import os
import subprocess
import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import psycopg
from bson.binary import Binary, BinaryVectorDtype
from pgvector.psycopg import register_vector
from psycopg import sql
from pymongo import MongoClient
from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from .config import EXACT, BenchConfig
from .datasets import payload_text

Search = Callable[[np.ndarray], list[int]]

OLTP_ROWS = 100_000


class Writer(ABC):
    @abstractmethod
    def insert(self, doc_id: int, label: str, vec: np.ndarray) -> None: ...

    @abstractmethod
    def update(self, doc_id: int, vec: np.ndarray) -> None: ...

    @abstractmethod
    def delete(self, doc_id: int) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class OltpClient(ABC):
    @abstractmethod
    def transact(self, account_id: int) -> None:
        """Point read + single-row update: the operational traffic sharing the node."""

    @abstractmethod
    def close(self) -> None: ...


class Engine(ABC):
    name: str
    label: str
    param_name: str
    supports_oltp: bool = True  # whether the engine can also run the OLTP contention workload

    def __init__(self, cfg: BenchConfig):
        self.cfg = cfg
        self.build_warnings: list[str] = []

    @abstractmethod
    def describe(self) -> dict: ...

    @abstractmethod
    def load(self, ids: np.ndarray, vectors: np.ndarray, labels: np.ndarray) -> float:
        """Recreate the collection/table and bulk-insert docs (with payload); returns seconds."""

    @abstractmethod
    def build_index(self) -> float:
        """Build the vector index (+ label filter) and wait until it is queryable on the node
        that serves searches; returns seconds."""

    @abstractmethod
    def searcher(self, effort: int | str, label: str | None = None) -> Search:
        """Top-k search returning ids (payload is fetched too, for parity) at a given effort."""

    def plan(self, effort: int | str, label: str | None = None) -> str:
        return self.name

    @abstractmethod
    def writer(self) -> Writer: ...

    @abstractmethod
    def stats(self) -> dict: ...

    def maintenance(self) -> dict:
        """Run the engine's recommended maintenance after heavy churn; returns {step: seconds}."""
        return {}

    @abstractmethod
    def oltp_setup(self, rows: int = OLTP_ROWS) -> None: ...

    @abstractmethod
    def oltp_client(self) -> OltpClient: ...

    def setting(self, effort: int | str) -> str:
        return EXACT if effort == EXACT else f"{self.param_name}={effort}"

    @abstractmethod
    def close(self) -> None: ...


# ------------------------------------------------------------------ pgvector


def _pg_connect(dsn: str) -> psycopg.Connection:
    conn = psycopg.connect(dsn, autocommit=True)
    register_vector(conn)
    return conn


class _PgWriter(Writer):
    def __init__(self, cfg: BenchConfig):
        self.conn, self.cfg = _pg_connect(cfg.pg_dsn), cfg

    def insert(self, doc_id, label, vec):
        self.conn.execute("INSERT INTO items (id, label, embedding, payload) VALUES (%s, %s, %s, %s)",
                          (doc_id, label, vec, payload_text(doc_id, self.cfg.payload_bytes)), prepare=True)

    def update(self, doc_id, vec):
        self.conn.execute("UPDATE items SET embedding = %s WHERE id = %s", (vec, doc_id), prepare=True)

    def delete(self, doc_id):
        self.conn.execute("DELETE FROM items WHERE id = %s", (doc_id,), prepare=True)

    def close(self):
        self.conn.close()


class _PgOltp(OltpClient):
    def __init__(self, cfg: BenchConfig):
        self.conn = psycopg.connect(cfg.pg_dsn, autocommit=True)

    def transact(self, account_id):
        self.conn.execute("SELECT balance, note FROM accounts WHERE id = %s", (account_id,), prepare=True).fetchone()
        self.conn.execute("UPDATE accounts SET balance = balance + 1 WHERE id = %s", (account_id,), prepare=True)

    def close(self):
        self.conn.close()


class PgVector(Engine):
    name = "pgvector"
    label = "pgvector (HNSW)"
    param_name = "ef_search"
    INDEX = "items_embedding_hnsw"
    LABEL_INDEX = "items_label_idx"
    REPLICA_TIMEOUT_S = 1_800

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        if cfg.pg_iterative_scan != "relaxed_order":
            self.label = f"pgvector (HNSW, iterative_scan={cfg.pg_iterative_scan})"
        self.conn = psycopg.connect(cfg.pg_dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.notices: list[str] = []
        self.conn.add_notice_handler(lambda d: self.notices.append(d.message_primary))
        self._session: psycopg.Connection | None = None

    def describe(self) -> dict:
        q = lambda s: self.conn.execute(s).fetchone()[0]
        q("SELECT '[1]'::vector")  # loads the extension library, which registers the hnsw.* settings
        return {
            "version": q("SHOW server_version"),
            "pgvector": q("SELECT extversion FROM pg_extension WHERE extname = 'vector'"),
            "shared_buffers": q("SHOW shared_buffers"),
            "maintenance_work_mem": q("SHOW maintenance_work_mem"),
            "search_node": "replica" if self.cfg.pg_read_dsn else "primary",
            "iterative_scan": self.cfg.pg_iterative_scan,
            "max_scan_tuples": q("SHOW hnsw.max_scan_tuples"),
        }

    def load(self, ids, vectors, labels):
        self.conn.execute("DROP TABLE IF EXISTS items")
        self.conn.execute(
            f"CREATE TABLE items (id bigint PRIMARY KEY, label text NOT NULL, "
            f"embedding vector({self.cfg.dims}) NOT NULL, payload text NOT NULL)"
        )
        t0 = time.perf_counter()
        with self.conn.transaction():
            copy_sql = "COPY items (id, label, embedding, payload) FROM STDIN WITH (FORMAT BINARY)"
            with self.conn.cursor().copy(copy_sql) as copy:
                copy.set_types(["int8", "text", "vector", "text"])
                for doc_id, vec, label in zip(ids.tolist(), vectors, labels):
                    copy.write_row((doc_id, label, vec, payload_text(doc_id, self.cfg.payload_bytes)))
        elapsed = time.perf_counter() - t0
        self.conn.execute("VACUUM ANALYZE items")
        return elapsed

    def _wait_for_replica(self, timeout_s: float | None = None) -> None:
        if not self.cfg.pg_read_dsn:
            return
        lsn = self.conn.execute("SELECT pg_current_wal_lsn()").fetchone()[0]
        deadline = time.perf_counter() + (timeout_s or self.REPLICA_TIMEOUT_S)
        with psycopg.connect(self.cfg.pg_read_dsn, autocommit=True) as replica:
            while not replica.execute("SELECT pg_last_wal_replay_lsn() >= %s::pg_lsn", (lsn,)).fetchone()[0]:
                if time.perf_counter() > deadline:
                    raise TimeoutError("replica did not catch up")
                time.sleep(0.05)

    def build_index(self):
        self.conn.execute(f"SET max_parallel_maintenance_workers = {self.cfg.pg_build_workers}")
        self.notices.clear()
        t0 = time.perf_counter()
        self.conn.execute(f"CREATE INDEX {self.LABEL_INDEX} ON items (label)")
        self.conn.execute(
            f"CREATE INDEX {self.INDEX} ON items USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {self.cfg.hnsw_m}, ef_construction = {self.cfg.hnsw_ef_construction})"
        )
        self.conn.execute("ANALYZE items")
        self._wait_for_replica()
        elapsed = time.perf_counter() - t0
        self.build_warnings = [f"postgres notice: {n}" for n in self.notices]
        return elapsed

    def _sql(self, label: str | None) -> sql.Composed:
        k = sql.Literal(self.cfg.k)
        if label is None:
            return sql.SQL("SELECT id, payload FROM items ORDER BY embedding <=> %s LIMIT {}").format(k)
        # relaxed_order iterative scans can return slightly out-of-order rows; the outer sort fixes that.
        return sql.SQL(
            "WITH r AS MATERIALIZED (SELECT id, payload, embedding <=> %s AS d FROM items "
            "WHERE label = {} ORDER BY d LIMIT {}) SELECT id, payload FROM r ORDER BY d + 0"
        ).format(sql.Literal(label), k)

    def _configure(self, conn: psycopg.Connection, effort, label) -> None:
        if effort == EXACT:
            conn.execute("SET enable_indexscan = off")
            return
        conn.execute(f"SET hnsw.ef_search = {int(effort)}")
        if label is None:
            conn.execute("SET enable_seqscan = off")
        else:
            # off (pgvector's default) post-filters a single ef_search-sized candidate list, so
            # selective filters can return fewer than k rows; the iterative modes keep scanning.
            conn.execute(f"SET hnsw.iterative_scan = {self.cfg.pg_iterative_scan}")

    def plan(self, effort, label=None):
        with _pg_connect(self.cfg.pg_search_dsn) as conn:
            self._configure(conn, effort, label)
            text = "\n".join(r[0] for r in conn.execute(
                sql.SQL("EXPLAIN ") + self._sql(label), (np.ones(self.cfg.dims, np.float32),)))
        if self.INDEX in text:
            return "hnsw"
        if self.LABEL_INDEX in text:
            return "btree+sort"
        return "seqscan+sort"

    def searcher(self, effort, label=None):
        # Planner settings are baked into cached prepared plans, so each setting gets a fresh session.
        if self._session is not None:
            self._session.close()
        conn = self._session = _pg_connect(self.cfg.pg_search_dsn)
        self._configure(conn, effort, label)
        if label is None and (self.plan(effort) == "hnsw") == (effort == EXACT):
            raise RuntimeError(f"unexpected plan for {self.setting(effort)}")
        query = self._sql(label)

        def search(q):
            return [r[0] for r in conn.execute(query, (q,), prepare=True).fetchall()]

        return search

    def writer(self):
        return _PgWriter(self.cfg)

    def stats(self):
        row = self.conn.execute(
            "SELECT pg_relation_size(%s), pg_total_relation_size('items'), n_live_tup, n_dead_tup, "
            "autovacuum_count FROM pg_stat_user_tables WHERE relname = 'items'", (self.INDEX,)
        ).fetchone()
        keys = ("vector_index_bytes", "total_bytes", "live_rows", "dead_rows", "autovacuums")
        return dict(zip(keys, row)) if row else {}

    def maintenance(self):
        t0 = time.perf_counter()
        self.conn.execute("VACUUM items")
        self._wait_for_replica()
        return {"vacuum_s": time.perf_counter() - t0}

    def reindex(self) -> float:
        """pgvector's own advice when VACUUM on a big HNSW index is slow: rebuild it first."""
        self.conn.execute(f"SET max_parallel_maintenance_workers = {self.cfg.pg_build_workers}")
        t0 = time.perf_counter()
        self.conn.execute(f"REINDEX INDEX CONCURRENTLY {self.INDEX}")
        self._wait_for_replica()
        return time.perf_counter() - t0

    def oltp_setup(self, rows=OLTP_ROWS):
        self.conn.execute("DROP TABLE IF EXISTS accounts")
        self.conn.execute("CREATE TABLE accounts (id int PRIMARY KEY, balance bigint NOT NULL, note text NOT NULL)")
        self.conn.execute("INSERT INTO accounts SELECT g, 0, repeat('x', 200) FROM generate_series(0, %s) g",
                          (rows - 1,))
        self.conn.execute("VACUUM ANALYZE accounts")
        self._wait_for_replica()

    def oltp_client(self):
        return _PgOltp(self.cfg)

    def close(self):
        if self._session is not None:
            self._session.close()
        self.conn.close()


# ------------------------------------------------------------------ MongoDB


def _bin(vec: np.ndarray) -> Binary:
    return Binary.from_vector(vec, BinaryVectorDtype.FLOAT32)


class _MongoWriter(Writer):
    def __init__(self, cfg: BenchConfig):
        self.client, self.cfg = MongoClient(cfg.mongo_uri), cfg
        self.col = self.client["vectordb"]["items"]

    def insert(self, doc_id, label, vec):
        self.col.insert_one({"_id": doc_id, "label": label, "embedding": _bin(vec),
                             "payload": payload_text(doc_id, self.cfg.payload_bytes)})

    def update(self, doc_id, vec):
        self.col.update_one({"_id": doc_id}, {"$set": {"embedding": _bin(vec)}})

    def delete(self, doc_id):
        self.col.delete_one({"_id": doc_id})

    def close(self):
        self.client.close()


class _MongoOltp(OltpClient):
    def __init__(self, cfg: BenchConfig):
        self.client = MongoClient(cfg.mongo_uri)
        self.col = self.client["vectordb"]["accounts"]

    def transact(self, account_id):
        self.col.find_one({"_id": account_id}, {"balance": 1, "note": 1})
        self.col.update_one({"_id": account_id}, {"$inc": {"balance": 1}})

    def close(self):
        self.client.close()


class AtlasVectorSearch(Engine):
    name = "atlas"
    label = "MongoDB Vector Search"
    param_name = "numCandidates"
    INDEX = "vector_index"
    BATCH = 1_000
    INDEX_TIMEOUT_S = 3_600

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        self.client = MongoClient(cfg.mongo_uri)
        self.db = self.client["vectordb"]
        self.col = self.db["items"]

    def describe(self):
        return {"version": self.client.server_info()["version"],
                "search_node": "separate mongot" if self.cfg.topology == "isolated" else "co-located mongot"}

    def load(self, ids, vectors, labels):
        self.col.drop()
        self._wait_index_gone()
        t0 = time.perf_counter()
        id_list = ids.tolist()
        for start in range(0, len(id_list), self.BATCH):
            batch = [
                {"_id": id_list[i], "label": labels[i], "embedding": _bin(vectors[i]),
                 "payload": payload_text(id_list[i], self.cfg.payload_bytes)}
                for i in range(start, min(start + self.BATCH, len(id_list)))
            ]
            self.col.insert_many(batch, ordered=False)
        return time.perf_counter() - t0

    def _wait_index_gone(self, timeout_s: float = 120) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            try:
                if not list(self.col.list_search_indexes(self.INDEX)):
                    return
            except OperationFailure:
                return
            time.sleep(0.5)

    def build_index(self):
        definition = {"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": self.cfg.dims, "similarity": "cosine",
             "hnswOptions": {"maxEdges": self.cfg.hnsw_m, "numEdgeCandidates": self.cfg.hnsw_ef_construction}},
            {"type": "filter", "path": "label"},
        ]}
        t0 = time.perf_counter()
        model = SearchIndexModel(definition=definition, name=self.INDEX, type="vectorSearch")
        while True:
            try:
                self.col.create_search_index(model)
                break
            except OperationFailure as e:
                if "already exists" not in str(e) or time.perf_counter() - t0 > 120:
                    raise
                time.sleep(1)
        while True:
            indexes = list(self.col.list_search_indexes(self.INDEX))
            if indexes and indexes[0].get("status") == "FAILED":
                raise RuntimeError(f"search index build failed: {indexes[0]}")
            if indexes and indexes[0].get("queryable") is True:
                return time.perf_counter() - t0
            if time.perf_counter() - t0 > self.INDEX_TIMEOUT_S:
                raise TimeoutError(f"search index not queryable after {self.INDEX_TIMEOUT_S}s")
            time.sleep(0.1)

    def searcher(self, effort, label=None):
        stage = {"index": self.INDEX, "path": "embedding", "limit": self.cfg.k}
        if effort == EXACT:
            stage["exact"] = True
        else:
            stage["numCandidates"] = int(effort)
        if label is not None:
            stage["filter"] = {"label": label}
        col = self.col

        def search(q):
            pipeline = [{"$vectorSearch": {**stage, "queryVector": _bin(q)}}, {"$project": {"_id": 1, "payload": 1}}]
            return [doc["_id"] for doc in col.aggregate(pipeline)]

        return search

    def plan(self, effort, label=None):
        return "mongot (pre-filter)" if label else "mongot"

    def writer(self):
        return _MongoWriter(self.cfg)

    def _mongot_bytes(self) -> int | None:
        """Size of mongot's Lucene data on disk; $collStats only sees mongod's own files."""
        if not self.cfg.mongot_container:
            return None
        try:
            out = subprocess.run(["docker", "exec", self.cfg.mongot_container, "du", "-sk", "/data/mongot"],
                                 capture_output=True, text=True, timeout=30, check=True).stdout
            return int(out.split()[0]) * 1024
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def stats(self):
        s = next(self.col.aggregate([{"$collStats": {"storageStats": {}}}]))["storageStats"]
        mongod = s.get("storageSize", 0) + s.get("totalIndexSize", 0)
        mongot = self._mongot_bytes()
        return {"live_rows": s.get("count"), "vector_index_bytes": mongot,
                "total_bytes": mongod + mongot if mongot is not None else None}

    def oltp_setup(self, rows=OLTP_ROWS):
        accounts = self.db["accounts"]
        accounts.drop()
        note = "x" * 200
        for start in range(0, rows, 10_000):
            accounts.insert_many([{"_id": i, "balance": 0, "note": note} for i in range(start, min(start + 10_000, rows))])

    def oltp_client(self):
        return _MongoOltp(self.cfg)

    def close(self):
        self.client.close()


# ------------------------------------------------------------------ nomongo-t (standalone mongot)
#
# nomongo-t is a fork of MongoDB's mongot that serves Lucene full-text and vector search over gRPC
# with no mongod. The client creates an index, pushes BSON straight into Lucene, and searches it.
# That makes it two things for this benchmark: an ablation of AtlasVectorSearch's mongod -> mongot
# hop (same Lucene engine, no coordinator, no document fetch), and a home for nomongo-t's streaming
# filtered vector search -- a third filtering strategy beside pgvector's iterative_scan and Lucene's
# pre-filter + exact fallback. It is not a general database (no OLTP), so supports_oltp is False and
# it opts out of the contention track; search, filtered and churn all apply.

NOMONGOT_INDEX = "items"
NOMONGOT_VERSION = os.environ.get("NOMONGOT_VERSION", "nomongo-t standalone")
# Classic and streaming engines share one physical index (streaming is a query-time option, not an
# index option), so remember what this process already ingested and skip a redundant rebuild for the
# second engine. Keyed by (address, name) and reset each fresh `python benchmark.py`, so a new run
# never reuses a previous run's data.
_NOMONGOT_BUILT: dict[tuple[str, str], int] = {}


def _nomongot_modules():
    try:
        from mongot_standalone import Client, api, decode_bson, encode_bson
    except ImportError as e:  # keep the harness usable for pgvector/atlas without the client installed
        raise RuntimeError("nomongo-t engine needs: pip install mongot-standalone-client==0.13.0") from e
    return Client, api, encode_bson, decode_bson


def _nomongot_client(cfg: BenchConfig):
    Client, *_ = _nomongot_modules()
    kwargs = {}
    if cfg.nomongot_ca:
        kwargs["ca_file"] = cfg.nomongot_ca
    if cfg.nomongot_token:
        kwargs["token_file"] = cfg.nomongot_token
    return Client(cfg.nomongot_address, **kwargs)


def _nomongot_index_id(client, name: str = NOMONGOT_INDEX) -> str:
    _, api, *_ = _nomongot_modules()
    for idx in client.list_indexes(api.ListIndexesRequest()).indexes:
        if idx.name == name:
            return idx.index_id
    raise RuntimeError(f"nomongo-t index {name!r} not found; run load() first")


def nomongot_query_body(mode: str, k: int, effort, label: str | None, stored: bool) -> dict:
    """The vector-search body (minus queryVector), shared by every search and unit-tested directly.

    `stream` is nomongo-t's resumable filtered walk: `stream_finite` uses a streaming candidate pool
    under the ordinary top-k contract; `stream_auto` lets each Lucene segment pick classic or
    streaming. Exact search is exact per segment and never streams.
    """
    body: dict = {"path": "embedding", "limit": k}
    if stored:
        body["returnStoredSource"] = True
    if label is not None:
        body["filter"] = {"label": label}
    if effort == EXACT:
        body["exact"] = True
        return body
    body["numCandidates"] = int(effort)
    if mode == "stream_finite":
        body["stream"] = True
    elif mode == "stream_auto":
        body["stream"] = "auto"
    return body


class _NoMongoTWriter(Writer):
    def __init__(self, cfg: BenchConfig, concern: str):
        self.cfg = cfg
        self.client = _nomongot_client(cfg)
        self.index_id = _nomongot_index_id(self.client)
        self.concern = concern

    def insert(self, doc_id, label, vec):
        self.client.upsert(self.index_id, {"_id": doc_id, "label": label, "embedding": _bin(vec),
                           "payload": payload_text(doc_id, self.cfg.payload_bytes)}, concern=self.concern)

    def update(self, doc_id, vec):
        # An upsert replaces the whole document, so re-supply the deterministic payload. The churn
        # track queries unfiltered, so the label (unused there) is intentionally not rewritten here.
        self.client.upsert(self.index_id, {"_id": doc_id, "embedding": _bin(vec),
                           "payload": payload_text(doc_id, self.cfg.payload_bytes)}, concern=self.concern)

    def delete(self, doc_id):
        self.client.delete(self.index_id, doc_id, concern=self.concern)

    def close(self):
        self.client.close()


class NoMongoT(Engine):
    name = "nomongot"
    label = "nomongo-t (Lucene direct)"
    param_name = "numCandidates"
    mode = "classic"
    supports_oltp = False
    BATCH = 1_000
    INDEX_TIMEOUT_S = 3_600
    # The cheapest write; search visibility then follows the server's refreshIntervalMillis (~1s).
    WRITE_CONCERN = "indexed"

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        self.client = _nomongot_client(cfg)
        self.index_id: str | None = None
        self._stored = True
        self._search_client = None
        self._search_index_id = None

    def describe(self):
        return {"version": NOMONGOT_VERSION, "search_node": "lucene-direct (no mongod)", "mode": self.mode}

    def _definition(self, stored: bool) -> dict:
        definition = {"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": self.cfg.dims, "similarity": "cosine",
             "hnswOptions": {"maxEdges": self.cfg.hnsw_m, "numEdgeCandidates": self.cfg.hnsw_ef_construction}},
            {"type": "filter", "path": "label"},
        ]}
        if stored:
            # Vector indexes reject storedSource:true; the document form stores just the payload so
            # the query can return the 1 KB blob over the wire (parity with the other engines, which
            # project {_id, payload}). `_id` is always returned at the hit's top level regardless.
            definition["storedSource"] = {"include": ["payload"]}
        return definition

    def _drop_existing(self):
        # DropIndex is optimistic-concurrency controlled: expected_revision must match the index's
        # current revision (the default 0 is rejected with "Index revision changed" once an index has
        # been built). Re-list each pass so a revision bumped by a background merge just retries.
        _, api, *_ = _nomongot_modules()
        deadline = time.perf_counter() + 120
        while True:
            stale = [i for i in self.client.list_indexes(api.ListIndexesRequest()).indexes
                     if i.name == NOMONGOT_INDEX]
            if not stale:
                return
            if time.perf_counter() > deadline:
                raise TimeoutError("existing nomongo-t index did not drop")
            for idx in stale:
                try:
                    self.client.drop_index(api.DropIndexRequest(
                        index_id=idx.index_id, expected_revision=idx.desired_revision))
                except Exception as e:  # noqa: BLE001 -- revision raced a merge; re-list and retry
                    if "revision" not in str(e).lower():
                        raise
            time.sleep(0.5)

    def _wait_ready(self):
        _, api, *_ = _nomongot_modules()
        deadline = time.perf_counter() + self.INDEX_TIMEOUT_S
        while True:
            idx = self.client.get_index(api.GetIndexRequest(index_id=self.index_id))
            if idx.lifecycle_state == "READY":
                return
            if idx.lifecycle_state == "FAILED":
                raise RuntimeError(f"nomongo-t index build failed: {idx.failure_message}")
            if time.perf_counter() > deadline:
                raise TimeoutError("nomongo-t index not READY")
            time.sleep(0.1)

    def load(self, ids, vectors, labels):
        _, api, encode_bson, _ = _nomongot_modules()
        key, n = (self.cfg.nomongot_address, NOMONGOT_INDEX), len(ids)
        if _NOMONGOT_BUILT.get(key) == n:  # a sibling engine already ingested this corpus in-process
            self.index_id = _nomongot_index_id(self.client)
            idx = self.client.get_index(api.GetIndexRequest(index_id=self.index_id))
            self._stored = b"storedSource" in idx.active_definition_bson
            return 0.0
        self._drop_existing()
        for stored in (True, False):
            try:
                desc = self.client.create_index(api.CreateIndexRequest(
                    name=NOMONGOT_INDEX, type=api.INDEX_TYPE_VECTOR_SEARCH,
                    definition_bson=encode_bson(self._definition(stored))))
                self.index_id, self._stored = desc.index_id, stored
                break
            except Exception as e:  # noqa: BLE001 -- only swallow the storedSource-unsupported case
                if stored and "storedSource" in str(e):
                    self.build_warnings.append("nomongo-t: vector index rejected storedSource; payload is "
                                               "not stored or returned (recall is unaffected)")
                    continue
                raise
        self._wait_ready()
        t0 = time.perf_counter()
        id_list = ids.tolist()
        for start in range(0, n, self.BATCH):
            batch = [{"_id": id_list[i], "label": labels[i], "embedding": _bin(vectors[i]),
                      "payload": payload_text(id_list[i], self.cfg.payload_bytes)}
                     for i in range(start, min(start + self.BATCH, n))]
            self.client.upsert_many(self.index_id, batch, concern="indexed")
        elapsed = time.perf_counter() - t0
        self._expected = n
        _NOMONGOT_BUILT[key] = n
        return elapsed

    def build_index(self):
        # No separate build step in the push model: wait until every ingested document is searchable
        # (a stats refresh forces a reader refresh), nomongo-t's equivalent of "queryable".
        _, api, *_ = _nomongot_modules()
        expected = getattr(self, "_expected", None)
        if expected is None:  # reused an index a sibling engine already built in this process
            return 0.0
        t0 = time.perf_counter()
        while True:
            s = self.client.get_index_stats(api.GetIndexStatsRequest(index_id=self.index_id, refresh=True))
            if s.document_count >= expected:
                return time.perf_counter() - t0
            if time.perf_counter() - t0 > self.INDEX_TIMEOUT_S:
                raise TimeoutError(f"only {s.document_count}/{expected} docs searchable")
            time.sleep(0.2)

    def _ensure_search(self):
        if self._search_client is None:
            self._search_client = _nomongot_client(self.cfg)
            self._search_index_id = _nomongot_index_id(self._search_client)

    def searcher(self, effort, label=None):
        _, api, encode_bson, decode_bson = _nomongot_modules()
        self._ensure_search()
        client, index_id, k = self._search_client, self._search_index_id, self.cfg.k
        body = nomongot_query_body(self.mode, k, effort, label, self._stored)

        def search(q):
            req = api.QueryRequest(index_id=index_id, batch_size=k,
                                   query_bson=encode_bson({**body, "queryVector": _bin(q)}))
            resp = client.vector_search(req)
            return [hit["_id"] for hit in decode_bson(resp.batch_bson)["results"]]

        return search

    def plan(self, effort, label=None):
        if effort == EXACT:
            return "lucene-direct (exact)"
        if self.mode != "classic":
            return "lucene-direct (streaming)"
        return "lucene-direct (pre-filter)" if label else "lucene-direct"

    def writer(self):
        return _NoMongoTWriter(self.cfg, self.WRITE_CONCERN)

    def stats(self):
        _, api, *_ = _nomongot_modules()
        index_id = self.index_id or _nomongot_index_id(self.client)
        s = self.client.get_index_stats(api.GetIndexStatsRequest(index_id=index_id, refresh=True))
        index_bytes = s.index_size_bytes or None
        total = index_bytes
        if s.HasField("directory_size_bytes") and s.directory_size_bytes.value:
            total = s.directory_size_bytes.value
        return {"live_rows": s.document_count, "vector_index_bytes": index_bytes, "total_bytes": total}

    def oltp_setup(self, rows=OLTP_ROWS):
        raise NotImplementedError("nomongo-t has no operational workload; it skips the contention track")

    def oltp_client(self):
        raise NotImplementedError("nomongo-t has no operational workload; it skips the contention track")

    def close(self):
        if self._search_client is not None:
            self._search_client.close()
        self.client.close()


class NoMongoTStream(NoMongoT):
    name = "nomongot-stream"
    label = "nomongo-t (streaming)"
    # stream:"auto" is the production-intended router: each Lucene segment independently picks the
    # streaming walk or classic ANN, and a disconnected/underfilled streaming leaf falls back to
    # classic -- so it keeps classic's recall while using the streaming path where it is cheaper.
    # --nomongot-stream-mode finite forces stream:true,limit:k instead (no per-segment fallback),
    # which collapses on far-region filters; see the README's streaming-filtered section.
    mode = "stream_auto"

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        self.mode = "stream_finite" if getattr(cfg, "nomongot_stream_mode", "auto") == "finite" else "stream_auto"


# The head-to-head default; nomongo-t engines are opt-in via --engines.
DEFAULT_ENGINES = ("pgvector", "atlas")
ENGINES: dict[str, type[Engine]] = {
    e.name: e for e in (PgVector, AtlasVectorSearch, NoMongoT, NoMongoTStream)
}


def make_engine(name: str, cfg: BenchConfig) -> Engine:
    return ENGINES[name](cfg)
