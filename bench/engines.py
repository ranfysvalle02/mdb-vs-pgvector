import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import psycopg
from bson.binary import Binary, BinaryVectorDtype
from pgvector.psycopg import register_vector
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from .config import EXACT, BenchConfig

Search = Callable[[np.ndarray], list[int]]


class Engine(ABC):
    name: str
    label: str
    param_name: str

    def __init__(self, cfg: BenchConfig):
        self.cfg = cfg
        self.build_warnings: list[str] = []

    @abstractmethod
    def describe(self) -> dict: ...

    @abstractmethod
    def load(self, docs: np.ndarray) -> float:
        """Recreate the collection/table and bulk-insert docs; returns seconds."""

    @abstractmethod
    def build_index(self) -> float:
        """Build the ANN index and wait until it is queryable; returns seconds."""

    @abstractmethod
    def searcher(self, param: int | str) -> Search:
        """Returns a top-k search function configured with the given search-effort parameter."""

    def setting(self, param: int | str) -> str:
        return EXACT if param == EXACT else f"{self.param_name}={param}"

    @abstractmethod
    def close(self) -> None: ...


class PgVector(Engine):
    name = "pgvector"
    label = "pgvector (HNSW)"
    param_name = "ef_search"
    INDEX = "items_embedding_hnsw"

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        self.conn = self._connect()
        self.notices: list[str] = []
        self.conn.add_notice_handler(lambda d: self.notices.append(d.message_primary))
        self._session: psycopg.Connection | None = None

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.cfg.pg_dsn, autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        return conn

    def describe(self) -> dict:
        q = lambda sql: self.conn.execute(sql).fetchone()[0]
        return {
            "version": q("SHOW server_version"),
            "pgvector": q("SELECT extversion FROM pg_extension WHERE extname = 'vector'"),
            "shared_buffers": q("SHOW shared_buffers"),
            "maintenance_work_mem": q("SHOW maintenance_work_mem"),
        }

    def load(self, docs: np.ndarray) -> float:
        self.conn.execute("DROP TABLE IF EXISTS items")
        self.conn.execute(f"CREATE TABLE items (id int PRIMARY KEY, embedding vector({self.cfg.dims}))")
        t0 = time.perf_counter()
        with self.conn.transaction():
            with self.conn.cursor().copy("COPY items (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["int4", "vector"])
                for i, vec in enumerate(docs):
                    copy.write_row((i, vec))
        elapsed = time.perf_counter() - t0
        self.conn.execute("VACUUM ANALYZE items")
        return elapsed

    def build_index(self) -> float:
        self.conn.execute(f"SET max_parallel_maintenance_workers = {self.cfg.pg_build_workers}")
        self.notices.clear()
        t0 = time.perf_counter()
        self.conn.execute(
            f"CREATE INDEX {self.INDEX} ON items USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {self.cfg.hnsw_m}, ef_construction = {self.cfg.hnsw_ef_construction})"
        )
        elapsed = time.perf_counter() - t0
        self.build_warnings = [f"postgres notice: {n}" for n in self.notices]
        return elapsed

    def searcher(self, param: int | str) -> Search:
        # Planner settings are baked into cached prepared plans, so each setting gets a fresh session.
        if self._session is not None:
            self._session.close()
        conn = self._session = self._connect()
        if param == EXACT:
            conn.execute("SET enable_indexscan = off")
        else:
            conn.execute("SET enable_seqscan = off")
            conn.execute(f"SET hnsw.ef_search = {int(param)}")

        sql = f"SELECT id FROM items ORDER BY embedding <=> %s LIMIT {self.cfg.k}"
        plan = "\n".join(r[0] for r in conn.execute(f"EXPLAIN {sql}", (np.ones(self.cfg.dims, np.float32),)))
        if (self.INDEX in plan) == (param == EXACT):
            raise RuntimeError(f"unexpected plan for {self.setting(param)}:\n{plan}")

        def search(q: np.ndarray) -> list[int]:
            return [r[0] for r in conn.execute(sql, (q,), prepare=True).fetchall()]

        return search

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
        self.conn.close()


class AtlasVectorSearch(Engine):
    name = "atlas"
    label = "Atlas Vector Search"
    param_name = "numCandidates"
    INDEX = "vector_index"
    BATCH = 1_000
    INDEX_TIMEOUT_S = 1_800

    def __init__(self, cfg: BenchConfig):
        super().__init__(cfg)
        self.client = MongoClient(cfg.mongo_uri)
        self.col = self.client["vectordb"]["items"]

    def describe(self) -> dict:
        return {"version": self.client.server_info()["version"]}

    def load(self, docs: np.ndarray) -> float:
        self.col.drop()
        t0 = time.perf_counter()
        for start in range(0, len(docs), self.BATCH):
            batch = [
                {"_id": i, "embedding": Binary.from_vector(docs[i], BinaryVectorDtype.FLOAT32)}
                for i in range(start, min(start + self.BATCH, len(docs)))
            ]
            self.col.insert_many(batch, ordered=False)
        return time.perf_counter() - t0

    def build_index(self) -> float:
        field = {
            "type": "vector",
            "path": "embedding",
            "numDimensions": self.cfg.dims,
            "similarity": "cosine",
            "hnswOptions": {"maxEdges": self.cfg.hnsw_m, "numEdgeCandidates": self.cfg.hnsw_ef_construction},
        }
        t0 = time.perf_counter()
        self.col.create_search_index(SearchIndexModel(definition={"fields": [field]}, name=self.INDEX, type="vectorSearch"))
        while True:
            indexes = list(self.col.list_search_indexes(self.INDEX))
            if indexes and indexes[0].get("status") == "FAILED":
                raise RuntimeError(f"search index build failed: {indexes[0]}")
            if indexes and indexes[0].get("queryable") is True:
                return time.perf_counter() - t0
            if time.perf_counter() - t0 > self.INDEX_TIMEOUT_S:
                raise TimeoutError(f"search index not queryable after {self.INDEX_TIMEOUT_S}s")
            time.sleep(0.1)

    def searcher(self, param: int | str) -> Search:
        stage = {"index": self.INDEX, "path": "embedding", "limit": self.cfg.k}
        if param == EXACT:
            stage["exact"] = True
        else:
            stage["numCandidates"] = int(param)
        col = self.col

        def search(q: np.ndarray) -> list[int]:
            pipeline = [
                {"$vectorSearch": {**stage, "queryVector": Binary.from_vector(q, BinaryVectorDtype.FLOAT32)}},
                {"$project": {"_id": 1}},
            ]
            return [doc["_id"] for doc in col.aggregate(pipeline)]

        return search

    def close(self) -> None:
        self.client.close()


ENGINES: dict[str, type[Engine]] = {e.name: e for e in (PgVector, AtlasVectorSearch)}


def make_engine(name: str, cfg: BenchConfig) -> Engine:
    return ENGINES[name](cfg)
