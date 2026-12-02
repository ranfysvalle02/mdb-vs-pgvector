import time
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

# --- Benchmark Configuration ---
NUM_DOCS = 20_000
NUM_QUERIES = 500
DIMS = 384
TOP_K = 10
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64
HNSW_EF_SEARCH = 100
ATLAS_NUM_CANDIDATES = 100  # Analogous to ef_search

PG_CONN_STR = "postgresql://bench:benchpassword@localhost:5432/vectordb"
MONGO_URI = "mongodb://bench:benchpassword@localhost:27017/?directConnection=true"


def generate_dataset(n_docs: int, n_queries: int, dims: int):
    print(f"Generating {n_docs:,} docs & {n_queries:,} queries ({dims}d)...")
    rng = np.random.default_rng(42)
    docs = rng.standard_normal((n_docs, dims), dtype=np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)

    queries = rng.standard_normal((n_queries, dims), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    # Exact cosine similarity ground truth for Recall@K
    sims = queries @ docs.T
    ground_truth = np.argsort(-sims, axis=1)[:, :TOP_K]
    return docs, queries, ground_truth


def compute_metrics(latencies_ms: list[float], retrieved: list[list[int]], ground_truth: np.ndarray, total_time: float):
    recalls = [
        len(set(ret) & set(gt)) / TOP_K
        for ret, gt in zip(retrieved, ground_truth)
    ]
    return {
        "qps": len(latencies_ms) / total_time,
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "recall@10": float(np.mean(recalls)),
    }


def benchmark_pgvector(docs: np.ndarray, queries: np.ndarray, ground_truth: np.ndarray):
    print("\n--- Benchmarking pgvector ---")
    with psycopg.connect(PG_CONN_STR, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)

        conn.execute("DROP TABLE IF EXISTS items;")
        conn.execute(f"CREATE TABLE items (id INT PRIMARY KEY, embedding vector({DIMS}));")

        # 1. Ingestion (using Postgres COPY for realistic bulk performance)
        t0 = time.perf_counter()
        with conn.cursor().copy("COPY items (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "vector"])
            for idx, vec in enumerate(docs):
                copy.write_row((idx, vec))
        ingest_time = time.perf_counter() - t0

        # 2. Index Build
        t0 = time.perf_counter()
        conn.execute(
            f"CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION});"
        )
        index_time = time.perf_counter() - t0

        # 3. Search
        conn.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH};")
        # Warmup
        for q in queries[:20]:
            conn.execute("SELECT id FROM items ORDER BY embedding <=> %s LIMIT %s;", (q, TOP_K)).fetchall()

        latencies = []
        retrieved = []
        t_start = time.perf_counter()
        for q in queries:
            q0 = time.perf_counter()
            rows = conn.execute(
                "SELECT id FROM items ORDER BY embedding <=> %s LIMIT %s;",
                (q, TOP_K),
            ).fetchall()
            latencies.append((time.perf_counter() - q0) * 1000)
            retrieved.append([r[0] for r in rows])
        total_search_time = time.perf_counter() - t_start

    stats = compute_metrics(latencies, retrieved, ground_truth, total_search_time)
    stats["ingest_s"] = ingest_time
    stats["index_s"] = index_time
    return stats


def benchmark_atlas_search(docs: np.ndarray, queries: np.ndarray, ground_truth: np.ndarray):
    print("\n--- Benchmarking MongoDB Atlas Vector Search (Local) ---")
    client = MongoClient(MONGO_URI)
    db = client["vectordb"]
    col = db["items"]
    col.drop()

    # 1. Ingestion
    t0 = time.perf_counter()
    batch_size = 2_000
    for i in range(0, len(docs), batch_size):
        batch = [
            {"_id": idx, "embedding": docs[idx].tolist()}
            for idx in range(i, min(i + batch_size, len(docs)))
        ]
        col.insert_many(batch, ordered=False)
    ingest_time = time.perf_counter() - t0

    # 2. Index Build (mongot builds asynchronously; poll until queryable)
    t0 = time.perf_counter()
    index_model = SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": DIMS,
                    "similarity": "cosine",
                }
            ]
        },
        name="vector_index",
        type="vectorSearch",
    )
    col.create_search_index(model=index_model)

    while True:
        indexes = list(col.list_search_indexes("vector_index"))
        if indexes and indexes[0].get("queryable") is True:
            break
        time.sleep(0.5)
    index_time = time.perf_counter() - t0

    # 3. Search
    def run_query(q_list):
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "embedding",
                    "queryVector": q_list,
                    "numCandidates": ATLAS_NUM_CANDIDATES,
                    "limit": TOP_K,
                }
            },
            {"$project": {"_id": 1}},
        ]
        return [doc["_id"] for doc in col.aggregate(pipeline)]

    query_lists = [q.tolist() for q in queries]
    # Warmup
    for q in query_lists[:20]:
        run_query(q)

    latencies = []
    retrieved = []
    t_start = time.perf_counter()
    for q in query_lists:
        q0 = time.perf_counter()
        res = run_query(q)
        latencies.append((time.perf_counter() - q0) * 1000)
        retrieved.append(res)
    total_search_time = time.perf_counter() - t_start

    client.close()
    stats = compute_metrics(latencies, retrieved, ground_truth, total_search_time)
    stats["ingest_s"] = ingest_time
    stats["index_s"] = index_time
    return stats


def main():
    docs, queries, ground_truth = generate_dataset(NUM_DOCS, NUM_QUERIES, DIMS)
    pg_stats = benchmark_pgvector(docs, queries, ground_truth)
    atlas_stats = benchmark_atlas_search(docs, queries, ground_truth)

    print("\n" + "=" * 62)
    print(f"{'Metric':<22} | {'pgvector (HNSW)':<17} | {'Atlas Vector Search':<18}")
    print("-" * 62)
    metrics = [
        ("Ingest Time (s)", "ingest_s", ".2f"),
        ("Index Build/Sync (s)", "index_s", ".2f"),
        ("Throughput (QPS)", "qps", ".1f"),
        ("Latency p50 (ms)", "p50_ms", ".2f"),
        ("Latency p95 (ms)", "p95_ms", ".2f"),
        ("Latency p99 (ms)", "p99_ms", ".2f"),
        ("Recall@10", "recall@10", ".4f"),
    ]
    for label, key, fmt in metrics:
        pg_val = f"{pg_stats[key]:{fmt}}"
        at_val = f"{atlas_stats[key]:{fmt}}"
        print(f"{label:<22} | {pg_val:<17} | {at_val:<18}")
    print("=" * 62)


if __name__ == "__main__":
    main()
