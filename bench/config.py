from dataclasses import dataclass

EXACT = "exact"

TOPOLOGIES = {
    # Everything for an engine on one node: Postgres + pgvector, and mongod + mongot (Atlas Local).
    "colocated": {
        "pg_dsn": "postgresql://bench:benchpassword@localhost:5432/vectordb",
        "pg_read_dsn": None,
        "mongo_uri": "mongodb://bench:benchpassword@localhost:27017/?directConnection=true",
        "mongot_container": "bench_atlas_local",
    },
    # Search isolated from the operational node: vector reads hit a Postgres streaming replica;
    # MongoDB runs mongot in its own container (the Search Nodes architecture).
    "isolated": {
        "pg_dsn": "postgresql://bench:benchpassword@localhost:5433/vectordb",
        "pg_read_dsn": "postgresql://bench:benchpassword@localhost:5434/vectordb",
        "mongo_uri": "mongodb://localhost:27018/?directConnection=true",
        "mongot_container": "bench_mongot",
    },
}


@dataclass(frozen=True)
class BenchConfig:
    topology: str
    pg_dsn: str
    pg_read_dsn: str | None
    mongo_uri: str
    dims: int
    k: int
    hnsw_m: int
    hnsw_ef_construction: int
    pg_build_workers: int
    payload_bytes: int
    mongot_container: str | None = None
    pg_iterative_scan: str = "relaxed_order"

    @property
    def pg_search_dsn(self) -> str:
        return self.pg_read_dsn or self.pg_dsn
