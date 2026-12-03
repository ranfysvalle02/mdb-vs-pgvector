from dataclasses import dataclass

EXACT = "exact"

# nomongo-t is its own standalone server, independent of the pgvector/MongoDB topology, so the same
# connection applies to both. Its TLS cert + admin token are generated on first container boot and
# copied to the host by docker/nomongot/pull-secrets.sh.
NOMONGOT = {
    "nomongot_address": "localhost:27029",
    "nomongot_ca": "docker/nomongot/secrets/server.crt",
    "nomongot_token": "docker/nomongot/secrets/admin.token",
}

TOPOLOGIES = {
    # Everything for an engine on one node: Postgres + pgvector, and mongod + mongot (Atlas Local).
    "colocated": {
        "pg_dsn": "postgresql://bench:benchpassword@localhost:5432/vectordb",
        "pg_read_dsn": None,
        "mongo_uri": "mongodb://bench:benchpassword@localhost:27017/?directConnection=true",
        "mongot_container": "bench_atlas_local",
        **NOMONGOT,
    },
    # Search isolated from the operational node: vector reads hit a Postgres streaming replica;
    # MongoDB runs mongot in its own container (the Search Nodes architecture).
    "isolated": {
        "pg_dsn": "postgresql://bench:benchpassword@localhost:5433/vectordb",
        "pg_read_dsn": "postgresql://bench:benchpassword@localhost:5434/vectordb",
        "mongo_uri": "mongodb://localhost:27018/?directConnection=true",
        "mongot_container": "bench_mongot",
        **NOMONGOT,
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
    nomongot_address: str = "localhost:27029"
    nomongot_ca: str | None = None
    nomongot_token: str | None = None
    nomongot_stream_mode: str = "auto"  # nomongot-stream: "auto" (per-segment router) or "finite"

    @property
    def pg_search_dsn(self) -> str:
        return self.pg_read_dsn or self.pg_dsn
