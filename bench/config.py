from dataclasses import dataclass

EXACT = "exact"


@dataclass(frozen=True)
class BenchConfig:
    pg_dsn: str
    mongo_uri: str
    dims: int
    k: int
    hnsw_m: int
    hnsw_ef_construction: int
    pg_build_workers: int
