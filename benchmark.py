"""pgvector vs. MongoDB Vector Search, head to head on real embeddings.

Tracks:
  search      unfiltered top-k: recall vs throughput, compared at equal recall
  filtered    the same across filter selectivities (50% down to 0.1% of the corpus)
  churn       updates/deletes/inserts under query load: freshness, recall drift, maintenance
  contention  OLTP transactions alongside a rising vector-search load (workload isolation)
  all         every track, in that order

Every engine is swept over its own search-effort knob (pgvector hnsw.ef_search, MongoDB
numCandidates) because the same number means different amounts of work in each; results
are compared at equal recall against exact ground truth.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from bench import report, ui
from bench.config import EXACT, TOPOLOGIES, BenchConfig
from bench.datasets import LABEL_PERCENTS, VECTORDBBENCH, load_dataset
from bench.engines import DEFAULT_ENGINES, ENGINES
from bench.tracks import churn, contention, filtered, search
from bench.tracks.common import Context

TRACKS = {"search": search, "filtered": filtered, "churn": churn, "contention": contention}
ATLAS_MIN_EF_CONSTRUCTION = 100
LUCENE_ENGINES = {"atlas", "nomongot", "nomongot-stream"}  # mongot/Lucene: numEdgeCandidates >= 100
EFFORT_LIMITS = {"pgvector": 1000, "atlas": 10_000, "nomongot": 10_000, "nomongot-stream": 10_000}
DEFAULT_SWEEP = "10,20,40,80,160,320,640,1000,exact"
DEFAULT_FILTERED_SWEEP = "10,40,100,200,400,1000"
QUICK = {
    "docs": 20_000,
    "queries": 200,
    "duration": 3.0,
    "repeats": 1,
    "pg_ef_search": "10,40,160,640,exact",
    "atlas_num_candidates": "10,40,160,640,exact",
    "pg_filtered_ef": "40,400",
    "atlas_filtered_candidates": "40,400",
    "labels": "label_50p,label_1p",
    "rounds": 2,
    "vector_clients": "0,4",
}


def efforts(value: str) -> list[int | str]:
    return [EXACT if v.strip() == EXACT else int(v) for v in value.split(",") if v.strip()]


def floats(value: str) -> list[float]:
    return [float(v) for v in value.split(",") if v.strip()]


def ints(value: str) -> list[int]:
    return [int(v) for v in value.split(",") if v.strip()]


def mix(value: str) -> dict[str, float]:
    out = {k: float(v) for k, v in (part.split("=") for part in value.split(","))}
    if set(out) != {"update", "delete", "insert"} or abs(sum(out.values()) - 1) > 1e-6:
        raise argparse.ArgumentTypeError("mix must be update=..,delete=..,insert=.. summing to 1")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("track", help=f"one of {', '.join([*TRACKS, 'all'])}, or a comma-separated list")

    d = p.add_argument_group("dataset")
    d.add_argument("--dataset", default="cohere-100k",
                   help=f"VectorDBBench set ({', '.join(VECTORDBBENCH)}; downloaded on first use), "
                        "hdf5:<ann-benchmarks file>, or random (diagnostic only)")
    d.add_argument("--docs", type=int, help="limit the corpus to the first N vectors")
    d.add_argument("--queries", type=int, default=1000)
    d.add_argument("-k", type=int, default=10, help="neighbors per query (recall@k)")
    d.add_argument("--payload-bytes", type=int, default=1024,
                   help="text stored with every doc and returned with every hit, by both engines")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--label-mode", choices=["shipped", "cluster"], default="shipped",
                   help="shipped: the dataset's own labels (VectorDBBench's are independent of the vectors); "
                        "cluster: each label is a ball in embedding space")

    i = p.add_argument_group("index (identical on both engines)")
    i.add_argument("--m", type=int, default=16, help="HNSW max edges per node (pgvector m / MongoDB maxEdges)")
    i.add_argument("--ef-construction", type=int, default=100,
                   help="HNSW build beam (pgvector ef_construction / MongoDB numEdgeCandidates, >= 100)")
    i.add_argument("--pg-build-workers", type=int, default=3)
    i.add_argument("--pg-iterative-scan", choices=["off", "strict_order", "relaxed_order"], default="relaxed_order",
                   help="pgvector hnsw.iterative_scan for filtered queries (pgvector's own default is off)")

    e = p.add_argument_group("environment")
    e.add_argument("--topology", choices=list(TOPOLOGIES), default="colocated",
                   help="colocated: one node per engine; isolated: Postgres primary + read replica vs "
                        "mongod + separate mongot (see docker-compose.yml profiles)")
    e.add_argument("--engines", default=",".join(DEFAULT_ENGINES),
                   help=f"comma-separated subset of {list(ENGINES)} (default: {','.join(DEFAULT_ENGINES)}; "
                        "nomongo-t engines need its server, see docker/nomongot/)")
    e.add_argument("--pg-dsn", help="override the topology's Postgres primary DSN")
    e.add_argument("--pg-read-dsn", help="override the topology's Postgres search DSN")
    e.add_argument("--mongo-uri", help="override the topology's MongoDB URI")
    e.add_argument("--nomongot-address", help="override the nomongo-t gRPC address (host:port)")
    e.add_argument("--nomongot-ca", help="override the nomongo-t TLS CA/cert file")
    e.add_argument("--nomongot-token", help="override the nomongo-t bearer token file")
    e.add_argument("--nomongot-stream-mode", choices=["auto", "finite"], default="auto",
                   help="nomongot-stream walk: auto (per-segment router, recall-safe) or finite "
                        "(forced finite pool, no exact fallback -- drops recall on far-region filters)")

    m = p.add_argument_group("measurement")
    m.add_argument("--clients", type=int, default=8, help="concurrent search client processes (0 = serial only)")
    m.add_argument("--duration", type=float, default=10.0, help="seconds per load run")
    m.add_argument("--repeats", type=int, default=3, help="load runs per setting (median + range reported)")
    m.add_argument("--warmup", type=int, default=50, help="warm-up queries per setting")
    m.add_argument("--recall-targets", type=floats, default=floats("0.8,0.9,0.95,0.99"))
    m.add_argument("--target-recall", type=float, default=0.95,
                   help="churn/contention: each engine is calibrated to the cheapest setting reaching this")

    s = p.add_argument_group("search / filtered tracks")
    s.add_argument("--pg-ef-search", default=DEFAULT_SWEEP)
    s.add_argument("--atlas-num-candidates", default=DEFAULT_SWEEP)
    s.add_argument("--nomongot-num-candidates", default=DEFAULT_SWEEP,
                   help="numCandidates sweep for both nomongo-t engines (classic + streaming)")
    s.add_argument("--labels", default="label_50p,label_10p,label_1p,label_0.1p",
                   help=f"filter labels; available: {', '.join('label_' + x for x in LABEL_PERCENTS)}")
    s.add_argument("--query-placement", choices=["shipped", "near", "far", "both"], default="shipped",
                   help="shipped: the dataset's queries for every label; near/far: queries inside or outside "
                        "each label's region; both: near and far")
    s.add_argument("--query-source", choices=["dataset", "synthetic"], default="dataset",
                   help="dataset: take near/far from the dataset's queries; synthetic: build them from "
                        "documents in the region, or from the documents farthest from it")
    s.add_argument("--placed-queries", type=int, default=400, help="queries per label for near/far placements")
    s.add_argument("--pg-filtered-ef", default=DEFAULT_FILTERED_SWEEP)
    s.add_argument("--atlas-filtered-candidates", default=DEFAULT_FILTERED_SWEEP)
    s.add_argument("--nomongot-filtered-candidates", default=DEFAULT_FILTERED_SWEEP,
                   help="filtered numCandidates sweep for both nomongo-t engines")
    s.add_argument("--filtered-recall-targets", type=floats, default=floats("0.9,0.95"))

    c = p.add_argument_group("churn track")
    c.add_argument("--rounds", type=int, default=3)
    c.add_argument("--churn", type=float, default=0.1, help="fraction of the corpus written per round")
    c.add_argument("--mix", type=mix, default=mix("update=0.5,delete=0.25,insert=0.25"))
    c.add_argument("--write-rate", type=int, default=500, help="target writes/s across all writers (0 = unthrottled)")
    c.add_argument("--writers", type=int, default=2)
    c.add_argument("--churn-clients", type=int, default=4,
                   help="search clients during churn; fewer than --clients so writes aren't starved of CPU")
    c.add_argument("--reserve", type=float, default=0.2,
                   help="fraction of vectors held back as the source of inserted/updated embeddings")
    c.add_argument("--max-round-s", type=float, default=300, help="round time limit when unthrottled")
    c.add_argument("--reindex", action="store_true", help="after VACUUM, also REINDEX the pgvector index and re-measure")

    o = p.add_argument_group("contention track")
    o.add_argument("--oltp-clients", type=int, default=4)
    o.add_argument("--vector-clients", default="0,2,4,8")

    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--quick", action="store_true", help="smoke run; shrinks any of "
                   f"{', '.join(sorted(QUICK))} left at defaults")

    a = p.parse_args(argv)
    if a.quick:
        for dest, value in QUICK.items():
            if getattr(a, dest) == p.get_default(dest):
                setattr(a, dest, value)
    a.engines = [x.strip() for x in a.engines.split(",") if x.strip()]
    if unknown := set(a.engines) - set(ENGINES):
        p.error(f"unknown engines: {sorted(unknown)}")
    if LUCENE_ENGINES & set(a.engines) and a.ef_construction < ATLAS_MIN_EF_CONSTRUCTION:
        p.error(f"mongot/Lucene requires numEdgeCandidates >= {ATLAS_MIN_EF_CONSTRUCTION}; raise "
                "--ef-construction so every engine builds the same graph")
    nomongot = efforts(a.nomongot_num_candidates)
    nomongot_filtered = efforts(a.nomongot_filtered_candidates)
    a.sweeps = {"pgvector": efforts(a.pg_ef_search), "atlas": efforts(a.atlas_num_candidates),
                "nomongot": nomongot, "nomongot-stream": nomongot}
    a.filtered_efforts = {"pgvector": efforts(a.pg_filtered_ef), "atlas": efforts(a.atlas_filtered_candidates),
                          "nomongot": nomongot_filtered, "nomongot-stream": nomongot_filtered}
    for kind in (a.sweeps, a.filtered_efforts):
        for name, values in kind.items():
            bad = [v for v in values if v != EXACT and not a.k <= v <= EFFORT_LIMITS[name]]
            if bad:
                p.error(f"{name} search effort must be between k={a.k} and {EFFORT_LIMITS[name]}: {bad}")
    a.labels = [x.strip() for x in a.labels.split(",") if x.strip()]
    a.query_placement = ["near", "far"] if a.query_placement == "both" else [a.query_placement]
    if a.query_source == "synthetic" and a.query_placement == ["shipped"]:
        p.error("--query-source synthetic needs --query-placement near, far, or both")
    a.vector_clients = ints(a.vector_clients) if isinstance(a.vector_clients, str) else a.vector_clients
    a.tracks = list(TRACKS) if a.track == "all" else [t.strip() for t in a.track.split(",") if t.strip()]
    if unknown := [t for t in a.tracks if t not in TRACKS]:
        p.error(f"unknown tracks: {unknown}; choose from {', '.join([*TRACKS, 'all'])}")
    return a


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def _git() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return rev.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _limits() -> str:
    """CPU / memory limits of the running benchmark containers, as Docker reports them."""
    try:
        names = subprocess.run(["docker", "ps", "--filter", "label=bench.role", "--format", "{{.Names}}"],
                               capture_output=True, text=True, timeout=10).stdout.split()
        if not names:
            raise OSError
        out = json.loads(subprocess.run(["docker", "inspect", *names], capture_output=True, text=True, timeout=10).stdout)
        parts = []
        for c in out:
            h = c["HostConfig"]
            cpus = h.get("NanoCpus", 0) / 1e9 or "unlimited"
            mem = ui.fmt_bytes(h["Memory"]) if h.get("Memory") else "unlimited"
            parts.append(f"{c['Name'].lstrip('/')}: {cpus} CPU, {mem}")
        return "; ".join(sorted(parts))
    except (OSError, ValueError, subprocess.SubprocessError):
        return f"{os.environ.get('BENCH_CPUS', '4')} CPU, {os.environ.get('BENCH_MEM', '4g')} (from env; not verified)"


def main(argv=None) -> None:
    a = parse_args(argv)
    started = datetime.now()
    tag = a.dataset.replace(":", "_").replace("/", "_")
    if a.label_mode != "shipped":
        tag += f"-{a.label_mode}"
    out_dir = a.out / (f"{started:%Y%m%d-%H%M%S}-{a.topology}-{'+'.join(a.tracks) if a.track != 'all' else 'all'}-{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "run.log", "w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log)

    t = TOPOLOGIES[a.topology]
    print(f"Loading dataset {a.dataset} ...", flush=True)
    ds = load_dataset(a.dataset, a.k, a.queries, a.docs, seed=a.seed, label_mode=a.label_mode)

    def _stat(key: str, value) -> str:
        if isinstance(value, float):
            return f"{key}={value:.3f}"
        if isinstance(value, int):
            return f"{key}={value:,}"
        return f"{key}={value}"

    print("  " + ", ".join(_stat(k, v) for k, v in ds.stats.items()))
    abspath = lambda path: str(Path(path).resolve()) if path else path  # worker processes need it cwd-independent
    cfg = BenchConfig(
        topology=a.topology,
        pg_dsn=a.pg_dsn or t["pg_dsn"],
        pg_read_dsn=a.pg_read_dsn or t["pg_read_dsn"],
        mongo_uri=a.mongo_uri or t["mongo_uri"],
        dims=ds.dims, k=a.k, hnsw_m=a.m, hnsw_ef_construction=a.ef_construction,
        pg_build_workers=a.pg_build_workers, payload_bytes=a.payload_bytes,
        mongot_container=t["mongot_container"], pg_iterative_scan=a.pg_iterative_scan,
        nomongot_address=a.nomongot_address or t["nomongot_address"],
        nomongot_ca=abspath(a.nomongot_ca or t["nomongot_ca"]),
        nomongot_token=abspath(a.nomongot_token or t["nomongot_token"]),
        nomongot_stream_mode=a.nomongot_stream_mode,
    )
    skip = {"out", "pg_dsn", "pg_read_dsn", "mongo_uri", "sweeps", "filtered_efforts"}
    meta = {
        "started": started.isoformat(timespec="seconds"), "git": _git(), "tracks": a.tracks,
        "topology": a.topology, "limits": _limits(),
        "host": f"{platform.platform()}, {os.cpu_count()} CPUs, Python {platform.python_version()}",
        "args": {k: v for k, v in vars(a).items() if k not in skip}, "dataset": {"name": ds.name, **ds.stats},
    }
    results = {"meta": meta, "tracks": {}}
    ctx = Context(a, cfg, ds, out_dir, a.sweeps)

    def save():
        meta["took"] = ui.elapsed()
        native = lambda o: o.item() if hasattr(o, "item") else str(o)
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=native))

    try:
        for track in a.tracks:
            ui.header(f"track: {track}")
            results["tracks"][track] = TRACKS[track].run(ctx)
            save()
    finally:
        save()
        if results["tracks"]:
            print(f"\nReport: {report.write(results, out_dir)}")
        print(f"Total runtime: {ui.elapsed()}")
        sys.stdout = sys.__stdout__
        log.close()


if __name__ == "__main__":
    main()
