"""Recall-matched benchmark: pgvector (HNSW) vs. MongoDB Atlas Vector Search.

ANN engines trade accuracy for speed through a search-effort knob (pgvector's
hnsw.ef_search, Atlas's numCandidates). The same number means different amounts of work
in each engine, so this sweeps both knobs and compares throughput at equal recall.
"""

import argparse
import platform
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from bench import report
from bench.config import EXACT, BenchConfig
from bench.datasets import load_dataset
from bench.engines import ENGINES, make_engine
from bench.runner import LoadGenerator, measure_serial, settle

ATLAS_MIN_EF_CONSTRUCTION = 100
DEFAULT_SWEEP = "10,20,40,80,160,320,640,1000,exact"
QUICK = {
    "docs": 20_000,
    "queries": 300,
    "duration": 3.0,
    "pg_ef_search": [10, 40, 160, 640, EXACT],
    "atlas_num_candidates": [10, 40, 160, 640, EXACT],
}


def param_list(value: str) -> list[int | str]:
    return [EXACT if v.strip() == EXACT else int(v) for v in value.split(",") if v.strip()]


def float_list(value: str) -> list[float]:
    return [float(v) for v in value.split(",") if v.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("dataset")
    d.add_argument("--dataset", choices=["clustered", "random", "hdf5"], default="clustered",
                   help="clustered: embedding-like synthetic (default); random: uniform on the sphere, "
                        "worst case for ANN; hdf5: an ann-benchmarks file")
    d.add_argument("--hdf5-path", help="path to an ann-benchmarks .hdf5 file (with --dataset hdf5)")
    d.add_argument("--docs", type=int, default=100_000)
    d.add_argument("--queries", type=int, default=1_000)
    d.add_argument("--dims", type=int, default=384, help="ignored for hdf5 datasets")
    d.add_argument("--seed", type=int, default=42)

    i = p.add_argument_group("index (applied to both engines)")
    i.add_argument("-k", type=int, default=10, help="neighbors per query (Recall@k)")
    i.add_argument("--m", type=int, default=16, help="HNSW max edges per node (pgvector m / Atlas maxEdges)")
    i.add_argument("--ef-construction", type=int, default=100,
                   help="HNSW build beam width (pgvector ef_construction / Atlas numEdgeCandidates, min 100)")
    i.add_argument("--pg-build-workers", type=int, default=3, help="pgvector parallel index build workers")

    s = p.add_argument_group("search sweep")
    s.add_argument("--engines", default=",".join(ENGINES), help=f"comma-separated subset of {list(ENGINES)}")
    s.add_argument("--pg-ef-search", type=param_list, default=param_list(DEFAULT_SWEEP),
                   help="hnsw.ef_search values; 'exact' forces a sequential scan")
    s.add_argument("--atlas-num-candidates", type=param_list, default=param_list(DEFAULT_SWEEP),
                   help="numCandidates values; 'exact' uses exact: true (ENN)")
    s.add_argument("--recall-targets", type=float_list, default=float_list("0.8,0.9,0.95,0.99"))
    s.add_argument("--warmup", type=int, default=50, help="warmup queries per setting")
    s.add_argument("--clients", type=int, default=8, help="concurrent client processes for throughput (0 = skip)")
    s.add_argument("--duration", type=float, default=10.0, help="seconds of concurrent load per setting")

    c = p.add_argument_group("connections / output")
    c.add_argument("--pg-dsn", default="postgresql://bench:benchpassword@localhost:5432/vectordb")
    c.add_argument("--mongo-uri", default="mongodb://bench:benchpassword@localhost:27017/?directConnection=true")
    c.add_argument("--out", type=Path, default=Path("results"), help="directory for JSON results / plots")
    c.add_argument("--plot", action="store_true", help="also write a recall-vs-QPS PNG (needs matplotlib)")
    c.add_argument("--quick", action="store_true",
                   help=f"~1.5 minute smoke run; overrides any of {sorted(QUICK)} left at their defaults")

    args = p.parse_args()
    if args.quick:
        for dest, value in QUICK.items():
            if getattr(args, dest) == p.get_default(dest):
                setattr(args, dest, value)
    args.engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if unknown := set(args.engines) - set(ENGINES):
        p.error(f"unknown engines: {sorted(unknown)}")
    if "atlas" in args.engines and args.ef_construction < ATLAS_MIN_EF_CONSTRUCTION:
        p.error(f"Atlas requires numEdgeCandidates >= {ATLAS_MIN_EF_CONSTRUCTION}; raise --ef-construction "
                "so both engines build with the same setting")
    for flag, params, limit in (("--pg-ef-search", args.pg_ef_search, 1000),
                                ("--atlas-num-candidates", args.atlas_num_candidates, 10_000)):
        bad = [v for v in params if v != EXACT and not args.k <= v <= limit]
        if bad:
            p.error(f"{flag} values must be between k={args.k} and {limit}: {bad}")
    return args


def step(label: str) -> None:
    print(f"  {label} ...", end=" ", flush=True)


def elapsed(since: datetime) -> str:
    minutes, seconds = divmod(int((datetime.now() - since).total_seconds()), 60)
    return f"{minutes}m{seconds:02d}s"


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    started = datetime.now()

    print(f"Preparing {args.dataset} dataset: {args.docs:,} docs, {args.queries:,} queries ...")
    ds = load_dataset(args.dataset, args.docs, args.queries, args.dims, args.k, args.seed, args.hdf5_path)
    print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v:,}" for k, v in ds.stats.items()))

    cfg = BenchConfig(
        pg_dsn=args.pg_dsn,
        mongo_uri=args.mongo_uri,
        dims=ds.dims,
        k=args.k,
        hnsw_m=args.m,
        hnsw_ef_construction=args.ef_construction,
        pg_build_workers=args.pg_build_workers,
    )
    results = {
        "started_at": started.isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "config": {k: v for k, v in vars(args).items() if k not in ("out", "pg_dsn", "mongo_uri")},
        "dataset": {"name": ds.name, **ds.stats},
        "engines": {},
    }

    sweeps = {"pgvector": args.pg_ef_search, "atlas": args.atlas_num_candidates}
    for engine_no, name in enumerate(args.engines, 1):
        engine = make_engine(name, cfg)
        try:
            info = engine.describe()
            print(f"\n=== [{engine_no}/{len(args.engines)}] {engine.label} {info['version']} "
                  f"(+{elapsed(started)}) ===")
            step("ingest")
            ingest_s = engine.load(ds.docs)
            print(f"{ingest_s:.2f}s")
            step("index build")
            index_s = engine.build_index()
            print(f"{index_s:.2f}s")
            for warning in engine.build_warnings:
                print(f"    {warning}")

            # One full pass before measuring: fills caches and lets mongot's JVM JIT-compile the hot path.
            step("warm-up pass")
            t0 = time.perf_counter()
            approximate = [p for p in sweeps[name] if p != EXACT]
            warm = engine.searcher(max(approximate) if approximate else EXACT)
            for q in ds.queries:
                warm(q)
            print(f"{time.perf_counter() - t0:.0f}s")
            step("settle (results + QPS stable for 15s)")
            settle_s = settle(engine.searcher(min(approximate) if approximate else EXACT), ds.queries)
            print(f"{settle_s:.0f}s")

            points = []
            settings = sweeps[name]
            print(f"  sweeping {len(settings)} settings"
                  + (f", {args.duration:.0f}s of {args.clients}-client load each" if args.clients else ""))
            load_gen = LoadGenerator(name, cfg, ds.queries, args.clients, args.warmup) if args.clients else nullcontext()
            print("        " + report.sweep_header(args.clients).replace("\n", "\n        "))
            with load_gen as load:
                for i, param in enumerate(settings, 1):
                    t0 = time.perf_counter()
                    point = {"param": param, "setting": engine.setting(param)}
                    point |= measure_serial(engine.searcher(param), ds, args.warmup)
                    if load:
                        point |= load.run(param, args.duration)
                    points.append(point)
                    print(f"  [{i}/{len(settings)}] {report.sweep_line(point)}   ({time.perf_counter() - t0:.0f}s)")

            results["engines"][name] = {
                "label": engine.label, "server": info, "ingest_s": ingest_s, "index_s": index_s, "settle_s": settle_s,
                "sweep": points,
            }
        finally:
            engine.close()

    report.print_summary(results, args.recall_targets)
    stem = args.out / f"{started:%Y%m%d-%H%M%S}-{args.dataset}-{ds.stats['docs']}"
    report.save_json(results, stem.with_suffix(".json"))
    if args.plot:
        report.plot(results, stem.with_suffix(".png"))
    print(f"Total runtime: {elapsed(started)}")


if __name__ == "__main__":
    main()
