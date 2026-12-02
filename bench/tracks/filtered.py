"""Filtered search across selectivities.

Postgres is left to plan each filtered query itself (HNSW with iterative scan, a B-tree on the
label, or a sequential scan); the chosen plan is recorded next to every result. MongoDB
pre-filters inside mongot.

`--label-mode cluster` makes every label a ball in embedding space instead of VectorDBBench's
random assignment. `--query-placement near/far` then aims the queries into that ball or away
from it, which is the case where pre-filtering and post-filtering come apart.
"""

import zlib

import numpy as np

from .. import ui
from ..datasets import Evaluator, neighbor_overlap, placed_queries, region_queries
from ..engines import make_engine
from .common import Context, prepare, search_fleet, sweep, validate_ground_truth


def _cases(ctx: Context, snapshot) -> list[dict]:
    """One entry per measured (label, query placement), with the queries to run against it."""
    placements = ctx.args.query_placement
    if placements == ["shipped"]:
        return [{"key": label, "label": label, "queries": ctx.ds.queries, "placement": "shipped",
                 "correlation": None} for label in ctx.args.labels]
    n = ctx.args.placed_queries
    if ctx.args.query_source == "dataset":
        n_have = len(ctx.ds.queries)
        n = min(n, n_have if len(placements) == 1 else n_have // 2)
    if n < ctx.cfg.k:
        raise SystemExit(f"need at least k={ctx.cfg.k} queries per filter case, got {n}")
    cases = []
    for label in ctx.args.labels:
        if not np.any(snapshot.labels == label):
            raise SystemExit(f"label {label!r} matches no documents")
        share = float((snapshot.labels == label).mean())
        for placement in placements:
            if ctx.args.query_source == "synthetic":
                seed = (ctx.args.seed + zlib.adler32(f"{label}:{placement}".encode())) % 2**32
                queries = region_queries(snapshot.vectors, snapshot.labels, label, n, placement,
                                         np.random.default_rng(seed))
            else:
                queries = placed_queries(snapshot.vectors, snapshot.labels, ctx.ds.queries, label, n, placement)
            overlap = neighbor_overlap(snapshot, queries, label)
            print(f"  {label} {placement}: {n} queries, {overlap:.1%} of their true top-100 neighbors "
                  f"carry the label ({share:.2%} of the corpus does)")
            cases.append({"key": f"{label} {placement}", "label": label, "queries": queries,
                          "placement": placement, "correlation": overlap})
    return cases


def run(ctx: Context) -> dict:
    snapshot = ctx.ds.initial_snapshot()
    cases = _cases(ctx, snapshot)
    evaluators = {}
    for case in cases:
        evaluators[case["key"]] = Evaluator(snapshot, case["queries"], ctx.cfg.k, case["label"])
        # Shipped per-label neighbors only describe the dataset's own queries in their own order.
        if case["placement"] == "shipped":
            validate_ground_truth(evaluators[case["key"]], ctx.ds, case["label"])

    engines = {}
    for name in ctx.args.engines:
        engine = make_engine(name, ctx.cfg)
        try:
            info = engine.describe()
            ui.header(f"filtered | {engine.label} {info['version']}")
            setup = prepare(engine, snapshot, ctx.ds, ctx)
            fleet = search_fleet(engine, ctx)
            per_label = {}
            try:
                for case in cases:
                    share = (snapshot.labels == case["label"]).mean()
                    print(f"  filter {case['key']!r} ({share:.2%} of docs)")
                    per_label[case["key"]] = sweep(engine, evaluators[case["key"]], ctx.args.filtered_efforts[name],
                                                   fleet, ctx, case["label"])
            finally:
                if fleet:
                    fleet.close()
            engines[name] = {"label": engine.label, "server": info, **setup, "by_label": per_label}
        finally:
            engine.close()
    result = {"engines": engines,
              "selectivity": {c["key"]: float((snapshot.labels == c["label"]).mean()) for c in cases}}
    correlation = {c["key"]: c["correlation"] for c in cases if c["correlation"] is not None}
    if correlation:
        result["correlation"] = correlation
    return result
