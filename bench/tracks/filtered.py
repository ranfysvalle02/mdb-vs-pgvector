"""Filtered search across selectivities (VectorDBBench label filters, 50% down to 0.1%).

Postgres is left to plan each filtered query itself (HNSW with iterative scan, B-tree on the
label, or a sequential scan); the chosen plan is recorded next to every result. MongoDB
pre-filters inside mongot.
"""

from .. import ui
from ..datasets import Evaluator
from ..engines import make_engine
from .common import Context, prepare, search_fleet, sweep, validate_ground_truth


def run(ctx: Context) -> dict:
    snapshot = ctx.ds.initial_snapshot()
    evaluators = {}
    for label in ctx.args.labels:
        evaluators[label] = Evaluator(snapshot, ctx.ds.queries, ctx.cfg.k, label)
        validate_ground_truth(evaluators[label], ctx.ds, label)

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
                for label in ctx.args.labels:
                    share = (snapshot.labels == label).mean()
                    print(f"  filter label = {label!r} ({share:.2%} of docs)")
                    per_label[label] = sweep(engine, evaluators[label], ctx.args.filtered_efforts[name], fleet, ctx, label)
            finally:
                if fleet:
                    fleet.close()
            engines[name] = {"label": engine.label, "server": info, **setup, "by_label": per_label}
        finally:
            engine.close()
    selectivity = {label: float((snapshot.labels == label).mean()) for label in ctx.args.labels}
    return {"engines": engines, "selectivity": selectivity}
