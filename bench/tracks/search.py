"""Unfiltered top-k search: recall vs throughput sweep, compared at equal recall."""

from .. import ui
from ..datasets import Evaluator
from ..engines import make_engine
from .common import Context, prepare, search_fleet, sweep, validate_ground_truth


def run(ctx: Context) -> dict:
    snapshot = ctx.ds.initial_snapshot()
    evaluator = Evaluator(snapshot, ctx.ds.queries, ctx.cfg.k)
    gt_agreement = validate_ground_truth(evaluator, ctx.ds, None)
    engines = {}
    for name in ctx.args.engines:
        engine = make_engine(name, ctx.cfg)
        try:
            info = engine.describe()
            ui.header(f"search | {engine.label} {info['version']}")
            setup = prepare(engine, snapshot, ctx.ds, ctx)
            fleet = search_fleet(engine, ctx)
            try:
                points = sweep(engine, evaluator, ctx.efforts[name], fleet, ctx)
            finally:
                if fleet:
                    fleet.close()
            engines[name] = {"label": engine.label, "server": info, **setup, "sweep": points}
        finally:
            engine.close()
    return {"gt_agreement": gt_agreement, "engines": engines}
