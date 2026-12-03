"""Workload isolation: operational (OLTP) traffic vs. a rising vector-search load.

OLTP clients run point-read + update transactions against an `accounts` table/collection on
the operational node while vector clients ramp up. In the colocated topology both workloads
share one node per engine; in the isolated topology Postgres serves vectors from a streaming
replica and MongoDB from a separate mongot, which is where this track is most telling.
"""

from .. import ui
from ..datasets import Evaluator
from ..engines import ENGINES, make_engine
from ..runner import Fleet, combine, search_fleet_inits
from .common import Context, calibrate, prepare


def run_engine(name: str, ctx: Context) -> dict:
    a, ds = ctx.args, ctx.ds
    snapshot = ds.initial_snapshot()
    engine = make_engine(name, ctx.cfg)
    try:
        info = engine.describe()
        ui.header(f"contention | {engine.label} {info['version']}")
        setup = prepare(engine, snapshot, ds, ctx)
        t0 = ui.step("OLTP table setup")
        engine.oltp_setup()
        ui.done(t0)
        ladder = [e for e in ctx.efforts[name] if e != "exact"]
        effort, _ = calibrate(engine, Evaluator(snapshot, ds.queries, ctx.cfg.k), a.target_recall, ladder)
        max_vec = max(a.vector_clients)
        roles = {"oltp": [{"rows": 100_000}] * a.oltp_clients}
        if max_vec:
            roles["search"] = search_fleet_inits(ds.queries, max_vec)
        steps = []
        with Fleet(name, ctx.cfg, roles) as fleet:
            payloads = {"oltp": [{}] * a.oltp_clients}
            if max_vec:
                payloads["search"] = [{"effort": effort, "warmup": 10}] * max_vec
            fleet.prepare(payloads)
            print(f"        {'vector clients':>14} {'OLTP tx/s':>10} {'OLTP p50':>9} {'OLTP p99':>9} "
                  f"{'vector QPS':>11} {'vector p99':>11}")
            for v in a.vector_clients:
                runs = [fleet.run(a.duration, counts={"oltp": a.oltp_clients, "search": v}) for _ in range(a.repeats)]
                oltp = [combine(r["oltp"], prefix="oltp_") for r in runs]
                vec = [combine(r["search"], prefix="search_") for r in runs if "search" in r]
                med = lambda xs, k: sorted(x[k] for x in xs)[len(xs) // 2] if xs else 0.0
                step = {"vector_clients": v, "oltp_runs": oltp, "search_runs": vec,
                        "oltp_tps": med(oltp, "oltp_per_s"), "oltp_p50_ms": med(oltp, "oltp_p50_ms"),
                        "oltp_p99_ms": med(oltp, "oltp_p99_ms"),
                        "vector_qps": med(vec, "search_per_s"), "vector_p99_ms": med(vec, "search_p99_ms")}
                steps.append(step)
                print(f"        {v:>14} {step['oltp_tps']:>10,.0f} {step['oltp_p50_ms']:>8.2f}m {step['oltp_p99_ms']:>8.2f}m "
                      f"{step['vector_qps']:>11,.0f} {step['vector_p99_ms']:>10.2f}m", flush=True)
        return {"label": engine.label, "server": info, **setup, "effort": effort, "setting": engine.setting(effort),
                "steps": steps}
    finally:
        engine.close()


def run(ctx: Context) -> dict:
    names = [n for n in ctx.args.engines if ENGINES[n].supports_oltp]
    for name in ctx.args.engines:
        if not ENGINES[name].supports_oltp:
            print(f"  skipping {name} on the contention track (no operational/OLTP workload)")
    return {"engines": {name: run_engine(name, ctx) for name in names}}
