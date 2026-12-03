import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import stats, ui
from ..config import EXACT, BenchConfig
from ..datasets import Dataset, Evaluator, Snapshot
from ..engines import Engine
from ..runner import Fleet, combine, measure_serial, search_fleet_inits, settle


@dataclass
class Context:
    args: argparse.Namespace
    cfg: BenchConfig
    ds: Dataset
    out_dir: Path
    efforts: dict[str, list] = field(default_factory=dict)


def prepare(engine: Engine, snapshot: Snapshot, ds: Dataset, ctx: Context) -> dict:
    """Ingest, index, warm up and settle; returns timings and size stats."""
    t0 = ui.step(f"ingest {len(snapshot.ids):,} docs")
    ingest_s = engine.load(snapshot.ids, snapshot.vectors, snapshot.labels)
    # ingest_s == 0 means a sibling engine already ingested this corpus in-process (e.g. the
    # nomongo-t classic + streaming engines share one physical index), so there is no rate to show.
    rate = f"{len(snapshot.ids) / ingest_s:,.0f} docs/s" if ingest_s else "reused in-process index"
    ui.done(text=f"{ingest_s:.1f}s ({rate})")
    ui.step("index build (until searchable)")
    index_s = engine.build_index()
    ui.done(text=f"{index_s:.1f}s")
    for w in engine.build_warnings:
        print(f"    {w}")

    # One pass before measuring: fills caches and lets mongot's JVM JIT-compile the hot path.
    approximate = [e for e in ctx.efforts[engine.name] if e != EXACT] or [EXACT]
    t0 = ui.step("warm-up pass")
    warm = engine.searcher(max(approximate))
    for q in ds.queries:
        warm(q)
    ui.done(t0)
    ui.step("settle (results + QPS stable for 15s)")
    settle_s = settle(engine.searcher(min(approximate)), ds.queries)
    ui.done(text=f"{settle_s:.0f}s")
    return {"ingest_s": ingest_s, "index_s": index_s, "settle_s": settle_s, "stats": engine.stats()}


def search_fleet(engine: Engine, ctx: Context) -> Fleet | None:
    if not ctx.args.clients:
        return None
    return Fleet(engine.name, ctx.cfg, {"search": search_fleet_inits(ctx.ds.queries, ctx.args.clients)})


def measure_point(engine: Engine, evaluator: Evaluator, effort, fleet: Fleet | None, ctx: Context,
                  label: str | None = None) -> dict:
    a = ctx.args
    point = {"effort": effort, "setting": engine.setting(effort), "label": label, "plan": engine.plan(effort, label)}
    point |= measure_serial(engine.searcher(effort, label), evaluator, a.warmup)
    point["qps"] = point["serial_qps"]
    if fleet:
        fleet.prepare({"search": [{"effort": effort, "label": label, "warmup": 10}] * a.clients})
        runs = [combine(fleet.run(a.duration)["search"], prefix="load_") for _ in range(a.repeats)]
        point["load_runs"] = runs
        point["qps_spread"] = stats.spread([r["load_per_s"] for r in runs])
        point["qps"] = point["qps_spread"]["median"]
        for key in ("load_p50_ms", "load_p99_ms"):
            point[key] = float(np.median([r[key] for r in runs]))
    return point


def sweep_header(ctx: Context) -> str:
    cols = f"{'setting':<18} {'recall':>7} {'p50 ms':>7} {'p99 ms':>7} {'QPS 1c':>8}"
    if ctx.args.clients:
        cols += f" {'QPS ' + str(ctx.args.clients) + 'c (median, range)':>30} {'p99 ms@load':>11}"
    return f"        {cols}\n        {'-' * len(cols)}"


def sweep_line(i: int, n: int, p: dict) -> str:
    line = f"  [{i}/{n}] {p['setting']:<18} {p['recall']:>7.4f} {p['p50_ms']:>7.2f} {p['p99_ms']:>7.2f} {p['serial_qps']:>8.0f}"
    if "qps_spread" in p:
        s = p["qps_spread"]
        line += f" {s['median']:>12,.0f} ({s['min']:>6,.0f}-{s['max']:>6,.0f}) {p['load_p99_ms']:>11.2f}"
    if p["plan"] in ("btree+sort", "seqscan+sort"):
        line += f"  [{p['plan']}]"
    if p.get("short_share"):
        line += f"  [{p['short_share']:.0%} of queries < k rows, {p['empty_share']:.0%} empty]"
    return line


def sweep(engine: Engine, evaluator: Evaluator, efforts: list, fleet: Fleet | None, ctx: Context,
          label: str | None = None) -> list[dict]:
    points = []
    print(sweep_header(ctx))
    for i, effort in enumerate(efforts, 1):
        points.append(measure_point(engine, evaluator, effort, fleet, ctx, label))
        print(sweep_line(i, len(efforts), points[-1]), flush=True)
    return points


def calibrate(engine: Engine, evaluator: Evaluator, target: float, ladder: list) -> tuple:
    """Smallest effort on the ladder whose recall meets `target` (single client)."""
    ui.step(f"calibrating {engine.param_name} for recall >= {target}")
    best = None
    for effort in ladder:
        r = measure_serial(engine.searcher(effort), evaluator, warmup=20)
        best = (effort, r)
        if r["recall"] >= target:
            break
    ui.done(text=f"{engine.setting(best[0])} -> recall {best[1]['recall']:.4f} ({ui.elapsed()})")
    return best


def validate_ground_truth(evaluator: Evaluator, ds: Dataset, label: str | None) -> float | None:
    ref = ds.reference.get(label)
    if ref is None:
        return None
    agreement = evaluator.agreement(ref)
    print(f"  ground truth check vs VectorDBBench ({label or 'unfiltered'}): {agreement:.2%} agreement")
    if agreement < 0.98:
        raise RuntimeError("our exact ground truth disagrees with VectorDBBench's; refusing to report recall")
    return agreement
