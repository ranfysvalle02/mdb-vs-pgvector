"""Day-2 churn: updates/deletes/inserts against a live index while queries keep running.

Each round rewrites a fraction of the corpus with real held-out vectors. We measure query
throughput and tail latency during writes, achieved write throughput, write-to-searchable lag
(freshness), and recall after each round against exact ground truth for the new state of the
corpus; then after each engine's recommended maintenance.
"""

import time

import numpy as np

from .. import ui
from ..config import EXACT
from ..datasets import Dataset, Evaluator, Snapshot
from ..engines import Engine, make_engine
from ..runner import PROBE_LABEL, Fleet, combine, measure_serial, search_fleet_inits, settle
from .common import Context, calibrate, prepare

PROBE_ID_BASE = 2_000_000_000
MARKER_ID_BASE = 1_999_000_000


class Corpus:
    """What each document id currently holds: a row of Dataset.vectors plus its label."""

    def __init__(self, ds: Dataset, n_initial: int):
        self.ds = ds
        self.row = {i: i for i in range(n_initial)}
        self.label = {i: ds.labels[i] for i in range(n_initial)}
        self.reserve = np.arange(n_initial, len(ds.vectors))
        self.reserve_pos = 0
        self.next_id = len(ds.vectors)

    def _reserve_row(self) -> int:
        r = int(self.reserve[self.reserve_pos % len(self.reserve)])
        self.reserve_pos += 1
        return r

    def snapshot(self) -> Snapshot:
        ids = np.fromiter(sorted(self.row), dtype=np.int64)
        rows = np.fromiter((self.row[i] for i in ids.tolist()), dtype=np.int64, count=len(ids))
        labels = np.array([self.label[i] for i in ids.tolist()], dtype=object)
        return Snapshot(ids, self.ds.vectors[rows], labels)

    def plan_round(self, n_ops: int, mix: dict[str, float], rng: np.random.Generator):
        """Random ops over distinct live docs; returns (ops for workers, effects to apply once done)."""
        n_upd = int(n_ops * mix["update"])
        n_del = int(n_ops * mix["delete"])
        n_ins = n_ops - n_upd - n_del
        live = np.fromiter(self.row, dtype=np.int64)
        chosen = rng.choice(live, size=min(n_upd + n_del, len(live)), replace=False).tolist()
        ops, effects = [], []
        for doc_id in chosen[:n_upd]:
            row = self._reserve_row()
            ops.append(("update", doc_id, self.ds.vectors[row]))
            effects.append(("update", doc_id, row, None))
        for doc_id in chosen[n_upd:]:
            ops.append(("delete", doc_id))
            effects.append(("delete", doc_id, None, None))
        for _ in range(n_ins):
            row, doc_id = self._reserve_row(), self.next_id
            self.next_id += 1
            ops.append(("insert", doc_id, self.ds.labels[row], self.ds.vectors[row]))
            effects.append(("insert", doc_id, row, self.ds.labels[row]))
        order = rng.permutation(len(ops))
        return [ops[i] for i in order], [effects[i] for i in order]

    def apply(self, effect) -> None:
        kind, doc_id, row, label = effect
        if kind == "delete":
            self.row.pop(doc_id, None)
            self.label.pop(doc_id, None)
        else:
            self.row[doc_id] = row
            if kind == "insert":
                self.label[doc_id] = label


def _partition(items: list, effects: list, workers: int):
    parts = [([], []) for _ in range(workers)]
    for op, eff in zip(items, effects):
        w = op[1] % workers
        parts[w][0].append(op)
        parts[w][1].append(eff)
    return parts


def _barrier(engine: Engine, dims: int, marker_id: int, timeout_s: float = 300) -> float:
    """Block until every write so far is searchable; returns seconds waited.

    Both engines apply changes in commit order (WAL replay, change stream), so once a marker
    written last is visible -- and then gone again after deleting it -- so is everything before it.
    """
    writer, search = engine.writer(), engine.searcher(EXACT, PROBE_LABEL)
    vec = np.full(dims, 1 / np.sqrt(dims), dtype=np.float32)
    t0 = time.perf_counter()
    try:
        writer.insert(marker_id, PROBE_LABEL, vec)
        while marker_id not in search(vec):
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("writes did not become searchable")
            time.sleep(0.01)
        writer.delete(marker_id)
        while marker_id in search(vec):
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("deletes did not become searchable")
            time.sleep(0.01)
    finally:
        writer.close()
    return time.perf_counter() - t0


def _measure_state(engine: Engine, corpus: Corpus, effort, ctx: Context) -> dict:
    evaluator = Evaluator(corpus.snapshot(), ctx.ds.queries, ctx.cfg.k)
    r = measure_serial(engine.searcher(effort), evaluator, warmup=20)
    return {"recall": r["recall"], "p50_ms": r["p50_ms"], "p99_ms": r["p99_ms"], "serial_qps": r["serial_qps"],
            "live_docs": len(corpus.row), "stats": engine.stats()}


def _fmt_state(tag: str, s: dict) -> str:
    st = s["stats"]
    extra = f", dead rows {st['dead_rows']:,}, autovacuums {st['autovacuums']}" if "dead_rows" in st else ""
    return (f"  {tag:<26} recall {s['recall']:.4f}  p50 {s['p50_ms']:.2f} ms  p99 {s['p99_ms']:.2f} ms  "
            f"live {s['live_docs']:,}{extra}")


def run_engine(name: str, ctx: Context) -> dict:
    a, ds = ctx.args, ctx.ds
    n_initial = min(ds.n_docs, int(len(ds.vectors) * (1 - a.reserve)))
    corpus = Corpus(ds, n_initial)
    engine = make_engine(name, ctx.cfg)
    try:
        info = engine.describe()
        ui.header(f"churn | {engine.label} {info['version']}")
        setup = prepare(engine, corpus.snapshot(), ds, ctx)
        ladder = [e for e in ctx.efforts[name] if e != "exact"]
        effort, _ = calibrate(engine, Evaluator(corpus.snapshot(), ds.queries, ctx.cfg.k), a.target_recall, ladder)
        result = {"label": engine.label, "server": info, **setup, "effort": effort,
                  "setting": engine.setting(effort), "rounds": []}
        result["baseline"] = _measure_state(engine, corpus, effort, ctx)
        print(_fmt_state("baseline", result["baseline"]))

        readers = a.churn_clients
        roles = {"search": search_fleet_inits(ds.queries, readers), "write": [{} for _ in range(a.writers)],
                 "probe": [{}]}
        with Fleet(name, ctx.cfg, roles) as fleet:
            fleet.prepare({"search": [{"effort": effort, "warmup": 10}] * readers,
                           "probe": [{"next_id": PROBE_ID_BASE, "dims": ctx.cfg.dims, "interval": 0.25,
                                      "timeout": 30.0}]})
            base = fleet.run(a.duration, counts={"search": readers})
            result["baseline"]["load"] = combine(base["search"], prefix="search_")
            print(f"  {'baseline load':<26} {result['baseline']['load']['search_per_s']:,.0f} QPS "
                  f"({readers} clients), p99 {result['baseline']['load']['search_p99_ms']:.2f} ms")

            n_ops = int(n_initial * a.churn)
            for r in range(1, a.rounds + 1):
                ops, effects = corpus.plan_round(n_ops, a.mix, np.random.default_rng(a.seed + r))
                parts = _partition(ops, effects, a.writers)
                rate = a.write_rate / a.writers if a.write_rate else 0
                fleet.prepare({"write": [{"ops": p[0], "rate": rate} for p in parts]})
                # Slack lets a briefly-slowed writer catch up; ops still unapplied at the deadline are dropped.
                duration = (1.5 * n_ops / a.write_rate + 2) if a.write_rate else a.max_round_s
                t0 = ui.step(f"round {r}/{a.rounds}: {n_ops:,} writes "
                             f"({'unthrottled' if not a.write_rate else f'{a.write_rate:,} ops/s target'})")
                res = fleet.run(duration)
                for part, w in zip(parts, res["write"]):
                    for eff in part[1][: w["applied"]]:
                        corpus.apply(eff)
                applied = sum(w["applied"] for w in res["write"])
                ui.done(t0)
                write = combine(res["write"], prefix="write_")
                search = combine(res["search"], prefix="search_")
                lags = [x for p in res["probe"] for x in p["lags"]]
                fresh = {"probe_count": len(lags), "probe_timeouts": sum(p["timeouts"] for p in res["probe"])}
                if lags:
                    lag_ms = np.asarray(lags) * 1000
                    fresh |= {"lag_p50_ms": float(np.percentile(lag_ms, 50)),
                              "lag_p95_ms": float(np.percentile(lag_ms, 95)), "lag_max_ms": float(lag_ms.max())}
                caught_up_s = _barrier(engine, ctx.cfg.dims, MARKER_ID_BASE + r)
                state = _measure_state(engine, corpus, effort, ctx)
                rnd = {"round": r, "planned_ops": n_ops, "applied_ops": applied, **write, **search, **fresh,
                       "caught_up_s": caught_up_s, "after": state}
                result["rounds"].append(rnd)
                print(f"    during: {search['search_per_s']:,.0f} QPS (p99 {search['search_p99_ms']:.2f} ms) | "
                      f"writes {write.get('write_per_s', 0):,.0f}/s applied {applied:,}/{n_ops:,} "
                      f"(p99 {write.get('write_p99_ms', 0):.2f} ms) | freshness p50 "
                      f"{fresh.get('lag_p50_ms', float('nan')):.0f} ms, p95 {fresh.get('lag_p95_ms', float('nan')):.0f} ms")
                print(_fmt_state(f"after round {r}", state))

        t0 = ui.step("maintenance")
        result["maintenance"] = engine.maintenance()
        ui.done(t0, ", ".join(f"{k} {v:.1f}s" for k, v in result["maintenance"].items()) or "none required")
        ui.step("settle")
        result["settle_after_s"] = settle(engine.searcher(effort), ds.queries)
        ui.done(text=f"{result['settle_after_s']:.0f}s")
        result["after_maintenance"] = _measure_state(engine, corpus, effort, ctx)
        print(_fmt_state("after maintenance+settle", result["after_maintenance"]))

        if a.reindex and hasattr(engine, "reindex"):
            t0 = ui.step("REINDEX INDEX CONCURRENTLY")
            result["reindex_s"] = engine.reindex()
            ui.done(text=f"{result['reindex_s']:.1f}s")
            result["after_reindex"] = _measure_state(engine, corpus, effort, ctx)
            print(_fmt_state("after reindex", result["after_reindex"]))
        return result
    finally:
        engine.close()


def run(ctx: Context) -> dict:
    return {"engines": {name: run_engine(name, ctx) for name in ctx.args.engines}}
