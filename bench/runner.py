import multiprocessing as mp
import queue
import random
import time
import traceback

import numpy as np

from .config import EXACT, BenchConfig
from .datasets import Evaluator
from .engines import Search, make_engine

PROBE_LABEL = "probe"


def latency_summary(latencies_s, elapsed_s: float | None = None, prefix: str = "") -> dict:
    lat = np.asarray(latencies_s, dtype=float) * 1000
    if not len(lat):
        return {f"{prefix}count": 0}
    out = {f"{prefix}count": int(len(lat)), **{f"{prefix}p{p}_ms": float(np.percentile(lat, p)) for p in (50, 95, 99)}}
    if elapsed_s:
        out[f"{prefix}per_s"] = len(lat) / elapsed_s
    return out


def measure_serial(search: Search, evaluator: Evaluator, warmup: int) -> dict:
    """One client, one query at a time: recall and unloaded latency."""
    queries = evaluator.queries
    for q in queries[:warmup]:
        search(q)
    latencies, retrieved = [], []
    t_start = time.perf_counter()
    for q in queries:
        t0 = time.perf_counter()
        retrieved.append(search(q))
        latencies.append(time.perf_counter() - t0)
    total = time.perf_counter() - t_start
    lat = latency_summary(latencies)
    returned = np.array([len(set(r)) for r in retrieved])
    return {"recall": evaluator.mean_recall(retrieved), "serial_qps": len(queries) / total,
            "mean_returned": float(returned.mean()), "short_share": float((returned < evaluator.k).mean()),
            "empty_share": float((returned == 0).mean()),
            **{k: v for k, v in lat.items() if k != "count"}}


def settle(search: Search, queries: np.ndarray, stable_s: float = 15.0, tolerance: float = 0.25,
           timeout_s: float = 300.0, sample: int = 200, min_pass_s: float = 1.0) -> float:
    """Block until the index stops changing; returns seconds waited.

    "Queryable" is not "finished": mongot keeps merging Lucene segments after an index
    reports ready, which changes both results and latency. Settled means repeated passes over
    a query sample return identical ids at a steady QPS for `stable_s` seconds. Passes run for
    at least `min_pass_s` because sub-second timings are too noisy to compare.
    """
    sample_queries = queries[:sample]

    def run_pass():
        t0 = time.perf_counter()
        ids = [tuple(search(q)) for q in sample_queries]
        n = len(ids)
        while time.perf_counter() - t0 < min_pass_s:
            for q in sample_queries:
                search(q)
            n += len(sample_queries)
        return ids, n / (time.perf_counter() - t0)

    t_start = time.perf_counter()
    ref_ids, ref_qps = run_pass()
    stable_since = time.perf_counter()
    while time.perf_counter() - stable_since < stable_s:
        if time.perf_counter() - t_start > timeout_s:
            print(f"(still changing after {timeout_s:.0f}s; measuring anyway)", end=" ")
            break
        ids, qps = run_pass()
        if ids != ref_ids or abs(qps - ref_qps) > tolerance * ref_qps:
            ref_ids, ref_qps, stable_since = ids, qps, time.perf_counter()
    return time.perf_counter() - t_start


# ------------------------------------------------------------------ worker processes


def _wait_until(t: float) -> None:
    while (left := t - time.time()) > 0:
        time.sleep(min(left, 0.001))


def _run_search(state, start_at, deadline):
    search, queries, i = state["search"], state["queries"], state["offset"]
    latencies = []
    _wait_until(start_at)
    while time.time() < deadline:
        t0 = time.perf_counter()
        search(queries[i % len(queries)])
        latencies.append(time.perf_counter() - t0)
        i += 1
    state["offset"] = i
    return {"latencies": latencies, "end": time.time()}


def _run_write(state, start_at, deadline):
    writer, ops, rate = state["writer"], state["ops"], state["rate"]
    latencies, applied = [], 0
    _wait_until(start_at)
    t_start = time.time()
    for op in ops:
        if time.time() >= deadline:
            break
        if rate:
            _wait_until(t_start + applied / rate)
        t0 = time.perf_counter()
        kind = op[0]
        if kind == "insert":
            writer.insert(op[1], op[2], op[3])
        elif kind == "update":
            writer.update(op[1], op[2])
        else:
            writer.delete(op[1])
        latencies.append(time.perf_counter() - t0)
        applied += 1
    return {"latencies": latencies, "applied": applied, "end": time.time()}


def _run_oltp(state, start_at, deadline):
    client, rng = state["client"], state["rng"]
    latencies = []
    _wait_until(start_at)
    while time.time() < deadline:
        t0 = time.perf_counter()
        client.transact(rng.randrange(state["rows"]))
        latencies.append(time.perf_counter() - t0)
    return {"latencies": latencies, "end": time.time()}


def _run_probe(state, start_at, deadline):
    """Insert a uniquely-labelled doc, then poll a filtered search until it shows up."""
    writer, search, interval = state["writer"], state["search"], state["interval"]
    lags, timeouts, inserted = [], 0, []
    _wait_until(start_at)
    while time.time() < deadline - 1:
        doc_id = state["next_id"]
        state["next_id"] += 1
        vec = state["rng"].standard_normal(state["dims"]).astype(np.float32)
        vec /= np.linalg.norm(vec)
        writer.insert(doc_id, PROBE_LABEL, vec)
        inserted.append(doc_id)
        t0 = time.perf_counter()
        while doc_id not in search(vec):
            if time.perf_counter() - t0 > state["timeout"]:
                timeouts += 1
                break
            time.sleep(0.005)
        else:
            lags.append(time.perf_counter() - t0)
        time.sleep(interval)
    for doc_id in inserted:
        writer.delete(doc_id)
    return {"lags": lags, "timeouts": timeouts, "end": time.time()}


RUNNERS = {"search": _run_search, "write": _run_write, "oltp": _run_oltp, "probe": _run_probe}


def _prepare(role, engine, state, payload):
    if role == "search":
        state["search"] = engine.searcher(payload["effort"], payload.get("label"))
        for q in state["queries"][state["offset"] : state["offset"] + payload.get("warmup", 20)]:
            state["search"](q)
    elif role == "write":
        state.setdefault("writer", engine.writer())
        state["ops"], state["rate"] = payload["ops"], payload["rate"]
    elif role == "oltp":
        state.setdefault("client", engine.oltp_client())
    elif role == "probe":
        state.setdefault("writer", engine.writer())
        state["search"] = engine.searcher(EXACT, PROBE_LABEL)
        state.update(payload)


def _worker(role, worker_idx, engine_name, cfg, init, commands, results):
    engine = make_engine(engine_name, cfg)
    state = {**init, "rng": random.Random(worker_idx)}
    if role == "probe":
        state["rng"] = np.random.default_rng(worker_idx)
    try:
        while (cmd := commands.get()) is not None:
            if cmd[0] == "prepare":
                _prepare(role, engine, state, cmd[1])
                results.put(("ready", role, worker_idx, None))
            else:
                _, start_at, duration = cmd
                results.put(("done", role, worker_idx, RUNNERS[role](state, start_at, start_at + duration)))
    except Exception:
        results.put(("error", role, worker_idx, traceback.format_exc()))
    finally:
        for key in ("writer", "client"):
            if key in state:
                state[key].close()
        engine.close()


class Fleet:
    """Groups of client processes (one connection each), started in lock-step.

    Processes rather than threads so Python driver overhead and the GIL don't cap throughput.
    `roles` maps a role name to one init dict per worker.
    """

    TIMEOUT_S = 900

    def __init__(self, engine_name: str, cfg: BenchConfig, roles: dict[str, list[dict]]):
        ctx = mp.get_context("spawn")
        self.results = ctx.Queue()
        self.workers: dict[tuple[str, int], tuple] = {}
        for role, inits in roles.items():
            for i, init in enumerate(inits):
                q = ctx.Queue()
                p = ctx.Process(target=_worker, args=(role, i, engine_name, cfg, init, q, self.results), daemon=True)
                p.start()
                self.workers[(role, i)] = (p, q)

    def _collect(self, expected: set) -> dict:
        out = {}
        while expected - out.keys():
            try:
                status, role, idx, payload = self.results.get(timeout=self.TIMEOUT_S)
            except queue.Empty:
                raise TimeoutError(f"workers {sorted(expected - out.keys())} did not report") from None
            if status == "error":
                raise RuntimeError(f"{role} worker {idx} failed:\n{payload}")
            out[(role, idx)] = payload
        return out

    def prepare(self, payloads: dict[str, list[dict]]) -> None:
        keys = set()
        for role, per_worker in payloads.items():
            for i, payload in enumerate(per_worker):
                self.workers[(role, i)][1].put(("prepare", payload))
                keys.add((role, i))
        self._collect(keys)

    def run(self, duration: float, counts: dict[str, int] | None = None) -> dict[str, list[dict]]:
        """Run every worker, or only the first `counts[role]` workers of each listed role."""
        keys = {k for k in self.workers if counts is None or k[1] < counts.get(k[0], 0)}
        if not keys:
            return {}
        start_at = time.time() + 0.25
        for k in keys:
            self.workers[k][1].put(("run", start_at, duration))
        done = self._collect(keys)
        by_role: dict[str, list[dict]] = {}
        for (role, _), payload in sorted(done.items()):
            by_role.setdefault(role, []).append({**payload, "elapsed": payload["end"] - start_at})
        return by_role

    def close(self) -> None:
        for p, q in self.workers.values():
            q.put(None)
        for p, _ in self.workers.values():
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def combine(results: list[dict], key: str = "latencies", prefix: str = "") -> dict:
    """Merge per-worker latency lists into throughput + percentiles."""
    lat = [x for r in results for x in r[key]]
    elapsed = max((r["elapsed"] for r in results), default=0)
    return latency_summary(lat, elapsed, prefix)


def search_fleet_inits(queries: np.ndarray, clients: int) -> list[dict]:
    return [{"queries": queries, "offset": i * len(queries) // clients} for i in range(clients)]
