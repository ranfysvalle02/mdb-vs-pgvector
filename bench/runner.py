import multiprocessing as mp
import queue
import time
import traceback

import numpy as np

from .config import BenchConfig
from .datasets import Dataset
from .engines import Search, make_engine


def _percentiles(latencies_s: np.ndarray, prefix: str = "") -> dict:
    ms = latencies_s * 1000
    return {f"{prefix}p{p}_ms": float(np.percentile(ms, p)) for p in (50, 95, 99)}


def settle(search: Search, queries: np.ndarray, stable_s: float = 15.0, tolerance: float = 0.25,
           timeout_s: float = 300.0, sample: int = 200, min_pass_s: float = 1.0) -> float:
    """Block until the index stops changing; returns seconds waited.

    "Queryable" is not "finished": mongot keeps merging Lucene segments after an Atlas index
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


def measure_serial(search: Search, ds: Dataset, warmup: int) -> dict:
    """One client, one query at a time: recall and unloaded latency."""
    queries = ds.queries
    for q in queries[:warmup]:
        search(q)

    latencies = np.empty(len(queries))
    retrieved = []
    t_start = time.perf_counter()
    for i, q in enumerate(queries):
        t0 = time.perf_counter()
        retrieved.append(search(q))
        latencies[i] = time.perf_counter() - t0
    total = time.perf_counter() - t_start

    return {
        "recall": float(np.mean([ds.recall(i, ids) for i, ids in enumerate(retrieved)])),
        "serial_qps": len(queries) / total,
        **_percentiles(latencies),
    }


def _load_worker(engine_name: str, cfg: BenchConfig, queries: np.ndarray, offset: int, warmup: int, commands, results):
    engine = make_engine(engine_name, cfg)
    try:
        while (cmd := commands.get()) is not None:
            if cmd[0] == "prepare":
                search = engine.searcher(cmd[1])
                for q in queries[offset : offset + warmup]:
                    search(q)
                results.put(("ready", offset, None))
                continue

            _, start_at, duration = cmd
            deadline = start_at + duration
            latencies = []
            i = offset
            while time.time() < start_at:
                time.sleep(0.0005)
            while time.time() < deadline:
                t0 = time.perf_counter()
                search(queries[i % len(queries)])
                latencies.append(time.perf_counter() - t0)
                i += 1
            results.put(("done", offset, (latencies, time.time())))
    except Exception:
        results.put(("error", offset, traceback.format_exc()))
    finally:
        engine.close()


class LoadGenerator:
    """N client processes (one connection each) hammering the engine for a fixed duration.

    Processes rather than threads so Python driver overhead and the GIL don't cap throughput.
    """

    TIMEOUT_S = 600

    def __init__(self, engine_name: str, cfg: BenchConfig, queries: np.ndarray, clients: int, warmup: int):
        ctx = mp.get_context("spawn")
        self.clients = clients
        self.results = ctx.Queue()
        self.commands = [ctx.Queue() for _ in range(clients)]
        self.procs = [
            ctx.Process(
                target=_load_worker,
                args=(engine_name, cfg, queries, i * len(queries) // clients, warmup, self.commands[i], self.results),
                daemon=True,
            )
            for i in range(clients)
        ]
        for p in self.procs:
            p.start()

    def _collect(self, kind: str) -> list:
        out = []
        while len(out) < self.clients:
            try:
                status, worker, payload = self.results.get(timeout=self.TIMEOUT_S)
            except queue.Empty:
                raise TimeoutError(f"load workers did not report '{kind}' within {self.TIMEOUT_S}s") from None
            if status == "error":
                raise RuntimeError(f"load worker {worker} failed:\n{payload}")
            out.append(payload)
        return out

    def run(self, param: int | str, duration: float) -> dict:
        for c in self.commands:
            c.put(("prepare", param))
        self._collect("ready")

        start_at = time.time() + 0.25
        for c in self.commands:
            c.put(("run", start_at, duration))
        done = self._collect("done")

        latencies = np.concatenate([np.asarray(lat) for lat, _ in done])
        elapsed = max(end for _, end in done) - start_at
        return {"clients": self.clients, "load_qps": len(latencies) / elapsed, **_percentiles(latencies, "load_")}

    def close(self) -> None:
        for c in self.commands:
            c.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
