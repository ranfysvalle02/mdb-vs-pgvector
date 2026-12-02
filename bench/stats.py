import math

import numpy as np


def spread(values: list[float]) -> dict:
    """Median and range across repeats."""
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def pareto(points: list[dict], qps_key: str) -> list[dict]:
    """Points not beaten on both recall and QPS by another point, sorted by recall."""
    frontier, best_qps = [], -math.inf
    for p in sorted(points, key=lambda p: (-p["recall"], -p[qps_key])):
        if p[qps_key] > best_qps:
            frontier.append(p)
            best_qps = p[qps_key]
    return frontier[::-1]


def qps_at_recall(points: list[dict], target: float, qps_key: str) -> dict | None:
    """Throughput at exactly `target` recall, interpolated (log-QPS, linear in recall) between
    the two Pareto points that bracket it. None if no setting reached the target."""
    frontier = pareto(points, qps_key)
    above = [p for p in frontier if p["recall"] >= target]
    if not above:
        return None
    hi = above[0]
    below = [p for p in frontier if p["recall"] < target]
    if not below or hi["recall"] == target:
        return {"qps": hi[qps_key], "interpolated": False, "between": [hi["setting"]]}
    lo = below[-1]
    frac = (target - lo["recall"]) / (hi["recall"] - lo["recall"])
    log_qps = math.log(lo[qps_key]) + frac * (math.log(hi[qps_key]) - math.log(lo[qps_key]))
    return {"qps": math.exp(log_qps), "interpolated": True, "between": [lo["setting"], hi["setting"]]}
