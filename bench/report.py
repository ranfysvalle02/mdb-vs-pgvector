import json
from pathlib import Path


def table(headers: list[str], rows: list[list[str]], text_cols: int = 1) -> str:
    """Left-aligns the first `text_cols` columns, right-aligns the (numeric) rest."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    fmt = lambda cells: "  ".join(
        c.ljust(w) if i < text_cols else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths))
    )
    rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([fmt(headers), rule, *(fmt(r) for r in rows)])


def throughput_key(point: dict) -> float:
    return point.get("load_qps", point["serial_qps"])


SWEEP_WIDTHS = [18, 8, 7, 7, 7, 12, 14, 13]


def _fixed(cells: list[str]) -> str:
    return "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, SWEEP_WIDTHS)))


def sweep_header(clients: int) -> str:
    headers = ["setting", "recall@k", "p50 ms", "p95 ms", "p99 ms", "QPS 1 client"]
    if clients:
        headers += [f"QPS {clients} clients", "p99 ms loaded"]
    line = _fixed(headers)
    return f"{line}\n{'-' * len(line)}"


def sweep_line(point: dict) -> str:
    return _fixed(sweep_row(point))


def sweep_row(point: dict) -> list[str]:
    row = [
        point["setting"],
        f"{point['recall']:.4f}",
        f"{point['p50_ms']:.2f}",
        f"{point['p95_ms']:.2f}",
        f"{point['p99_ms']:.2f}",
        f"{point['serial_qps']:.0f}",
    ]
    if "load_qps" in point:
        row += [f"{point['load_qps']:.0f}", f"{point['load_p99_ms']:.2f}"]
    return row


def best_at_recall(points: list[dict], target: float) -> dict | None:
    eligible = [p for p in points if p["recall"] >= target]
    return max(eligible, key=throughput_key) if eligible else None


def print_summary(results: dict, targets: list[float]) -> None:
    engines = results["engines"]
    clients = results["config"]["clients"]
    qps_label = f"QPS ({clients} clients)" if clients else "QPS (1 client)"

    print("\n" + "=" * 78)
    print("Build")
    print(table(
        ["engine", "ingest s", "index build s", "total s"],
        [[e["label"], f"{e['ingest_s']:.2f}", f"{e['index_s']:.2f}", f"{e['ingest_s'] + e['index_s']:.2f}"]
         for e in engines.values()],
    ))

    print(f"\nFastest configuration reaching each recall target (ranked by {qps_label})")
    rows, verdicts = [], []
    for target in targets:
        winners = {}
        for i, (name, e) in enumerate(engines.items()):
            best = best_at_recall(e["sweep"], target)
            label = f">= {target:.2f}" if i == 0 else ""
            if best is None:
                rows.append([label, e["label"], "not reached", "", "", "", ""])
                continue
            winners[e["label"]] = throughput_key(best)
            p50 = best.get("load_p50_ms", best["p50_ms"])
            p99 = best.get("load_p99_ms", best["p99_ms"])
            rows.append([label, e["label"], best["setting"], f"{best['recall']:.4f}",
                         f"{throughput_key(best):.0f}", f"{p50:.2f}", f"{p99:.2f}"])
        if len(winners) == 2:
            (a, qa), (b, qb) = sorted(winners.items(), key=lambda kv: -kv[1])
            verdicts.append(f"  recall >= {target:.2f}: {a} {qa / qb:.2f}x the throughput of {b}")
        elif len(winners) == 1:
            verdicts.append(f"  recall >= {target:.2f}: only {next(iter(winners))} reached it")
    print(table(["target", "engine", "setting", "recall", qps_label, "p50 ms", "p99 ms"], rows, text_cols=3))
    if verdicts:
        print("\n" + "\n".join(verdicts))
    print("=" * 78)


def save_json(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {path}")


def plot(results: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  --plot skipped: pip install matplotlib")
        return

    clients = results["config"]["clients"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for e in results["engines"].values():
        pts = sorted((p for p in e["sweep"] if p["param"] != "exact"), key=lambda p: p["recall"])
        ax.plot([p["recall"] for p in pts], [throughput_key(p) for p in pts], marker="o", label=e["label"])
        for p in pts:
            ax.annotate(str(p["param"]), (p["recall"], throughput_key(p)), textcoords="offset points",
                        xytext=(4, 4), fontsize=7)
        exact = next((p for p in e["sweep"] if p["param"] == "exact"), None)
        if exact:
            ax.axhline(throughput_key(exact), linestyle=":", linewidth=1, color=ax.lines[-1].get_color(),
                       label=f"{e['label']} exact scan")
    ds = results["dataset"]
    ax.set(
        xlabel=f"Recall@{results['config']['k']}",
        ylabel=f"QPS ({clients} clients)" if clients else "QPS (1 client)",
        yscale="log",
        title=f"{Path(ds['name'].removeprefix('hdf5:')).stem}: {ds['docs']:,} docs x {ds['dims']}d",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Plot written to {path}")
