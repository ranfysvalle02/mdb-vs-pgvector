"""Overlays filtered-track runs (e.g. one per pgvector iterative_scan mode) in one plot + table.

    python -m bench.compare results/<off> results/<strict> results/<relaxed+atlas> \
        --unfiltered results/<search run> --effort 40 --out docs/filter-modes.png
"""

import argparse
import json
from pathlib import Path

from .report import COLORS, _plt
from .stats import qps_at_recall

PG_SHADES = {"off": "#D9822B", "strict_order": "#7FA7D9", "relaxed_order": "#336791"}


def _load(path: str) -> dict:
    p = Path(path)
    return json.loads((p / "results.json" if p.is_dir() else p).read_text())


def series(run_paths: list[str]) -> tuple[dict, dict]:
    """{series name: {"color", "by_label"}} and {label: selectivity} across runs."""
    out, selectivity = {}, {}
    for path in run_paths:
        res = _load(path)["tracks"]["filtered"]
        selectivity.update(res["selectivity"])
        for name, e in res["engines"].items():
            mode = e["server"].get("iterative_scan")
            key = f"pgvector, iterative_scan={mode}" if mode else e["label"]
            out[key] = {"color": PG_SHADES.get(mode, COLORS.get(name)), "by_label": e["by_label"]}
    return out, selectivity


def unfiltered_recall(path: str | None, effort: int) -> dict:
    if not path:
        return {}
    engines = _load(path)["tracks"]["search"]["engines"]
    out = {}
    for name, e in engines.items():
        hit = [p["recall"] for p in e["sweep"] if p["effort"] == effort]
        if hit:
            out[name] = hit[0]
    return out


def _at(pts: list[dict], effort: int) -> dict | None:
    return next((p for p in pts if p["effort"] == effort), None)


def _scan(p: dict) -> bool:
    """Postgres answered with a B-tree or sequential scan plus an exact sort, not the vector index."""
    return p["plan"].endswith("+sort")


def table(ser: dict, selectivity: dict, effort: int, target: float) -> list[str]:
    labels = sorted(selectivity, key=selectivity.get, reverse=True)
    out = ["| series | " + " | ".join(f"{selectivity[l] * 100:g}% match" for l in labels) + " |",
           "|---|" + "---|" * len(labels)]
    for name, s in ser.items():
        cells = []
        for label in labels:
            p = _at(s["by_label"][label], effort)
            q = qps_at_recall(s["by_label"][label], target, "qps")
            cell = f"{p['recall']:.2f}" if p else "-"
            if p and p.get("short_share"):
                cell += f", {p['short_share']:.0%} short"
            if p and p.get("empty_share"):
                cell += f" / {p['empty_share']:.0%} empty"
            if p and _scan(p):
                cell += f" ({p['plan']})"
            cell += f"; {q['qps']:,.0f} QPS" if q else "; -"
            cells.append(cell)
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", f"Each cell: recall@k at effort {effort}, the share of queries returning fewer than k rows "
                f"(and none), the plan if not the vector index, then single-client QPS at recall {target}."]
    return out


def plot(ser: dict, selectivity: dict, unfiltered: dict, effort: int, target: float, path: Path) -> None:
    plt = _plt()
    labels = sorted(selectivity, key=selectivity.get)
    xs_all = [selectivity[l] * 100 for l in labels]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for name, s in ser.items():
        pts = [(selectivity[l] * 100, _at(s["by_label"][l], effort)) for l in labels]
        pts = [(x, p) for x, p in pts if p]
        style = dict(color=s["color"], label=name)
        axes[0].plot([x for x, _ in pts], [p["recall"] for _, p in pts], "-", **style)
        axes[1].plot([x for x, _ in pts], [p.get("short_share", 0) * 100 for _, p in pts], "-", **style)
        for x, p in pts:
            hollow = _scan(p)
            for ax, y in ((axes[0], p["recall"]), (axes[1], p.get("short_share", 0) * 100)):
                ax.plot(x, y, "o", color=s["color"], markerfacecolor="white" if hollow else s["color"])
        qs = [(selectivity[l] * 100, qps_at_recall(s["by_label"][l], target, "qps")) for l in labels]
        qs = [(x, q["qps"]) for x, q in qs if q]
        axes[2].plot([x for x, _ in qs], [q for _, q in qs], "o-", **style)
    for name, r in unfiltered.items():
        color = PG_SHADES["relaxed_order"] if name == "pgvector" else COLORS.get(name)
        axes[0].axhline(r, color=color, ls=":", lw=1, label=f"{'pgvector' if name == 'pgvector' else 'MongoDB'} unfiltered")
    axes[0].set(ylabel="recall@k", ylim=(0, 1.02), title=f"Recall at effort {effort} (hollow = not the vector index)")
    axes[1].set(ylabel="% of queries", ylim=(-3, 103), title=f"Queries returning fewer than k rows (effort {effort})")
    axes[2].set(ylabel="QPS, 1 client (log)", yscale="log", title=f"Throughput at recall {target}")
    for ax in axes:
        ax.set(xscale="log", xlabel="% of corpus matching the filter (log)")
        ax.set_xticks(xs_all, [f"{x:g}%" for x in xs_all])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    lo, hi = axes[2].get_ylim()
    ticks = [t for t in (50, 100, 200, 500, 1000, 2000, 5000, 10000) if lo <= t <= hi]
    axes[2].set_yticks(ticks, [f"{t:,}" for t in ticks])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="filtered-track run directories or results.json files")
    ap.add_argument("--unfiltered", help="search-track run, for unfiltered recall at the same effort")
    ap.add_argument("--effort", type=int, default=40, help="ef_search / numCandidates to compare at (default 40)")
    ap.add_argument("--target", type=float, default=0.9, help="recall target for the QPS panel")
    ap.add_argument("--out", default="filter-modes.png")
    a = ap.parse_args(argv)
    ser, selectivity = series(a.runs)
    plot(ser, selectivity, unfiltered_recall(a.unfiltered, a.effort), a.effort, a.target, Path(a.out))
    print("\n".join(table(ser, selectivity, a.effort, a.target)))
    print(f"\nPlot: {a.out}")


if __name__ == "__main__":
    main()
