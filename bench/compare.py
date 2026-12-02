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


def _case(key: str) -> tuple[str, str | None]:
    for placement in ("near", "far"):
        suffix = " " + placement
        if key.endswith(suffix):
            return key[: -len(suffix)], placement
    return key, None


def series(run_paths: list[str]) -> tuple[dict, dict]:
    """{series name: {"color", "ls", "by_label"}} and {base label: selectivity} across runs.

    A run that measured the same filter with queries inside and outside the region becomes two
    series. Runs without a placement are unchanged.
    """
    out, selectivity = {}, {}
    for path in run_paths:
        res = _load(path)["tracks"]["filtered"]
        for name, e in res["engines"].items():
            mode = e["server"].get("iterative_scan")
            base_name = f"pgvector, iterative_scan={mode}" if mode else e["label"]
            groups: dict[str | None, dict] = {}
            for key, pts in e["by_label"].items():
                base, placement = _case(key)
                groups.setdefault(placement, {})[base] = pts
                selectivity[base] = res["selectivity"][key]
            for placement, by_label in groups.items():
                key = base_name if placement is None else f"{base_name}, query {placement}"
                out[key] = {"color": PG_SHADES.get(mode, COLORS.get(name)),
                            "ls": "--" if placement == "far" else "-", "by_label": by_label}
    return out, selectivity


def correlation_lines(run_paths: list[str], selectivity: dict) -> list[str]:
    """How often a query's true neighbors pass the filter, per placement. Empty for older runs."""
    found: dict[str, dict] = {}
    for path in run_paths:
        for key, value in (_load(path)["tracks"]["filtered"].get("correlation") or {}).items():
            base, placement = _case(key)
            found.setdefault(placement or "shipped", {})[base] = value
    if not found:
        return []
    labels = sorted(selectivity, key=selectivity.get, reverse=True)
    lines = ["Share of each query's true top-100 neighbors that pass the filter "
             "(close to the selectivity when labels are independent of the vectors):"]
    for placement, values in found.items():
        cells = ", ".join(f"{selectivity[label] * 100:g}% → {values[label]:.0%}"
                          for label in labels if label in values)
        lines.append(f"- {placement}: {cells}")
    return lines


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


def _draw(ax, xs, ys, style: dict, hollow_at: list[tuple[float, float]] | None = None) -> None:
    ax.plot(xs, ys, style["ls"], color=style["color"], label=style["label"])
    if hollow_at is None:
        ax.plot(xs, ys, "o", color=style["color"])
        return
    for x, y, hollow in hollow_at:
        ax.plot(x, y, "o", color=style["color"], markerfacecolor="white" if hollow else style["color"])


def _plot_placed(ser: dict, selectivity: dict, effort: int, target: float, path: Path) -> None:
    """Two rows, because the same filter behaves differently inside and outside its region."""
    plt = _plt()
    labels = sorted(selectivity, key=selectivity.get)
    xs_all = [selectivity[label] * 100 for label in labels]
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.2), sharex=True)
    rows = (("near", "Inside the region"), ("far", "Outside the region"))
    for r, (placement, title) in enumerate(rows):
        subset = {name: s for name, s in ser.items() if name.endswith(f", query {placement}")}
        for name, s in subset.items():
            legend = name[: -len(f", query {placement}")]
            style = {"color": s["color"], "ls": "-", "label": legend}
            present = [label for label in labels if label in s["by_label"]]
            pts = [(selectivity[label] * 100, _at(s["by_label"][label], effort)) for label in present]
            pts = [(x, p) for x, p in pts if p]
            hollow = [(x, p["recall"], _scan(p)) for x, p in pts]
            _draw(axes[r, 0], [x for x, _ in pts], [p["recall"] for _, p in pts], style, hollow)
            hollow = [(x, p.get("short_share", 0) * 100, _scan(p)) for x, p in pts]
            _draw(axes[r, 1], [x for x, _ in pts], [y for _, y, _ in hollow], style, hollow)
            qs = [(selectivity[label] * 100, qps_at_recall(s["by_label"][label], target, "qps"))
                  for label in present]
            qs = [(x, q["qps"]) for x, q in qs if q]
            _draw(axes[r, 2], [x for x, _ in qs], [q for _, q in qs], style)
        axes[r, 0].set(ylabel="recall@k", ylim=(0, 1.02), title=f"{title}: recall at effort {effort}")
        axes[r, 1].set(ylabel="% of queries", ylim=(-3, 103), title=f"{title}: fewer than k rows")
        axes[r, 2].set(ylabel="QPS, 1 client (log)", yscale="log", title=f"{title}: QPS at recall {target}")
        for c in range(3):
            axes[r, c].set_xscale("log")
            axes[r, c].grid(alpha=0.3)
            axes[r, c].minorticks_off()
            if r == 1:
                axes[r, c].set_xlabel("% of corpus matching the filter (log)")
                axes[r, c].set_xticks(xs_all, [f"{x:g}%" for x in xs_all])
        lo, hi = axes[r, 2].get_ylim()
        ticks = [t for t in (50, 100, 200, 500, 1000, 2000, 5000, 10000) if lo * 0.999 <= t <= hi * 1.001]
        if ticks:
            axes[r, 2].set_yticks(ticks)
            axes[r, 2].set_yticklabels([f"{t:,}" for t in ticks])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot(ser: dict, selectivity: dict, unfiltered: dict, effort: int, target: float, path: Path) -> None:
    if any(", query " in name for name in ser):
        _plot_placed(ser, selectivity, effort, target, path)
        return
    plt = _plt()
    labels = sorted(selectivity, key=selectivity.get)
    xs_all = [selectivity[l] * 100 for l in labels]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for name, s in ser.items():
        pts = [(selectivity[l] * 100, _at(s["by_label"][l], effort)) for l in labels]
        pts = [(x, p) for x, p in pts if p]
        style = dict(color=s["color"], label=name, linestyle=s.get("ls", "-"))
        axes[0].plot([x for x, _ in pts], [p["recall"] for _, p in pts], **style)
        axes[1].plot([x for x, _ in pts], [p.get("short_share", 0) * 100 for _, p in pts], **style)
        for x, p in pts:
            hollow = _scan(p)
            for ax, y in ((axes[0], p["recall"]), (axes[1], p.get("short_share", 0) * 100)):
                ax.plot(x, y, "o", color=s["color"], markerfacecolor="white" if hollow else s["color"])
        qs = [(selectivity[l] * 100, qps_at_recall(s["by_label"][l], target, "qps")) for l in labels]
        qs = [(x, q["qps"]) for x, q in qs if q]
        axes[2].plot([x for x, _ in qs], [q for _, q in qs], marker="o", **style)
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
    print("\n".join(correlation_lines(a.runs, selectivity)))
    print("\n".join(table(ser, selectivity, a.effort, a.target)))
    print(f"\nPlot: {a.out}")


if __name__ == "__main__":
    main()
