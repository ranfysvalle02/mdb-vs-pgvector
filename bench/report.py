"""Turns results.json into report.md + one plot per track."""

import json
import math
from pathlib import Path

from .stats import pareto, qps_at_recall
from .ui import fmt_bytes

COLORS = {"pgvector": "#336791", "atlas": "#00684A", "nomongot": "#7E3FF2", "nomongot-stream": "#E8A33D"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _ratio(a: float | None, b: float | None) -> str:
    if not a or not b:
        return "n/a"
    return f"{a / b:.2f}x" if a >= b else f"{b / a:.2f}x"


def _winner(row: dict, names: list[str], labels: dict) -> str:
    vals = {n: (row.get(n) or {}).get("qps") for n in names}
    got = {n: v for n, v in vals.items() if v}
    if len(got) < 2:
        return f"only {labels[next(iter(got))]} reached it" if got else "neither reached it"
    best = max(got, key=got.get)
    other = min(got, key=got.get)
    return f"{labels[best]} {_ratio(got[best], got[other])}"


def _qps(cell: dict | None) -> str:
    if not cell:
        return "not reached"
    return f"{cell['qps']:,.0f}" + ("" if cell["interpolated"] else " (measured)")


def _setup_table(engines: dict) -> list[str]:
    out = ["| engine | server | ingest | index build | settle | vector index on disk | total on disk |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for e in engines.values():
        server = e["server"]["version"] + (f", pgvector {e['server']['pgvector']}" if "pgvector" in e["server"] else "")
        out.append(f"| {e['label']} | {server} | {e['ingest_s']:.1f}s | {e['index_s']:.1f}s | {e['settle_s']:.0f}s | "
                   f"{fmt_bytes(e['stats'].get('vector_index_bytes'))} | {fmt_bytes(e['stats'].get('total_bytes'))} |")
    out += ["", "Postgres sizes are uncompressed heap + TOAST + indexes; MongoDB's are WiredTiger's compressed "
                "collection + indexes plus mongot's Lucene directory."]
    return out


def search_summary(res: dict, targets: list[float]) -> list[dict]:
    return [{"target": t, **{n: qps_at_recall(e["sweep"], t, "qps") for n, e in res["engines"].items()}}
            for t in targets]


def filtered_summary(res: dict, targets: list[float]) -> list[dict]:
    rows = []
    for label, share in res["selectivity"].items():
        for t in targets:
            row = {"label": label, "selectivity": share, "target": t}
            for n, e in res["engines"].items():
                pts = e["by_label"][label]
                row[n] = qps_at_recall(pts, t, "qps")
                row[f"{n}_max_recall"] = max(p["recall"] for p in pts)
                row[f"{n}_plans"] = sorted({p["plan"] for p in pts})
            rows.append(row)
    return rows


# ------------------------------------------------------------------ search


def _search_md(res: dict, meta: dict) -> list[str]:
    engines = res["engines"]
    names, labels = list(engines), {n: e["label"] for n, e in engines.items()}
    load = f"{meta['args']['clients']} concurrent clients" if meta["args"]["clients"] else "1 client"
    out = ["## Unfiltered search", ""]
    if res.get("gt_agreement") is not None:
        out += [f"Exact ground truth agrees with VectorDBBench's shipped neighbors on {res['gt_agreement']:.2%} "
                "of results.", ""]
    out += _setup_table(engines) + ["", f"**Throughput at equal recall** ({load}, median of "
                                         f"{meta['args']['repeats']} runs, interpolated on each Pareto frontier):", ""]
    out += ["| recall@k target | " + " | ".join(labels[n] + " QPS" for n in names) + " | faster |",
            "|---|" + "---:|" * len(names) + "---|"]
    for row in search_summary(res, meta["args"]["recall_targets"]):
        out.append(f"| {row['target']} | " + " | ".join(_qps(row.get(n)) for n in names) +
                   f" | {_winner(row, names, labels)} |")
    for n, e in engines.items():
        out += ["", f"<details><summary>{e['label']} sweep</summary>", "",
                "| setting | recall | p50 ms | p99 ms | QPS 1 client | QPS under load (min-max) | p99 ms under load |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for p in e["sweep"]:
            s = p.get("qps_spread")
            rng = f"{s['median']:,.0f} ({s['min']:,.0f}-{s['max']:,.0f})" if s else "-"
            out.append(f"| {p['setting']} | {p['recall']:.4f} | {p['p50_ms']:.2f} | {p['p99_ms']:.2f} | "
                       f"{p['serial_qps']:,.0f} | {rng} | {p.get('load_p99_ms', float('nan')):.2f} |")
        out += ["", "</details>"]
    return out


def _search_plot(res: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, e in res["engines"].items():
        pts = [p for p in e["sweep"] if p["setting"] != "exact"]
        front = pareto(pts, "qps")
        axes[0].plot([p["recall"] for p in front], [p["qps"] for p in front], "o-", color=COLORS.get(n), label=e["label"])
        axes[1].plot([p["recall"] for p in front], [p.get("load_p99_ms", p["p99_ms"]) for p in front], "o-",
                     color=COLORS.get(n), label=e["label"])
    axes[0].set(xlabel="recall@k", ylabel="QPS (log)", yscale="log", title="Throughput vs recall (up and right is better)")
    axes[1].set(xlabel="recall@k", ylabel="p99 latency ms (log)", yscale="log", title="Tail latency vs recall")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ filtered


def _case_placement(key: str) -> str | None:
    for placement in ("near", "far"):
        if key.endswith(" " + placement):
            return placement
    return None


def _filtered_md(res: dict, meta: dict) -> list[str]:
    engines = res["engines"]
    names, labels = list(engines), {n: e["label"] for n, e in engines.items()}
    args = meta["args"]
    intro = "The filter keeps only documents with a given label; selectivity is the share of the corpus that matches."
    if args.get("label_mode") == "cluster":
        intro += " Each label is a ball in embedding space, so documents that share a label are neighbors."
    placements = args.get("query_placement") or ["shipped"]
    if placements != ["shipped"]:
        where = ("built from documents in the region (`near`) or from the documents farthest from it (`far`)"
                 if args.get("query_source") == "synthetic" else
                 "the dataset's queries closest to the region (`near`) or farthest from it (`far`)")
        intro += f" Each region is measured with queries {where}."
    intro += (" Postgres picks its own plan for each filtered query (HNSW with iterative scan, a B-tree on the label, "
              "or a sequential scan); the chosen plans are listed for each setting.")
    out = ["## Filtered search (selectivity sweep)", "", intro, ""]
    out += _setup_table(engines) + [""]
    corr = res.get("correlation") or {}
    corr_col = " | true top-100 in filter" if corr else ""
    out += ["| filter | matches | recall target | " + " | ".join(labels[n] + " QPS" for n in names) +
            " | faster | " + " | ".join(labels[n] + " max recall" for n in names) + " | pgvector plans" + corr_col + " |",
            "|---|---:|---|" + "---:|" * len(names) + "---|" + "---:|" * len(names) + "---|" +
            ("---:|" if corr else "")]
    for row in filtered_summary(res, args["filtered_recall_targets"]):
        overlap = f" | {corr[row['label']]:.0%}" if corr else ""
        out.append(f"| {row['label']} | {row['selectivity']:.2%} | {row['target']} | " +
                   " | ".join(_qps(row.get(n)) for n in names) + f" | {_winner(row, names, labels)} | " +
                   " | ".join(f"{row[f'{n}_max_recall']:.4f}" for n in names) +
                   f" | {', '.join(row.get('pgvector_plans', [])) or '-'}{overlap} |")
    for n, e in engines.items():
        out += ["", f"<details><summary>{e['label']} per setting</summary>", "",
                "| filter | setting | plan | recall | rows returned (mean of k) | queries < k rows | empty | "
                "p50 ms | QPS |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for label, pts in e["by_label"].items():
            for p in pts:
                out.append(f"| {label} | {p['setting']} | {p['plan']} | {p['recall']:.4f} | "
                           f"{p.get('mean_returned', float('nan')):.1f} | {p.get('short_share', 0):.0%} | "
                           f"{p.get('empty_share', 0):.0%} | {p['p50_ms']:.2f} | {p['qps']:,.0f} |")
        out += ["", "</details>"]
    return out


def _filtered_plot(res: dict, meta: dict, path: Path) -> None:
    plt = _plt()
    targets = meta["args"]["filtered_recall_targets"]
    summary = filtered_summary(res, targets)
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 4.5), squeeze=False)
    for ax, target in zip(axes[0], targets):
        rows = sorted((r for r in summary if r["target"] == target), key=lambda r: r["selectivity"])
        placements = list(dict.fromkeys(_case_placement(r["label"]) for r in rows))
        for n, e in res["engines"].items():
            for placement in placements:
                got = [r for r in rows if r.get(n) and _case_placement(r["label"]) == placement]
                if not got:
                    continue
                legend = e["label"] if placements == [None] else f"{e['label']}, {placement or 'shipped'}"
                ax.plot([r["selectivity"] * 100 for r in got], [r[n]["qps"] for r in got],
                        "o--" if placement == "far" else "o-", color=COLORS.get(n), label=legend)
        ax.set(xscale="log", yscale="log", xlabel="% of corpus matching the filter (log)", ylabel="QPS (log)",
               title=f"Filtered QPS at recall {target}")
        ticks = list(dict.fromkeys(r["selectivity"] * 100 for r in rows))
        ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ churn


def _churn_md(res: dict, meta: dict) -> list[str]:
    a = meta["args"]
    out = ["## Churn (day-2 operations)", "",
           f"Each round rewrites {a['churn']:.0%} of the corpus (mix: " +
           ", ".join(f"{v:.0%} {k}s" for k, v in a["mix"].items()) +
           f") using real held-out vectors, at {a['write_rate'] or 'unthrottled'} writes/s from {a['writers']} writers, "
           f"while {a.get('churn_clients', a['clients'])} clients keep querying. Freshness is the time from a committed insert to that "
           "document showing up in a search. Recall is re-scored against exact ground truth for the corpus as it "
           "stands after each round.", ""]
    for n, e in res["engines"].items():
        b = e["baseline"]
        out += [f"### {e['label']} ({e['setting']}, calibrated for recall >= {a['target_recall']})", "",
                "| phase | recall | serial p50 ms | QPS under load | p99 ms under load | writes/s (share applied) | write p99 ms | "
                "freshness p50 / p95 ms | live docs | storage | dead rows |",
                "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
        dead = lambda s: f"{s['stats']['dead_rows']:,}" if s["stats"].get("dead_rows") is not None else "-"
        st = lambda s: (fmt_bytes(s["stats"].get("total_bytes")), dead(s))
        out.append(f"| baseline | {b['recall']:.4f} | {b['p50_ms']:.2f} | {b['load']['search_per_s']:,.0f} | "
                   f"{b['load']['search_p99_ms']:.2f} | - | - | - | {b['live_docs']:,} | {st(b)[0]} | {st(b)[1]} |")
        for r in e["rounds"]:
            s = r["after"]
            fresh = (f"{r['lag_p50_ms']:.0f} / {r['lag_p95_ms']:.0f}" if "lag_p50_ms" in r else "-") + \
                    (f" ({r['probe_timeouts']} timed out)" if r["probe_timeouts"] else "")
            out.append(f"| round {r['round']} | {s['recall']:.4f} | {s['p50_ms']:.2f} | {r['search_per_s']:,.0f} | "
                       f"{r['search_p99_ms']:.2f} | {r.get('write_per_s', 0):,.0f} "
                       f"({r['applied_ops'] / r['planned_ops']:.0%}) | {r.get('write_p99_ms', 0):.2f} | "
                       f"{fresh} | {s['live_docs']:,} | {st(s)[0]} | {st(s)[1]} |")
        for key, tag in (("after_maintenance", "after maintenance"), ("after_reindex", "after REINDEX")):
            if key in e:
                s = e[key]
                out.append(f"| {tag} | {s['recall']:.4f} | {s['p50_ms']:.2f} | - | - | - | - | - | {s['live_docs']:,} | "
                           f"{st(s)[0]} | {st(s)[1]} |")
        maint = ", ".join(f"{k.removesuffix('_s')} {v:.1f}s" for k, v in e["maintenance"].items()) or "none required"
        out += ["", f"Maintenance: {maint}; settle afterwards {e['settle_after_s']:.0f}s"
                + (f"; REINDEX {e['reindex_s']:.1f}s" if "reindex_s" in e else "") + ".", ""]
    return out


def _churn_plot(res: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for n, e in res["engines"].items():
        rounds = e["rounds"]
        xs = [0] + [r["round"] for r in rounds]
        c = COLORS.get(n)
        axes[0].plot(xs, [e["baseline"]["recall"]] + [r["after"]["recall"] for r in rounds], "o-", color=c, label=e["label"])
        if "after_maintenance" in e:
            axes[0].plot([xs[-1] + 1], [e["after_maintenance"]["recall"]], "s", color=c)
        axes[1].plot(xs, [e["baseline"]["load"]["search_per_s"]] + [r["search_per_s"] for r in rounds], "o-", color=c,
                     label=e["label"])
        axes[2].plot(xs[1:], [r.get("lag_p95_ms", math.nan) for r in rounds], "o-", color=c, label=e["label"])
    axes[0].set(xlabel="churn round (square = after maintenance)", ylabel="recall@k", title="Recall drift")
    axes[1].set(xlabel="churn round (0 = no writes)", ylabel="QPS", title="Query throughput during writes")
    axes[2].set(xlabel="churn round", ylabel="p95 ms", yscale="log", title="Freshness: insert -> searchable")
    from matplotlib.ticker import MaxNLocator

    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ contention


def _contention_md(res: dict, meta: dict) -> list[str]:
    a = meta["args"]
    out = ["## Workload isolation (OLTP + vector search)", "",
           f"{a['oltp_clients']} clients run point-read + update transactions against a 100k-row accounts table "
           "on the operational node while vector clients ramp up. The question: how much does vector search hurt "
           "the operational workload? Read the *vs. no vectors* column: absolute OLTP rates also reflect driver "
           "overhead and each engine's default durability (Postgres WAL flush per commit, MongoDB w:majority "
           "journaled writes), which this track doesn't try to equalize.", "",
           "| engine | vector clients | OLTP tx/s | vs. no vectors | OLTP p99 ms | vector QPS | vector p99 ms |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for e in res["engines"].values():
        base = e["steps"][0]["oltp_tps"] if e["steps"] else None
        for s in e["steps"]:
            rel = f"{s['oltp_tps'] / base - 1:+.0%}" if base else "-"
            vq = f"{s['vector_qps']:,.0f}" if s["vector_clients"] else "-"
            vp = f"{s['vector_p99_ms']:.2f}" if s["vector_clients"] else "-"
            out.append(f"| {e['label']} | {s['vector_clients']} | {s['oltp_tps']:,.0f} | {rel} | "
                       f"{s['oltp_p99_ms']:.2f} | {vq} | {vp} |")
    return out


def _contention_plot(res: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for n, e in res["engines"].items():
        xs = [s["vector_clients"] for s in e["steps"]]
        c = COLORS.get(n)
        axes[0].plot(xs, [s["oltp_tps"] for s in e["steps"]], "o-", color=c, label=e["label"])
        axes[1].plot(xs, [s["oltp_p99_ms"] for s in e["steps"]], "o-", color=c, label=e["label"])
    axes[0].set(xlabel="concurrent vector clients", ylabel="OLTP tx/s", title="Operational throughput")
    axes[1].set(xlabel="concurrent vector clients", ylabel="OLTP p99 ms", title="Operational tail latency")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ top level


def _meta_md(meta: dict) -> list[str]:
    a, ds = meta["args"], meta["dataset"]
    kth = f"sim_top{a['k']}"
    out = [f"# pgvector vs MongoDB Vector Search: {', '.join(meta['tracks'])}", "",
           f"- **Run:** {meta['started']} (git {meta.get('git', 'unknown')}), took {meta.get('took', '?')}",
           f"- **Dataset:** `{a['dataset']}`: {ds['docs']:,} docs x {ds['dims']} dims, {ds['queries']:,} queries, "
           f"k={a['k']}" + (f" (first {ds['docs']:,} of {ds['docs'] + ds['reserve']:,} vectors)" if ds.get("reserve") else ""),
           f"- **Difficulty:** mean cosine similarity of 1st / {a['k']}th / 100th neighbor "
           f"{ds['sim_top1']:.3f} / {ds[kth]:.3f} / {ds['sim_top100']:.3f}, "
           f"median doc {ds['sim_median']:.3f}",
           f"- **Topology:** `{meta['topology']}`; per node {meta['limits']}",
           f"- **Index:** HNSW m={a['m']}, ef_construction={a['ef_construction']} on both engines; float32, cosine",
           f"- **Payload:** {a['payload_bytes']} bytes of text returned with every hit by both engines",
           f"- **Host:** {meta['host']}", ""]
    return out


def write(results: dict, out_dir: Path) -> Path:
    meta, tracks = results["meta"], results["tracks"]
    lines = _meta_md(meta)
    plots = {}
    sections = {
        "search": (_search_md, lambda p: _search_plot(tracks["search"], p)),
        "filtered": (_filtered_md, lambda p: _filtered_plot(tracks["filtered"], meta, p)),
        "churn": (_churn_md, lambda p: _churn_plot(tracks["churn"], p)),
        "contention": (_contention_md, lambda p: _contention_plot(tracks["contention"], p)),
    }
    for name, (md, plot) in sections.items():
        if name in tracks:
            lines += md(tracks[name], meta) + [""]
            plots[name] = plot
    lines += ["## Plots", ""]
    for name, draw in plots.items():
        path = out_dir / f"{name}.png"
        draw(path)
        lines += [f"![{name}]({path.name})", ""]
    report = out_dir / "report.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Re-render report.md and plots from a results.json")
    p.add_argument("results", type=Path)
    a = p.parse_args(argv)
    print(write(json.loads(a.results.read_text()), a.results.parent))


if __name__ == "__main__":
    main()
