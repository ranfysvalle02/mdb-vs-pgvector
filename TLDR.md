# TL;DR

**PostgreSQL + pgvector vs MongoDB Vector Search**, on real Cohere 768-d embeddings (100k docs,
1,000 queries, k=10, 1 KB payload per hit), both HNSW `m=16, ef_construction=100`, 4 CPU / 4 GB per
node, compared **at equal recall** (not equal settings). Full detail in the [README](README.md); the
reasoning in [blog-1](blog-1.md), [blog-2](blog-2.md), [blog-lucene](blog-lucene.md),
[blog-3](blog-3.md).

## The verdict

**Neither engine wins outright - they fail in opposite places.** pgvector is faster per query and
fresher; MongoDB is better at selective filters, exact search, and absorbing writes. Pick by which
of your constraints is load-bearing, not by a single QPS number.

| Dimension | Winner | Margin on this data |
|---|---|---|
| Unfiltered top-10 at equal recall (0.80-0.99) | **pgvector** | 1.7-2.3x more QPS |
| Exact / brute-force search | **MongoDB** | ~39x (236 vs 6 QPS) |
| Filter matching ~50% of corpus | pgvector | 1.4-1.6x |
| Filter matching ~10% | MongoDB | 1.1-1.2x |
| Filter matching ~1% | **MongoDB** | ~5.9x (Lucene goes exact per segment) |
| Filter matching ~0.1% | pgvector | 1.4x (B-tree + sort over ~100 rows) |
| Query *outside* a filtered region | **MongoDB** | 0.98-1.00 recall vs pgvector default 0.01-0.12 |
| Write-to-searchable freshness | **pgvector** | ~1 ms (synchronous) vs ~750 ms (async mongot) |
| Write throughput under query load | **MongoDB** | 500/s @ 8 ms p99 vs ~370/s @ 28 ms p99 |
| Recall under 30% churn | tie | pgvector 0.962->0.956 (needs VACUUM); MongoDB flat ~0.97 |
| Maintenance after churn | **MongoDB** | pgvector VACUUM 249 s / REINDEX 18.5 s; MongoDB none |
| OLTP hit from colocated vector load | MongoDB | at 8 clients: pgvector -77%, MongoDB -63% |
| ...with search isolated (replica / separate mongot) | both recover | pgvector -39%, MongoDB -35%, p99 < 7 ms |

## Key insights

- **Per-query efficiency favors pgvector here.** One in-process HNSW graph beats
  `mongod -> mongot -> Lucene` at every recall level; MongoDB needs ~2x the candidates for the same
  recall on Cohere (`numCandidates=80` ~ `ef_search=40`). This is data-dependent: on NYTimes-256 the
  curves crossed near 0.92 recall. **Run your own embeddings.**
- **pgvector's filtering is a planner story, not just an index story.** It post-filters, so with its
  default `iterative_scan=off` a 2-20% filter returns *fewer than k rows for 72-100% of queries*
  (up to 45% empty). `relaxed_order` (this repo's default) fixes the row count and recovers recall
  to 0.94-0.97, but costs latency. The planner also misjudges plan choice at points (keeps HNSW at
  1% where a B-tree is 5x faster; picks a seq scan at 50% / `ef_search=1000`).
- **The sharpest result: a filtered region the query sits *outside* of.** pgvector's default returns
  almost nothing (recall 0.01-0.12, up to 93% empty); iterative scan stalls at 0.67-0.86 under
  `max_scan_tuples` for 10-31 ms before flipping to an exact B-tree plan. MongoDB's pre-filter holds
  0.98-1.00 in 1.5-5.6 ms because Lucene goes exact per segment when few match.
- **Writes are a genuine trade-off.** pgvector: committed row is instantly searchable, but every
  write is a graph insert and dead rows linger until a slow VACUUM. MongoDB: cheap, maintenance-free
  writes, but ~0.75 s until searchable (intrinsic to mongot's change-stream sync, not colocation).
- **Colocation hurts both; isolating search fixes most of it.** 8 colocated vector clients cut OLTP
  63-77% (~40 ms p99). A Postgres read replica or separate mongot roughly halves the loss and keeps
  OLTP p99 in single-digit ms.

## Optional third engine: nomongo-t (`mongot` without `mongod`)

Opt-in behind `--engines`; never changes the two-engine headline. It isolates the `mongod` hop and
adds a streaming/resumable filtered walk. Measured on the full 100k corpus, far-region filters:

- **The `mongod -> mongot` hop is real and grows with scale:** reaching the same Lucene directly
  (no coordinator, no document re-fetch) gave **~2.2-3.3x** MongoDB's QPS at equal recall (it was
  only ~1.3x on a 20k subset). Sizes the hop, not Atlas (different build).
- **Streaming's `auto` router matched classic recall to 4 decimals** - it sends disconnected/
  underfilled filtered walks back to classic ANN, which is exactly the far-region case.
- **Forcing the finite stream collapses recall (0.03-0.86, never past 0.86 even at effort 160)** -
  the same pathology as pgvector's non-exact scan. Streaming is built for a different regime (a
  single ~5 GB segment where materializing the pre-filter alone costs >500 ms), which 100k never
  reaches - so at this scale it correctly does nothing.

## When to choose which

- **Choose pgvector** if you want the fastest QPS at a given recall on mostly-unfiltered or
  lightly-filtered search, need read-your-write freshness, or already run Postgres and want one
  system. Budget for VACUUM/REINDEX and use `relaxed_order` for selective filters.
- **Choose MongoDB** if your queries are highly selective, filter into regions the query is outside
  of, need frequent exact search, or have heavy write/update churn where maintenance-free indexing
  and cheap writes matter more than sub-ms freshness.

## Caveats

One host (14 CPUs, nodes capped at 4/4). **Atlas Local / Community Search are not Atlas** (Community
Search's gRPC path adds a fixed ~4-5 ms/query here; don't size Atlas from this). Different storage
formats (uncompressed Postgres vs compressed WiredTiger + Lucene). Near-default configs, no
quantization/partitioning. Two filter geometries (random labels + single balls), both
single-predicate. 100k docs fit in memory; larger sets are where memory pressure and Lucene's 5 GB
segment cap start to matter.
