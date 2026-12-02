# pgvector vs MongoDB Vector Search: the benchmark, digested

*Six tracks, eight filter selectivities, two topologies, one host. Here's what the numbers say, and
what they don't.*

---

## The short version

There is no winner. There's a map.

| If your workload is mostly... | The faster engine here | By how much |
|---|---|---|
| unfiltered top-10 search | pgvector | 1.7-2.3x more QPS at equal recall |
| filters matching ~50% of documents | pgvector | 1.4-1.6x |
| filters matching 1-10% of documents | MongoDB | 1.1-1.2x at 10%, 5.9x at 1% |
| filters matching ~0.1% of documents | pgvector | 1.4x (an exact B-tree plan over ~100 rows) |
| a filtered region the query sits outside of | MongoDB | recall 0.98-1.00 vs 0.01-0.86 |
| exact (brute-force) search | MongoDB | 39x under 8 clients |
| read-your-own-write freshness | pgvector | ~1 ms vs ~750 ms |
| heavy continuous writes | MongoDB | 500/s at 8 ms p99 vs ~370/s at 28 ms |
| zero maintenance after churn | MongoDB | no step vs a 249 s `VACUUM` |

If you only read one paragraph: **pgvector is faster per query and instantly fresh; MongoDB is far
better at selective filters and exact search, absorbs writes more cheaply, and never needs a vacuum.**
Which one matters more depends on your filters and your writes, not on a headline QPS number.

The rest of this post goes track by track. For *why* each result comes out the way it does, see the
[architecture comparison](blog-1.md) and the [Lucene deep dive](blog-lucene.md).

## How it was measured

- **Data:** 100,000 real Cohere embeddings (768 dimensions) from VectorDBBench's `cohere_small_100k`,
  1,000 queries, top-10. Ground truth was recomputed exactly and agreed with VectorDBBench's published
  neighbors on 100.00% of results.
- **Engines:** PostgreSQL 17.12 + pgvector 0.8.7; MongoDB 8.3.17 via Atlas Local (`mongod` and `mongot`
  in one container). Both HNSW with `m=16, ef_construction=100`, cosine, float32.
- **Hardware:** 4 CPU / 4 GB per database node, all on one 14-core Apple Silicon machine.
- **Fairness rules:** both engines return the same 1 KB text payload with every hit; measurement
  waits until results and QPS are stable (mongot keeps merging after reporting "queryable"); every
  load test is a median of 3 x 10 s runs with 8 concurrent clients.

The most important rule: **compare at equal recall, not equal settings.** `ef_search=40` and
`numCandidates=40` don't do the same work or return the same quality. So each engine's knob is swept
from 10 to 1000, each sweep forms a recall-vs-throughput curve, and the comparison reads both curves
at the same recall (0.80, 0.90, 0.95, 0.99).

## 1. Unfiltered search: pgvector, about 2x

| recall@10 | pgvector QPS | MongoDB QPS | |
|---|---:|---:|---|
| 0.80 | 6,593 | 3,285 | pgvector 2.0x |
| 0.90 | 5,108 | 2,737 | pgvector 1.9x |
| 0.95 | 3,671 | 2,120 | pgvector 1.7x |
| 0.99 | 1,446 | 623 | pgvector 2.3x |

![Throughput and tail latency vs recall, unfiltered](docs/cohere-100k-search.png)

pgvector's curve sits above MongoDB's everywhere. The settings tell the same story: MongoDB needed
`numCandidates=80` to match the recall pgvector got at `ef_search=40`. One graph walked in-process
beats `mongod` to `mongot` to per-segment Lucene graphs on this data.

Two details soften it. At the recall most people run (0.95-0.98), p99 latency under load is about the
same for both, 35-45 ms on this saturated host. And this result depends on the data: on NYTimes-256
embeddings (v1 of this repo) the curves crossed near recall 0.92 and MongoDB led above it.

Building the index took 21 s for pgvector and 13 s for MongoDB. On disk, pgvector used 901 MB
(391 MB of it HNSW, heap uncompressed) and MongoDB 816 MB (457 MB of it Lucene, collection compressed).

## 2. Exact search: MongoDB, 39x

When you need perfect recall, both engines can skip the graph and score every document:

| | pgvector | MongoDB |
|---|---:|---:|
| 1 client | 13 QPS (76 ms p50) | 61 QPS (16 ms p50) |
| 8 clients | 6 QPS | 236 QPS |

Serially MongoDB is 4.7x faster. Under load, Postgres's parallel sequential scans fight each other for
4 CPUs and throughput actually *drops*, while MongoDB's brute-force path over Lucene's stored vectors
scales. Exact search matters more than it sounds: it's the right tool for small tenants, small
filtered sets and recall audits, and it's what makes MongoDB's selective filters fast (section 3).

## 3. Filtered search: it depends on how much the filter keeps

The filter keeps documents with one label, independent of where they sit in embedding space.
Throughput under 8 clients, at recall 0.95:

| filter keeps | pgvector QPS | MongoDB QPS | faster | pgvector's plan |
|---|---:|---:|---|---|
| 50% | 2,730 | 1,936 | pgvector 1.4x | HNSW |
| 10% | 1,302 | 1,520 | MongoDB 1.2x | HNSW (iterative scan) |
| 1% | 916 | 5,428 | **MongoDB 5.9x** | B-tree + exact sort |
| 0.1% | 10,092 | 7,075 | pgvector 1.4x | B-tree + exact sort |

![Filtered search across selectivities](docs/cohere-100k-filtered.png)

pgvector's performance is U-shaped. At 50% the filter barely matters and HNSW does its usual job. At
0.1% the planner fetches the ~100 matching rows through a B-tree and sorts them exactly, which is very
fast. In between, it either walks the graph discarding most of what it finds, or exactly scores
thousands of rows.

MongoDB gets *faster* as the filter narrows. Lucene evaluates the filter first and, when few documents
match, scores them all exactly instead of walking the graph. At 1% (1,000 documents), its cheapest
setting already returned recall 1.00 in 1.1 ms.

The planner is a hidden variable. At 1%, `ef_search=10` kept the HNSW plan at 17 ms; every higher
setting switched to the B-tree plan at 3.3 ms with perfect recall. At 50%, `ef_search=1000` switched
to a sequential scan and fell to 11 QPS. With pgvector, check `EXPLAIN` at the setting you actually run.

## 4. pgvector out of the box: short and empty results

Section 3 used `hnsw.iterative_scan = relaxed_order`. pgvector's default is `off`, which post-filters
a single 40-row candidate list. One client, 1,000 queries, recall at pgvector's default
`ef_search=40` (MongoDB at `numCandidates=40`):

| filter keeps | pgvector `off` (default) | `strict_order` | `relaxed_order` | MongoDB |
|---|---|---:|---:|---:|
| 100% (no filter) | 0.96 | 0.96 | 0.96 | 0.94 |
| 50% | 0.94 | 0.94 | 0.94 | 0.96 |
| 20% | 0.75, 72% of queries short | 0.91 | 0.94 | 0.98 |
| 10% | 0.39, 99% short, 2% empty | 0.90 | 0.95 | 0.99 |
| 5% | 0.20, 100% short, 13% empty | 0.91 | 0.96 | 1.00 |
| 2% | 0.08, 100% short, 45% empty | 0.91 | 0.97 | 1.00 |
| 1% and below | 1.00 (B-tree plan) | 1.00 | 1.00 | 1.00 |

"Short" means fewer than 10 rows came back.

![Recall, short results and latency for each pgvector iterative_scan mode](docs/cohere-100k-filter-modes.png)

- **The default is a trap for moderately selective filters.** At a 2% filter almost half the queries
  return *nothing*. Raising `ef_search` only partly helps: at 5% it takes `ef_search=400` to fill every
  result.
- **Iterative scans fix the row count.** Not one short result in either mode. `relaxed_order` is 3-6
  points of recall better than `strict_order` at 2-20%, but costs latency: 9.5 ms p50 at 2%, against
  MongoDB's 1.4 ms.
- **Pre-filtering didn't cost MongoDB recall.** At a fixed `numCandidates`, MongoDB's recall *rises*
  as the filter narrows, because the whole candidate budget goes to matching documents.

If you run pgvector with filters, `SET hnsw.iterative_scan = relaxed_order` is the single most
important setting in this post.

## 5. When the filter is a region

The labels above are scattered randomly. Real filters often aren't: a tenant's documents, one
language, or one product category tend to sit near each other in embedding space. To test that, each
label was rebuilt as a neighborhood (the documents nearest a seed), and queries were placed either
**inside** it or **outside** it, far away. 400 queries, one client, recall at effort 40:

| filter keeps | pgvector `off` | `relaxed_order` | MongoDB |
|---|---|---:|---:|
| 10%, query inside | 0.94 | 0.97 | 0.98 |
| 2%, query inside | 0.81, 35% short | 0.94 | 1.00 |
| 10%, query outside | 0.12, 60% empty | 0.86 at 10 ms | 0.98 at 5.6 ms |
| 5%, query outside | 0.01, 93% empty | 0.77 at 31 ms | 1.00 at 2.8 ms |
| 2%, query outside | 0.07, 76% empty | 0.82 at 24 ms | 1.00 at 1.5 ms |

![Recall, short results and QPS with queries inside and outside a filtered region](docs/cohere-100k-cluster-filters.png)

- **Inside the region, pgvector's default is mostly fine.** The query's own neighbors already carry the
  label. This is the "a tenant searches their own data" case.
- **Outside the region, post-filtering finds almost nothing.** The graph walk starts where the query is,
  and the matching documents are somewhere else.
- **Iterative scans walk toward the region and stall.** At a 5% region, `relaxed_order` stayed at recall
  0.77-0.79 and 31 ms from `ef_search=10` all the way to 400: it hits `hnsw.max_scan_tuples` (20,000)
  first. Only at `ef_search=1000` did the planner switch to the exact B-tree plan, which reached recall
  1.00 in 15 ms, *faster* than the approximate plan.
- **MongoDB didn't care where the query was.** The filter decides eligibility before the walk starts.

The "outside" case is the shape of "find similar items, but only in category X" when the query comes
from a different category, or a cross-lingual search restricted to one language.

## 6. Churn: freshness, writes and recall

Three rounds, each rewriting 10% of the corpus (half updates, a quarter deletes, a quarter inserts) at
a target of 500 writes per second while 4 clients query. Each engine was first tuned to its cheapest
setting with recall at least 0.95.

| | pgvector (`ef_search=40`) | MongoDB (`numCandidates=80`) |
|---|---|---|
| query QPS: idle, then during writes | 2,779, then 2,206-2,304 | 2,023, then 1,329-1,653 |
| writes/s achieved (target 500), p99 | ~370, 28 ms | ~500, 8 ms |
| insert to searchable, p50 / p95 | **1 / 1 ms** | 753 / 812 ms |
| recall: start, after 3 rounds | 0.962, 0.956 | 0.970, 0.975 |
| dead rows after 3 rounds | 18,291 (autovacuum hadn't run) | none |
| maintenance | `VACUUM` **249 s** (recall back to 0.965); `REINDEX CONCURRENTLY` 18.5 s | none |

![Recall, throughput and storage across churn rounds](docs/cohere-100k-churn.png)

This is the clearest trade-off in the benchmark:

- **pgvector writes are expensive and instantly visible.** Each write updates the graph inside its
  transaction, so the row is searchable at commit, but the write path couldn't keep up with 500/s.
- **MongoDB writes are cheap and visible in under a second.** The database write is ordinary storage;
  `mongot` catches up through a change stream about 750 ms later. That lag stayed the same on the
  isolated topology, so it's inherent to the design, not a resource problem.
- **pgvector leaves a maintenance bill.** Dead rows accumulate, recall drifts slightly, and `VACUUM`
  on an HNSW index is slow because it has to repair the graph. `REINDEX CONCURRENTLY` was 13x faster,
  which is why pgvector's documentation suggests reindexing first.

## 7. Does vector search hurt the rest of the database?

Four OLTP clients run point reads and updates against a 100k-row table on the same node, while vector
clients ramp from 0 to 8. Compare the relative columns: absolute OLTP rates differ by driver and default
durability settings.

| vector clients | pgvector OLTP | MongoDB OLTP |
|---:|---:|---:|
| 2 | -19% | -12% |
| 4 | -36% | -22% |
| 8 | -77% (p99 ~38 ms) | -63% (p99 ~45 ms) |

![OLTP throughput as vector load rises, colocated](docs/cohere-100k-contention-colocated.png)

Both collapse at 8 vector clients on 4 CPUs. MongoDB degrades more gently at moderate load.

Then the same test with search moved off the operational node: a Postgres streaming read replica for
pgvector, and a separate `mongot` for MongoDB.

| at 8 vector clients | pgvector OLTP | MongoDB OLTP |
|---|---:|---:|
| colocated | -77% | -63% |
| isolated | **-39%** | **-35%** |
| OLTP p99, isolated | < 4 ms | < 7 ms |

![OLTP throughput as vector load rises, isolated](docs/cohere-100k-contention-isolated.png)

Isolation roughly halves the damage for both and keeps OLTP p99 in single-digit milliseconds. The
Postgres replica isolates more completely, because the primary does no vector work at all (what's left
is the shared host), but it serves search from a copy that lags 7-9 ms. With MongoDB, `mongod` still
coordinates every query and fetches the result documents.

## What to take away

- **Building RAG over mostly unfiltered data, with moderate writes?** pgvector's per-query efficiency
  and instant freshness are hard to beat. Plan for `REINDEX` after heavy churn.
- **Multi-tenant, per-user or per-category search?** Selective filters are where MongoDB's pre-filtering
  and exact fallback pull far ahead, especially when filtered documents cluster away from the query.
- **On pgvector with filters at all?** Turn on `hnsw.iterative_scan = relaxed_order`, and look at
  `EXPLAIN` at your real `ef_search`. The default can return empty results.
- **Heavy, continuous writes?** MongoDB absorbs them more cheaply and needs no vacuum, if sub-second
  staleness is acceptable.
- **Need read-your-own-write in search?** pgvector, or design around MongoDB's ~750 ms lag.
- **Serious vector load beside OLTP?** Isolate search, on either engine.
- **Above all:** run your own embeddings, filters and write mix. The unfiltered result flipped between
  two datasets in this very repository.

## What this doesn't tell you

- **It's one machine.** Database nodes are capped at 4 CPU / 4 GB, but clients share the host. With
  more clients than cores, p99 under load mostly measures queueing. Trust ratios and curve shapes, not
  absolute numbers.
- **It's not Atlas.** Atlas Local bundles `mongod` and `mongot` in one container. The isolated topology
  used Community Search, whose gRPC path added a fixed ~4-5 ms per query here. Atlas Search Nodes run a
  different build.
- **It's 100k documents.** Both indexes fit in memory. Memory pressure, more Lucene segments and longer
  vacuums start at the 1M scale (`--dataset cohere-1m` is supported, not yet run).
- **It's defaults.** No quantization (`halfvec`, scalar or binary), no partitioning, no partial indexes.
- **One filter shape is missing.** A filter that unions many distant clusters, like a category scattered
  across embedding space, hasn't been tested.

## Reproduce it

```bash
docker compose up -d --wait
pip install -r requirements.txt
python benchmark.py all              # every track on 100k docs, about an hour
```

Every run writes `results/<run>/` with the raw `results.json`, a `report.md`, plots and the full log.
Track options, topologies and the complete result tables are in the [README](README.md).
