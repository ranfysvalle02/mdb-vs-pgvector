# mdb-vs-pgvector

A head-to-head benchmark of **PostgreSQL + pgvector** and **MongoDB Vector Search** on real
embeddings, measuring the things that decide a production choice: search at *equal recall*,
filtered search across selectivities, freshness and recall under continuous writes, maintenance
cost, and how much vector search hurts the operational workload sharing the database.

Each run writes `results/<run>/` with `results.json` (every raw number), `report.md`, plots and
the full console log, so any claim can be traced back to a measurement.

## Results at a glance

Cohere 768-d embeddings (VectorDBBench `cohere_small_100k`, 100k docs, 1,000 queries, k=10,
1 KB payload returned per hit), both engines HNSW `m=16, ef_construction=100`, 4 CPU / 4 GB per node,
one Apple Silicon host. pgvector 0.8.7 on PostgreSQL 17.12; MongoDB 8.3.17 (Atlas Local).

| Question | Answer on this data |
|---|---|
| Unfiltered top-10 at equal recall | **pgvector 1.7-2.3x more QPS** at every recall target from 0.80 to 0.99 |
| Exact (brute-force) search | **MongoDB 39x more QPS** (236 vs 6) under 8 clients |
| Filter matching 50% of docs | pgvector 1.4-1.6x |
| Filter matching 10% | MongoDB 1.1-1.2x |
| Filter matching 1% | **MongoDB 5.9x** (Lucene goes exact per segment; Postgres falls back to B-tree + sort) |
| Filter matching 0.1% | pgvector 1.4x (B-tree + sort over ~100 rows) |
| pgvector out of the box (`iterative_scan=off`, `ef_search=40`), filter matching 2-20% | **Short results:** 72-100% of queries return fewer than 10 rows, up to 45% return none; recall 0.08-0.75. `relaxed_order` fixes it (0.94-0.97) |
| Does pre-filtering cost MongoDB recall? | Not on these (uncorrelated) filters: at `numCandidates=40` recall rises from 0.94 unfiltered to 0.96-1.00 filtered |
| Write-to-searchable lag | **pgvector ~1 ms** (synchronous index) vs MongoDB ~750 ms (asynchronous mongot) |
| Write throughput under query load | **MongoDB 500/s at 8 ms p99** vs pgvector ~370/s at 28 ms p99 (target 500/s) |
| Recall after 30% of the corpus churned | pgvector 0.962 -> 0.956 (recovers with VACUUM); MongoDB flat at ~0.97 |
| Maintenance after churn | pgvector `VACUUM` **249 s** for 18k dead rows (`REINDEX` 18.5 s); MongoDB none |
| OLTP slowdown from 4 colocated vector clients | pgvector -36%, MongoDB -22% (both collapse at 8 on 4 CPUs) |
| ...with search on its own node, 8 vector clients | pgvector -39% (vs -77%), MongoDB -35% (vs -63%); OLTP p99 stays < 7 ms |

Neither engine "wins". pgvector is faster per query at the same recall and has instant
freshness; MongoDB is far better at selective filters and exact search, absorbs writes more
cheaply, and needs no vacuum. Full tables are in [Results](#results), and the trade-offs behind them
in [What the numbers mean](#what-the-numbers-mean).

## Why this benchmark is different

Most vector database comparisons fall into the same traps. This one is built to avoid them:

| Trap | What this benchmark does |
|---|---|
| Comparing at equal *settings* (`ef_search=100` vs `numCandidates=100`) | Sweeps each engine's own knob and compares throughput **at equal recall**, interpolated on each engine's Pareto frontier |
| Random or toy vectors | Real embeddings from [VectorDBBench](https://github.com/zilliztech/VectorDBBench) (Cohere, OpenAI), with their published ground truth; exact ground truth is recomputed and **cross-checked (100.00% agreement)** |
| Returning only ids | Both engines store and return the same 1 KB text payload with every hit |
| Measuring right after "index ready" | Warm-up pass, then waits until results and QPS are stable for 15 s (mongot keeps merging Lucene segments after reporting queryable) |
| Static data | Churn track: updates, deletes and inserts of real held-out vectors under query load; recall re-scored against exact ground truth for the corpus *as it is after each round* |
| Ignoring maintenance | Measures VACUUM / REINDEX time and recall before and after |
| Unfiltered only | Filter selectivities from 50% to 0.1% using VectorDBBench's label columns, with the Postgres plan recorded for every setting |
| Single run | Median and range of repeated load runs; plus serial latency per setting |
| Ignoring the rest of the database | Contention track: OLTP transactions alongside rising vector load |
| One topology | `colocated` (one node per engine) and `isolated` (search on a separate node: Postgres read replica vs separate mongot) |
| Unpinned versions | All images pinned; versions, limits, git commit and host recorded in every report |

## Quick start

```bash
docker compose up -d --wait          # colocated topology (default profile, see .env)
pip install -r requirements.txt

python benchmark.py search --quick   # ~2 min smoke run on 20k docs (downloads cohere-100k, 313 MB, once)
python benchmark.py all              # every track on 100k docs, ~1 hour
```

The isolated topology (Postgres primary + streaming replica; mongod + separate mongot):

```bash
docker compose stop
COMPOSE_PROFILES=isolated docker compose up -d --wait
python benchmark.py churn,contention --topology isolated
```

Progress prints live; `python -m bench.report results/<run>/results.json` re-renders a report.

## Tracks

| Track | What it measures |
|---|---|
| `search` | Recall vs throughput for each engine's search-effort knob (`hnsw.ef_search` 10-1000 + exact; `numCandidates` 10-1000 + exact). Serial latency (1 client) and throughput under `--clients` concurrent processes, `--repeats` runs each. Summary: QPS at recall 0.80 / 0.90 / 0.95 / 0.99. |
| `filtered` | The same sweep with a label filter at 50%, 10%, 1% and 0.1% selectivity (`--labels` takes any of 50p, 20p, 10p, 5p, 2p, 1p, 0.5p, 0.1p). Postgres plans each query itself (HNSW, B-tree + sort, or sequential scan) and the plan is reported, along with how many queries returned fewer than k rows; `--pg-iterative-scan` picks `off` (pgvector's default), `strict_order` or `relaxed_order` (this benchmark's default). MongoDB pre-filters in mongot via a `filter` field in the index. |
| `churn` | Each engine is calibrated to its cheapest setting with recall >= 0.95. Then 3 rounds, each rewriting 10% of the corpus (50% updates, 25% deletes, 25% inserts) at 500 writes/s while 4 clients query and a probe measures insert-to-searchable lag. After each round: wait until all writes are visible, re-score recall against exact ground truth for the new corpus, record dead rows and storage. Then each engine's recommended maintenance (`VACUUM`; optionally `REINDEX INDEX CONCURRENTLY`) and a final measurement. |
| `contention` | 4 OLTP clients (point read + update on a 100k-row accounts table) on the operational node while vector clients step 0, 2, 4, 8. Reports OLTP throughput and p99 relative to no vector load. |

## Topologies

| | pgvector | MongoDB |
|---|---|---|
| `colocated` | one Postgres container | `mongodb-atlas-local` (mongod + mongot in one container) |
| `isolated` | primary (writes, OLTP) + hot-standby streaming replica serving vector queries (`hot_standby_feedback=on`) | Community `mongod` + a separate Community Search `mongot` container over gRPC |

Every node gets the same cap (`BENCH_CPUS`, `BENCH_MEM`; default 4 CPU / 4 GB). Postgres runs with
`shared_buffers=1GB`, `maintenance_work_mem=1GB` (so HNSW builds stay in memory) and
`shm_size: 2g`; MongoDB runs with defaults.

## Results

All numbers below are from `results/` runs on Cohere 100k, colocated topology, 8 clients
(4 during churn), median of 3 x 10 s runs. Plots are regenerated by every run.

### Unfiltered search

| recall@10 target | pgvector QPS | MongoDB QPS | faster |
|---|---:|---:|---|
| 0.80 | 6,593 | 3,285 | pgvector 2.0x |
| 0.90 | 5,108 | 2,737 | pgvector 1.9x |
| 0.95 | 3,671 | 2,120 | pgvector 1.7x |
| 0.99 | 1,446 | 623 | pgvector 2.3x |
| exact (1.00) | 6 (13 single-client) | 236 | MongoDB 39x |

![Cohere 100k search](docs/cohere-100k-search.png)

Index build: pgvector 21 s, MongoDB 13 s. On disk: pgvector 901 MB total (391 MB HNSW index,
uncompressed heap), MongoDB 816 MB (457 MB Lucene, compressed collection).

### Filtered search

| filter matches | target | pgvector QPS | MongoDB QPS | faster | pgvector plan at that point |
|---|---|---:|---:|---|---|
| 50% | 0.90 | 3,854 | 2,357 | pgvector 1.6x | HNSW |
| 50% | 0.95 | 2,730 | 1,936 | pgvector 1.4x | HNSW |
| 10% | 0.95 | 1,302 | 1,520 | MongoDB 1.2x | HNSW (iterative scan) |
| 1% | 0.95 | 916 | 5,428 | MongoDB 5.9x | B-tree + sort |
| 0.1% | 0.95 | 10,092 | 7,075 | pgvector 1.4x | B-tree + sort |

![Cohere 100k filtered](docs/cohere-100k-filtered.png)

The Postgres planner matters as much as the index: at 1% selectivity `ef_search=10` keeps the HNSW
iterative scan (17 ms, recall 0.98), while every higher setting flips to a B-tree scan plus sort
(3.3 ms, recall 1.0). At 50% selectivity `ef_search=1000` flips to a sequential scan (11 QPS).

### Post-filtering, iterative scans and pre-filtering

pgvector applies a `WHERE` clause *after* the HNSW scan. With its default `hnsw.iterative_scan = off`
the scan produces one `ef_search`-sized candidate list, so a filter that rejects most candidates
leaves fewer than k rows. Since 0.8, `strict_order` and `relaxed_order` keep scanning the graph until
k rows pass (or `hnsw.max_scan_tuples`, default 20,000, is reached). MongoDB pre-filters: Lucene
skips non-matching documents during graph traversal and goes exact per segment when few match.

Each pgvector mode was swept separately over eight selectivities (1 client, 1,000 queries).
Recall@10 at effort 40, which is pgvector's default `ef_search`:

| filter matches | pgvector `off` (default) | pgvector `strict_order` | pgvector `relaxed_order` | MongoDB `numCandidates=40` |
|---|---|---:|---:|---:|
| none (unfiltered) | 0.96 | 0.96 | 0.96 | 0.94 |
| 50% | 0.94 | 0.94 | 0.94 | 0.96 |
| 20% | 0.75, 72% of queries < 10 rows | 0.91 | 0.94 | 0.98 |
| 10% | 0.39, 99% < 10 rows, 2% empty | 0.90 | 0.95 | 0.99 |
| 5% | 0.20, 100% < 10 rows, 13% empty | 0.91 | 0.96 | 1.00 |
| 2% | 0.08, 100% < 10 rows, 45% empty | 0.91 | 0.97 | 1.00 |
| 1% and below | 1.00 (B-tree + sort) | 1.00 (B-tree + sort) | 1.00 (B-tree + sort) | 1.00 |

![Cohere 100k filter modes](docs/cohere-100k-filter-modes.png)

- **Post-filtering does return short or empty results.** With `iterative_scan=off`, moderately
  selective filters (2-20%) return fewer than k rows for most queries, and up to 45% return
  nothing. Raising `ef_search` only partly helps: at 5% it takes `ef_search=400` to fill every
  result. Below 2% the planner switches to a B-tree scan plus exact sort and the problem
  disappears, except at `ef_search=10`, where it kept HNSW at 1% and 90% of queries came back empty.
- **Iterative scans fix the row count and cost latency.** No query in either iterative mode
  returned fewer than k rows. However, recall at a given `ef_search` is 1-2 points below unfiltered
  at 10-50% selectivity, and at 2-5% it barely responds to `ef_search` (0.96-0.97 from 10 to 200)
  until the planner switches to the exact B-tree plan. At 2-20% `strict_order` is 3-6 points worse
  than `relaxed_order`. At 2% a relaxed iterative scan takes 9.5 ms p50 against MongoDB's 1.4 ms.
- **Pre-filtering didn't cost MongoDB recall here.** At a fixed `numCandidates`, recall *rises*
  as the filter narrows (0.94 unfiltered, 0.96 at 50%, 1.00 at 5% and below), because the candidate
  budget is spent only on matching documents and small matching sets are searched exactly.
- **Equal recall evens it out at moderate filters.** Once each mode is tuned to reach recall 0.9,
  all three pgvector modes land within 16% of each other in QPS; `off` just needs a much
  higher `ef_search` to get there. MongoDB is faster from 10% down to 0.5%.

These labels are independent of the vectors (each label's share of the true nearest neighbors
matches its share of the corpus to within 0.7 points). Filters correlated with the query, such as a
tenant whose documents sit far from the query, are the hard case for both approaches and aren't
measured yet; see [Caveats](#caveats).

Reproduce: run `python benchmark.py filtered --clients 0 --labels label_50p,label_20p,label_10p,label_5p,label_2p,label_1p,label_0.5p,label_0.1p`
once per `--pg-iterative-scan` mode, then
`python -m bench.compare results/<run>... --unfiltered results/<search run> --effort 40`.

### Churn

| | pgvector | MongoDB |
|---|---|---|
| calibrated setting (recall >= 0.95) | `ef_search=40` | `numCandidates=80` |
| query QPS: no writes -> during writes | 2,779 -> 2,206-2,304 | 2,023 -> 1,329-1,653 |
| writes/s achieved (target 500), p99 | ~370, 28 ms | ~500, 8 ms |
| insert -> searchable, p50 / p95 | 1 / 1 ms | 753 / 812 ms |
| recall: baseline -> after 3 rounds | 0.962 -> 0.956 | 0.970 -> 0.975 |
| dead rows after 3 rounds | 18,291 (autovacuum hadn't run) | n/a |
| maintenance | `VACUUM` 249 s -> recall 0.965; `REINDEX CONCURRENTLY` 18.5 s | none |

![Cohere 100k churn](docs/cohere-100k-churn.png)

### Workload isolation (colocated)

| vector clients | pgvector OLTP tx/s | vs. none | MongoDB OLTP tx/s | vs. none |
|---:|---:|---:|---:|---:|
| 0 | 7,476 | | 2,347 | |
| 2 | 6,077 | -19% | 2,056 | -12% |
| 4 | 4,804 | -36% | 1,841 | -22% |
| 8 | 1,747 | -77% | 868 | -63% |

Absolute OLTP rates differ by driver overhead and default durability (WAL flush per commit vs
`w:majority` journaled writes); compare the relative columns.

![Cohere 100k contention](docs/cohere-100k-contention-colocated.png)

### Isolated topology

Postgres primary + streaming replica (vector queries on the replica) vs Community mongod 8.3.17 +
separate Community Search mongot 1.79.1. Same caps per node.

| vector clients | pgvector OLTP tx/s (on primary) | vs. none | MongoDB OLTP tx/s | vs. none |
|---:|---:|---:|---:|---:|
| 0 | 6,085 | | 2,343 | |
| 2 | 5,258 | -14% | 2,128 | -9% |
| 4 | 4,006 | -34% | 2,030 | -13% |
| 8 | 3,707 | -39% (colocated: -77%) | 1,523 | -35% (colocated: -63%) |

OLTP p99 stays under 4 ms (pgvector) and 7 ms (MongoDB) even at 8 vector clients, against ~40 ms
colocated. Two things keep the drop from being zero:

- **Postgres:** the primary does no vector work at all, so the remaining loss is the shared host
  (both Postgres nodes and up to 12 client processes on 14 cores).
- **MongoDB:** `mongod` still coordinates every `$vectorSearch` and fetches the matching documents
  itself, so search is only partly offloaded to mongot.

![Cohere 100k contention, isolated](docs/cohere-100k-contention-isolated.png)

Churn on the isolated topology:

- **Freshness:** pgvector's lag becomes the replica's replay lag, 7 ms p50 / 9 ms p95. MongoDB's
  stays at ~750 ms, so it's intrinsic to mongot's change-stream sync, not to colocation.
- **Maintenance:** `VACUUM` 234 s vs `REINDEX` 17.5 s, the same picture as colocated.
- **MongoDB query throughput** here (~700-800 QPS) reflects Community Search's per-query gRPC
  overhead; see [Caveats](#caveats).

## What the numbers mean

- **Per-query efficiency favors pgvector on this data.** One HNSW graph per table, evaluated
  in-process, beats mongod -> mongot -> Lucene at every recall level here.   MongoDB needs about twice
  as many candidates for the same recall on Cohere (`numCandidates=80` ~ `ef_search=40`), likely
  because Lucene searches one graph per segment and merges the results. On NYTimes-256 (v1 of this repo) the curves crossed near 0.92 recall and
  MongoDB won above it, so the answer depends on the data; run your own embeddings.
- **Selective filters favor MongoDB.** Lucene pre-filters inside the graph and switches to exact
  search per segment when few documents match. Postgres has to pick between an HNSW scan that
  discards non-matching rows and a B-tree + sort, and its cost model misjudges that choice at
  several points (HNSW kept at 1% where the B-tree plan is 5x faster; a sequential scan chosen at
  50% with `ef_search=1000`).
- **Exact search favors MongoDB by an order of magnitude.** Useful for small tenants, small
  filtered sets and recall audits.
- **Writes are a real trade-off.** pgvector maintains the graph synchronously: a committed row is
  searchable at once, but each write pays for a graph insert, and deleted rows linger until VACUUM,
  which on HNSW is slow (pgvector's README recommends `REINDEX` first for this reason). MongoDB
  writes are cheap and maintenance-free, but search sees them about 0.75 s later.
- **Sharing a node hurts both; isolating search fixes most of it.** Colocated, 8 vector clients
  cut OLTP by 63-77% with ~40 ms p99. With a Postgres read replica or a separate mongot the loss
  halves and OLTP p99 stays in single-digit milliseconds. A Postgres replica isolates more
  completely (the primary does no vector work), but it serves search from a copy that lags by
  milliseconds; MongoDB keeps document fetches on mongod.

## Caveats

- **One host.** Server containers and client processes share one machine (14 CPUs); each node is
  capped at 4 CPU / 4 GB, but clients and Docker's VM compete for the rest. With more clients than
  cores, "p99 under load" mostly measures queueing.
- **Atlas Local and Community Search are not Atlas.** Atlas Local bundles mongod and mongot in one
  container. The isolated topology uses Community Search 1.79.1, whose gRPC query path adds a
  fixed ~4-5 ms per query in this setup (mongot reports ~2 ms of execution; the gap persists over
  localhost and with 14 CPUs). Atlas Search Nodes run a different build; don't size Atlas from this.
- **Different storage formats.** Postgres sizes are uncompressed heap + TOAST + indexes; MongoDB's
  are compressed WiredTiger plus mongot's Lucene directory. MongoDB also fetches the full
  document (including its embedding) before projecting the payload; Postgres reads the payload from
  the heap tuple.
- **Defaults, not tuning.** Both engines run near-default configs with the same HNSW parameters.
  Quantization (pgvector `halfvec`/`bit`, MongoDB scalar/binary), partitioning and replica counts
  are out of scope for these results; the harness accepts any DSN/URI to test them.
- **Uncorrelated filters only.** VectorDBBench's labels are assigned independently of the vectors.
  Filters correlated with the query (per-tenant or per-category data that clusters in embedding
  space) can starve a pre-filtered graph walk of connected matching nodes, and push an iterative
  scan into `hnsw.max_scan_tuples`; that case needs its own labels and isn't covered yet.
- **100k docs.** At this size both indexes fit in memory. Larger sets (`--dataset cohere-1m`,
  `openai-500k`) are supported and are where memory pressure and Lucene's 5 GB segment cap start
  to matter.

## Options

`python benchmark.py --help` lists everything. The most useful:

| Flag | Default | |
|---|---|---|
| `track` | | `search`, `filtered`, `churn`, `contention`, `all`, or a comma-separated list |
| `--dataset` | `cohere-100k` | also `cohere-1m`, `openai-50k`, `openai-500k`, `hdf5:<path>`, `random` |
| `--topology` | `colocated` | `isolated` needs `COMPOSE_PROFILES=isolated` |
| `--docs`, `--queries`, `-k` | all, 1000, 10 | |
| `--payload-bytes` | 1024 | text returned with every hit |
| `--clients`, `--duration`, `--repeats` | 8, 10 s, 3 | `--clients 0` = serial only |
| `--pg-ef-search`, `--atlas-num-candidates` | `10,20,...,1000,exact` | search sweep |
| `--labels`, `--pg-filtered-ef`, `--atlas-filtered-candidates` | 50p, 10p, 1p, 0.1p | filtered sweep |
| `--pg-iterative-scan` | `relaxed_order` | `off` (pgvector's default), `strict_order`, `relaxed_order` |
| `--rounds`, `--churn`, `--mix`, `--write-rate`, `--churn-clients` | 3, 0.1, 50/25/25, 500, 4 | churn |
| `--reindex` | off | churn: also REINDEX the pgvector index |
| `--oltp-clients`, `--vector-clients` | 4, `0,2,4,8` | contention |
| `--target-recall` | 0.95 | churn/contention calibration |
| `--quick` | | small, fast preset |

## Layout

```
benchmark.py            CLI: dataset -> tracks -> results.json + report.md + plots
bench/datasets.py       VectorDBBench / hdf5 loaders, exact (filtered) ground truth, tie-aware recall
bench/engines.py        PgVector and AtlasVectorSearch: load, index, search, write, stats, maintenance, OLTP
bench/runner.py         serial measurement, settle, multi-process fleets (search / write / probe / OLTP)
bench/stats.py          Pareto frontier, equal-recall interpolation, spread across repeats
bench/report.py         markdown tables and plots from results.json
bench/compare.py        overlays several filtered runs (e.g. one per iterative_scan mode)
bench/tracks/           search, filtered, churn, contention
docker/isolated/        mongod / mongot config, replica bootstrap
tests/                  unit tests for recall, ground truth, interpolation, churn bookkeeping, settle
```
