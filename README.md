# mdb-vs-pgvector

A benchmark of **pgvector (HNSW)** vs. **MongoDB Atlas Vector Search** that compares the two at
*equal recall*, on equal hardware.

## Why "equal recall" matters

Every approximate-nearest-neighbor (ANN) index trades accuracy for speed through a search-effort
knob: `hnsw.ef_search` in pgvector, `numCandidates` in Atlas. The same number does **not** mean the
same amount of work in the two engines, so setting both to 100 and comparing QPS compares a fast,
inaccurate search against a slower, accurate one.

The first version of this repo did exactly that and reported pgvector at 2x Atlas's QPS, with a
Recall@10 of 0.39 vs. 0.81. pgvector was mostly faster because it was returning the wrong
neighbors. This version sweeps both knobs and reports the fastest setting that reaches each recall
target.

## Quick start

```bash
docker compose up -d --wait          # Postgres 17 + pgvector, MongoDB Atlas Local
pip install -r requirements.txt

python benchmark.py --quick          # ~1.5 min smoke run (20k docs)
python benchmark.py --plot           # default: 100k clustered docs, ~6 min
```

Real embeddings from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks#data-sets)
(any `*-angular.hdf5` file):

```bash
mkdir -p data
curl -Lo data/nytimes-256-angular.hdf5 http://ann-benchmarks.com/nytimes-256-angular.hdf5   # 301 MB
python benchmark.py --dataset hdf5 --hdf5-path data/nytimes-256-angular.hdf5 --docs 290000 --plot  # ~15-20 min
```

Progress prints live (`[3/9] ef_search=40 ...`). Each run writes `results/<timestamp>-<dataset>-<docs>.json`
and, with `--plot`, a recall-vs-QPS chart next to it.

## Method

| Step | What happens |
|---|---|
| Dataset | `clustered` (default): synthetic, with neighbor similarities shaped like sentence embeddings. `random`: uniform on the sphere, the worst case for any ANN index. `hdf5`: real ann-benchmarks data. All vectors are unit-normalized; similarity is cosine. |
| Ground truth | Exact top-k computed in NumPy. Recall counts a result as correct if its similarity is at least the k-th true neighbor's, so tied duplicates aren't penalized (same rule as ann-benchmarks). |
| Index | Both engines build HNSW with the same `m` / `maxEdges` (16) and `ef_construction` / `numEdgeCandidates` (100, Atlas's minimum). |
| Ingest | pgvector: binary `COPY`. Atlas: `insert_many` with BSON float32 binary vectors. |
| Warm-up | One pass over all queries, then repeated passes until results and throughput are stable for 15 s. Atlas keeps merging index segments after it reports "queryable". Skipping this made it look up to 3x slower at low `numCandidates`. |
| Latency + recall | One client, one query at a time, at every sweep setting. |
| Throughput | `--clients` separate processes (default 8, one connection each) running queries for `--duration` seconds (default 10). Processes, not threads, so the Python driver and GIL don't become the bottleneck. |
| Summary | For each recall target (0.80 / 0.90 / 0.95 / 0.99): the highest-throughput setting of each engine that reaches it. |

`docker-compose.yml` gives each container the same budget (4 CPUs, 4 GB; override with `BENCH_CPUS` /
`BENCH_MEM`) and tunes Postgres so HNSW builds stay in memory (`maintenance_work_mem`, `shm_size`).

## Results (one machine, Dec 2026)

Apple Silicon Mac, Docker Desktop, 4 CPUs / 4 GB per container, PostgreSQL 17.12 + pgvector 0.8.7,
MongoDB 8.3.11 (`mongodb-atlas-local`). QPS is with 8 concurrent clients. These are single runs;
treat differences under about 20% as noise.

**NYTimes, 256-d, 289,761 docs (real data, hard):**

| Recall target | pgvector | Atlas | Faster |
|---|---|---|---|
| ≥ 0.80 | 3,237 QPS (`ef_search=40`) | 1,824 QPS (`numCandidates=80`) | pgvector 1.8x |
| ≥ 0.90 | 1,190 QPS (`ef_search=160`) | 849 QPS (`numCandidates=320`) | pgvector 1.4x |
| ≥ 0.95 | 334 QPS (`ef_search=640`) | 527 QPS (`numCandidates=640`) | Atlas 1.6x |
| ≥ 0.99 | 40 QPS (exact scan) | 268 QPS (exact) | Atlas 6.7x |
| Index build | 51–113 s (varied between runs) | 38 s | |

![NYTimes recall vs QPS](docs/nytimes-256.png)

**Clustered synthetic, 384-d, 100,000 docs:**

| Recall target | pgvector | Atlas | Faster |
|---|---|---|---|
| ≥ 0.90 | 11,170 QPS (`ef_search=20`) | 3,588 QPS (`numCandidates=10`) | pgvector 3.1x |
| ≥ 0.95 | 8,914 QPS (`ef_search=40`) | 2,986 QPS (`numCandidates=20`) | pgvector 3.0x |
| ≥ 0.99 | 3,150 QPS (`ef_search=160`) | 2,525 QPS (`numCandidates=40`) | pgvector 1.25x |

**Takeaway:** pgvector has lower per-query overhead and wins clearly at moderate recall. Atlas
reaches high recall with fewer candidates and wins at ≥ 0.95 on hard data. Its exact
(brute-force) search is also 4–7x faster than a Postgres sequential scan.

## Caveats

- **Atlas Local is not production Atlas.** `mongod` and `mongot` (the Lucene search process) share one
  container here and talk over a local hop on every query. Production Atlas can run `mongot` on
  dedicated Search Nodes. Use these numbers to compare the engines, not to size a cluster.
- **`$vectorSearch` fetches documents.** After the index lookup, `mongod` loads each matching
  document (including its embedding) before `$project`. pgvector returns only `id`.
- **Atlas `hnswOptions` can't be confirmed.** Atlas Local validates `maxEdges` / `numEdgeCandidates`
  (it rejects out-of-range values) but doesn't echo them back in the index definition.
- **More clients than cores.** 8 clients on 4 CPUs measures saturated throughput, so the "p99
  loaded" column mostly reflects queueing.
- **Not measured:** metadata filters, writes during queries, memory and disk footprint, multiple
  runs with error bars.

## Options

`python benchmark.py --help` lists everything. The most useful:

| Flag | Default | |
|---|---|---|
| `--dataset {clustered,random,hdf5}` | `clustered` | `--hdf5-path` for hdf5 |
| `--docs`, `--queries`, `--dims` | 100000, 1000, 384 | `--dims` ignored for hdf5 |
| `--pg-ef-search`, `--atlas-num-candidates` | `10,20,…,1000,exact` | comma-separated sweep |
| `--clients`, `--duration` | 8, 10 s | `--clients 0` skips the throughput phase |
| `--m`, `--ef-construction` | 16, 100 | applied to both engines |
| `--engines` | `pgvector,atlas` | run just one |
| `--quick` | | small, fast preset |

## Layout

```
benchmark.py         CLI: dataset -> ingest -> index -> warm/settle -> sweep -> report
bench/datasets.py    synthetic + hdf5 loaders, exact ground truth, tie-aware recall
bench/engines.py     PgVector and AtlasVectorSearch (load / build_index / searcher)
bench/runner.py      serial measurement, settle check, multi-process load generator
bench/report.py      tables, recall-matched summary, JSON, plot
```
