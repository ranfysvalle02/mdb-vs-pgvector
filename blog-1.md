# pgvector vs Atlas Vector Search: same algorithm, different machines

*Both run HNSW. One runs it inside a relational database's transaction, the other in a Lucene-based
search process next to the database. Almost every difference you'll see in production follows from
that one design choice.*

---

## TL;DR

- **pgvector** is an index type inside PostgreSQL. The HNSW graph lives in Postgres pages, is updated
  synchronously inside your transaction, and is queried with `ORDER BY embedding <=> $1 LIMIT k`.
  Filters are ordinary `WHERE` clauses, and the query planner decides how to combine them with the
  vector index.
- **Atlas Vector Search** is a `$vectorSearch` stage in MongoDB's aggregation pipeline, served by
  `mongot`, a separate Lucene-based process that keeps its own index in sync with the database through
  a change stream. Filters are evaluated inside Lucene *before and during* the graph walk.
- From that one split come the trade-offs:
  pgvector gets transactional freshness and very efficient unfiltered search;
  MongoDB gets pre-filtering with an exact-search fallback, cheap writes and no vacuum.
  In this repository's benchmark, pgvector served 1.7-2.3x more unfiltered queries per second at
  equal recall, and MongoDB was 5.9x faster at a 1% filter, 39x faster at exact search under load,
  and needed no maintenance after heavy churn.

The numbers are digested in [blog-2.md](blog-2.md); this post is about *why* they come out that way.

## The common ground: HNSW

Both engines use HNSW (Hierarchical Navigable Small World), a layered proximity graph. Each vector is
a node connected to its approximate nearest neighbors. A search enters at the sparse top layer, greedily
moves toward the query, drops down a layer, and repeats until it reaches the dense bottom layer, where it
explores a candidate list and returns the best k.

Two parameters shape the graph and one shapes each query:

| | pgvector | Atlas Vector Search |
|---|---|---|
| links per node | `m` (default 16) | `hnswOptions.maxEdges` (default 16) |
| build-time candidate list | `ef_construction` (default 64) | `hnswOptions.numEdgeCandidates` (default 100) |
| query-time candidate list | `SET hnsw.ef_search` (default 40) | `numCandidates` in each query |
| exact (brute force) search | drop the index from the plan | `exact: true` |

The benchmark builds both with `m=16, ef_construction=100` so the graphs are as alike as the engines
allow. Same algorithm, same parameters. The differences come from where the graph lives.

## pgvector: an index access method inside Postgres

### Defining and querying

```sql
CREATE EXTENSION vector;
CREATE TABLE items (id bigint PRIMARY KEY, label text, payload text, embedding vector(768));

CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100);
CREATE INDEX ON items (label);

SET hnsw.ef_search = 40;
SELECT id, payload FROM items ORDER BY embedding <=> $1 LIMIT 10;
```

That's the whole API. Vector search is just an `ORDER BY` on a distance operator, and the HNSW index is
one more access method the planner can choose, next to B-trees and sequential scans.

### What that buys you

- **Transactional freshness.** The graph is updated inside the writing transaction. When the `INSERT`
  commits, the row is searchable. The benchmark measured about 1 ms from commit to first appearance in
  search results.
- **Everything is one database.** Joins, foreign keys, row-level security, backups, point-in-time
  recovery and streaming replication all cover the vectors for free. A read replica is a full copy of
  the index, which is the natural way to move search load off the primary.
- **Efficient unfiltered search.** One graph per index, walked in-process over shared buffers, with no
  network hop between the query and the index. On the benchmark's Cohere embeddings this was the most
  efficient path per query at every recall level.

### What it costs

- **Every write pays for a graph insert.** And under MVCC an `UPDATE` writes a new row version, which
  means a new graph node. In the churn track, pgvector applied about 370 writes per second (target
  500) at a 28 ms p99, while MongoDB applied the full 500 at 8 ms.
- **Deletes become dead tuples.** The old graph nodes stay until `VACUUM` removes them *and repairs
  their neighbors' links*, which is expensive on HNSW. pgvector's own README suggests reindexing first
  to speed vacuum up. In the benchmark, `VACUUM` took 249 s after 18k dead rows, against 18.5 s for
  `REINDEX INDEX CONCURRENTLY`. Autovacuum hadn't run on its own by then.
- **Filtering is post-filtering.** The HNSW scan produces candidates in distance order, and the
  `WHERE` clause is applied afterwards. That's the subject of the next section.

### Filters and the planner

With a filter, Postgres has three plans to choose from:

1. **HNSW scan, then filter.** Walk the graph, discard rows that fail the `WHERE`.
2. **B-tree on the filter column, then exact sort.** Fetch every matching row and compute every distance.
3. **Sequential scan, then sort.** Read everything.

Its cost model picks one per query. Plan 1 has a well-known failure mode: with the default
`hnsw.iterative_scan = off`, the scan produces a single `ef_search`-sized candidate list (40 rows by
default). If the filter rejects 38 of them, you get 2 rows back, not 10.

pgvector 0.8 added **iterative index scans** to fix that:

```sql
SET hnsw.iterative_scan = relaxed_order;   -- or strict_order
SET hnsw.max_scan_tuples = 20000;          -- the default cap on how far the scan may go
```

With iterative scans on, the scan keeps walking the graph until k rows pass the filter or it hits
`max_scan_tuples`. `relaxed_order` may return rows slightly out of order, so wrap the query and sort
again:

```sql
WITH r AS MATERIALIZED (
  SELECT id, payload, embedding <=> $1 AS d FROM items WHERE label = $2 ORDER BY d LIMIT 10
) SELECT id, payload FROM r ORDER BY d + 0;
```

What the benchmark found:

- **The default really does return short results.** With `iterative_scan=off` and a filter matching
  2-20% of the corpus, 72-100% of queries returned fewer than 10 rows, up to 45% returned none, and
  recall was 0.08-0.75.
- **Iterative scans fix the row count, not the cost.** No short results, recall 0.94-0.97 with
  `relaxed_order`, but at a 2% filter it took 9.5 ms p50 against MongoDB's 1.4 ms.
- **The planner is a bigger variable than the index.** At a 1% filter, `ef_search=10` kept the HNSW
  plan (17 ms, recall 0.98), while every higher setting switched to the B-tree plan (3.3 ms, recall
  1.00). At 50%, `ef_search=1000` switched to a sequential scan and throughput fell to 11 QPS.

Other options pgvector documents for filters are partial indexes (one HNSW index per common filter
value) and partitioning. Both work well when the filter values are few and known ahead of time.

## Atlas Vector Search: a search process beside the database

### Defining and querying

```javascript
db.items.createSearchIndex({
  name: "vector_index",
  type: "vectorSearch",
  definition: { fields: [
    { type: "vector", path: "embedding", numDimensions: 768, similarity: "cosine",
      hnswOptions: { maxEdges: 16, numEdgeCandidates: 100 } },
    { type: "filter", path: "label" }
  ]}
});

db.items.aggregate([
  { $vectorSearch: {
      index: "vector_index", path: "embedding", queryVector: q,
      numCandidates: 80, limit: 10,
      filter: { label: "label_1p" }          // optional; fields must be declared as "filter"
  } },
  { $project: { _id: 1, payload: 1 } }
]);
```

### How a query flows

1. `mongod` receives the aggregation and forwards the `$vectorSearch` stage to `mongot`.
2. `mongot` runs the search in Lucene, segment by segment, and returns document ids and scores.
3. `mongod` fetches those documents and runs the rest of the pipeline (`$project`, `$lookup`,
   `$group`, whatever you add).

`mongot` keeps its Lucene index in sync by tailing a **change stream** from the database. In Atlas it
runs on the database nodes by default, or on dedicated **Search Nodes** so search can scale and fail
independently.

### What that buys you

- **Pre-filtering with an exact fallback.** Filters run in Lucene's inverted index first, producing
  the set of eligible documents for each segment. If that set is small, Lucene skips the graph and
  scores every eligible document exactly. Otherwise it walks the graph collecting only eligible
  documents, and switches to exact scoring if the walk gets more expensive than that would be.
  [blog-lucene.md](blog-lucene.md) walks through the machinery. In the benchmark, recall at a fixed
  `numCandidates` *rose* as filters narrowed (0.94 unfiltered, 1.00 at 5% and below), and a 1% filter
  ran 5.9x faster than pgvector.
- **Region-agnostic filters.** When the filtered documents form a neighborhood and the query sits far
  from it, post-filtering looks in the wrong place. MongoDB held recall at 0.98-1.00 in that case,
  where pgvector's default fell to 0.01-0.12 and iterative scans stalled at 0.67-0.86.
- **Cheap writes, no vacuum.** The write path is ordinary `mongod` storage; the index is updated later
  by `mongot`. Lucene segments are immutable, so deletes are bitmap flags and background merges rebuild
  graphs from live documents. After 30% of the corpus churned, recall was flat at about 0.97 with no
  maintenance step.
- **Fast exact search.** `exact: true` scored the full 100k corpus at 236 QPS under 8 clients, against
  6 QPS for a Postgres sequential scan. That makes exact search practical for small tenants, small
  filtered sets and recall audits.
- **Search can live on separate hardware.** Search Nodes take the graph walk off the database nodes
  without creating a second copy of your documents.

### What it costs

- **Eventual consistency.** A committed write is searchable once `mongot` has seen it on the change
  stream and Lucene has opened a segment containing it: about 750 ms in the benchmark, on both
  topologies. You can't read your own write through `$vectorSearch` immediately.
- **More hops per query.** `mongod` to `mongot` to Lucene and back, then a document fetch. On the
  benchmark's unfiltered workload, MongoDB needed roughly twice the candidates for the same recall
  and delivered about half the throughput.
- **Partial offload.** Even with a separate `mongot`, `mongod` coordinates every query and fetches the
  result documents. At 8 vector clients, a separate `mongot` cut MongoDB's OLTP loss from 63% to 35%;
  a Postgres read replica cut Postgres's from 77% to 39% and left the primary with no vector work at all.
- **Filters must be declared.** A field must be in the index definition as `type: "filter"` to use it
  in `$vectorSearch.filter`, and the filter language is a subset of MQL.

## Side by side

| | pgvector | Atlas Vector Search |
|---|---|---|
| where the index lives | Postgres pages, shared buffers, WAL | Lucene segments in `mongot` |
| index updated | synchronously, in your transaction | asynchronously, via change stream |
| write to searchable | ~1 ms (replica: replay lag, 7-9 ms) | ~750 ms |
| filtering | post-filter, iterative scan, or B-tree + exact sort (planner decides) | pre-filter in Lucene, exact per segment when few match |
| deletes | dead tuples until `VACUUM` repairs the graph | delete bitmap, reclaimed by segment merges |
| maintenance | `VACUUM` / `REINDEX` | none |
| exact search | sequential scan | `exact: true` over Lucene's stored vectors |
| isolating search | streaming read replica (full copy) | Search Nodes (index only; `mongod` still fetches docs) |
| query language | SQL, joins with anything | aggregation pipeline, `$lookup` with anything |
| compression | `halfvec`, `bit`, binary quantization via expression indexes | scalar and binary quantization in the index definition |

## Choosing

Neither engine wins outright. The question is which costs your workload can absorb.

**pgvector fits well when:**

- most queries are unfiltered, or filtered on broad criteria (tens of percent of the corpus)
- read-your-own-writes matters: a user uploads a document and searches for it immediately
- the data already lives in Postgres and you want joins, transactions and one backup story
- write volume is moderate, or you can schedule `REINDEX` after heavy churn

**Atlas Vector Search fits well when:**

- filters are selective: per tenant, per user, per category, especially below ~10% of the corpus
- filtered documents cluster together and queries might come from anywhere
- writes are heavy and continuous, and nobody wants to own a vacuum schedule
- sub-second staleness is acceptable
- you want search on its own hardware without maintaining a second copy of the data

**Either way:**

- Compare at **equal recall**, not equal settings. `ef_search=40` and `numCandidates=40` are not the same
  amount of work or quality.
- Test **your own embeddings and filters**. In v1 of this benchmark, on NYTimes-256 embeddings, the
  unfiltered curves crossed near recall 0.92 and MongoDB led above it.
- If you're on pgvector with filters, turn on `hnsw.iterative_scan` and check `EXPLAIN` at the
  `ef_search` you actually use.
- **Isolate search from OLTP** once vector load is significant. Colocated, 8 vector clients cut OLTP
  throughput by 63-77% on both engines.

## A note on what was measured

The benchmark ran PostgreSQL 17.12 + pgvector 0.8.7 against MongoDB 8.3.17, using Atlas Local
(`mongod` and `mongot` in one container) and Community Search 1.79.1 (a separate `mongot`), on one
machine with 4 CPU / 4 GB per node. That is not Atlas: Search Nodes run a different build, and the
Community gRPC path added a fixed ~4-5 ms per query in this setup. Treat the ratios and curve shapes as
the result, not the absolute numbers, and see the [README](README.md#caveats) for the full caveats.
