# mongot without mongod

*Can I interest you in some post-filtering, streaming vector search? A reader pointed me at
[nomongo-t](https://github.com/beardsandbeers/nomongo-t) and asked whether it belonged in this
benchmark. It did, for a reason I didn't expect.*

---

## The question

The [pgvector vs MongoDB benchmark](README.md) in this repo is deliberately two-horse: PostgreSQL
with pgvector against MongoDB Vector Search, on real embeddings, measured where production decisions
actually get made. So when someone sends you a third engine, the honest first question is not "how do
I add it" but "does it belong, or am I benchmarking it somewhere else?"

nomongo-t is an unofficial, standalone fork of MongoDB's `mongot` - the Lucene-based search process
that normally sits *beside* `mongod` - with the `mongod` taken away. It speaks gRPC, you push BSON
documents straight into it, and it serves full-text and vector search over Lucene directly. No
database, no replica set, no change stream. Just the search engine.

Two things made it belong here rather than in a separate writeup.

## Reason one: it isolates a cost the main benchmark can only estimate

MongoDB Vector Search is two processes. `mongod` receives the `$vectorSearch`, hands the vector work
to `mongot`, gets back a list of document ids and scores, and then fetches those documents from its
own collection to return them. The benchmark's headline numbers already pay for that round trip, and
one of its recurring themes is "more hops per query" - but it can't cleanly say how much the hop
costs, because it can't run `mongot` without `mongod`.

nomongo-t can. It is the same Lucene engine reached directly, so pointing it at the identical corpus,
the identical HNSW parameters, and the identical filtered queries turns the hop into a subtraction.

The answer, on a filtered far-region sweep over the full 100k corpus: at equal recall, the direct
engine served **2-3 times** the queries per second. At a 5% filter and search effort 160, MongoDB did
284 QPS and nomongo-t did 935; at 2%, 625 against 1,345; recall identical to the fourth decimal,
because it is the same graph. (On a 20k subset the same gap was only ~1.3x - the coordinator's fixed
per-query cost is a bigger share of a slower query as the corpus grows.) That gap - a coordinator
parsing the request, dispatching it, and re-fetching the matching documents - is the per-query price
of the architecture, and now it has a number. (With the usual caveat: Atlas Search Nodes are a
different build. This sizes the hop, not Atlas.)

## Reason two: it has a filtering strategy the other two don't

The main benchmark pits two ways of filtering a vector search against each other.
[pgvector post-filters](README.md#post-filtering-iterative-scans-and-pre-filtering): it runs the HNSW
scan and applies the `WHERE` clause afterward, optionally iterating the scan until enough rows pass.
[Lucene pre-filters](blog-lucene.md#the-same-scaling-laws-applied-to-vectors): it evaluates the
filter first and walks the graph visiting only matching documents, falling back to an exact per-segment
scan when few match. The sharpest result in the whole benchmark is what happens when the matching
documents are a *cluster the query sits outside of*: pgvector's one-shot post-filter looks where the
query is, the matches are elsewhere, and recall falls to 0.01-0.12. Lucene's pre-filter stays at
0.98-1.00.

nomongo-t adds a third option: a **resumable** filtered walk. Instead of one bounded pass, it opens a
cursor over the pinned Lucene reader and keeps the walk's state - frontier, visited set, per-segment
queues - alive across `getMore` pages. When a segment's frontier runs dry it *reseeds* from the next
unvisited vector, so draining the cursor eventually covers even the disconnected islands a bounded
walk never reaches. It is the vector-search analogue of pgvector's relaxed iterative scan, but it
resumes the same graph rather than restarting it.

So: a clean ablation *and* a genuinely new strategy. It belonged.

## What actually happened

I expected the streaming walk to be the story. It wasn't - and the reason it wasn't is the
interesting part.

nomongo-t's automatic mode (`stream: "auto"`) decides per Lucene segment whether to use the streaming
walk or classic ANN. On the benchmark's filters it chose classic every single time, and matched
classic recall exactly: 0.960, 0.996, 1.000 across the same far-region points where it could have
streamed. Streaming neither helped nor hurt.

You only see what streaming costs if you take the router's choice away. Force the finite streaming
pool (`stream: true, limit: k`), which skips the exact fallback, and recall on those same far filters
collapses into the **0.03-0.86** range - never climbing past 0.86 even at search effort 160 - the
exact pathology pgvector's non-exact scan shows, for the exact same reason: the walk explores outward
from the query, exhausts its candidate budget before it reaches the far cluster, and has no safety net
to catch it.

That is the finding. The safety nets that keep recall high - classic's exact fallback, `auto`'s
per-segment fallback - cost nothing to fire *when the filter is cheap to materialize*, and at 20k to
100k documents the filter is always cheap: building the set of matching documents takes under a
millisecond. nomongo-t's streaming design is explicit that its target is the opposite regime - a
single ~5 GB segment where preparing the pre-filter *alone* takes
[more than 500 ms](https://github.com/beardsandbeers/nomongo-t/blob/main/docs/streaming-filtered-hnsw-design.md) -
and in that regime resuming a walk instead of re-materializing a giant bitmap is the whole point.
This benchmark runs three orders of magnitude below that. The router knew it, stayed on classic, and
the streaming feature correctly did nothing.

## The honest conclusion

Adding nomongo-t strengthened the filtered thesis without changing the headline. It confirmed that
MongoDB's filtered recall comes from Lucene and not from `mongod`, priced the `mongod` hop at 2-3x
throughput (and climbing with corpus size), and located exactly where a resumable filtered walk earns
its keep - which is not here. "Streaming vector search" is a real third strategy, and the most useful thing a 100k-document
benchmark can say about it is *at this scale, don't* - and show you the recall cliff you'd walk off if
you forced it.

It is opt-in behind `--engines` and never touches the two-engine default. The numbers, the plot and
the reproduce commands are in the
[streaming filtered section](README.md#a-third-filtering-strategy-streaming-filtered-search-optional)
of the README; the Lucene mechanics are in
[the scaling-laws post](blog-lucene.md#making-the-filtered-walk-resumable).
