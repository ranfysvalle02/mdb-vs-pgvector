# Exploring the scaling laws of Lucene

*Why search engines are unreasonably fast at filtering, why they choke on a million fields, and what
that same machinery means for vector search.*

---

## Overhead is the whole story

In a recent discussion, a colleague raised a very interesting point. Some databases
and engines handle multi-tenancy by deploying tons of small containers rather than centralizing and
sharing compute and memory. Shared multi-tenant instances are common, and we all know the problems
they bring, the noisy neighbor first among them.

At the same time, serverless offerings share compute across tenants at every level. Sometimes it's
low level: the same storage layer, or the same fleet of hosts running isolated pods. Sometimes it's
higher: one database runtime serving many tenants through isolated namespaces. With databases, the
latter has always been the rule. Remember buying webspace that came with PHP and a MySQL database?
You got *a database* (I hate the polysemous term), but really you got a namespace on a shared server,
permissioned to your user. Why is that?

It isn't operational complexity, not anymore. With containers and automation, the difference between
creating a namespace and starting a container is small. If anything, enforcing resource limits on a
Kubernetes pod is easier than enforcing them on a shared database namespace.

Historically, the reason was resource efficiency. Every runtime carries a fixed amount of overhead.
That's why we use containers instead of full virtual machines: a dozen Alpine pods use far less
memory, disk and CPU than a dozen full operating systems.

Programmers in high-level languages know this kind of overhead well. Napkin math says a million
10-character strings at 2 bytes per character is 2 x 10<sup>7</sup> bytes, about 19 MB of raw data.
Allocate one block of memory, keep a pointer to each string, and you're at roughly 20 MB.

Now do the same in a language that manages objects for you. On a classic JVM layout each string costs:

- 20 bytes of text (2 bytes x 10 characters), plus the char array's own header
- a 12-byte object header
- a 4-byte cached hash
- 12 bytes of fields (value reference, offset, count)

Each 20-byte string carries about 28 bytes of overhead whose only job is to manage it and provide
conveniences like hashing. Put a million of them in an `ArrayList<String>`, which adds a reference
per element, and you are north of 70 MB. That's more than three times the data.

That notion propagates through the whole stack, from storage formats to high-level application
structures. Keep it in mind; it comes back at the end.

## The problem statement: polymorphism

Does this still matter for databases today? Should we build them differently?

Go back to the conversation that started this: a very common situation, and one MongoDB was
literally built for. Polymorphism.

I doubt there's a DBA or developer who hasn't met some sort of `payload` or `data` column. Relational
databases used to stuff a blob in there, or build an entity-attribute-value (EAV) schema. Tell me
about the worst one you've seen:

![An entity-attribute-value schema: one table per value type, joined back to entities and attributes](docs/lucene/eav-schema.png)

Luckily, most relational databases now have some form of JSON column, so it's not as awful as it was:

![A table with a JSON metadata column](docs/lucene/json-column.png)

This pattern is everywhere in multi-tenant applications. MongoDB was built on it: JSON as the
standard for data exchange, and the recognition that massive multi-tenant systems store data whose
shape can't be anticipated, but which you still want to query rather than just store. Years before
PostgreSQL shipped JSONB (9.4, 2014), MongoDB 1.0 let you insert this document:

```json
{
  "id": "abcdef",
  "entity": "person",
  "attributes": {
    "name": "<family name>",
    "givenName": "<given name>",
    "email": "user@example.com",
    "phone": "+10000000000",
    "address": {
      "street": "1 Example St",
      "city": "Anytown",
      "state": "CA",
      "zip": "12345"
    }
  }
}
```

and query it with:

```json
{ "entity": "person", "attributes.address.city": "Anytown" }
```

Storing that is easy. Querying it quickly, on whatever attribute a tenant happens to invent, is
the hard part.

## Make it work, make it right, make it fast

Making it right is a challenge at times, but most databases do a decent job. "Make it fast" is the
hard part. Or rather, it's a trade-off.

In information retrieval there are only two ways to make something fast: brute force and indexing.

**Brute force** means that, unable to narrow the search space, you inspect every item to see if it
matches. MongoDB calls this a collection scan; relational databases call it a full table scan. The
way to get millisecond latency from brute force is massive parallelism. That was the core idea behind
Hadoop: store chunks on HDFS and split the scanning across a squillion workers. Given a billion CPU
cores and infinite IOPS, you could inspect a billion records in parallel and answer in milliseconds.
We can all see why that isn't *commercially* feasible.

**Indexing** narrows the data down instead. Without getting into how B-trees, LSM trees or hash
indexes work, the point of an index is to locate values quickly. But an index is an extra data
structure, sometimes several, that has to be built and stored. Usually you also want it in memory:
even on modern NVMe, an index living on disk adds latency many workloads can't accept.

Here's a real example, a `bookings` collection:

![Atlas collection list: bookings has 3.6K documents, 123 B average size, 3 indexes totaling 507 KB](docs/lucene/atlas-collections.png)

![Storage size tooltip: 196.61 KB allocated, 440.50 KB uncompressed data](docs/lucene/atlas-storage-tooltip.png)

A booking looks like this:

```json
{
  "_id": { "$oid": "68fb84256720cd22b74e37b6" },
  "location": "US",
  "booking_number": 1,
  "booking_cost": 99,
  "user_id": "user_16b87ae2-b0e0-11f0-8005-0242ac110005",
  "listing_id": "24615811",
  "checkin_date": { "$date": "2025-10-24T13:50:29.545Z" },
  "checkout_date": { "$date": "2025-10-25T13:50:29.545Z" },
  "ts": { "$date": "2025-10-24T13:50:29.545Z" }
}
```

It has three indexes:

![Index sizes: _id 188.4 KB, location_1__id_1 180.2 KB, ts_1_location_1 139.3 KB](docs/lucene/atlas-index-sizes.png)

So for an average of 123 bytes of document, which doesn't need to be in memory unless we're working
on it, we store about 141 bytes of index that *does* need to be in memory for efficient lookups.

That seems unintuitive, but indexes can and do exceed the size of the raw data, and the problem gets
worse because parts of them must stay resident. It isn't unusual with Splunk or Elasticsearch either
(see [Splunk's storage estimates](https://help.splunk.com/en/splunk-enterprise/get-started/deployment-capacity-manual/10.0/hardware-capacity-planning/estimate-your-storage-requirements)).
Every index duplicates data structures. "Make it fast" sometimes works against "make it work".

## Make it fast, but still work?

Back to arbitrary, tenant-defined attributes. Leave deeply nested objects aside and focus on the
simple case first.

Traditional indexing has two main limitations here:

1. **Database indexes are transactional.** We expect every index to be perfectly consistent with
   every row or document, so a read after a write is always accurate. That means every index slows
   down *writes*.
2. **Intersecting B-tree or GIN indexes is slow,** often an order of magnitude slower than one
   composite index that answers the query in a single traversal. Each index has to be scanned for
   its full list of pointers, then a bitmap is built and merged.

Index every attribute a tenant might query and a multi-tenant system ingesting thousands of writes
per second grinds to a halt. And if we didn't care about wasting resources, we'd just use Hadoop.

## How is Lucene so unreasonably fast?

When architects hit "many fields, arbitrary query logic", the answer always seems to be: use a
search engine. But why? What lets them answer complex boolean combinations of many fields in one- or
two-digit milliseconds? Let's take Apache Lucene apart.

You'll get different answers from different people. My take is that there are three reasons Lucene
is great at multi-field filtering:

- highly compressed data structures
- a sorted storage layout
- parallelizable search

### Segments: many small indexes instead of one big one

A Lucene index is a set of immutable **segments**. Think of each segment as a mini index. There is no
such thing as an in-place update or delete: an update writes the new version into a new segment and
marks the old one deleted, and a delete just flags the document in a per-segment bitmap. Lucene
merges segments in the background, reclaiming deleted documents as it goes. New segments are built
in memory, flushed to disk when a RAM or document-count threshold is hit, and then opened for search.

So there is no single data structure spanning all segments. Searching for "gobbledygook" means
searching every segment and merging the results, and that work can run in parallel.

By default, Lucene's merge policy caps merged segments at 5 GB. It's a sane setting: segments stay
fast to search while merges stay reasonably fast too. All the big structures are immutable and
sorted, by value or by document id, so merging huge segments would be painful, and merging happens
constantly. Even with no updates or deletes, inserts only live in memory *up to a point*, so small
segments get written first and slowly merged in the background.

Now the napkin math. Say a search takes 5 ms per segment. With 10 cores you can search 50 GB (10
segments) in 5 ms; with 100 cores, 500 GB in the same 5 ms. That's a slight exaggeration: merging
results from 100 segments costs something, since each slice returns its own top hits (in practice
Lucene keeps a priority queue of the best ones rather than sorting everything). It's also only true
when the searcher is given an executor; by default Lucene walks segments one after another. Still,
it's a very good way to scale out huge indexes, even across machines. We're doing the Hadoop
map-reduce thing after all, just over pre-sorted, compressed data.

Parallelism aside, even a single segment is incredibly fast at intersections, because several data
structures with deliberately optimized layouts let it take shortcuts. That's where the real magic is.

## Lucene internals: what's the magic?

Different field types behave a little differently, so let's start with the most common one: keywords.
Analyzed text isn't much different; values are chunked up and normalized before each **term** (the
combination of field and value) is indexed.

Lucene builds three important structures per field, per segment. Each is immutable once flushed and
organized for fast lookups, with deliberate trade-offs between size and traversal speed. (Documents
that haven't been flushed yet live in simpler transient in-memory structures, like hash tables.)

### The terms dictionary: a BlockTree

The **terms dictionary** lists every term in a field, with some statistics and a pointer into the
postings list. It's a **BlockTree**: a hierarchical, sorted structure that groups the field's terms by
shared prefix. Take this handful of terms:

```
app  apple  apricot  banana  band  bandana  bandwidth  can  candle  candy
```

Each leaf block holds entries. An entry can be a full record with term statistics (how many documents
contain the term, total occurrences) and pointers into other files: postings, positions,
payloads and offsets. Here's [an example](https://mermaid.live/edit#pako:eNpdU01vozAQ_StoDu2FROUzwGEv22P3sr1tqSpjuwlSYiOv0ZaN8t87HjsuqRDw3vOb8cyAz8C1kNDB3rDpkDz97lWvksRobV96uL_v4dVx5giLbCI6Xfng6BAZmQf2xZUX1FXhjvPIyM-D3yn2jU1uC3wGDylH6bWjXKlm5FRqQKscuCFeuORBjEEqvCputGgW393_RmEPYY3wahdO3eEzRiAWVKoHN_oS5CVmcJNONpsfCUvukgFv7nXmxcnPmwgNAR1hGAH5tilmINvAwkuF6YdgPwaKco1EsBZ9dxTIKYwz_4lCDqydvL61CJdeQQonaU5sFPgznV1QD_YgT9h_h1DIdzYf8fP06oJWNlv9vCgOnTWzTGGeBLPycWT4G56ge2fHv6hOTEF3hg_osjLf1nlTVbu6zbMiq_IUFpR32TZvq12DICuKvCwvKfzXGlM8bOu2LOqi3JVNWTVNjRFGz_vDOvsfsvoS9saV7rGRSkjzU8_K4iZtW6cgxWi1-eUPC52ZyydLRwSV)
of a BlockTree built for those terms:

![A BlockTree grouping terms under the prefixes a/ap, b/ba/ban and c/ca](docs/lucene/blocktree.png)

The actual shape depends on a few parameters that set the minimum and maximum size of each block.
The structure serves two purposes:

1. a reasonably efficient greedy search for a term, following prefix branches
2. storage for each term's pointers and statistics

Because terms are sorted before they're written, terms that share a prefix sit next to each other on
disk. Paging in one block is very likely to bring in enough of the tree to resolve a term in a single
disk read.

### FSTs: finite state transducers

The BlockTree's prefix hierarchy helps, but it's still large, and finding a term means navigating it
with binary searches. It's also bad at proving a term *doesn't* exist: you have to descend to the
lowest level of the prefix before you know.

So Lucene builds an **FST** (finite state transducer) over the BlockTree's *prefixes*, not all of its
terms. It does two things:

- quickly rule out a term whose prefix isn't in the index, exiting early without touching anything else
- point to the offset in the BlockTree where the full term should be, if it exists

A transducer is an automaton of states and edges. Unlike a trie, which stores one character per state
and fans out to one terminal state per term, an FST shares both prefixes *and* suffixes. That gives a
much better compression ratio. (Background: [finite-state transducers](https://en.wikipedia.org/wiki/Finite-state_transducer),
and [FSTs in NLP](https://www.geeksforgeeks.org/nlp/finite-state-transducer-fsts-in-nlp/).)

![A transducer over all ten terms: non-branching runs are compressed and the shared suffix "le" is stored once](docs/lucene/fst-all-terms.png)

With clever encoding, non-branching runs (band to bandwidth) cost little despite the five extra hops,
and the shared suffix "le" in app**le** and cand**le** is stored once. In practice the FST is much
smaller, because it only covers the prefix blocks:

![The FST Lucene actually builds: each prefix block (a, ap, b, ba, ban, c, ca) gets an output pointing into the BlockTree](docs/lucene/fst-prefix-blocks.png)

Every prefix block gets an output pointer in the FST; how deep that goes is set by the min and max
block-size parameters (see [the code](https://github.com/apache/lucene/blob/ca9b680591c1ea155353ccb1a3f499bb5fc2eb29/lucene/codecs/src/java/org/apache/lucene/codecs/blocktreeords/OrdsBlockTreeTermsWriter.java#L508)).

In recent Lucene versions the terms-index FST lives off heap, memory-mapped and mostly in RAM, and it
grows with the number of terms. Because it's compressed, its size depends far more on the **entropy**
of the terms than on how many there are: the less prefix and suffix sharing, the bigger the FST.

### Postings lists: skipping instead of scanning

So far, a [TermQuery](https://github.com/apache/lucene/blob/ca9b680591c1ea155353ccb1a3f499bb5fc2eb29/lucene/core/src/java/org/apache/lucene/search/TermQuery.java#L39) works like this:

1. Walk the FST to see whether the term could exist.
   - If not, return early. In Lucene terms the query effectively becomes a [MatchNoDocsQuery](https://github.com/apache/lucene/blob/ca9b680591c1ea155353ccb1a3f499bb5fc2eb29/lucene/core/src/java/org/apache/lucene/search/MatchNoDocsQuery.java#L23).
   - If the prefix exists, continue.
2. Jump to the indicated block in the BlockTree and binary-search for the full term.
   - If it isn't there, same as above.
   - If it is, return the term's statistics and its offset in the postings.

What's a **postings list**? Per segment, per field, per term, it stores at least the ids of the
documents containing the term, skip data, and usually term frequencies. Positions, offsets and
payloads live in separate files.

Start with a naive implementation. To find documents containing two terms, we could store each term's
document ids in an array or linked list, walk one list, and check the other for each id. That doesn't
scale if the lists aren't sorted, and it gets worse with every extra term. So the first optimization
is to keep postings sorted by document id. Then you advance a cursor on one list, move the other
cursor forward until it reaches or passes the same id, and either record a match or move on.

![Intersecting two sorted postings lists by advancing a cursor on each](docs/lucene/postings-intersection.png)

But suppose each list has a million documents, one term appears in nearly every one, and the other
matches once every 100k. If the only way to move forward is one id at a time, intersection takes a
long time.

**Skip lists**, as the name suggests, let you skip. They add skip pointers on several levels, a lot
like the BlockTree's hierarchy. To advance to document N you follow the highest-level pointers until
the next one would overshoot, then drop down a level. The cost of seeking is close to O(log n)
instead of O(n), because the number of levels grows with the length of the list.

![A multi-level skip list: "cat" matches 3 documents, so the cursor on "siamese" (100 documents) jumps straight from 1 to 64 to 96](docs/lucene/skip-list.png)

There are more clever tricks in there. Skip blocks also store **impacts**: the term frequencies and
norms for the whole block, which give an upper bound on the score of any document in it. When you
only want the top k, Lucene can skip entire blocks that can't beat the current k-th best hit without
looking at a single document inside them (see [BlockMaxConjunctionScorer](https://github.com/apache/lucene/blob/fb3cc564a2876576c0e573b8cbb87a7e8336b120/lucene/core/src/java/org/apache/lucene/search/BlockMaxConjunctionScorer.java#L123)).
Newer postings formats store skip data inline with the document blocks rather than as a separate
multi-level list, but the principle hasn't changed.

### Recap

Lucene does many small optimizations, but the biggest one is writing several sorted structures
deliberately designed for fast pointer chasing.

- Each **segment** is an independent index with its own structures, so segments can be searched
  in parallel, map-reduce style, without sharing anything.
- Each **field** (a unique path plus field type) in each segment has its own structures for its
  **terms**:
  - **FST:** in-memory prefix matching to jump to the right spot in the terms dictionary.
  - **BlockTree:** finishes the term lookup (the FST already matched the prefix) and returns term
    statistics and a pointer to the postings.
  - **Postings with skip data:** every document id containing the term, for this field, in this
    segment. This is the "inverted" in inverted index: terms point to documents. The layout lets
    a cursor seek forward quickly.

An intersection, whether across fields or within one, opens a cursor on each postings list and
advances them together, skipping ahead until they all land on the same document id.

The last optimization is a two-phase approach, needed both for scoring and for faster intersection.
First, a scatter-gather pass over the terms dictionaries. Some segments drop out entirely here because
they don't contain the terms. The rest return term statistics, which are combined into global document
and term frequencies. Those statistics also tell Lucene which order to advance the cursors in: the
most selective term goes first, so the other lists skip the biggest possible stretches.

## Why can't we scale to a million fields?

Here's an empirical observation everyone knows: Lucene struggles with a very large number of fields.
Elasticsearch even ships a guard rail, `index.mapping.total_fields.limit`, at 1,000 fields by default,
to prevent "mapping explosion". But why? I've accepted that as common wisdom for years without asking.
Scientific curiosity is getting the better of me.

If you followed the internals section, you know how much of Lucene's data is *per segment*, *per
field* and *per term*. One explanation could be compression: maybe one big FST over a million terms
compresses far better than a hundred thousand small ones? Maybe delta encoding makes one long postings
list far more compact than many short ones?

Remember the Java object overhead from the beginning of this article?

Yes. It's Java. But it's also the way Lucene thinks about its content. Count what a field costs:

- **Per field, per segment, fixed costs.** Every segment records every field it contains in its
  field infos. Every indexed field gets its own terms dictionary, its own FST root, and often its
  own norms and doc values. A field that appears in three documents pays the same fixed setup as a
  field that appears in all of them. Multiply by the number of segments, then by the number of
  fields.
- **Per field indexing buffers.** While a segment is being built in memory, the indexing chain keeps
  per-field state: its own term hash, its own buffers, its own objects. Many fields fill the RAM
  buffer sooner, which means more and smaller segments, which means more merging. Every merge
  rewrites every field's structures.
- **Compression stops working.** An FST compresses shared prefixes and suffixes; a tiny FST has
  almost nothing to share. Delta-encoded postings shine on long, dense runs of document ids; a
  sparse field's postings are short and scattered. The per-structure headers that are noise on a big
  field dominate a small one.
- **Sorted layout has a price.** BlockTrees rely on terms arriving in sorted byte order, and postings
  must be sorted by document id for skipping to work. Lucene pays that sorting cost per field, per
  segment, at flush time and again at every merge.

So both hypotheses are right, and they compound. A million fields means a million sets of small,
poorly compressed structures, each with fixed object and file overhead, rebuilt at every merge. It's
the `ArrayList<String>` problem again: the data is small; the bookkeeping is not.

The fix follows from the diagnosis. Don't give each tenant attribute its own field. Index arbitrary
attributes as *terms* of one field, for example `address.city=Anytown`, `entity=person`. A million
fields becomes one field with a million terms, and that is exactly the shape FSTs and BlockTrees are
built for: sorted, prefix-heavy, and long. Elasticsearch's `flattened` field type works this way, and
it's the same idea as MongoDB's attribute pattern. You give up per-attribute typing and scoring; you
keep the fast intersections.

## The same scaling laws, applied to vectors

Everything above was about terms. Lucene does vector search too, and Atlas Vector Search runs on it
inside `mongot`, the search process that sits beside `mongod`. The vector side follows the same
scaling laws, and they show up directly in the measurements of the
[pgvector vs MongoDB benchmark](README.md) in this repository.

**One graph per segment.** A vector field gets an HNSW graph *per segment*, just as a keyword field
gets a terms dictionary per segment. A query searches each segment's graph and merges the top hits.
That keeps segments independent and parallel, and it means deletes are just bitmap flags and merges
rebuild graphs from live documents. In the benchmark's churn track, after 30% of the corpus was
rewritten, MongoDB's recall stayed flat at about 0.97 with no maintenance at all, while pgvector's
single graph drifted slightly and needed a `VACUUM` that took 249 seconds.

The price shows up as cost per query. Several smaller graphs give a slightly different
recall-for-effort curve than one big graph, and merging their results is extra work. On Cohere's
768-dimension embeddings, MongoDB needed roughly twice the candidates of pgvector for the same recall
(`numCandidates=80` against `ef_search=40`), and pgvector served 1.7-2.3x more queries per second at
equal recall. Per-segment search is a plausible part of that; the benchmark doesn't isolate it.

The price also shows up as freshness. A segment has to be flushed and reopened before it's
searchable, and mongot learns about writes from a change stream. In the benchmark a committed insert
took about 750 ms to appear in search results, against about 1 ms for pgvector, which updates its
graph inside the writing transaction.

**Filters reuse the postings machinery.** This is where the internals pay off. A filtered vector
query in Lucene first evaluates the filter against the inverted index: the FSTs, BlockTrees and
postings above. The result is the set of matching document ids per segment. Then:

![Lucene's filtered k-NN: evaluate the filter to get P matching docs; if P <= k, run an exact search over P; otherwise run HNSW, skipping non-matching docs, and fall back to exact search if the traversal visits more than P nodes](docs/lucene/lucene-filtered-knn.png)

*Source: [OpenSearch documentation, Lucene k-NN filter implementation](https://docs.opensearch.org/2.5/search-plugins/knn/filter-search-knn/#lucene-k-nn-filter-implementation).*

In words, per segment:

1. If the filter matches no more documents than the candidates you asked for, skip the graph and
   score every match exactly.
2. Otherwise walk the HNSW graph, but only collect documents that pass the filter.
3. If that walk visits more nodes than there are matching documents, an exact scan would have been
   cheaper, so stop and do that instead.

That is pre-filtering with a safety net, and its signature is all over the benchmark:

- **Recall rises as the filter narrows.** At a fixed `numCandidates=40`, MongoDB's recall went from
  0.94 unfiltered to 0.96 at a 50% filter, 0.99 at 10%, and 1.00 at 5% and below. The candidate
  budget is only spent on matching documents, and small matching sets are searched exactly.
- **At 1% the cheapest setting is already exact.** With 1,000 matching documents, `numCandidates=10`
  gives recall 1.00 at 1.1 ms, and raising it changes nothing. MongoDB served 5.9x the throughput of
  pgvector at that selectivity.
- **Sometimes more candidates is faster.** At a 10% filter, `numCandidates=1000` answered in about
  4.1 ms against 5.1 ms at 200-400, in two separate runs. A budget larger than a segment's matching
  set sends it straight down the exact branch instead of attempting the graph first.
- **Distance from the filtered region doesn't matter.** When the matching documents form a
  neighborhood and the query sits far away from it, a post-filter (pgvector's default) looks in the
  wrong place and returned recall 0.01-0.12, with most result sets empty. MongoDB stayed at
  0.98-1.00, because the filter decides which documents are eligible before the graph walk starts.

Newer Lucene releases keep refining how the graph is traversed under a filter. Which Lucene version a
given mongot ships, and how that changes these numbers, is something the benchmark didn't test.

### Making the filtered walk resumable

Look again at the safety net. Step 3 says: if the HNSW walk visits more nodes than there are matching
documents, give up and scan exactly. That is a *bounded* walk. It explores a fixed candidate budget
out from the query's entry point, and if the matching documents are a cluster far from that point, it
either stumbles into them within budget or bails to the exact scan. Both outcomes keep recall high,
but both are one-shot: there is no "show me more" that continues the same walk.

[nomongo-t](https://github.com/beardsandbeers/nomongo-t), an unofficial standalone fork of `mongot`,
makes the walk *resumable*. A streaming filtered query opens a cursor over the pinned Lucene reader
and keeps its frontier, its visited set and its per-segment queues alive across `getMore` calls. A
page boundary needs no checkpoint, no graph replay, no new search. More than that, it
[reseeds exhausted graph leaves](https://github.com/beardsandbeers/nomongo-t/blob/main/docs/deep-vector-streaming-design.md):
when a segment's frontier empties, it finds the next unvisited vector ordinal and resumes level-zero
expansion from there, so a full drain covers even the disconnected islands the bounded walk would
miss. That is the missing third option beside pgvector's iterative scan (keep scanning the one graph
until k rows pass or `max_scan_tuples` stops you) and Lucene's pre-filter-with-exact-fallback.

I [benchmarked it](README.md#a-third-filtering-strategy-streaming-filtered-search-optional) as an
optional third engine on the full 100k corpus, reached directly over gRPC with no `mongod` (full
write-up: [mongot without mongod](blog-3.md)). Two things fell out, and neither was the headline I
expected:

- **The `mongod -> mongot` hop is real, and it grows with scale.** Run the same Lucene pre-filter
  directly, with no coordinator and no document fetch, and it serves roughly 2-3 times the queries
  per second at the same recall (at effort 160: 2.2x at 2% selectivity, 2.3x at 10%, 3.3x at 5%). On
  a 20k subset the same gap was only ~1.3x; the per-query coordination and document re-fetch cost a
  larger share as the corpus grows. That is the cost of the hop, isolated from the engine.
- **At this scale, streaming correctly does nothing.** nomongo-t's automatic mode routes each segment
  to the streaming walk or to classic ANN, and on these filters it chose classic every time, matching
  its recall exactly. Forcing the finite streaming pool instead *dropped* recall into the 0.03-0.86
  range on far-region filters - never recovering past 0.86 even at effort 160 - because that path
  skips the exact fallback. The safety nets that hold recall up
  only cost something when the pre-filter is expensive to materialize - a single ~5 GB segment where
  building the accepted-document set alone takes over half a second. That is the regime streaming is
  built for, and it is exactly the regime a 100k-document benchmark never enters. The feature isn't
  slower here; there is simply nothing for it to save, and the router knows it.

The scaling laws cut both ways again: the same per-segment, immutable-reader design that makes
pre-filtering cheap at small scale is what makes a resumable, reseeding cursor worth building at large
scale.

## Takeaways

- Lucene is fast because it writes **sorted, compressed, immutable** structures and searches **many
  independent segments**. Everything else is pointer chasing with shortcuts.
- Its weaknesses come from the same place. Per-field, per-segment fixed costs make huge field counts
  expensive; immutable segments make freshness eventual and turn updates into merges.
- For arbitrary tenant attributes, model attributes as terms of one field, not as a million fields.
- For vector search, the segment model buys pre-filtering with an exact fallback, flat recall under
  churn and no vacuum, and it costs some per-query efficiency and sub-second freshness. Whether that
  trade is right for you depends on how selective your filters are and how fresh your results must be.
  The [benchmark write-up](blog-2.md) has the numbers, and the
  [architecture comparison](blog-1.md) explains where each one comes from.
