"""Datasets, corpus snapshots, and exact ground truth.

Real embeddings are the default: VectorDBBench's public Cohere / OpenAI sets, which ship
query vectors, top-1000 neighbors, and scalar labels at fixed selectivities (with
per-label ground truth). ann-benchmarks HDF5 files are also supported. Uniform random
vectors remain available only as a diagnostic worst case.
"""

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VDB_BASE_URL = "https://assets.zilliz.com/benchmark"
TIE_EPSILON = 1e-5
LABEL_PERCENTS = ["50p", "20p", "10p", "5p", "2p", "1p", "0.5p", "0.2p", "0.1p"]

VECTORDBBENCH = {
    "cohere-100k": ("cohere_small_100k", 768),
    "cohere-1m": ("cohere_medium_1m", 768),
    "openai-50k": ("openai_small_50k", 1536),
    "openai-500k": ("openai_medium_500k", 1536),
}


@dataclass
class Dataset:
    """All vectors available to a run.

    Rows [0, n_docs) are the initial corpus (document id == row). Rows beyond that are a
    reserve pool that the churn track draws new and updated vectors from.
    """

    name: str
    vectors: np.ndarray
    labels: np.ndarray
    queries: np.ndarray
    n_docs: int
    reference: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    @property
    def dims(self) -> int:
        return self.vectors.shape[1]

    def initial_snapshot(self) -> "Snapshot":
        ids = np.arange(self.n_docs)
        return Snapshot(ids, self.vectors[: self.n_docs], self.labels[: self.n_docs])


@dataclass
class Snapshot:
    """The live corpus at one point in time: document ids with their current vector and label."""

    ids: np.ndarray
    vectors: np.ndarray
    labels: np.ndarray

    def __post_init__(self):
        self.position = np.full(int(self.ids.max(initial=-1)) + 1, -1, dtype=np.int64)
        self.position[self.ids] = np.arange(len(self.ids))

    def lookup(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Vectors for ids plus a mask of which ids are live in this snapshot."""
        ids = np.asarray(ids, dtype=np.int64)
        in_range = (ids >= 0) & (ids < len(self.position))
        pos = np.where(in_range, self.position[np.clip(ids, 0, len(self.position) - 1)], -1)
        live = pos >= 0
        vecs = np.zeros((len(ids), self.vectors.shape[1]), dtype=np.float32)
        vecs[live] = self.vectors[pos[live]]
        return vecs, live


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero vectors have no cosine similarity; drop them first")
    return x / norms


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Apple Accelerate's sgemm raises spurious FP warnings; real problems are caught by the finiteness check.
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.isfinite(out).all():
        raise ValueError("non-finite similarities")
    return out


@dataclass
class GroundTruth:
    ids: np.ndarray
    kth_similarity: np.ndarray

    @property
    def k(self) -> int:
        return self.ids.shape[1]


def exact_ground_truth(snapshot: Snapshot, queries: np.ndarray, k: int, label: str | None = None,
                       chunk: int = 128) -> GroundTruth:
    mask = np.ones(len(snapshot.ids), bool) if label is None else snapshot.labels == label
    cand_ids, cand_vecs = snapshot.ids[mask], snapshot.vectors[mask]
    if len(cand_ids) < k:
        raise ValueError(f"only {len(cand_ids)} documents match label={label!r}; need k={k}")
    ids = np.empty((len(queries), k), dtype=np.int64)
    kth = np.empty(len(queries), dtype=np.float32)
    for s in range(0, len(queries), chunk):
        sims = _matmul(queries[s : s + chunk], cand_vecs.T)
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        ids[s : s + chunk] = cand_ids[np.take_along_axis(top, order, axis=1)]
        kth[s : s + chunk] = np.take_along_axis(top_sims, order, axis=1)[:, -1]
    return GroundTruth(ids, kth)


class Evaluator:
    """Scores search results against exact ground truth for one snapshot (+ optional label filter).

    A result counts as correct if it is live, matches the filter, and its true similarity is
    at least the k-th neighbor's, so ties with the k-th neighbor (duplicate vectors) aren't
    penalized, as in ann-benchmarks.
    """

    def __init__(self, snapshot: Snapshot, queries: np.ndarray, k: int, label: str | None = None):
        self.snapshot, self.queries, self.k, self.label = snapshot, queries, k, label
        self.gt = exact_ground_truth(snapshot, queries, k, label)

    def recall(self, query_idx: int, ids: list[int]) -> float:
        ids = list(dict.fromkeys(ids))[: self.k]
        if not ids:
            return 0.0
        vecs, live = self.snapshot.lookup(ids)
        if self.label is not None:
            pos = self.snapshot.position[np.asarray(ids)[live]]
            live[live] = self.snapshot.labels[pos] == self.label
        sims = vecs @ self.queries[query_idx]
        return int(((sims >= self.gt.kth_similarity[query_idx] - TIE_EPSILON) & live).sum()) / self.k

    def mean_recall(self, retrieved: list[list[int]]) -> float:
        return float(np.mean([self.recall(i, ids) for i, ids in enumerate(retrieved)]))

    def agreement(self, reference_ids: np.ndarray) -> float:
        """Fraction of our top-k that a reference ground truth also lists in its top-k."""
        ref = reference_ids[:, : self.k]
        return float(np.mean([len(set(a) & set(b)) / self.k for a, b in zip(self.gt.ids.tolist(), ref.tolist())]))


def difficulty_stats(snapshot: Snapshot, queries: np.ndarray, k: int, sample: int = 200) -> dict:
    """Mean cosine similarity of the 1st / k-th / 100th neighbor and of a typical doc.

    The smaller the gap between the k-th neighbor and the median doc, the harder the
    dataset is for any approximate index.
    """
    sims = np.sort(_matmul(queries[:sample], snapshot.vectors.T), axis=1)[:, ::-1]
    return {
        "sim_top1": float(sims[:, 0].mean()),
        f"sim_top{k}": float(sims[:, k - 1].mean()),
        "sim_top100": float(sims[:, min(99, sims.shape[1] - 1)].mean()),
        "sim_median": float(np.median(sims, axis=1).mean()),
    }


def payload_text(doc_id: int, nbytes: int) -> str:
    """Deterministic filler standing in for a ~nbytes text chunk (both engines store and return it)."""
    if nbytes <= 0:
        return ""
    words = ("vector", "search", "index", "graph", "segment", "replica", "tenant", "query",
             "embedding", "document", "latency", "recall", "update", "delete", "merge", "vacuum")
    out, i = [f"doc-{doc_id}"], doc_id
    while sum(len(w) + 1 for w in out) < nbytes:
        i = (i * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(words[i % len(words)])
    return " ".join(out)[:nbytes]


# ---------------------------------------------------------------- loaders


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done, last = 0, -1
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            pct = int(100 * done / total) if total else -1
            if total > 50 << 20 and pct // 10 != last:
                last = pct // 10
                print(f"    {dest.name}: {pct}% of {total / 1e6:,.0f} MB", flush=True)
    tmp.rename(dest)


def ensure_vectordbbench(name: str) -> Path:
    dir_name, _ = VECTORDBBENCH[name]
    root = DATA_DIR / dir_name
    files = ["train.parquet", "test.parquet", "neighbors.parquet", "scalar_labels.parquet",
             *(f"neighbors_labels_label_{p}.parquet" for p in LABEL_PERCENTS)]
    missing = [f for f in files if not (root / f).exists()]
    if missing:
        print(f"  downloading {len(missing)} file(s) for {name} into {root} ...", flush=True)
        for f in missing:
            _download(f"{VDB_BASE_URL}/{dir_name}/{f}", root / f)
    return root


def _read_vectors(path: Path, id_col: str, vec_col: str) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=[id_col, vec_col])
    ids = table[id_col].to_numpy()
    flat = table[vec_col].combine_chunks().flatten().to_numpy(zero_copy_only=False)
    vecs = flat.astype(np.float32, copy=False).reshape(len(ids), -1)
    order = np.argsort(ids, kind="stable")
    return ids[order], vecs[order]


def _read_neighbors(path: Path) -> np.ndarray:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    order = np.argsort(table["id"].to_numpy())
    rows = table["neighbors_id"].to_pylist()
    width = min(len(r) for r in rows)
    return np.array([rows[i][:width] for i in order], dtype=np.int64)


def load_vectordbbench(name: str):
    import pyarrow.parquet as pq

    root = ensure_vectordbbench(name)
    ids, vectors = _read_vectors(root / "train.parquet", "id", "emb")
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError(f"{name}: expected train ids 0..N-1")
    _, queries = _read_vectors(root / "test.parquet", "id", "emb")
    lab = pq.read_table(root / "scalar_labels.parquet").to_pydict()
    labels = np.empty(len(ids), dtype=object)
    labels[np.asarray(lab["id"])] = lab["labels"]
    reference = {None: _read_neighbors(root / "neighbors.parquet")}
    for p in LABEL_PERCENTS:
        reference[f"label_{p}"] = _read_neighbors(root / f"neighbors_labels_label_{p}.parquet")
    return _normalize(vectors), labels, _normalize(queries), reference


def synthetic_labels(n: int, rng: np.random.Generator) -> np.ndarray:
    """VectorDBBench's label mix (50% / 20% / ... / 0.1%, remainder 'label_foo') assigned at random."""
    labels = np.full(n, "label_foo", dtype=object)
    perm, start = rng.permutation(n), 0
    for p in LABEL_PERCENTS:
        size = int(round(n * float(p[:-1]) / 100))
        labels[perm[start : start + size]] = f"label_{p}"
        start += size
    return labels


def _centroid(vectors: np.ndarray) -> np.ndarray:
    center = vectors.mean(axis=0)
    norm = np.linalg.norm(center)
    if norm == 0:
        raise ValueError("centroid has zero length")
    return (center / norm).astype(np.float32)


def cluster_labels(vectors: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """VectorDBBench's selectivities, but each label is a ball in embedding space.

    The tightest ball is carved out first. Every later seed is the remaining point farthest
    from the seeds already chosen, so the regions sit apart instead of nesting. Whatever is
    left over is `label_foo`, same as the random labeling.
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    n = len(vectors)
    labels = np.full(n, "label_foo", dtype=object)
    remaining = np.ones(n, dtype=bool)
    sizes = sorted(((p, int(round(n * float(p[:-1]) / 100))) for p in LABEL_PERCENTS), key=lambda x: x[1])
    seeds: list[np.ndarray] = []
    for p, size in sizes:
        idx = np.flatnonzero(remaining)
        if size < 1 or size > len(idx):
            raise ValueError(f"label_{p} needs {size} documents, {len(idx)} remaining")
        block = vectors[idx]
        if not seeds:
            seed_at = int(rng.integers(0, len(idx)))
        else:
            best = np.full(len(idx), -np.inf, np.float32)
            stacked = np.stack(seeds)
            for start in range(0, len(stacked), 4):
                best = np.maximum(best, _matmul(block, stacked[start : start + 4].T).max(axis=1))
            seed_at = int(np.argmin(best))
        seed = int(idx[seed_at])
        nearest = np.argpartition(-_matmul(block, vectors[seed]), size - 1)[:size]
        labels[idx[nearest]] = f"label_{p}"
        remaining[idx[nearest]] = False
        seeds.append(vectors[seed])
    return labels


def placed_queries(vectors: np.ndarray, labels: np.ndarray, queries: np.ndarray, label: str, n: int,
                   placement: str) -> np.ndarray:
    """The `n` dataset queries closest to (`near`) or farthest from (`far`) a label's centroid."""
    if placement not in ("near", "far"):
        raise ValueError(placement)
    centroid = _centroid(vectors[labels == label])
    order = np.argsort(_matmul(queries, centroid), kind="stable")
    pick = order[-n:] if placement == "near" else order[:n]
    return np.ascontiguousarray(queries[pick])


def region_queries(vectors: np.ndarray, labels: np.ndarray, label: str, n: int, placement: str,
                   rng: np.random.Generator, noise: float = 0.02) -> np.ndarray:
    """One real document per query, plus per-coordinate noise, then renormalized.

    Averaging several documents sounds safer but lands off the data: embeddings sit in tight
    topics, and the mean of documents from different topics is a vector nobody embedded.
    `near` draws from the label. `far` draws from the documents farthest from that label.
    """
    if placement not in ("near", "far"):
        raise ValueError(placement)
    members = np.flatnonzero(labels == label)
    if len(members) == 0:
        raise ValueError(f"no documents with label {label!r}")
    if placement == "near":
        pool = members
    else:
        sims = _matmul(vectors, _centroid(vectors[members]))
        n_far = max(n, int(round(0.01 * len(vectors))))
        farthest = np.argpartition(sims, n_far - 1)[:n_far]
        outside = farthest[labels[farthest] != label]
        pool = outside if len(outside) >= min(n, 8) else farthest
    pick = rng.choice(pool, size=n, replace=n > len(pool))
    out = vectors[pick] + noise * rng.standard_normal((n, vectors.shape[1])).astype(np.float32)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return np.ascontiguousarray(out, dtype=np.float32)


def neighbor_overlap(snapshot: Snapshot, queries: np.ndarray, label: str, depth: int = 100) -> float:
    """Share of the true nearest `depth` neighbors that carry `label`.

    Equals the label's share of the corpus when the label is independent of the vectors, and is
    much higher when the queries land inside the label's region.
    """
    depth = min(depth, len(snapshot.ids))
    gt = exact_ground_truth(snapshot, queries, depth)
    return float((snapshot.labels[snapshot.position[gt.ids]] == label).mean())


def load_hdf5(path: str, rng: np.random.Generator):
    import h5py

    with h5py.File(path, "r") as f:
        train, test = f["train"][:], f["test"][:]
    keep = lambda x: x[np.linalg.norm(x, axis=1) > 0]
    vectors, queries = _normalize(keep(train)), _normalize(keep(test))
    return vectors, synthetic_labels(len(vectors), rng), queries, {}


def load_random(n: int, n_queries: int, dims: int, rng: np.random.Generator):
    vectors = _normalize(rng.standard_normal((n, dims), dtype=np.float32))
    queries = _normalize(rng.standard_normal((n_queries, dims), dtype=np.float32))
    return vectors, synthetic_labels(n, rng), queries, {}


def load_dataset(spec: str, k: int, n_queries: int, docs: int | None = None, reserve: float = 0.0,
                 seed: int = 42, random_dims: int = 768, random_docs: int = 100_000,
                 label_mode: str = "shipped") -> Dataset:
    """`spec` is a VectorDBBench name (cohere-100k, ...), hdf5:<path>, or random.

    `docs` limits the initial corpus; `reserve` holds back that fraction of the vectors as a
    pool for churn inserts and updates.
    """
    rng = np.random.default_rng(seed)
    if spec in VECTORDBBENCH:
        vectors, labels, queries, reference = load_vectordbbench(spec)
    elif spec.startswith("hdf5:"):
        vectors, labels, queries, reference = load_hdf5(spec[5:], rng)
    elif spec == "random":
        print("  warning: uniform random vectors have no cluster structure; use only as a worst-case diagnostic")
        vectors, labels, queries, reference = load_random(random_docs, n_queries, random_dims, rng)
    else:
        raise SystemExit(f"unknown dataset {spec!r}; choose from {sorted(VECTORDBBENCH)}, hdf5:<path>, random")

    queries = queries[:n_queries]
    n_total = len(vectors)
    n_docs = min(docs or n_total, int(round(n_total * (1 - reserve))))
    if label_mode == "cluster":
        print("  building clustered labels (one ball per selectivity, seeds far apart) ...", flush=True)
        labels = np.array(labels, copy=True)
        labels[:n_docs] = cluster_labels(np.ascontiguousarray(vectors[:n_docs]), rng)
        reference = {}  # shipped per-label neighbors describe the random labels, not these balls
    elif label_mode != "shipped":
        raise SystemExit(f"unknown label mode {label_mode!r}; choose shipped or cluster")
    if n_docs < n_total:
        reference = {}  # shipped ground truth only applies to the full train set
    ds = Dataset(spec, vectors, labels, queries, n_docs, {k_: v[: len(queries)] for k_, v in reference.items()})
    snap = ds.initial_snapshot()
    ds.stats = {"docs": n_docs, "reserve": n_total - n_docs, "queries": len(queries), "dims": ds.dims,
                "label_mode": label_mode, **difficulty_stats(snap, queries, k)}
    return ds
