from dataclasses import dataclass, field

import numpy as np


TIE_EPSILON = 1e-5


@dataclass
class Dataset:
    name: str
    docs: np.ndarray
    queries: np.ndarray
    ground_truth: np.ndarray
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        k = self.ground_truth.shape[1]
        last = self.docs[self.ground_truth[:, k - 1]]
        self.kth_similarity = np.einsum("ij,ij->i", self.queries, last)

    @property
    def dims(self) -> int:
        return self.docs.shape[1]

    def recall(self, query_idx: int, ids: list[int]) -> float:
        """Fraction of the k slots filled with a true top-k neighbor.

        Scored by similarity rather than id so that documents tied with the k-th neighbor
        (common with duplicate vectors) count as correct, as in ann-benchmarks.
        """
        k = self.ground_truth.shape[1]
        ids = list(dict.fromkeys(ids))[:k]
        if not ids:
            return 0.0
        sims = self.docs[ids] @ self.queries[query_idx]
        return int((sims >= self.kth_similarity[query_idx] - TIE_EPSILON).sum()) / k


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("dataset contains zero vectors; cosine similarity is undefined for them")
    return x / norms


def _similarities(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    # Apple Accelerate's sgemm raises spurious FP warnings; real problems are caught by the finiteness check.
    with np.errstate(all="ignore"):
        sims = queries @ docs.T
    if not np.isfinite(sims).all():
        raise ValueError("non-finite similarities while computing ground truth")
    return sims


def exact_neighbors(docs: np.ndarray, queries: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    gt = np.empty((len(queries), k), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        sims = _similarities(queries[s : s + chunk], docs)
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
        gt[s : s + chunk] = np.take_along_axis(top, order, axis=1)
    return gt


def difficulty_stats(docs: np.ndarray, queries: np.ndarray, k: int, sample: int = 200) -> dict:
    """Mean cosine similarity of the 1st / k-th / 100th neighbor vs. a typical doc.

    The smaller the gap between the k-th neighbor and the median doc, the harder the
    dataset is for any approximate index.
    """
    sims = np.sort(_similarities(queries[:sample], docs), axis=1)[:, ::-1]
    return {
        "sim_top1": float(sims[:, 0].mean()),
        f"sim_top{k}": float(sims[:, k - 1].mean()),
        "sim_top100": float(sims[:, min(99, sims.shape[1] - 1)].mean()),
        "sim_median": float(np.median(sims, axis=1).mean()),
    }


def random_unit(n_docs: int, n_queries: int, dims: int, rng: np.random.Generator):
    """Uniform on the unit sphere: no neighborhood structure, worst case for HNSW."""
    docs = rng.standard_normal((n_docs, dims), dtype=np.float32)
    queries = rng.standard_normal((n_queries, dims), dtype=np.float32)
    return _normalize(docs), _normalize(queries)


def clustered(n_docs: int, n_queries: int, dims: int, rng: np.random.Generator):
    """Topic -> sub-topic -> point mixture with a shared mean direction.

    Tuned so neighbor similarities (top-1 ~0.7, median ~0.13) resemble sentence-embedding
    models rather than isotropic noise. Queries are drawn from the same distribution but
    are not copies of documents.
    """
    n_topics, subs_per_topic = max(10, n_docs // 1000), 10
    mean_dir = _normalize(rng.standard_normal((1, dims)))
    topics = _normalize(rng.standard_normal((n_topics, dims)))
    centers = _normalize(
        np.repeat(topics, subs_per_topic, axis=0)
        + 0.8 * _normalize(rng.standard_normal((n_topics * subs_per_topic, dims)))
    )

    def sample(n):
        labels = rng.integers(0, len(centers), n)
        return _normalize(0.5 * mean_dir + centers[labels] + 0.8 * _normalize(rng.standard_normal((n, dims))))

    return sample(n_docs), sample(n_queries)


def load_hdf5(path: str, n_docs: int, n_queries: int):
    """ann-benchmarks format (train/test datasets), e.g. glove-100-angular.hdf5."""
    try:
        import h5py
    except ImportError as e:
        raise SystemExit("--dataset hdf5 requires h5py: pip install h5py") from e
    with h5py.File(path, "r") as f:
        distance = f.attrs.get("distance", "unknown")
        if isinstance(distance, bytes):
            distance = distance.decode()
        if distance not in ("angular", "cosine", "unknown"):
            print(f"  warning: {path} uses '{distance}' distance; this benchmark measures cosine")
        docs = f["train"][:n_docs]
        queries = f["test"][:n_queries]
    return _drop_zero_vectors(docs, "train"), _drop_zero_vectors(queries, "test")


def _drop_zero_vectors(x: np.ndarray, label: str) -> np.ndarray:
    nonzero = np.linalg.norm(x, axis=1) > 0
    if not nonzero.all():
        print(f"  dropping {(~nonzero).sum():,} zero vectors from '{label}'")
    return _normalize(x[nonzero])


def load_dataset(kind: str, n_docs: int, n_queries: int, dims: int, k: int, seed: int, path: str | None) -> Dataset:
    rng = np.random.default_rng(seed)
    if kind == "random":
        docs, queries = random_unit(n_docs, n_queries, dims, rng)
    elif kind == "clustered":
        docs, queries = clustered(n_docs, n_queries, dims, rng)
    elif kind == "hdf5":
        if not path:
            raise SystemExit("--dataset hdf5 requires --hdf5-path")
        docs, queries = load_hdf5(path, n_docs, n_queries)
    else:
        raise ValueError(f"unknown dataset {kind!r}")

    if len(docs) < k:
        raise SystemExit(f"need at least k={k} documents, got {len(docs)}")
    name = kind if kind != "hdf5" else f"hdf5:{path}"
    ds = Dataset(name, docs, queries, exact_neighbors(docs, queries, k))
    ds.stats = {"docs": len(docs), "queries": len(queries), "dims": ds.dims, **difficulty_stats(docs, queries, k)}
    return ds
