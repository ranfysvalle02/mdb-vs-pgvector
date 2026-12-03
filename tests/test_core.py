import time

import numpy as np
import pytest

from bench import stats
from bench.config import EXACT
from bench.datasets import (
    Dataset, Evaluator, Snapshot, cluster_labels, exact_ground_truth, neighbor_overlap, payload_text,
    placed_queries, region_queries, synthetic_labels,
)
from bench.engines import DEFAULT_ENGINES, ENGINES, NoMongoT, NoMongoTStream, nomongot_query_body
from bench.runner import measure_serial, settle
from bench.tracks.churn import Corpus, _partition


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def snap():
    # ids 10..14; 12 and 13 are exact duplicates (a tie at rank 2/3).
    vecs = unit([[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0.8, 0.2, 0], [0, 0, 1]])
    labels = np.array(["a", "b", "a", "b", "a"], dtype=object)
    return Snapshot(np.arange(10, 15), vecs, labels)


Q = unit([[1, 0, 0]])


def test_snapshot_lookup_marks_unknown_ids_dead(snap):
    vecs, live = snap.lookup([12, 99, -1, 14])
    assert live.tolist() == [True, False, False, True]
    assert np.allclose(vecs[0], snap.vectors[2])
    assert not vecs[1].any()


def test_exact_ground_truth_orders_by_similarity(snap):
    gt = exact_ground_truth(snap, Q, k=2)
    assert gt.ids[0].tolist() == [10, 11]


def test_recall_accepts_ties_with_kth_neighbor(snap):
    ev = Evaluator(snap, Q, k=3)  # true top-3: 10, 11, and either 12 or 13
    assert ev.recall(0, [10, 11, 12]) == 1.0
    assert ev.recall(0, [10, 11, 13]) == 1.0
    assert ev.recall(0, [10, 11, 14]) == pytest.approx(2 / 3)


def test_recall_ignores_duplicates_and_dead_ids(snap):
    ev = Evaluator(snap, Q, k=2)
    assert ev.recall(0, [10, 10]) == 0.5
    assert ev.recall(0, [10, 12345]) == 0.5
    assert ev.recall(0, []) == 0.0


def test_filtered_recall_counts_only_matching_label(snap):
    ev = Evaluator(snap, Q, k=2, label="a")  # label a: 10, 12, 14 -> top-2: 10, 12
    assert ev.gt.ids[0].tolist() == [10, 12]
    assert ev.recall(0, [10, 12]) == 1.0
    assert ev.recall(0, [10, 11]) == 0.5  # 11 is closer but has label b: a filter violation


def test_measure_serial_counts_short_and_empty_results(snap):
    queries = unit([[1, 0, 0], [0.9, 0.1, 0], [0, 0, 1]])
    ev = Evaluator(snap, queries, k=2)
    answers = iter([[10, 11], [10, 10], []])  # full, one distinct id, empty
    m = measure_serial(lambda q: next(answers), ev, warmup=0)
    assert m["mean_returned"] == pytest.approx(1.0)
    assert m["short_share"] == pytest.approx(2 / 3)
    assert m["empty_share"] == pytest.approx(1 / 3)


def test_filtered_ground_truth_needs_k_matches(snap):
    with pytest.raises(ValueError):
        exact_ground_truth(snap, Q, k=3, label="b")


def test_agreement_with_reference(snap):
    ev = Evaluator(snap, Q, k=2)
    assert ev.agreement(np.array([[10, 11, 12]])) == 1.0
    assert ev.agreement(np.array([[10, 14]])) == 0.5


def points(*pairs):
    return [{"recall": r, "qps": q, "setting": f"s{i}"} for i, (r, q) in enumerate(pairs)]


def test_pareto_drops_dominated_points():
    front = stats.pareto(points((0.8, 100), (0.9, 50), (0.85, 40), (0.95, 60)), "qps")
    assert [(p["recall"], p["qps"]) for p in front] == [(0.8, 100), (0.95, 60)]


def test_qps_at_recall_interpolates_in_log_space():
    r = stats.qps_at_recall(points((0.8, 1000), (1.0, 10)), 0.9, "qps")
    assert r["interpolated"] and r["qps"] == pytest.approx(100)


def test_qps_at_recall_exact_hit_and_unreached():
    pts = points((0.8, 1000), (0.9, 500))
    assert stats.qps_at_recall(pts, 0.9, "qps") == {"qps": 500, "interpolated": False, "between": ["s1"]}
    assert stats.qps_at_recall(pts, 0.95, "qps") is None
    below_all = stats.qps_at_recall(pts, 0.5, "qps")
    assert below_all["qps"] == 1000 and not below_all["interpolated"]


def test_spread():
    assert stats.spread([3, 1, 2]) == {"median": 2.0, "min": 1.0, "max": 3.0, "n": 3}


def make_dataset(n=50, d=8, seed=0):
    rng = np.random.default_rng(seed)
    vecs = unit(rng.standard_normal((n, d)))
    return Dataset("t", vecs, synthetic_labels(n, rng), unit(rng.standard_normal((4, d))), n)


def test_corpus_round_applies_consistently():
    ds = make_dataset()
    corpus = Corpus(ds, 40)
    ops, effects = corpus.plan_round(8, {"update": 0.5, "delete": 0.25, "insert": 0.25}, np.random.default_rng(1))
    kinds = [o[0] for o in ops]
    assert kinds.count("update") == 4 and kinds.count("delete") == 2 and kinds.count("insert") == 2
    touched = [o[1] for o in ops if o[0] != "insert"]
    assert len(set(touched)) == len(touched), "a doc is updated or deleted at most once per round"
    for e in effects:
        corpus.apply(e)
    snap = corpus.snapshot()
    assert len(snap.ids) == 40 - 2 + 2
    for op in ops:
        if op[0] == "delete":
            assert not snap.lookup([op[1]])[1][0]
        else:
            vecs, live = snap.lookup([op[1]])
            assert live[0] and np.allclose(vecs[0], op[-1])
    inserted = [o for o in ops if o[0] == "insert"]
    assert all(o[1] >= len(ds.vectors) for o in inserted), "new ids never collide with existing ones"
    pos = snap.position[inserted[0][1]]
    assert snap.labels[pos] == inserted[0][2]


def test_corpus_update_keeps_label():
    ds = make_dataset()
    corpus = Corpus(ds, 40)
    ops, effects = corpus.plan_round(4, {"update": 1.0, "delete": 0.0, "insert": 0.0}, np.random.default_rng(2))
    before = {o[1]: corpus.label[o[1]] for o in ops}
    for e in effects:
        corpus.apply(e)
    assert all(corpus.label[i] == lbl for i, lbl in before.items())


def test_partition_keeps_ops_with_their_effects():
    ops = [("delete", i) for i in range(10)]
    effects = [("delete", i, None, None) for i in range(10)]
    parts = _partition(ops, effects, 3)
    for w, (o, e) in enumerate(parts):
        assert all(x[1] % 3 == w for x in o)
        assert [x[1] for x in o] == [x[1] for x in e]


def test_settle_returns_once_results_are_stable():
    queries = unit(np.random.default_rng(0).standard_normal((5, 4)))
    waited = settle(lambda q: [1, 2, 3], queries, stable_s=0.3, min_pass_s=0.05, timeout_s=5)
    assert 0.3 <= waited < 5


def test_settle_waits_while_results_change():
    t0 = time.perf_counter()

    def search(q):  # like an index still merging: results drift for 0.3s, then hold
        elapsed = time.perf_counter() - t0
        return [int(elapsed * 100)] if elapsed < 0.3 else [99]

    queries = unit(np.random.default_rng(0).standard_normal((5, 4)))
    waited = settle(search, queries, stable_s=0.2, min_pass_s=0.02, timeout_s=5)
    assert waited >= 0.5


def test_synthetic_labels_match_vectordbbench_mix():
    labels = synthetic_labels(100_000, np.random.default_rng(0))
    assert (labels == "label_50p").sum() == 50_000
    assert (labels == "label_1p").sum() == 1_000
    assert (labels == "label_0.1p").sum() == 100


def test_cluster_labels_are_disjoint_balls():
    rng = np.random.default_rng(0)
    vecs = unit(rng.standard_normal((2_000, 16)).astype(np.float32))
    labels = cluster_labels(vecs, np.random.default_rng(1))
    assert np.array_equal(labels, cluster_labels(vecs, np.random.default_rng(1)))
    assert (labels == "label_50p").sum() == 1_000
    assert (labels == "label_1p").sum() == 20
    assert (labels == "label_0.1p").sum() == 2
    assert (labels == "label_foo").sum() == 2_000 - sum((labels == f"label_{p}").sum() for p in (
        "50p", "20p", "10p", "5p", "2p", "1p", "0.5p", "0.2p", "0.1p"))
    member = labels == "label_1p"
    centroid = vecs[member].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    with np.errstate(all="ignore"):  # Apple Accelerate warns on this sgemm; the values are finite
        inside, outside = (vecs[member] @ centroid).mean(), (vecs[~member] @ centroid).mean()
    assert inside > outside + 0.15


def test_placed_queries_split_around_the_centroid():
    rng = np.random.default_rng(0)
    vecs = unit(rng.standard_normal((100, 8)).astype(np.float32))
    labels = np.array(["a"] * 20 + ["b"] * 80, dtype=object)
    queries = unit(rng.standard_normal((30, 8)).astype(np.float32))
    near = placed_queries(vecs, labels, queries, "a", 5, "near")
    far = placed_queries(vecs, labels, queries, "a", 5, "far")
    centroid = vecs[:20].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    assert (near @ centroid).min() > (far @ centroid).max()


def test_region_queries_land_inside_or_outside_the_cluster():
    rng = np.random.default_rng(0)
    blobs, labels = [], []
    for i in range(4):
        center = np.zeros(16, np.float32)
        center[i] = 1.0
        blobs.append(unit(center + 0.01 * rng.standard_normal((200, 16)).astype(np.float32)))
        labels += [f"c{i}"] * 200
    vecs = np.vstack(blobs)
    labels = np.array(labels, dtype=object)
    snap = Snapshot(np.arange(len(vecs)), vecs, labels)
    near = region_queries(vecs, labels, "c0", 30, "near", np.random.default_rng(1))
    far = region_queries(vecs, labels, "c0", 30, "far", np.random.default_rng(1))
    assert neighbor_overlap(snap, near, "c0", depth=10) > 0.9
    assert neighbor_overlap(snap, far, "c0", depth=10) < 0.05


def test_payload_is_deterministic_and_sized():
    assert payload_text(7, 1024) == payload_text(7, 1024)
    assert payload_text(7, 1024) != payload_text(8, 1024)
    assert abs(len(payload_text(7, 1024).encode()) - 1024) <= 16
    assert payload_text(7, 0) == ""


def test_nomongot_query_body_classic_and_exact():
    classic = nomongot_query_body("classic", 10, 40, None, stored=True)
    assert classic == {"path": "embedding", "limit": 10, "returnStoredSource": True, "numCandidates": 40}
    exact = nomongot_query_body("classic", 10, EXACT, None, stored=False)
    assert exact == {"path": "embedding", "limit": 10, "exact": True}  # no stored source, no numCandidates


def test_nomongot_query_body_filter_and_streaming():
    finite = nomongot_query_body("stream_finite", 10, 80, "label_1p", stored=True)
    assert finite["filter"] == {"label": "label_1p"} and finite["numCandidates"] == 80
    assert finite["stream"] is True
    auto = nomongot_query_body("stream_auto", 10, 80, None, stored=False)
    assert auto["stream"] == "auto" and "returnStoredSource" not in auto
    # streaming is an approximate-only option: exact search never streams
    assert "stream" not in nomongot_query_body("stream_finite", 10, EXACT, None, stored=True)


def test_engine_registry_keeps_headline_default_two_way():
    assert DEFAULT_ENGINES == ("pgvector", "atlas")  # a plain run stays pgvector vs MongoDB
    assert set(ENGINES) == {"pgvector", "atlas", "nomongot", "nomongot-stream"}
    assert ENGINES["nomongot"] is NoMongoT and ENGINES["nomongot-stream"] is NoMongoTStream
    assert NoMongoT.mode == "classic" and NoMongoTStream.mode == "stream_auto"


def test_only_general_databases_run_the_oltp_contention_track():
    assert ENGINES["pgvector"].supports_oltp and ENGINES["atlas"].supports_oltp
    assert not ENGINES["nomongot"].supports_oltp and not ENGINES["nomongot-stream"].supports_oltp
