import math

import numpy as np
import pytest

from textbookqa.indexing.bm25 import BM25Index
from textbookqa.indexing.vector_store import FaissStore
from textbookqa.retrieval.fusion import reciprocal_rank_fusion


# ------------------------------------------------------------------ BM25 (hand-computed)
DOCS = [["cloud", "cloud", "storage"], ["cloud", "network"], ["network", "security", "security", "security"]]


def test_bm25_matches_hand_calculation():
    bm = BM25Index(k1=1.5, b=0.75).fit(DOCS)
    N, avgdl = 3, (3 + 2 + 4) / 3
    idf_cloud = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = idf_cloud * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert bm.scores(["cloud"])[0] == pytest.approx(expected, rel=1e-9)
    assert bm.idf("cloud") == pytest.approx(idf_cloud)
    assert bm.idf("nonexistent") == pytest.approx(math.log(1 + (3 + 0.5) / 0.5)) and bm.idf("nonexistent") > bm.idf("cloud")


def test_bm25_ranking_and_zero_score_exclusion():
    bm = BM25Index().fit(DOCS)
    ids, scores = bm.search(["security"], 5)
    assert ids == [2] and scores[0] > 0                      # only doc 2 matches
    ids, _ = bm.search(["cloud"], 5)
    assert ids[0] == 0 and set(ids) == {0, 1}                # higher tf ranks first
    assert bm.search(["unknown"], 5) == ([], [])
    assert BM25Index().fit([]).search(["x"], 3) == ([], [])


def test_bm25_explain_sums_to_score_and_ignores_duplicate_query_terms():
    bm = BM25Index().fit(DOCS)
    q = ["cloud", "network", "cloud"]
    assert sum(bm.explain(q, 1).values()) == pytest.approx(bm.scores(q)[1])
    assert bm.scores(["cloud", "cloud"]).tolist() == bm.scores(["cloud"]).tolist()


# ------------------------------------------------------------------ RRF (hybrid ranking)
def test_rrf_scores_match_formula():
    fused = reciprocal_rank_fusion({"dense": ["a", "b", "c"], "sparse": ["b", "a", "d"]}, k=60)
    by = {f.item: f for f in fused}
    assert by["a"].score == pytest.approx(1 / 61 + 1 / 62)
    assert by["b"].score == pytest.approx(1 / 62 + 1 / 61)
    assert by["c"].score == pytest.approx(1 / 63) and by["d"].score == pytest.approx(1 / 63)
    assert by["a"].ranks == {"dense": 1, "sparse": 2}


def test_rrf_document_found_by_both_beats_documents_found_by_one():
    fused = reciprocal_rank_fusion({"dense": ["x", "shared", "y"], "sparse": ["z", "shared", "w"]})
    assert fused[0].item == "shared"


def test_rrf_weights_ties_duplicates_and_determinism():
    f = reciprocal_rank_fusion({"dense": ["a"], "sparse": ["b"]}, weights={"dense": 2.0})
    assert [x.item for x in f] == ["a", "b"] and f[0].score == pytest.approx(2 / 61)
    tie = reciprocal_rank_fusion({"dense": ["a"], "sparse": ["b"]})
    assert [x.item for x in tie] == ["a", "b"]                  # tie broken by str(item), deterministic
    dup = reciprocal_rank_fusion({"dense": ["a", "a", "b"]})
    assert dup[0].score == pytest.approx(1 / 61) and dup[1].ranks["dense"] == 3
    assert reciprocal_rank_fusion({}) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"d": ["a"]}, k=-1)


# ------------------------------------------------------------------ FAISS
def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_faiss_search_order_and_cosine_scores(tmp_path):
    vecs = _unit([[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0]])
    store = FaissStore(3)
    store.add(vecs)
    ids, scores = store.search(_unit([1, 0, 0]), 3)
    assert ids == [0, 1, 2] and scores == pytest.approx([1.0, 0.8, 0.0], abs=1e-6)
    store.save(tmp_path / "x.index")
    again = FaissStore.load(tmp_path / "x.index")
    assert again.size == 3 and again.dim == 3 and again.search(_unit([0, 1, 0]), 1)[0] == [2]


def test_faiss_edge_cases():
    store = FaissStore(4)
    assert store.search(np.ones(4), 3) == ([], [])             # empty index
    store.add(_unit(np.eye(4)))
    assert len(store.search(np.ones(4), 100)[0]) == 4          # k larger than index
    with pytest.raises(ValueError):
        store.add(np.ones((2, 5)))
    with pytest.raises(ValueError):
        store.search(np.ones(5), 1)
