"""The Python package end to end on a small synthetic corpus (pytest)."""

import logging
import shutil
import threading

import numpy as np
import pytest

import mars

DIM, TOKENS, CENTRES, LEAVES, QUERIES, K = 128, 6000, 32, 64, 24, 10
CONFIG = {
    "partition": {
        "sample": 6000,
        "holdout": 300,
        "parents": 8,
        "leaves": LEAVES,
        "coarse_points": 64,
        "backend": "fp32",
    }
}


def tokens_near_centres(rng, centres, count):
    which = rng.integers(0, len(centres), count)
    x = centres[which] + 0.4 * rng.standard_normal((count, DIM), dtype=np.float32)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    """A built index, its queries, and their exact top-K documents by MaxSim."""
    rng = np.random.default_rng(11)
    centres = rng.standard_normal((CENTRES, DIM), dtype=np.float32)
    lengths = []
    while sum(lengths) < TOKENS:
        lengths.append(min(int(rng.integers(1, 41)), TOKENS - sum(lengths)))
    lengths = np.array(lengths)
    embeddings = tokens_near_centres(rng, centres, TOKENS)
    queries = tokens_near_centres(rng, centres, QUERIES * mars.QUERY_TOKENS).reshape(
        QUERIES, mars.QUERY_TOKENS, DIM
    )
    root = tmp_path_factory.mktemp("mars")
    np.save(root / "emb.npy", embeddings)
    path = root / "index"
    mars.build(root / "emb.npy", lengths, path, threads=4, config=CONFIG)

    # Exact MaxSim: per query token, the best token of each document, summed over query tokens.
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    sims = queries @ embeddings.T  # (queries, query tokens, tokens)
    maxsim = np.maximum.reduceat(sims, starts, axis=2).sum(axis=1)  # (queries, documents)
    truth = np.argsort(-maxsim, axis=1, kind="stable")[:, :K].astype(np.int64)
    return {"path": path, "root": root, "queries": queries, "truth": truth, "documents": len(lengths)}


def test_info(corpus):
    index = mars.Index(corpus["path"], threads=2)
    info = index.info
    assert info.dim == DIM and info.num_documents == corpus["documents"]
    assert info.num_tokens == TOKENS and info.num_leaves == LEAVES
    assert info.placement == "ram,ram,ssd" and info.threads == 2 and info.lanes == 1
    assert info.query_tokens == mars.QUERY_TOKENS and info.kernels
    assert "ram,ram,ssd" in repr(index)


def test_search_results(corpus):
    index = mars.Index(corpus["path"], threads=2)
    scores, ids = index.search(corpus["queries"], k=K, n_probe=16, k_doc=300, c_shortlist=0.99)
    assert scores.shape == ids.shape == (QUERIES, K)
    assert scores.dtype == np.float32 and ids.dtype == np.int64
    assert ((ids >= 0) & (ids < corpus["documents"])).all()
    assert (np.diff(scores, axis=1) <= 0).all()  # best first
    one_scores, one_ids = index.search(corpus["queries"][0], k=K, n_probe=16, k_doc=300, c_shortlist=0.99)
    assert (one_ids[0] == ids[0]).all() and np.allclose(one_scores[0], scores[0])


def test_placements_and_lanes_agree(corpus):
    found = []
    for placement in ("all_dram", "hybrid", "all_ssd", "ram,ssd,ssd"):
        for lanes in (1, 2):
            index = mars.Index(corpus["path"], placement, threads=2, lanes=lanes)
            assert index.info.lanes == lanes
            found.append(index.search(corpus["queries"], k=K, n_probe=8, k_doc=100, c_shortlist=0.95)[1])
    for ids in found[1:]:
        assert (ids == found[0]).all()


def test_recall_against_brute_force(corpus):
    index = mars.Index(corpus["path"], "all_dram", threads=2)
    _, ids = index.search(corpus["queries"], k=K, n_probe=LEAVES, k_doc=2000, c_shortlist=0.99)
    assert mars.recall(ids, corpus["truth"]) >= 0.95


def test_tune_then_search_at_targets(corpus, tmp_path):
    path = tmp_path / "index"
    shutil.copytree(corpus["path"], path)
    index = mars.Index(path, threads=2)
    with pytest.raises(mars.InvalidArgumentError):
        index.search(corpus["queries"], k=K, target_recall=0.9)
    result = index.tune(corpus["queries"], corpus["truth"], k=K, targets=(0.9, 0.8), repeats=1)
    assert result.gamma > 0 and result.gamma_fitted
    assert [s.target for s in result.settings] == [0.8, 0.9]
    for setting in result.settings:
        assert setting.reachable and setting.recall >= setting.required
        _, ids = index.search(corpus["queries"], k=K, target_recall=setting.target)
        assert mars.recall(ids, corpus["truth"]) >= setting.target
    # Written with the index: a fresh open takes the targets; another placement has none.
    assert (path / "tuning.json").exists()
    _, ids = mars.Index(path, threads=2).search(corpus["queries"], k=K, target_recall=0.9)
    assert mars.recall(ids, corpus["truth"]) >= 0.9
    with pytest.raises(mars.InvalidArgumentError):
        mars.Index(path, "all_ssd", threads=2).search(corpus["queries"], k=K, target_recall=0.9)


def test_errors(corpus, tmp_path):
    index = mars.Index(corpus["path"], threads=2)
    with pytest.raises(mars.InvalidArgumentError) as wrong_shape:
        index.search(np.zeros((2, 16, DIM), np.float32))
    assert isinstance(wrong_shape.value, ValueError)
    with pytest.raises(mars.InvalidArgumentError):
        index.search(corpus["queries"], k=0)
    with pytest.raises(mars.InvalidArgumentError):
        index.search(corpus["queries"], c_shortlist=1.5)
    with pytest.raises(mars.InvalidArgumentError):
        mars.Index(corpus["path"], "ram,disk,ssd")
    with pytest.raises(mars.InvalidArgumentError):
        mars.Index(corpus["path"], threads=2, lanes=3)
    with pytest.raises(mars.Error):
        mars.Index(tmp_path / "missing")
    with pytest.raises(mars.InvalidArgumentError):
        mars.build(corpus["root"] / "emb.npy", [3, 0, 2], tmp_path / "bad")
    with pytest.raises(mars.InvalidArgumentError):  # an index is there already
        mars.build(corpus["root"] / "emb.npy", np.ones(TOKENS, int), corpus["path"])


def test_inspection(corpus):
    contents = mars.describe_index(corpus["path"])
    assert contents.dim == DIM and contents.num_leaves == LEAVES and contents.files
    assert set(contents.tiers) == {"router_leaves", "ivf", "flat", "residual_hi", "residual_lo"}
    mars.verify_index(corpus["path"])
    memory = mars.estimate_memory(corpus["path"])
    assert memory.resident("all_dram") > memory.resident("hybrid") > memory.resident("all_ssd")
    assert memory.resident("all_ssd") == memory.always
    config = mars.build_configuration(corpus["root"] / "emb.npy", np.ones(TOKENS, int), config=CONFIG)
    assert config["partition"]["leaves"] == LEAVES


def test_log_lines_reach_logging(corpus, caplog):
    with caplog.at_level(logging.DEBUG, logger="mars"):
        mars.Index(corpus["path"], "all_dram", threads=2)
    assert any("resident" in record.getMessage() for record in caplog.records)


def test_concurrent_python_threads(corpus):
    index = mars.Index(corpus["path"], threads=2)
    want = index.search(corpus["queries"], k=K)[1]
    found = [None] * 4

    def run(i):
        found[i] = index.search(corpus["queries"], k=K)[1]

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all((ids == want).all() for ids in found)


def test_recall_helper():
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    assert mars.recall(np.array([[3, 2, 9], [4, -1, -1]]), truth) == pytest.approx(3 / 6)
    assert mars.recall(truth, truth, k=2) == 1.0
