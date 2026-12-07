"""The Python package end to end on a small synthetic corpus (pytest)."""

import logging
import shutil
import sqlite3
import threading
from contextlib import closing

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
    queries = tokens_near_centres(rng, centres, QUERIES * 32).reshape(QUERIES, 32, DIM)
    root = tmp_path_factory.mktemp("mars")
    np.save(root / "emb.npy", embeddings)
    path = root / "index"
    mars.build(root / "emb.npy", lengths, path, threads=4, config=CONFIG)

    # Exact MaxSim: per query token, the best token of each document, summed over query tokens.
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    sims = queries @ embeddings.T  # (queries, query tokens, tokens)
    maxsim = np.maximum.reduceat(sims, starts, axis=2).sum(axis=1)  # (queries, documents)
    truth = np.argsort(-maxsim, axis=1, kind="stable")[:, :K].astype(np.int64)
    return {
        "path": path,
        "root": root,
        "queries": queries,
        "truth": truth,
        "documents": len(lengths),
        "lengths": lengths,
    }


def test_build_from_array_and_lengths_file(corpus, tmp_path):
    embeddings_file = corpus["root"] / "emb.npy"
    embeddings = np.asfortranarray(np.load(embeddings_file))
    lengths_file = tmp_path / "doclens.npy"
    np.save(lengths_file, corpus["lengths"])
    index_dir = tmp_path / "index"
    passages = [f"段落 {doc_id}\nSecond line" for doc_id in range(corpus["documents"])]

    mars.build(
        embeddings, str(lengths_file), out=index_dir, passages=iter(passages), threads=4,
        config=CONFIG,
    )

    index = mars.Index(index_dir, placement="all_dram", threads=2)
    baseline = mars.Index(corpus["path"], placement="all_dram", threads=2)
    scores, ids = index.search(corpus["queries"], k=K)
    expected_scores, expected_ids = baseline.search(corpus["queries"], k=K)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(scores, expected_scores)
    np.testing.assert_array_equal(index.search_ids(corpus["queries"], k=K), expected_ids)

    disk_ids, disk_texts = index.search_passages(corpus["queries"], k=K)
    memory_ids, memory_texts = baseline.search_passages(corpus["queries"], k=K, passages=passages)
    np.testing.assert_array_equal(disk_ids, expected_ids)
    np.testing.assert_array_equal(memory_ids, expected_ids)
    assert disk_texts == memory_texts == [
        [passages[doc_id] for doc_id in row] for row in ids
    ]
    with pytest.raises(mars.FileError, match="no saved passages"):
        baseline.search_passages(corpus["queries"][0], k=K)

    expected = mars.build_configuration(embeddings_file, corpus["lengths"], config=CONFIG)
    actual = mars.build_configuration(embeddings, lengths_file, config=CONFIG)
    assert actual["partition"] == expected["partition"]

    store = index_dir / "passages.bin"
    with store.open("r+b") as file:
        file.seek(16)  # Bundle ID after the magic and the document count.
        file.write(baseline.info.id.encode("ascii"))
    reopened = mars.Index(index_dir, placement="all_dram", threads=2)
    with pytest.raises(mars.FileError, match="belongs to a different index"):
        reopened.search_passages(corpus["queries"][0], k=K)

    store.unlink()
    with closing(sqlite3.connect(index_dir / "passages.sqlite3")) as db, db:
        db.execute("CREATE TABLE owner (bundle_id TEXT NOT NULL)")
        db.execute("INSERT INTO owner VALUES (?)", (index.info.id,))
        db.execute("CREATE TABLE passages (doc_id INTEGER PRIMARY KEY, text TEXT NOT NULL)")
        db.executemany("INSERT INTO passages VALUES (?, ?)", enumerate(passages))
    legacy_ids, legacy_texts = reopened.search_passages(corpus["queries"], k=K)
    np.testing.assert_array_equal(legacy_ids, expected_ids)
    assert legacy_texts == disk_texts


@pytest.mark.parametrize("passages", [[], ["one", "extra"], [None], "one"])
def test_invalid_passages_do_not_publish_index(tmp_path, passages):
    index_dir = tmp_path / "index"
    with pytest.raises(mars.InvalidArgumentError, match="passage"):
        mars.build(np.zeros((1, DIM), dtype=np.float32), [1], index_dir, passages=passages)
    assert list(index_dir.iterdir()) == []


def test_info(corpus):
    index = mars.Index(corpus["path"], threads=2)
    info = index.info
    assert info.dim == DIM and info.num_documents == corpus["documents"]
    assert info.num_tokens == TOKENS and info.num_leaves == LEAVES
    assert info.placement == "ram,ram,ssd" and info.threads == 2 and info.lanes == 1
    assert info.kernels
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


def exact_top(queries, corpus_root, lengths):
    embeddings = np.load(corpus_root / "emb.npy")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    maxsim = np.maximum.reduceat(queries @ embeddings.T, starts, axis=2).sum(axis=1)
    return np.argsort(-maxsim, axis=1, kind="stable")[:, :K].astype(np.int64)


@pytest.mark.parametrize("tokens", [16, 64])
def test_query_lengths(corpus, tokens):
    """16- and 64-token queries: recall against exact MaxSim, and the same results as an
    equivalent query of another length (zero rows add nothing to any score)."""
    index = mars.Index(corpus["path"], "all_dram", threads=2)
    q32 = corpus["queries"]
    if tokens == 16:
        queries = q32[:, :16]
        same = np.concatenate([queries, np.zeros_like(queries)], axis=1)
    else:
        queries = np.concatenate([q32, np.roll(q32, 1, axis=0)], axis=1)  # two queries' tokens
        same = None
    settings = dict(k=K, n_probe=LEAVES, k_doc=2000, c_shortlist=0.99)
    _, ids = index.search(queries, **settings)
    assert ids.shape == (QUERIES, K)
    truth = exact_top(queries, corpus["root"], corpus["lengths"])
    assert mars.recall(ids, truth) >= 0.95
    if same is not None:
        np.testing.assert_array_equal(index.search(same, **settings)[1], ids)
    padded = np.concatenate([q32, np.zeros_like(q32)], axis=1)  # 64 tokens, half zero
    np.testing.assert_array_equal(
        index.search(padded, **settings)[1], index.search(q32, **settings)[1]
    )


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
    # Settings belong to the query length they were tuned with.
    with pytest.raises(mars.InvalidArgumentError):
        index.search(corpus["queries"][:, :16], k=K, target_recall=0.9)


def test_errors(corpus, tmp_path):
    index = mars.Index(corpus["path"], threads=2)
    with pytest.raises(mars.InvalidArgumentError) as wrong_shape:
        index.search(np.zeros((2, 24, DIM), np.float32))  # 16, 32 or 64 tokens per query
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
