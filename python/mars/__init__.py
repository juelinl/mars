"""MARS: multi-vector (ColBERT-style) retrieval on CPUs and SSDs.

Build an index from token embeddings, open it with each part in DRAM or on SSD, tune it for
recall targets, and search it::

    import mars

    index_dir = "my_mars_index"
    mars.build("emb.npy", "doclens.npy", out=index_dir)  # once per corpus
    index = mars.Index(index_dir)                        # the hybrid placement
    index.tune(train_queries, train_ground_truth)        # once per placement; stored with the index
    ids = index.search_ids(queries, k=100, target_recall=0.95)

Queries are arrays of shape (n, t, dim) with t = 16, 32 or 64 token embeddings per query (32 for
ColBERTv2). MARS needs Linux and an x86-64 CPU with AVX-512.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from . import _core

__all__ = [
    "Error",
    "InvalidArgumentError",
    "UnsupportedError",
    "FileError",
    "Index",
    "IndexInfo",
    "IndexContents",
    "IndexFile",
    "MemoryEstimate",
    "TunedSetting",
    "TuningResult",
    "QUERY_TOKENS",
    "PLACEMENTS",
    "build",
    "build_configuration",
    "describe_index",
    "verify_index",
    "estimate_memory",
    "recall",
]

__version__ = _core.version()

#: The query lengths MARS searches: token embeddings per query.
QUERY_TOKENS = (16, 32, 64)

#: The named placements: where the IVF, the flat codes and the residuals live.
PLACEMENTS = {
    "all_dram": "ram,ram,ram",
    "hybrid": "ram,ram,ssd",
    "all_ssd": "ssd,ssd,ssd",
}

PathLike = Union[str, "os.PathLike[str]"]


class Error(RuntimeError):
    """Base class of the errors MARS raises."""


class InvalidArgumentError(Error, ValueError):
    """A bad argument or setting: a wrong shape, a value out of range, an untuned target."""


class UnsupportedError(Error):
    """Something this machine or library version cannot do: a CPU without AVX-512, an index
    written by another version."""


class FileError(Error, OSError):
    """A file that cannot be opened, read or written."""


_core._set_exceptions(Error, InvalidArgumentError, UnsupportedError, FileError)

# The library's messages (what a load placed in DRAM, build progress) go to the "mars" logger.
_logger = logging.getLogger("mars")
_LEVELS = (logging.INFO, logging.DEBUG, logging.WARNING)  # info, progress, warning


def _log(level: int, line: str) -> None:
    _logger.log(_LEVELS[level] if 0 <= level < len(_LEVELS) else logging.INFO, line)


_core._set_log_handler(_log)
atexit.register(_core._set_log_handler, None)


def _placement(placement: str) -> str:
    return PLACEMENTS.get(placement, placement)


def _queries(queries, dim: int) -> np.ndarray:
    array = np.ascontiguousarray(queries, dtype=np.float32)
    if array.ndim == 2:
        array = array[np.newaxis]
    if array.ndim != 3 or array.shape[1] not in QUERY_TOKENS or array.shape[2] != dim:
        raise InvalidArgumentError(
            f"queries must have shape (n, t, {dim}) with t in {QUERY_TOKENS}, "
            f"got {np.shape(queries)}"
        )
    return array


@dataclass(frozen=True)
class IndexInfo:
    """What an open index holds and how it was opened."""

    path: str
    id: str
    dim: int
    num_documents: int
    num_tokens: int
    num_leaves: int
    placement: str
    threads: int
    lanes: int
    kernels: str
    load_ms: float


@dataclass(frozen=True)
class TunedSetting:
    """The fastest setting found for one recall target."""

    target: float
    required: float  # the training recall the target asked for (target plus the margin)
    reachable: bool
    n_probe: int
    k_doc: int
    c_shortlist: float
    recall: float  # measured on the training queries
    qps: float


@dataclass(frozen=True)
class TuningResult:
    gamma: float  # the shortlist's error scale the settings were tuned with
    gamma_fitted: bool
    settings: Tuple[TunedSetting, ...]  # one per target, in order


@dataclass(frozen=True)
class IndexFile:
    path: str
    kind: str
    layout: str
    bits: str
    bytes: int
    crc32c: str


@dataclass(frozen=True)
class IndexContents:
    id: str
    dim: int
    num_documents: int
    num_tokens: int
    num_leaves: int
    files: Tuple[IndexFile, ...]
    tiers: dict  # served part -> layout


@dataclass(frozen=True)
class MemoryEstimate:
    """The DRAM an open index holds, in bytes, from its files' sizes (within 100 MiB of the
    measured resident set). Add the working memory: about 400 MiB plus about 40 MiB per query in
    flight (lane). While opening, an IVF placed in DRAM briefly takes about twice its size."""

    ivf: int
    flat: int
    residual: int
    always: int  # the router, document table and rotation

    def resident(self, placement: str = "hybrid") -> int:
        """The bytes resident under a placement ("hybrid", "all_dram", "all_ssd" or "ram,ram,ssd")."""
        parts = _placement(placement).split(",")
        if len(parts) != 3 or any(p not in ("ram", "ssd") for p in parts):
            raise InvalidArgumentError(f"unknown placement {placement!r}")
        return self.always + sum(
            size for size, where in zip((self.ivf, self.flat, self.residual), parts) if where == "ram"
        )


class Index:
    """An open MARS index.

    Args:
        path: the index directory (from :func:`build`).
        placement: where each part lives: "hybrid" (the default: the filtering parts in DRAM,
            the residuals on SSD), "all_dram", "all_ssd", or three of "ram"/"ssd" for the IVF,
            flat and residual parts, e.g. "ram,ssd,ssd".
        threads: worker threads; 0 uses every CPU this process may use.
        lanes: queries a batch search runs at once, each on threads / lanes threads. Many
            one-thread lanes give the highest throughput; one lane gives the lowest latency.
        device: the SSD read settings: "auto", "i7i", "generic" or a device profile file.

    Searches and tuning on one index run one at a time; the GIL is released while they run.
    """

    def __init__(
        self,
        path: PathLike,
        placement: str = "hybrid",
        *,
        threads: int = 0,
        lanes: int = 1,
        device: str = "auto",
    ):
        self._index = _core._Index.open(
            os.path.abspath(path), _placement(placement), threads, lanes, device
        )
        self._info = IndexInfo(**self._index.info())
        self._passage_reader = None

    @property
    def info(self) -> IndexInfo:
        return self._info

    def search_ids(
        self,
        queries,
        k: int = 100,
        *,
        target_recall: Optional[float] = None,
        n_probe: int = 96,
        k_doc: int = 1800,
        c_shortlist: float = 0.975,
    ) -> np.ndarray:
        """Returns only document IDs, with the same options and ranking as :meth:`search`."""
        return self.search(
            queries,
            k,
            target_recall=target_recall,
            n_probe=n_probe,
            k_doc=k_doc,
            c_shortlist=c_shortlist,
        )[1]

    def search_passages(
        self,
        queries,
        k: int = 100,
        *,
        passages: Optional[Sequence[str]] = None,
        target_recall: Optional[float] = None,
        n_probe: int = 96,
        k_doc: int = 1800,
        c_shortlist: float = 0.975,
    ) -> tuple[np.ndarray, list[list[Optional[str]]]]:
        """Returns ``(ids, texts)`` with one row per query and one entry per rank.

        Reads passages saved by :func:`build` unless a sequence in corpus order is provided.
        Missing results pair an ID of ``-1`` with ``None``. Search options are the same
        as :meth:`search_ids`.
        """
        if passages is not None and (
            isinstance(passages, (str, bytes)) or len(passages) != self._info.num_documents
        ):
            raise InvalidArgumentError(
                f"passages must contain {self._info.num_documents} strings in corpus order"
            )

        ids = self.search_ids(
            queries,
            k,
            target_recall=target_recall,
            n_probe=n_probe,
            k_doc=k_doc,
            c_shortlist=c_shortlist,
        )
        if passages is None:
            from ._passages import _STORE_NAME, _read_legacy_passages

            wanted = list(dict.fromkeys(int(doc_id) for doc_id in ids.flat if doc_id >= 0))
            reader = self._passage_reader
            if reader is None:
                path = os.path.join(self._info.path, _STORE_NAME)
                if os.path.exists(path):
                    reader = _core._PassageReader(path, self._info.id, self._info.num_documents)
                    self._passage_reader = reader
            if reader is None:
                source = _read_legacy_passages(self._info.path, self._info.id, wanted)
            else:
                source = dict(zip(wanted, reader.read(wanted)))
        else:
            source = passages
        texts = [[source[int(doc_id)] if doc_id >= 0 else None for doc_id in row] for row in ids]
        return ids, texts

    def search(
        self,
        queries,
        k: int = 100,
        *,
        target_recall: Optional[float] = None,
        n_probe: int = 96,
        k_doc: int = 1800,
        c_shortlist: float = 0.975,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Searches a batch of queries.

        Args:
            queries: shape (n, t, dim) (or (t, dim) for one query), t = 16, 32 or 64 token
                embeddings per query, float32 or convertible.
            k: results per query.
            target_recall: use the fastest setting :meth:`tune` found for this recall target in
                this placement, k and query length; otherwise n_probe, k_doc and c_shortlist
                are used.
            n_probe: IVF leaves probed per query token (beyond the index's leaves: all of them).
            k_doc: candidates kept after token-level filtering (beyond its documents: all).
            c_shortlist: the shortlist's confidence, in (0.5, 1).

        Returns:
            (scores, ids): arrays of shape (n, k), best first; float32 MaxSim scores and int64
            document ids. A query with fewer than k results pads with score -inf and id -1.
        """
        array = _queries(queries, self._info.dim)
        scores, ids, _ = self._index.search(
            array, k, float(target_recall or 0), n_probe, k_doc, c_shortlist
        )
        return scores, ids

    def tune(
        self,
        queries,
        ground_truth,
        *,
        k: int = 100,
        targets: Sequence[float] = (0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99),
        margin: float = 0.005,
        repeats: int = 3,
        gamma: Optional[float] = None,
        refit_gamma: bool = False,
        write: bool = True,
    ) -> TuningResult:
        """Finds the fastest setting for each recall target, in this placement and at this
        thread and lane count, and lets :meth:`search` take ``target_recall``.

        Args:
            queries: training queries, shape (n, t, dim) with t = 16, 32 or 64: a few hundred
                to a few thousand drawn at random from those you will serve. The settings apply
                to queries of that length.
            ground_truth: shape (n, at least k), their exact top documents by MaxSim, best
                first (-1 pads).
            k: Recall@k and results per query.
            targets: the recall targets.
            margin: a setting qualifies for target T when its training recall is at least
                T + min(margin, (1 - T) / 10).
            repeats: two close finalists are measured this many more times; the median decides.
            gamma: the shortlist's error scale; None uses the index's fitted one, or fits it.
            refit_gamma: fit gamma even when the index has one.
            write: store the settings in the index directory (tuning.json), for later opens.

        Takes minutes: it runs many passes over the queries.
        """
        array = _queries(queries, self._info.dim)
        truth = np.ascontiguousarray(ground_truth, dtype=np.int64)
        if truth.ndim != 2:
            raise InvalidArgumentError("ground_truth must have shape (n, at least k)")
        result = self._index.tune(
            array, truth, k, list(targets), margin, repeats, float(gamma or 0), refit_gamma, write
        )
        return TuningResult(
            gamma=result["gamma"],
            gamma_fitted=result["gamma_fitted"],
            settings=tuple(TunedSetting(**s) for s in result["settings"]),
        )

    def __repr__(self) -> str:
        i = self._info
        return (
            f"mars.Index({i.path!r}, placement={i.placement!r}, documents={i.num_documents}, "
            f"threads={i.threads}, lanes={i.lanes})"
        )


def _embeddings_file(embeddings: Union[PathLike, np.ndarray], directory: str) -> str:
    if isinstance(embeddings, (str, os.PathLike)):
        return os.fspath(embeddings)
    if (
        not isinstance(embeddings, np.ndarray)
        or embeddings.ndim != 2
        or embeddings.size == 0
        or embeddings.dtype.kind != "f"
        or embeddings.dtype.itemsize not in (2, 4)
    ):
        raise InvalidArgumentError(
            "embeddings must be a file path or a nonempty float16 or float32 array of shape "
            "(tokens, dim)"
        )
    path = os.path.join(directory, "embeddings.npy")
    np.save(
        path,
        np.ascontiguousarray(embeddings, dtype=embeddings.dtype.newbyteorder("<")),
        allow_pickle=False,
    )
    return path


def _document_lengths_file(document_lengths, directory: str) -> str:
    if isinstance(document_lengths, (str, os.PathLike)):
        source = os.fspath(document_lengths)
        if os.path.splitext(source)[1].lower() != ".npy":
            return source
        try:
            lengths = np.lib.format.open_memmap(source, mode="r")
        except OSError as error:
            raise FileError(f"cannot read document lengths from {source}: {error}") from error
        except (ValueError, EOFError) as error:
            raise InvalidArgumentError(f"invalid document lengths file {source}: {error}") from error
    else:
        lengths = np.asarray(document_lengths)
    invalid_counts = "document_lengths must be positive integer token counts, one per document"
    if (
        lengths.ndim != 1
        or lengths.size == 0
        or lengths.dtype.kind not in "biuf"
        or not (lengths > 0).all()
    ):
        raise InvalidArgumentError(invalid_counts)
    limit = np.iinfo(np.int32).max
    if len(lengths) > limit or lengths.max().item() > limit:
        raise InvalidArgumentError("document_lengths do not fit the int32 file format")
    counts = lengths.astype("<i4", copy=False)
    if lengths.dtype.kind == "f" and (lengths != counts).any():
        raise InvalidArgumentError(invalid_counts)
    path = os.path.join(directory, "documents.lengths.bin")
    with open(path, "wb") as out:
        np.array([len(counts)], dtype="<i4").tofile(out)
        counts.tofile(out)
    return path


def build(
    embeddings: Union[PathLike, np.ndarray],
    document_lengths: Union[PathLike, np.ndarray, Sequence[int]],
    out: PathLike,
    *,
    passages: Optional[Iterable[str]] = None,
    threads: int = 0,
    shard_roots: Sequence[PathLike] = (),
    config: Optional[dict] = None,
) -> None:
    """Builds an index in directory ``out`` (created if missing; it must not hold an index).

    Args:
        embeddings: every document's tokens in corpus order, as a float16 or float32 NumPy
            array of shape (tokens, dim), a .npy path, or a MARS emb.f16.bin / emb.bin path.
            Arrays are saved to a temporary .npy file for the build.
        document_lengths: each document's token count, as a one-dimensional array, a .npy
            path, or a MARS doclens.bin path.
        out: the index directory.
        passages: optional text, one string per document in corpus order. Text is saved
            alongside the index for :meth:`Index.search_passages`.
        threads: build threads; 0 uses every CPU this process may use.
        shard_roots: two or more directories, one per drive, to stripe the index files over.
        config: overrides of the paper's build configuration, e.g.
            ``{"partition": {"leaves": 1048576}}``.
    """
    with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        mars_lengths = _document_lengths_file(document_lengths, scratch)
        mars_embeddings = _embeddings_file(embeddings, scratch)
        if passages is not None:
            from ._passages import _save_passages

            stack.enter_context(_save_passages(out, passages, mars_lengths))
        _core.build(
            mars_embeddings,
            mars_lengths,
            os.fspath(out),
            threads,
            [os.fspath(r) for r in shard_roots],
            json.dumps(config) if config else "",
            "",
            "mars.build (Python)",
        )


def build_configuration(
    embeddings: Union[PathLike, np.ndarray],
    document_lengths: Union[PathLike, np.ndarray, Sequence[int]],
    *,
    threads: int = 0,
    config: Optional[dict] = None,
) -> dict:
    """The configuration :func:`build` would use for these inputs: the paper's defaults, the
    overrides, and the partition sized from the corpus. Accepts the same input formats."""
    with tempfile.TemporaryDirectory() as scratch:
        mars_lengths = _document_lengths_file(document_lengths, scratch)
        mars_embeddings = _embeddings_file(embeddings, scratch)
        text = _core.build_configuration(
            mars_embeddings, mars_lengths, threads, json.dumps(config) if config else "", ""
        )
    return json.loads(text)


def describe_index(path: PathLike) -> IndexContents:
    """An index's shape, files and served layouts, from its manifest (without opening it)."""
    d = _core.describe_index(os.fspath(path))
    return IndexContents(
        id=d["id"],
        dim=d["dim"],
        num_documents=d["num_documents"],
        num_tokens=d["num_tokens"],
        num_leaves=d["num_leaves"],
        files=tuple(IndexFile(**f) for f in d["files"]),
        tiers=dict(d["tiers"]),
    )


def verify_index(path: PathLike, require_hashes: bool = False) -> None:
    """Recomputes every recorded file hash; raises :class:`Error` on the first mismatch. With
    ``require_hashes``, a file without a hash is an error too."""
    _core.verify_index(os.fspath(path), require_hashes)


def estimate_memory(path: PathLike) -> MemoryEstimate:
    """The DRAM an index needs in each placement, from its files' sizes."""
    return MemoryEstimate(**_core.estimate_memory(os.fspath(path)))


def recall(ids, ground_truth, k: Optional[int] = None) -> float:
    """Recall@k: the mean fraction of each query's first k ground-truth documents found among
    its first k results. ``ids`` is (n, at least k) as :meth:`Index.search_ids` returns it;
    ``ground_truth`` is (n, at least k), best first. k defaults to ids.shape[1]."""
    found = np.asarray(ids)
    truth = np.asarray(ground_truth)
    k = found.shape[1] if k is None else k
    if found.ndim != 2 or truth.ndim != 2 or len(found) != len(truth):
        raise InvalidArgumentError("ids and ground_truth must be 2-D with one row per query")
    if found.shape[1] < k or truth.shape[1] < k:
        raise InvalidArgumentError(f"ids and ground_truth need at least k = {k} columns")
    hits = 0
    for row, want in zip(found[:, :k], truth[:, :k]):
        hits += np.intersect1d(row[row >= 0], want[want >= 0]).size
    return hits / (len(found) * k)
