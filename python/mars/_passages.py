"""Storage for an index's optional passage text."""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from . import FileError, InvalidArgumentError, PathLike, describe_index

_STORE_NAME = "passages.bin"
_HEADER = struct.Struct("<8sQ32s")  # Magic, document count, and vector bundle ID.
_OFFSET = struct.Struct("<Q")  # Relative to the start of the UTF-8 data.


def _encoded_passages(passages: Iterable[str], count: int) -> Iterator[bytes]:
    if isinstance(passages, (str, bytes)):
        raise InvalidArgumentError("passages must contain one string per document")
    received = 0
    for doc_id, passage in enumerate(passages):
        if doc_id >= count:
            raise InvalidArgumentError(f"expected {count} passages but received more")
        if not isinstance(passage, str):
            raise InvalidArgumentError(f"passage {doc_id} must be a string")
        received += 1
        yield passage.encode("utf-8")
    if received != count:
        raise InvalidArgumentError(f"expected {count} passages but received {received}")


@contextmanager
def _save_passages(out: PathLike, passages: Iterable[str], lengths_path: str) -> Iterator[None]:
    directory = Path(out)
    try:
        with open(lengths_path, "rb") as lengths:
            header = lengths.read(4)
        count = int.from_bytes(header, "little", signed=True)
        if len(header) != 4 or count <= 0:
            raise InvalidArgumentError(f"invalid document count in {lengths_path}")
        directory.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=directory)
    except OSError as error:
        raise FileError(f"cannot prepare passage storage in {directory}: {error}") from error

    with scratch:
        staged = Path(scratch.name) / _STORE_NAME
        try:
            data_start = _HEADER.size + (count + 1) * _OFFSET.size
            with staged.open("w+b") as store, tempfile.TemporaryFile(dir=scratch.name) as offsets:
                store.seek(data_start)
                end = 0
                offsets.write(_OFFSET.pack(end))
                for passage in _encoded_passages(passages, count):
                    end += store.write(passage)
                    offsets.write(_OFFSET.pack(end))
                store.seek(_HEADER.size)
                offsets.seek(0)
                shutil.copyfileobj(offsets, store)
        except (OSError, UnicodeError) as error:
            raise FileError(f"cannot save passages in {directory}: {error}") from error

        yield  # The vector build assigns the bundle ID in its manifest.

        bundle_id = describe_index(directory).id.encode("ascii")
        try:
            with staged.open("r+b") as store:
                store.write(_HEADER.pack(b"MARSTXT1", count, bundle_id))
            os.replace(staged, directory / _STORE_NAME)
        except OSError as error:
            raise FileError(
                f"index built but passages could not be published in {directory}: {error}"
            ) from error


def _read_legacy_passages(directory: PathLike, bundle_id: str, wanted: list[int]) -> dict[int, str]:
    path = Path(directory) / "passages.sqlite3"
    if not path.exists():
        raise FileError(
            "index has no saved passages. Build with passages= or pass them to Index.search_passages()."
        )

    import sqlite3

    found = {}
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT bundle_id FROM owner").fetchone() != (bundle_id,):
                raise FileError(f"the passage store at {path} belongs to a different index")
            batch_size = 900  # Below SQLite's historical limit of 999 bound parameters.
            for start in range(0, len(wanted), batch_size):
                batch = wanted[start : start + batch_size]
                parameters = ",".join("?" for _ in batch)
                rows = db.execute(
                    f"SELECT doc_id, text FROM passages WHERE doc_id IN ({parameters})", batch
                )
                found.update(rows)
    except sqlite3.Error as error:
        raise FileError(f"cannot read passages from {path}: {error}") from error
    if len(found) != len(wanted):
        missing = next(doc_id for doc_id in wanted if doc_id not in found)
        raise FileError(f"passage for document {missing} is missing from {path}")
    return found
