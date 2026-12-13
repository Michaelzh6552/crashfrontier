from __future__ import annotations

import csv
import io
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from crashfrontier.errors import SchemaError

__all__ = [
    "DateIndex",
    "build_date_index",
    "load_date_index",
    "read_rows_by_ranges",
]

INDEX_VERSION = 2
_PROGRESS_EVERY = 1_000_000
_MTIME_ABS_TOL = 1e-6


@dataclass(frozen=True)
class DateIndex:
    source: Path
    size: int
    mtime: float
    delimiter: str
    header: bytes
    date_column: int
    ranges: dict[str, list[tuple[int, int]]]
    expiry_column: int | None = None
    expiry_keys: tuple[str, ...] = ()
    revision: tuple[int, ...] = ()


def file_revision(path: Path) -> tuple[int, ...]:
    """Identify a file revision without scanning the option table on each lookup."""
    info = path.stat()
    return (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino)


def _records(handle, delimiter: str, last_column: int):
    """Yield logical CSV records and exact byte offsets, including embedded newlines."""
    sep = delimiter.encode("utf-8")
    position = 0

    def lines(first):
        nonlocal position
        yield first.decode("utf-8-sig" if position == len(first) else "utf-8")
        for continuation in handle:
            position += len(continuation)
            yield continuation.decode("utf-8")

    for raw in handle:
        position += len(raw)
        if b'"' in raw:
            try:
                fields = next(csv.reader(lines(raw), delimiter=delimiter, strict=True))
            except csv.Error as exc:
                raise SchemaError(f"invalid CSV record ending at byte {position}: {exc}") from exc
            yield fields, position
        else:
            # Keep the common unquoted path independent of the number of trailing fields.
            yield raw.split(sep, last_column + 1), position


def _field(fields, column: int) -> str:
    if column >= len(fields):
        return ""
    value = fields[column]
    return (value.decode("utf-8") if isinstance(value, bytes) else value).strip()


def build_date_index(
    csv_path: Path,
    index_path: Path,
    *,
    date_column: int,
    delimiter: str,
    expiry_column: int | None = None,
) -> DateIndex:
    """Scan an uncompressed text table once and record byte ranges per date."""
    csv_path = Path(csv_path).resolve()
    index_path = Path(index_path)
    revision = file_revision(csv_path)
    size, mtime = _stat(csv_path)
    ranges: dict[str, list[tuple[int, int]]] = {}
    expiries: set[str] = set()
    current_key = ""
    last_column = max(date_column, expiry_column or 0)
    with csv_path.open("rb") as handle:
        records = _records(handle, delimiter, last_column)
        _, header_size = next(records, ([], 0))
        start = position = header_size
        with tqdm(total=size, unit="B", unit_scale=True) as bar:
            for count, (fields, end) in enumerate(records, 1):
                key = _field(fields, date_column)
                if expiry_column is not None:
                    expiries.add(_field(fields, expiry_column))
                if key != current_key:
                    if current_key:
                        ranges.setdefault(current_key, []).append((start, position))
                    current_key = key
                    start = position
                position = end
                if count % _PROGRESS_EVERY == 0:
                    bar.update(position - bar.n)
            if current_key:
                ranges.setdefault(current_key, []).append((start, position))
            bar.update(position - bar.n)
        handle.seek(0)
        header = handle.read(header_size)
    if file_revision(csv_path) != revision:
        raise SchemaError(f"option file changed while indexing: {csv_path}")
    expiries.discard("")
    index = DateIndex(
        source=csv_path,
        size=size,
        mtime=mtime,
        delimiter=delimiter,
        header=header,
        date_column=date_column,
        ranges=ranges,
        expiry_column=expiry_column,
        expiry_keys=tuple(sorted(expiries)),
        revision=revision,
    )
    _write_index(index_path, index)
    return index


def load_date_index(
    csv_path: Path,
    index_path: Path,
    *,
    date_column: int,
    delimiter: str,
    expiry_column: int | None = None,
) -> DateIndex:
    """Load a date index, rebuilding when source, size, mtime, column, or delimiter disagree."""
    csv_path = Path(csv_path)
    index_path = Path(index_path)
    size, mtime = _stat(csv_path)
    if index_path.is_file():
        try:
            index = _read_index(index_path)
        except (OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            index = None
        else:
            if (
                _same_resolved_path(index.source, csv_path)
                and index.revision == file_revision(csv_path)
                and (expiry_column is None or index.expiry_column == expiry_column)
                and index.size == size
                and _mtime_matches(index.mtime, mtime)
                and index.date_column == date_column
                and index.delimiter == delimiter
            ):
                return index
    return build_date_index(
        csv_path,
        index_path,
        date_column=date_column,
        delimiter=delimiter,
        expiry_column=expiry_column,
    )


def read_rows_by_ranges(
    index: DateIndex, raw_date: str, usecols: list[str] | None
) -> pd.DataFrame:
    """Read the raw CSV rows whose byte ranges belong to ``raw_date``."""
    spans = index.ranges.get(raw_date, [])
    chunks = [index.header]
    if spans:
        with Path(index.source).open("rb") as handle:
            for start, end in spans:
                handle.seek(start)
                chunks.append(handle.read(end - start))
    payload = b"".join(chunks)
    return pd.read_csv(
        io.BytesIO(payload),
        sep=index.delimiter,
        usecols=usecols,
        low_memory=False,
        encoding="utf-8-sig",
    )


def _stat(path: Path) -> tuple[int, float]:
    info = Path(path).stat()
    return int(info.st_size), float(info.st_mtime)


def _mtime_matches(stored: float, actual: float) -> bool:
    return math.isclose(stored, actual, rel_tol=0.0, abs_tol=_MTIME_ABS_TOL)


def _same_resolved_path(stored: Path, csv_path: Path) -> bool:
    try:
        return Path(stored).resolve() == Path(csv_path).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _write_index(index_path: Path, index: DateIndex) -> None:
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": INDEX_VERSION,
        "revision": index.revision,
        "expiry_column": index.expiry_column,
        "expiry_keys": index.expiry_keys,
        "source": str(index.source),
        "size": index.size,
        "mtime": index.mtime,
        "delimiter": index.delimiter,
        "header": index.header.decode("latin-1"),
        "date_column": index.date_column,
        "ranges": {
            key: [[start, end] for start, end in spans] for key, spans in index.ranges.items()
        },
    }
    write_json_index(index_path, payload)


def write_json_index(path: Path, payload: dict) -> None:
    """Use a distinct temporary file for each concurrent index builder."""
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False, mode="w", encoding="utf-8"
        ) as handle:
            temp = Path(handle.name)
            json.dump(payload, handle)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _read_index(index_path: Path) -> DateIndex:
    payload = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if payload["version"] != INDEX_VERSION:
        raise ValueError("outdated CSV index")
    ranges: dict[str, list[tuple[int, int]]] = {
        str(key): [(int(start), int(end)) for start, end in spans]
        for key, spans in payload["ranges"].items()
    }
    return DateIndex(
        source=Path(payload["source"]).resolve(),
        revision=tuple(payload["revision"]),
        expiry_column=payload["expiry_column"],
        expiry_keys=tuple(payload["expiry_keys"]),
        size=int(payload["size"]),
        mtime=float(payload["mtime"]),
        delimiter=str(payload["delimiter"]),
        header=str(payload["header"]).encode("latin-1"),
        date_column=int(payload["date_column"]),
        ranges=ranges,
    )
