# Index large files {#large-files-and-the-byte-offset-date-index}

For large, uncompressed quote files, a date index lets the reader jump to the rows
for a trading day. The file types and their combined size determine which reader
runs.

`open_option_source` uses a default memory limit of 512 MiB (536,870,912 bytes).
Set `Dataset(..., memory_limit=...)` to change it. A limit of zero lets you test
the indexed reader on a small eligible file.

The reader writes the index to `cache_dir`. Check `Dataset.describe()` for the resolved path.

## How the backend is chosen

Let `kinds = [file_kind(p) for p in paths]`,
`total_size = sum(st_size)`.

| Condition | `describe()["options"]["kind"]` | Class |
|---|---|---|
| argument is already a DataFrame | `frame` | `FrameSource` |
| `total_size <= memory_limit` (any suffix) | `frame` | whole-table `read_table` then `FrameSource` |
| all uncompressed `text` and `total_size > memory_limit` | `indexed_text` | `IndexedTextSource` |
| all `parquet` and above the threshold | `parquet` | `ParquetSource` (filter on the source date column) |
| all in `{text_gz, sas, stata, excel}` and above the threshold | `chunk_scan` | `ChunkScanSource` |
| mixed suffixes on large files | `SchemaError: mixed large option file types` | — |

So an uncompressed options CSV above the threshold → `indexed_text`. The
same content via `pd.read_csv` then `from_frames` tries to load the whole
table. **Large CSVs should stay on a path / `from_directory`.**

`.csv.gz`, even when large, does not get a byte-offset date index
(compressed streams cannot be sliced by offset). It uses `chunk_scan`; each
day may scan the whole file. Opening logs a warning that chunk scans reread
the entire file and that an uncompressed CSV is preferable
(`test_chunk_scan_source_for_gzip`).

## Default cache directory

When `cache_dir is None`: `paths[0].resolve().parent.parent / "CACHE"`.

| Option path | Default cache |
|---|---|
| `/path/to/market-data/RAW_DATA/options.csv` | `/path/to/market-data/CACHE` |
| `/path/to/market-data/options.csv` (options sit directly under the folder) | **one level above** `/path/to/CACHE` |

A flat directory should pass `cache_dir=` so the index stays next to the
files. CLI `--cache` has the same meaning.

`describe()["cache_dir"]`: if the backend has `_cache_dir`, that value is
used; otherwise the value stored on Dataset. A small-file `FrameSource` has
no `_cache_dir`, so the result equals the `cache_dir` you passed (which
may be `None`).

## Uncompressed text: byte-range index

`IndexedTextSource` locates the observation and expiry columns in the header.
The first scan records the byte ranges of complete CSV records for each
raw observation date. Quoted delimiters, escaped quotes, and embedded
newlines stay inside their fields. A date that occurs in several parts of
the file has one range per contiguous run. To fetch a day, the reader
combines the header with those ranges and parses the resulting table.

Version 2 of `{stem}.index.json` also stores the distinct raw expiry keys.
The reader infers the date order across the option files before selecting
a day. Changing `dayfirst` reinterprets the raw keys without rebuilding the
byte ranges. If multiple files have the same stem, a short hash of each
resolved path distinguishes the cache names.

A cache hit requires a matching format version, source path, column
positions, delimiter, and file revision. The revision records size,
modification and change times in nanoseconds, device, and inode. This
avoids scanning the entire file on each open. Python rebuilds stale
indexes on access. If the CLI reports a stale index, run
`crashfrontier index --data /path/to/market-data --force` with the same
column and cache options. The initial scan reports progress in bytes.

## Chunk-scan date cache

`ChunkScanSource` stores raw observation and expiry keys per file in
`{stem}.dates.json`. For `options.csv.gz` the name is `options.csv.dates.json`.
It checks the source revision and column names before reusing the keys.
All chunks use the same date order. Selecting a day still scans the file.

For large Excel files the reader loads a whole sheet at a time. Convert
to uncompressed CSV for repeated date lookups.

## Parquet

Above the threshold, every raw timestamp that normalizes to the requested
calendar day is kept, and the file is read with an `in` filter on those
values. A small parquet still loads whole into `FrameSource`. Requires
`pyarrow`.

## Force the index on a tiny CSV

`memory_limit=0` shows automatic index build, cache hit, and rebuild after
mtime change. The file is a few rows; the backend is the same as for a
multi-gigabyte uncompressed CSV.

```python
import json
import os
from pathlib import Path
import tempfile
import pandas as pd
from crashfrontier import Dataset
from crashfrontier.data.source import IndexedTextSource, open_option_source
from crashfrontier.data.index import load_date_index

body = pd.DataFrame(
    {
        "date": ["2021-07-21", "2021-07-22", "2021-07-21"],
        "exdate": ["2021-08-04", "2021-08-04", "2021-08-04"],
        "cp_flag": ["P", "C", "C"],
        "strike_price": [3900.0, 4100.0, 4000.0],
        "best_bid": [10.0, 9.0, 8.0],
        "best_offer": [10.2, 9.2, 8.2],
        "volume": [4, 5, 6],
    }
)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    csv_path = tmp / "opt.csv"
    cache = tmp / "CACHE"
    body.to_csv(csv_path, index=False)

    source, mapping = open_option_source(
        csv_path, cache_dir=cache, memory_limit=0
    )
    assert isinstance(source, IndexedTextSource)
    assert source.dates() == [pd.Timestamp("2021-07-21"), pd.Timestamp("2021-07-22")]
    day = source.rows("2021-07-21")
    assert len(day) == 2
    assert list(day.columns) == list(body.columns)

    index_path = cache / "opt.index.json"
    assert index_path.is_file()
    payload = json.loads(index_path.read_text())
    assert payload["size"] == csv_path.stat().st_size
    assert payload["delimiter"] == ","
    assert payload["date_column"] == 0
    assert set(payload["ranges"]) == {"2021-07-21", "2021-07-22"}
    assert len(payload["ranges"]["2021-07-21"]) == 2  # noncontiguous

    # second open should not rewrite (mtime unchanged). Dataset uses the same cache.
    mtime_before = index_path.stat().st_mtime
    ds = Dataset(csv_path, rates=0.0, strike_scale=1.0, cache_dir=cache, memory_limit=0)
    assert ds.describe()["options"]["kind"] == "indexed_text"
    assert index_path.stat().st_mtime == mtime_before

    index = load_date_index(csv_path, index_path, date_column=0, delimiter=",")
    assert index.date_column == 0

    stat = csv_path.stat()
    os.utime(csv_path, (stat.st_mtime + 10, stat.st_mtime + 10))
    open_option_source(csv_path, cache_dir=cache, memory_limit=0)
    rebuilt = json.loads(index_path.read_text())
    assert rebuilt["mtime"] != payload["mtime"]
    assert rebuilt["size"] == payload["size"]
    print("index OK", ds.describe()["options"]["kind"], list(payload["ranges"]))
```

`kind=="indexed_text"`; two ranges on the 21st; second open leaves `mtime`
unchanged; advancing the file time changes the `mtime` field in the
payload.

## Your extract (`CRASHFRONTIER_DATA`)

```python
import os
from pathlib import Path
from crashfrontier import Dataset
from crashfrontier.config import DEFAULT_MEMORY_LIMIT

root = Path(os.environ["CRASHFRONTIER_DATA"])
ds = Dataset.from_directory(root)
info = ds.describe()
print(info["options"]["kind"], info["cache_dir"])
print(info["options"]["n_dates"], info["options"]["first_date"], info["options"]["last_date"])
print("threshold bytes", DEFAULT_MEMORY_LIMIT)
```

If the uncompressed options CSV is larger than `DEFAULT_MEMORY_LIMIT`,
`kind` is `indexed_text` and `{stem}.index.json` sits under the resolved
`cache_dir`. Raising `memory_limit` above the size of the files loads the
entire table into memory through `FrameSource`.

`crashfrontier index` writes `{stem}.index.json` under the same rules;
`--force` rebuilds. There is no separate `Dataset.build_index` on the
Python side: opening `IndexedTextSource` calls `load_date_index`.

## Several files concatenated

For uncompressed CSVs with matching columns, the reader takes the union of
all dates. `rows(date)` concatenates matching records in file order. A
column mismatch raises `SchemaError: option file columns do not match`.
