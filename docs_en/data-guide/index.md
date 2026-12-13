# Data guide

The input format determines where to start. Load a directory or a set of tables
for multiple dates, or supply quotes for a single expiry and a known forward.

[Install the package](../getting-started/install.md) and set
`CRASHFRONTIER_DATA` to your [market data directory](../getting-started/data.md).
The examples use either `/path/to/market-data` or a temporary directory of
sample tables.

## Choose a reader {#there-is-no-datasetfrom_files}

| Input | Entry point | What it reads |
|---|---|---|
| A directory of market data | [`Dataset.from_directory`](from-directory.md) | Identifies tables in the directory or its `RAW_DATA/` subdirectory |
| Known file paths | [`Dataset`](from-directory.md#constructor-dataset-is-not-from_directory) | Opens the paths supplied for options, forwards, rates and spot |
| Several dates in memory | [`Dataset.from_frames`](from-frames.md) | Reads pandas tables directly in Python |
| One date and one expiry | [`CrossSection.from_quotes`](from-quotes.md) | Takes a single quote table and a known forward |

Use `Dataset.from_directory` for automatic discovery. The constructor
expects explicit paths. There is no `Dataset.from_files` method.

## Reading order

1. Identify the [file formats and column names](formats-columns.md).
2. Check the [date format and strike scale](dates-strikes.md).
3. Load a [directory](from-directory.md), [pandas tables](from-frames.md) or [one expiry](from-quotes.md).
4. Verify the [forward and rate](forwards-rates.md) and review the [quote filter](filters.md).
5. For large files, check the [date index](large-files.md).
6. Run the [validation checks](validation-checklist.md) before calling `compute_frontier`.

## Canonical option rows

`Dataset.option_rows(date)` and `canonicalize(...)` emit the same columns.
Required mappings: `date`, `expiry`, `cp_flag`, `strike`, `bid`, `ask`. A
missing required field makes `ColumnMap.detect` raise `SchemaError` with
aliases and the raw header.

| Canonical name | Type | Required | Rule |
|---|---|---|---|
| `date` | midnight `datetime64[ns]` | yes | observation date |
| `expiry` | midnight | yes | expiry |
| `cp_flag` | `"C"` / `"P"` | yes | see `parse_cp_flag` |
| `strike` | float | yes | **already divided by** `strike_scale` |
| `bid` / `ask` | float | yes | same price unit as the underlying |
| `volume` / `open_interest` / `impl_volatility` / `forward_price` | float | no | missing column → all NaN |
| `quote_id` | str | no | missing column → `r{row number}` |
| `am_settlement` | 0 or 1 | no | missing column → inferred from `root` |
| `symbol` / `root` / `expiry_indicator` | str | no | missing → `""` |
| `days` | int | derived | `(expiry - date).days` |

Common OptionMetrics source names: `exdate`, `strike_price`, `best_bid`,
`best_offer`, `optionid`. Full alias table: [formats-columns.md](formats-columns.md).

## Open a directory {#opening-a-directory-you-supply}

`from_directory` classifies one level under the folder you pass and, if it
exists, one level under `RAW_DATA/`. It does not recurse. Replace the path
with your extract, or set `CRASHFRONTIER_DATA`.

```python
from pathlib import Path
from crashfrontier import Dataset

root = Path("/path/to/market-data")

ds = Dataset.from_directory(root)
info = ds.describe()
print(info["options"]["kind"], info["options"]["n_dates"])
print(info["date_format"], info["strike_scale"])
print(info["forwards"], info["rates"], info["spot"])
```

`describe()` reports the date range, strike scale and availability of
forward, rate and spot data.
OptionMetrics IvyDB extracts typically
use `"%Y-%m-%d"` dates and `strike_scale` 1000; a FRED-style two-column rate
file classifies as `"series"`. How `kind` is chosen (for example
`indexed_text` when an uncompressed options CSV exceeds 512 MiB) is in
[large-files.md](large-files.md).

Passing a folder directly to `Dataset` scans only that folder for options.
It skips `RAW_DATA/` and requires explicit paths for forwards, rates and spot.

```python
from crashfrontier.errors import SchemaError

try:
    Dataset(root)
except SchemaError as exc:
    print(exc)  # Options may be in RAW_DATA/.
```

If the filter drops an unexpected number of rows or the model is
infeasible, check `filter_report`, the strike scale, the dates, the
settlement session and the forward source. Preserve the original bid
and ask prices when testing a different [filter](filters.md). The
[validation checklist](validation-checklist.md) covers each step.

## Default settings {#public-defaults-literals-from-source}

| Item | `Dataset` | `CrossSection.from_quotes` |
|---|---|---|
| `strike_scale` | `"auto"` (chosen once from 1/10/100/1000 on first row read, then cached) | `1.0` (**no** auto-detect) |
| `dayfirst` | `None` (ambiguous dates are month-day-year, with a warning) | same |
| `rate_unit` | `"percent"` (two-column rate series only) | none; `rate=` is already a decimal |
| `rate` | from the rate source | `0.0`, `rate_source="user"` |
| `forward` | chain `("table", "column", "parity")` | required argument, `forward_source="user"` |
| `am_settlement` | from the data; the selector may filter further | default `0` (PM) |
| `quote_filter` | `QuoteFilter()`: `min_volume=1`, calendar days `[7, 120]` | the same default filter |

## Source map

| Module | Contents |
|---|---|
| `crashfrontier/data/dataset.py` | `Dataset`, `from_directory`, `from_frames`, `describe` |
| `crashfrontier/data/source.py` | `classify_table`, `open_option_source`, four OptionSource types |
| `crashfrontier/data/schema.py` | `ALIASES`, `ColumnMap`, `canonicalize` |
| `crashfrontier/data/parse.py` | dates, numbers, C/P, settlement, `detect_strike_scale` |
| `crashfrontier/data/forwards.py` / `rates.py` / `spot.py` | auxiliary tables |
| `crashfrontier/data/filters.py` | `QuoteFilter` |
| `crashfrontier/data/cross_section.py` | `CrossSection.from_quotes`, `build_cross_section` |
| `crashfrontier/data/index.py` / `readers.py` | byte-offset date index, table readers |
| `crashfrontier/config.py` | `DEFAULT_MEMORY_LIMIT = 512 * 1024 * 1024`, `DEFAULT_LM_RANGE = (-0.35, 0.05)` |
