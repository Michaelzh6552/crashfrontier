# Validate a new data source {#ingest-validation-checklist}

Before running a time series, check the headers, dates, strike scale and bid–ask
prices on a single expiry. Trace discrepancies back to the source rows before
fitting the model.

The examples read the data path from `CRASHFRONTIER_DATA`. Header and unit checks use a
temporary table or a fixed OptionMetrics header string. See
[Market data](../getting-started/data.md).

## 0. Choose a reader {#0-entry-point}

Choose the [reader](index.md) that matches your file layout or in-memory table.

| Symptom | What to check |
|---|---|
| `Dataset` has no attribute `from_files` | Use `Dataset.from_directory` for discovery or `Dataset(...)` for explicit paths. |
| `no option tables in directory ...` | If the files are under `RAW_DATA/`, use `Dataset.from_directory` to include that subdirectory. |
| `describe()["forwards"] is None` despite a forward file | Pass the forward path to the constructor or scan the directory with `from_directory`. |
| `multiple forwards tables` | Specify the intended table with `forwards=`. |
| `in-memory option source cannot be serialized` | A dataset built with `from_frames` has no file specification. The series runs with one worker. |

## 1. Headers and classification

Check that the header maps to `date`, `expiry`, `cp_flag`, `strike`, `bid`
and `ask`. In the 38-column OptionMetrics example the settlement column
is `am_settlement`.

```python
from crashfrontier import ColumnMap

header = (
    "secid,date,symbol,symbol_flag,exdate,last_date,cp_flag,strike_price,"
    "best_bid,best_offer,volume,open_interest,impl_volatility,delta,gamma,vega,"
    "theta,optionid,cfadj,am_settlement,contract_size,ss_flag,forward_price,"
    "expiry_indicator,root,suffix,cusip,ticker,sic,index_flag,exchange_d,class,"
    "issue_type,industry_group,issuer,div_convention,exercise_style,am_set_flag"
)
mapping = ColumnMap.detect(header.split(","))
assert mapping.expiry == "exdate"
assert mapping.strike == "strike_price"
assert mapping.bid == "best_bid"
assert mapping.ask == "best_offer"
assert mapping.am_settlement == "am_settlement"
print("headers OK", mapping.rename_map())
```

On your own files, run `ColumnMap.detect(peek_columns(path))` or
`ColumnMap.detect(df.columns)`, and `classify_table(path)` on each table
under `CRASHFRONTIER_DATA` (or `/path/to/market-data`). If a required field
is missing, read the aliases listed in `SchemaError` and use `overrides` or
rename the header; do not edit data rows.

## 2. `describe()`: format, scale, auxiliary sources

```python
import os
from pathlib import Path
from crashfrontier import Dataset

root = Path(os.environ["CRASHFRONTIER_DATA"])
ds = Dataset.from_directory(root)
info = ds.describe()
print(info["date_format"], info["strike_scale"], info["options"]["kind"])
print(info["forwards"], info["rates"], info["spot"])
```

Check against **your** extract:

- `date_format` matches the file. Ambiguous `07/05/2017` that you want day-first: rebuild with `dayfirst=True`.
- `strike_scale`: OptionMetrics `strike_price` should be 1000; own index points should be 1. `auto` without a reference can misfire; passing the scale is safer.
- `kind`: uncompressed CSV larger than 512 MiB should be `indexed_text`; see [large-files.md](large-files.md).
- `rates=="zero"` when you thought a FRED-style series was attached: classification failed, or you used the constructor.

If you attached a forward table, a two-column rate series, and an index
spot file, expect `forwards=="table"`, `rates=="series"`, and `spot is True`.

## 3. One day’s `expiries()`

Pick a trading day you know, or the last date in the extract.

```python
import os
from pathlib import Path
from crashfrontier import Dataset

root = Path(os.environ["CRASHFRONTIER_DATA"])
ds = Dataset.from_directory(root)
date = ds.available_dates()[-1]
table = ds.expiries(date)
print(table.to_string(index=False))
assert set(table.columns) == {
    "expiry", "am_settlement", "root", "days", "n_rows",
    "n_put_strikes", "n_call_strikes", "forward", "forward_source",
}
```

Check that `forward` is finite. If `n_rows` is large but `n_put_strikes`
is zero, check the 7–120 day window and the quote filter. A Friday expiry
can have separate rows for PM-settled SPXW and AM-settled SPX contracts.

## 4. Cross-section: `x`, filter report, source names

```python
import os
from pathlib import Path
from crashfrontier import Dataset

root = Path(os.environ["CRASHFRONTIER_DATA"])
ds = Dataset.from_directory(root)
cs = ds.cross_section(ds.available_dates()[-1], target_days=30)
s = cs.summary()
print(s)
print(cs.filter_report)
assert 0.8 < float(cs.quotes["x"].median()) < 1.2
assert cs.filter_report["kept"] == s["n_quotes"]
assert cs.filter_report["kept"] > 0
```

`n_quotes`, rate, spot, and the exact expiry depend on the extract. After
a different file, do not insist on a previous kept count; insist on the
median `x` and that the source names match what you attached (`table` /
`series` if those files classified).

Median `x` near 1000: `strike_scale` was not divided enough. Near 0.001:
divided too much. Do not move the threshold `K` to “line up”.

## 5. Rate units

Table value `5.3` on a FRED-style two-column series: default `percent` →
`0.053`. Table already stores `0.053`: `rate_unit="decimal"`. Zero-curve
nodes are always percent. Constant `rates=0.053` is already a decimal. See
[forwards-rates.md](forwards-rates.md).

```python
from crashfrontier.data.rates import open_rate_source
import pandas as pd

s = open_rate_source(pd.DataFrame({"date": ["2021-07-21"], "rf": [5.3]}), unit="percent")
assert abs(s.rate(pd.Timestamp("2021-07-21"), 30) - 0.053) < 1e-12
z = open_rate_source(
    pd.DataFrame({"date": ["2021-07-21", "2021-07-21"], "days": [7, 365], "rate": [5.0, 7.0]}),
    unit="decimal",
)
assert abs(z.rate(pd.Timestamp("2021-07-21"), 7) - 0.05) < 1e-12
print("rate unit OK")
```

## 6. AM/PM

When the same `expiry` has two rows, pin `am_settlement` before computing.
Automatic choice when omitted: more put strikes, tie → PM.
`ambiguous_settlement` True is fine for exploratory notes; it is not a
final rule unless you also report which side was chosen.

## 7. Filter and infeasibility

Compare that day’s raw row count (`option_rows` or `expiries.n_rows`),
each `filter_report` count, and `kept`.

- `kept==0`: first check a column swap (bid/ask reversed, `dayfirst`, strike scaling), then consider a looser quote filter.
- Large `uncrossed`: the market is crossed, or the map is wrong. Do not batch `ask = bid`.
- If the solver raises `InfeasibleCrossSectionError`, record the date and check
  the forward and settlement. Retain the original market quotes. Replacing
  them with synthetic prices or Black-76 midpoints changes the bounds.

## 8. Large files

For uncompressed options CSV files over 512 MiB, check that
`kind == "indexed_text"` and that the index records the resolved file
path, revision and column settings. The index filename is `{stem}.index.json`
or `{stem}-{hash}.index.json` when stems collide.

Pass file paths directly to the reader to avoid loading the entire table
into memory. Large `.csv.gz` files use `chunk_scan`. Decompress them first
if you need indexed access.

## 9. One day, then a panel

After the cross-section checks, run one day’s `compute_frontier` with the
**same** `quote_filter` / `dayfirst` / `strike_scale` / `rate_unit`. Look
at `mode` (`hard` is the hard-constraint feasible case), quote count, and
probability/loss scale. Then `term_structure` / `frontier_series`.
`from_frames` + `workers>1` falls back to one process; that is expected.

## 10. Test with synthetic quotes {#10-custom-data-loop-no-vendor-extract}

If you have no OptionMetrics, this table proves the entry point works.
Bid/ask are only for a path test.

```python
import pandas as pd
from crashfrontier import ColumnMap, CrossSection, Dataset, QuoteFilter

options = pd.DataFrame(
    {
        "trade_date": ["17/01/2024", "17/01/2024"],
        "maturity": ["16/02/2024", "16/02/2024"],
        "right": ["P", "C"],
        "k": [4300.0, 4800.0],
        "bid_px": [10.0, 11.0],
        "ask_px": [11.0, 12.0],
        "volume": [5, 8],
    }
)
mapping = ColumnMap.detect(
    options.columns,
    overrides={
        "date": "trade_date",
        "expiry": "maturity",
        "cp_flag": "right",
        "strike": "k",
        "bid": "bid_px",
        "ask": "ask_px",
    },
)
ds = Dataset.from_frames(
    options,
    rates=0.053,
    column_map=mapping,
    strike_scale=1.0,
    dayfirst=True,
    quote_filter=QuoteFilter.permissive(),
)
assert ds.available_dates() == [pd.Timestamp("2024-01-17")]
assert ds.describe()["date_format"] == "%d/%m/%Y"
# No forward table, no forward_price, and too few paired strikes: expiries
# forward is NaN and cross_section raises NoEligibleExpiryError. That is
# asking for a real forward, or for from_quotes.
from crashfrontier.errors import NoEligibleExpiryError

try:
    ds.cross_section("17/01/2024", days=30)
    raise SystemExit("without a forward this panel should not be eligible")
except NoEligibleExpiryError:
    pass

cs2 = CrossSection.from_quotes(
    options,
    date="17/01/2024",
    expiry="16/02/2024",
    forward=4790.5,
    rate=0.053,
    column_map=mapping,
    strike_scale=1.0,
    dayfirst=True,
    quote_filter=QuoteFilter.permissive(),
)
assert cs2.forward_source == "user"
assert 0.8 < float(cs2.quotes["x"].median()) < 1.2
print("custom path OK", cs2.summary())
```

`17/01/2024` is 17 January with `dayfirst` left unset, because 17 is not a
month. `dayfirst=True` in the listing selects the same day. `from_quotes`
`x` is near 1. If `from_frames` fails for lack of a forward, add a real
forward table or use `from_quotes(..., forward=F)`. Do not duplicate the
put/call pair to fill in parity.

## Page index

| Check | Page |
|---|---|
| Directory vs constructor | [from-directory.md](from-directory.md) |
| In-memory multi-day tables | [from-frames.md](from-frames.md) |
| One day, one expiry | [from-quotes.md](from-quotes.md) |
| Suffixes and aliases | [formats-columns.md](formats-columns.md) |
| Dates / scale / settlement | [dates-strikes.md](dates-strikes.md) |
| Forward chain and rates | [forwards-rates.md](forwards-rates.md) |
| `filter_report` | [filters.md](filters.md) |
| Large-file date index | [large-files.md](large-files.md) |
