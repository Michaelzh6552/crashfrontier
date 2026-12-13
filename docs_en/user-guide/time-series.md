# Time series {#time-series-several-observation-dates}

Track the risk-neutral frontier at weekly intervals in the first quarter of 2017.
Each calculation uses the expiry closest to 30 days within the specified window.

## Run

Set `CRASHFRONTIER_DATA` to your [quote directory](../getting-started/data.md).
If a sample date is missing, choose one from `ds.available_dates()`. The short run covers the first two sampled weeks. Allow more time for the full quarter.

Save the script as `time_series_run.py` and run `python time_series_run.py`.

```python
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from crashfrontier import Dataset, frontier_series, plot_time_series, save_figure
from crashfrontier.series import pick_dates


def main() -> None:
    output = Path("outputs/user-guide/time-series")
    output.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_directory(Path(os.environ["CRASHFRONTIER_DATA"]))

    picked = pick_dates(
        ds.available_dates(),
        start="2017-01-01",
        end="2017-03-31",
        freq="W",
    )
    print("weekly sample (Wednesday first, then Tue, Thu, Mon, Fri):")
    print([stamp.date() for stamp in picked])

    # Short run: first two weeks to confirm the pipeline. Use dates=picked for the full quarter.
    table = frontier_series(
        ds,
        dates=picked[:2],
        K=0.90,
        gamma=0,
        target_days=30,
        window=(20, 45),
        snap="backward",
        on_error="skip",
        workers=1,
    )
    cols = [
        "requested_date",
        "date",
        "expiry",
        "days",
        "am_settlement",
        "prob_lo",
        "prob_hi",
        "loss_lo",
        "loss_hi",
        "depth_lo",
        "depth_hi",
        "error",
    ]
    print(table[cols].to_string(index=False))

    csv_path = Path("outputs/user-guide/time-series.csv")
    table.to_csv(csv_path, index=False)
    for value in ("prob", "loss", "depth"):
        fig = plot_time_series(table, value=value)
        save_figure(fig, Path(f"{output}_{value}"), formats=("png", "pdf"))
    print("wrote", csv_path.resolve())


if __name__ == "__main__":
    main()
```

For the full 2017Q1 (about 13 weekly points if those dates exist), replace `dates=picked[:2]` with either of:

```python
table = frontier_series(
    ds,
    start="2017-01-01",
    end="2017-03-31",
    freq="W",
    K=0.90,
    gamma=0,
    target_days=30,
    window=(20, 45),
    snap="backward",
    on_error="skip",
    workers=1,
)
```

`workers>1` calls `ds.spec()` and rebuilds the dataset in child processes; in-memory tables fall back to a single process. File-backed sources can use `workers=2`. `cache_path="outputs/user-guide/time-series-cache.csv"` is a result checkpoint, not the option date-index directory.

`cache_path` and CLI `--resume` reuse a successful row only for the same
requested date, data, and calculation settings. These include \(K\),
`gamma`, quote set, support cap, cross-section selection, parsing options,
filters, rates, and the version of the feasibility checks. Rows with errors
or missing or outdated signatures are recomputed.

For in-memory tables the signature uses the table contents. For files it
uses the resolved paths and file metadata, including size and nanosecond
timestamps. This avoids rereading a large option file to compute a hash.
If your storage system can replace content without changing any of that
metadata, start a fresh checkpoint. The option date index is separate.

## How to read the result

```text
frontier_series(ds, dates=None, *, start=None, end=None, freq="W", K=0.9, gamma=0,
                quote_set=None, days=None, target_days=30, window=(20, 45),
                am_settlement=None, snap="backward", workers=1,
                cache_path=None, on_error="skip", **frontier_kwargs)
```

- Choose either `dates` or `start/end/freq`. Without `dates`, `pick_dates` is used.
- `freq`: `D` / `W` / `M` / `Q`. Weekly sampling prefers Wednesday, then Tuesday, Thursday, Monday, Friday. Month and quarter take the last date with data in the period.
- `snap`: `backward`, `forward`, or `None`. If the requested date is missing from the option source, the default snaps to the past; `None` raises `NoSuchDateError`.
- Do not pass `days` and `target_days` together: once `days` is set, the target window is unused.
- `on_error="skip"` writes the failure into `error` and continues; `"raise"` stops immediately.
- Extra columns: `requested_date`, `error`.

The SPX contract closest to 30 days may settle in the morning. Setting `am_settlement=0` restricts the sample to afternoon contracts and can leave a date without an eligible expiry.

`plot_time_series(table, value="prob"|"loss"|"depth")` puts dates on the horizontal axis. Probability and depth are %. Loss is in basis points (bp): 1 basis point = 0.01 percentage points = 0.0001; 100 bp = 1%. The loss axis spells out “basis points”. Points with a non-empty `error` or NaN depth drop out of that band. The band is light and the midline is the darker line. Optional `overlay=` stacks a series on the right axis.

The first two weekly points from `pick_dates` in 2017Q1 are `2017-01-04` and `2017-01-11` (Wednesday preferred); both days are 30-day afternoon sessions:

| requested_date | days | am_settlement | prob_lo | prob_hi |
|---|---:|---:|---:|---:|
| 2017-01-04 | 30 | 0 | 0.010004 | 0.016505 |
| 2017-01-11 | 30 | 0 | 0.006253 | 0.015069 |

The script writes `outputs/user-guide/time-series.csv` and `time-series_prob` / `_loss` / `_depth` PNG and PDF. The full quarter runs from about `2017-01-04` to `2017-03-29`, 13 weekly points; a few days may have `am_settlement=1`.

<div class="cf-example-gallery">
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/09_time_series_prob.png" width="2214" height="978" alt="Crash-probability time-series bounds" loading="lazy">
    <figcaption>Weekly probability bounds from 4 to 18 January 2017. Each observation uses K = 0.90, γ = 0 and an expiry close to 30 days. The table above covers the first two dates.</figcaption>
  </figure>
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/09_time_series_loss.png" width="2214" height="977" alt="Expected crash-loss time-series bounds" loading="lazy">
    <figcaption>Weekly expected loss in basis points for the same three dates in January 2017.</figcaption>
  </figure>
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/09_time_series_depth.png" width="2214" height="978" alt="Conditional-depth time-series bounds" loading="lazy">
    <figcaption>Weekly conditional depth as a percentage of the forward price, 4–18 January 2017.</figcaption>
  </figure>
</div>

## Options

| Task | Call |
|---|---|
| Every trading day | `freq="D"` |
| Last date with data in each month | `freq="M"` |
| Pin calendar days to expiry | `days=30` without `window` |
| Physical series | `gamma=2, quote_set="put_wing", support_cap=5.0` (much slower) |
| Resume from a checkpoint | `cache_path="outputs/user-guide/series_cache.csv"` |
| Stop on failure | `on_error="raise"` |
| Overlay spot on the right axis | Build a date-indexed `Series`, then `plot_time_series(..., overlay=spot, overlay_label="Spot")` |

## Common errors

- **Expecting one call to write three figures.** In Python, loop over `value`.
- **`workers>1` with `Dataset.from_frames`.** The object cannot be serialized and falls back to 1.
- **Treating `cache_path` as the option date-index directory.** `cache_path` is a result CSV. The date-byte index of a large option file is a separate `{cache_dir}/{stem}.index.json` (a path hash is added when one dataset opens several files with the same stem).
- **Sunday request date with `snap=None`.** Immediate `NoSuchDateError`.
- **A completely blank depth figure.** Check whether `depth_lo` is all NaN in the CSV, and whether `error` is non-empty.
