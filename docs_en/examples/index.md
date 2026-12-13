---
hide:
  - navigation
---

# Examples

Start with 18 synthetic put quotes and a 14-day expiry. The first script
computes the frontier, plots it and saves the results. The SPX examples
use OptionMetrics data.

## Figure gallery

<div class="cf-example-gallery">
  <a class="cf-example-card" href="#figure-synthetic-frontier">
    <img src="../assets/images/examples/00_synthetic_frontier.png" width="2202" height="967" alt="Self-contained synthetic risk-neutral crash frontier" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>First frontier</strong>
      <small>18 synthetic puts · 14 days</small>
    </span>
  </a>
  <a class="cf-example-card" href="#figure-risk-neutral-nested">
    <img src="../assets/images/examples/02_risk_neutral_nested.png" width="2202" height="967" alt="Three nested quote-set layers" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>Nested quote sets</strong>
      <small>SPX · 5 July 2017 · 14 days</small>
    </span>
  </a>
  <a class="cf-example-card" href="#figure-gamma2">
    <img src="../assets/images/examples/04_gamma2.png" width="2201" height="967" alt="Physical gamma=2 crash frontier" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>Physical measure, γ = 2</strong>
      <small>SPX · 25 March 2020 · 30 days</small>
    </span>
  </a>
  <a class="cf-example-card" href="#figure-full-report">
    <img src="../assets/images/examples/05_full_report.png" width="2802" height="2131" alt="2-by-2 report" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>Full report</strong>
      <small>Three quote sets · Four panels</small>
    </span>
  </a>
  <a class="cf-example-card" href="#figure-threshold-profile">
    <img src="../assets/images/examples/08_threshold_profile.png" width="2202" height="942" alt="Threshold-profile bands" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>Threshold profile</strong>
      <small>Four thresholds · 14 days</small>
    </span>
  </a>
  <a class="cf-example-card" href="#figure-time-series-prob">
    <img src="../assets/images/examples/09_time_series_prob.png" width="2214" height="978" alt="Weekly crash-probability band" loading="lazy">
    <span class="cf-example-card__copy">
      <strong>Time series</strong>
      <small>Weekly · 4–18 January 2017</small>
    </span>
  </a>
</div>

---

## Synthetic risk-neutral example {#synthetic-risk-neutral}

[Install Crash Frontier](../getting-started/install.md), save the script as
`synthetic_frontier.py` and run `python synthetic_frontier.py`. It generates
its own quotes.

At a threshold of \(K=0.90\), a crash means the index finishes at or below
90% of its forward price. To price the puts, the script assigns symmetric
probabilities to seven values of \(X=S_T/F\) around 1. This gives
\(\mathbb{E}[X]=1\). With \(F=1\) and \(r=0\), a put with strike \(k\)
has a midprice of \(\mathbb{E}[(k-X)_+]\).

All 18 strikes fall within the default log-moneyness range
\([-0.35,0.05]\). The 14-day expiry also falls within the default window
of 7 to 120 days.

```python
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crashfrontier import (
    CrossSection,
    compute_frontier,
    plot_frontier_panels,
    save_figure,
    write_frontier,
)

atoms = np.array([0.60, 0.75, 0.88, 1.00, 1.12, 1.25, 1.40])
mass = np.array([0.05, 0.10, 0.15, 0.40, 0.15, 0.10, 0.05])
assert np.isclose(mass.sum(), 1.0)
assert np.isclose(float(mass @ atoms), 1.0)

strikes = np.round(np.linspace(0.71, 1.05, 18), 4)
mid = np.array([float(np.sum(mass * np.maximum(k - atoms, 0.0))) for k in strikes])
half = 0.001 + 0.04 * mid
quotes = pd.DataFrame(
    {
        "strike": strikes,
        "cp_flag": "P",
        "bid": np.maximum(mid - half, 0.0),
        "ask": mid + half,
        "volume": 10,
    }
)

cs = CrossSection.from_quotes(
    quotes,
    date="2024-01-17",
    expiry="2024-01-31",
    forward=1.0,
    rate=0.0,
)
print(cs.summary())

frontier = compute_frontier(cs, K=0.90)
print(frontier.describe())

out = Path("outputs/synthetic_frontier")
fig = plot_frontier_panels(frontier)
written = save_figure(fig, out)
plt.close(fig)
written.extend(write_frontier(frontier, out))
for path in written:
    print("wrote", path)
```

**Terminal output**

```text
{'date': Timestamp('2024-01-17 00:00:00'), 'expiry': Timestamp('2024-01-31 00:00:00'), 'am_settlement': 0, 'root': '', 'days': 14, 'tau': 0.038356164383561646, 'forward': 1.0, 'forward_source': 'user', 'rate': 0.0, 'rate_source': 'user', 'discount': 1.0, 'spot': nan, 'n_quotes': 18, 'n_puts': 18, 'n_calls': 0, 'n_put_strikes': 18, 'n_call_strikes': 0, 'ambiguous_settlement': False}
2024-01-17 → 2024-01-31 (14d)  K=0.90  γ=0
quote_set=put_wing  n_quotes=18  n_strikes=18
F=1 (user)  D=1  support_cap=none
mode=hard  method=hull  status=edges_certified  dimension=2
prob=[0.1402, 0.373]  loss=[0.02983, 0.03532]  depth=[0.0799732, 0.212767]
area=0.00349424  area_outer=0.00349424  area_ratio=0.650453  interior_ok=True  interior_margin=0.5
wrote outputs/synthetic_frontier.pdf
wrote outputs/synthetic_frontier.png
wrote outputs/synthetic_frontier_summary.csv
wrote outputs/synthetic_frontier_vertices.csv
wrote outputs/synthetic_frontier_halfplanes.csv
wrote outputs/synthetic_frontier_quotes.csv
wrote outputs/synthetic_frontier.json
```

<figure class="cf-example-figure" id="figure-synthetic-frontier">
  <img src="../assets/images/examples/00_synthetic_frontier.png" width="2202" height="967" alt="Output of the complete synthetic risk-neutral example" loading="lazy">
  <a class="cf-figure-code" href="#synthetic-risk-neutral">View code <span aria-hidden="true">↑</span></a>
  <figcaption>Risk-neutral bounds from 18 synthetic puts with 14 days to expiry and K = 0.90.</figcaption>
</figure>

With the full put wing, crash probability lies between **14.02% and 37.30%**.
To reproduce the three intervals at the top of the page, add
`from crashfrontier import nested_frontiers` and call
`nested_frontiers(cs, K=0.90)` after constructing `cs`.

The calculation uses the risk-neutral measure (γ = 0) with no upper
support cap. Tables report probability, loss and depth as decimals.
The plots show probability and depth as percentages and loss in basis
points. A loss of `0.0001` equals one basis point.

Pass a filename without an extension to `save_figure` and `write_frontier`.
The first saves a PNG and a PDF. The second exports the summary, vertices,
half-planes and quotes as CSV files along with a JSON file.

See [First crash frontier](../getting-started/first-frontier.md) for a
guide to the panels and [Risk-neutral frontier](../user-guide/risk-neutral.md)
for the bounds behind them.

---

## Your own quote directory {#your-directory}

Set `CRASHFRONTIER_DATA` to your [market data directory](../getting-started/data.md).
This script lists the available dates and picks the latest one. If the
quotes include a volume column, the default filter keeps rows with
`volume >= 1`.

```python
import os
from pathlib import Path

from crashfrontier import Dataset, compute_frontier

DATA_ROOT = Path(os.environ["CRASHFRONTIER_DATA"])
ds = Dataset.from_directory(DATA_ROOT)
print(ds.describe())

dates = ds.available_dates()
print(dates[0].date(), dates[-1].date(), "n_dates", len(dates))

date = dates[-1]
print(ds.expiries(date).to_string(index=False))

cs = ds.cross_section(date, target_days=30)
print(cs.summary())

frontier = compute_frontier(cs, K=0.90)
print(frontier.describe())
```

Choose one of `expiry`, `days` or `target_days` when calling `cross_section`.
Check `expiries` first, since AM and PM contracts trade separately.
If the latest date has no expiry close to 30 days, try another date
or specify an expiry. Use `nearest_date` to find the closest trading date.

See [Select a cross-section](../user-guide/select-cross-section.md) for
the selection rules. [Reading a directory](../data-guide/from-directory.md)
covers the directory layout and cache. For column names and IvyDB strike
scaling, see [CrossSection.from_quotes](../data-guide/from-quotes.md).

---

## SPX examples {#other-calls}

The remaining figures use OptionMetrics SPX quotes. The package does
not include these data. If a date is missing from your extract,
substitute one from `available_dates()`.

### Physical measures (γ = 1, 2) {#physical-gamma}

The contracts in this example traded on **25 March 2020** and settled
in the afternoon exactly 30 calendar days later. The script uses the
put wing and a finite support cap for both values of γ.

For γ > 0, the default `full_otm` includes calls as well as puts.
Restricting the calculation to `put_wing` changes the constraints and
can change the bounds. The axes show \(q_{\gamma,K}\) and
\(\ell_{\gamma,K}\). If the solver cannot certify the depth endpoints,
`depth_lo` and `depth_hi` may be missing even when the joint set is available.

```python
import os
from pathlib import Path

from crashfrontier import Dataset, compute_frontier

ds = Dataset.from_directory(Path(os.environ["CRASHFRONTIER_DATA"]))
cs = ds.cross_section("2020-03-25", days=30, am_settlement=0)
g1 = compute_frontier(cs, 0.90, gamma=1, quote_set="put_wing", support_cap=5.0)
g2 = compute_frontier(cs, 0.90, gamma=2, quote_set="put_wing", support_cap=5.0)
print(g1.describe())
print(g2.describe())
```

**Sample output** on that slice

| Model | Crash probability | Expected loss | Conditional depth |
|---|---:|---:|---:|
| γ=1, put wing, \(B=5\) | 14.2%–24.3% | 194–250 bp | 7.97%–16.9% |
| γ=2, put wing, \(B=5\) | 8.00%–19.4% | 110–171 bp | 7.21%–15.9% |

<div class="cf-example-gallery cf-example-gallery--two">
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/03_gamma1.png" width="2202" height="967" alt="Physical gamma=1 frontier on 2020-03-25" loading="lazy">
    <figcaption>Log utility (γ = 1). The puts traded on 25 March 2020 and settled on the afternoon of 24 April. The support cap is B = 5.</figcaption>
  </figure>
  <figure class="cf-example-figure" id="figure-gamma2">
    <img src="../assets/images/examples/04_gamma2.png" width="2201" height="967" alt="Physical gamma=2 frontier on 2020-03-25" loading="lazy">
    <a class="cf-figure-code" href="#physical-gamma">View code <span aria-hidden="true">↑</span></a>
    <figcaption>Power utility with γ = 2 and B = 5, using the same 30-day puts with PM settlement.</figcaption>
  </figure>
</div>

See [Physical frontier](../user-guide/physical.md) for the pricing kernel and support cap.

### Nested quote sets {#nested-quote-sets}

The script selects a 14-day expiry from a window of 7 to 21 days on
**5 July 2017**. It starts with `put_pair`, adds nearby strikes in
`local_eight` and finally uses `put_wing`. Each set of constraints
keeps the previous quotes, so the feasible region can only stay the
same or shrink.

```python
import os
from pathlib import Path

from crashfrontier import (
    Dataset,
    binding_quotes,
    nested_frontiers,
    plot_frontier_panels,
    plot_report,
)

ds = Dataset.from_directory(Path(os.environ["CRASHFRONTIER_DATA"]))
cs = ds.cross_section("2017-07-05", target_days=14, window=(7, 21))
fronts = nested_frontiers(
    cs,
    0.90,
    gamma=0,
    sets=("put_pair", "local_eight", "put_wing"),
)
for name, layer in fronts.items():
    print(name)
    print(layer.describe())

fig = plot_frontier_panels(fronts)
wing = fronts["put_wing"]
certificate = binding_quotes(
    cs, wing.K, quote_set=wing.quotes, mode=wing.mode,
    budget=wing.diagnostics["budget"],
    full_strike_count=wing.diagnostics["full_strike_count"],
    support_cap=wing.support_cap,
)
report = plot_report(cs, fronts, certificate=certificate)
```

**Example output**

<div class="cf-example-gallery cf-example-gallery--two">
  <figure class="cf-example-figure" id="figure-risk-neutral-nested">
    <img src="../assets/images/examples/02_risk_neutral_nested.png" width="2202" height="967" alt="Nested risk-neutral quote-set frontiers on 2017-07-05" loading="lazy">
    <a class="cf-figure-code" href="#nested-quote-sets">View code <span aria-hidden="true">↑</span></a>
    <figcaption>Two puts, eight nearby strikes and the full put wing for 5–19 July 2017. Each panel uses K = 0.90 and γ = 0.</figcaption>
  </figure>
  <figure class="cf-example-figure" id="figure-full-report">
    <img src="../assets/images/examples/05_full_report.png" width="2802" height="2131" alt="Full report on the 2017-07-05 nested frontier" loading="lazy">
    <a class="cf-figure-code" href="#nested-quote-sets">View code <span aria-hidden="true">↑</span></a>
    <figcaption>SPX quotes, joint bounds, conditional depth and the dual certificate for 5–19 July 2017, with K = 0.90 and γ = 0.</figcaption>
  </figure>
</div>

`write_frontier(fronts, stem)` combines the layers in each output table.
Passing `certificate=certificate` also writes `_binding.csv`. See
[Quote sets](../user-guide/quote-sets.md) and [Reports](../user-guide/reports.md)
for the contents of each file.

### Scenario check {#scenario-check}

Enter probability and loss as decimals. This example checks a scenario
against the risk-neutral put wing for **5 July 2017** with 14 days to
expiry. The `geometry` field in the dictionary returned by `scenario_check` reports
`inside`, `outside` or `boundary`.

```python
import os
from pathlib import Path

from crashfrontier import Dataset, compute_frontier, portfolio_bound, scenario_check

ds = Dataset.from_directory(Path(os.environ["CRASHFRONTIER_DATA"]))
cs = ds.cross_section("2017-07-05", target_days=14, window=(7, 21))
frontier = compute_frontier(cs, 0.90)
inner = frontier.vertices()
inner = inner.loc[inner["kind"].eq("inner")]
inside = scenario_check(
    cs,
    0.90,
    float(inner["prob"].mean()),
    float(inner["loss"].mean()),
    quote_set="put_wing",
)
print(inside["feasible"], inside["geometry"], inside["method"])

outside = scenario_check(cs, 0.90, 0.9, 0.5, quote_set="put_wing")
print(outside["feasible"], outside["geometry"], outside["method"])

lo, hi = portfolio_bound(cs, 0.90, 1.0, 0.0, quote_set="put_wing")
print("portfolio_bound 1{X<=K}", lo, hi)
```

**Sample output**

```text
True inside lp
False outside lp
portfolio_bound 1{X<=K} 0.0006565 0.0069257
```

<figure class="cf-example-figure">
  <img src="../assets/images/examples/06_scenario_check.png" width="2202" height="967" alt="2017-07-05 frontier used to classify candidate scenario points" loading="lazy">
  <figcaption>The risk-neutral frontier used to check scenarios for 5–19 July 2017. The calculation uses the put wing and K = 0.90.</figcaption>
</figure>

[Scenario check](../user-guide/scenario.md).

### Maturities, thresholds and dates {#term-threshold-series}

On **5 July 2017**, compare the 7-, 14- and 30-day targets at γ = 0
and K = 0.90, then vary the threshold for the 14-day expiry. The weekly
series runs from 4 to 18 January 2017 and selects the expiry closest
to 30 days within a window of 20 to 45 days.

The term structure plots the actual `days` to expiry. If a calculation
fails for a tenor or date, the table records the `error` and the plot
omits that observation.

```python
import os
from pathlib import Path

from crashfrontier import (
    Dataset,
    frontier_series,
    plot_term_structure,
    plot_threshold_profile,
    plot_time_series,
    term_structure,
    threshold_profile,
)

ds = Dataset.from_directory(Path(os.environ["CRASHFRONTIER_DATA"]))
tenor_table, tenor_fronts = term_structure(
    ds, "2017-07-05", tenors=(7, 14, 30), K=0.90, gamma=0
)
print(tenor_table.to_string(index=False))
fig_tenor = plot_term_structure(tenor_table)

cs = ds.cross_section("2017-07-05", target_days=14, window=(7, 21))
thr_table, thr_fronts = threshold_profile(
    cs, (0.80, 0.85, 0.90, 0.95), gamma=0
)
print(thr_table.to_string(index=False))
fig_thr = plot_threshold_profile(thr_table)

series = frontier_series(
    ds,
    start="2017-01-01",
    end="2017-01-18",
    freq="W",
    K=0.90,
    gamma=0,
    target_days=30,
    window=(20, 45),
    snap="backward",
    workers=1,
    on_error="skip",
)
print(series.to_string(index=False))
fig_prob = plot_time_series(series, value="prob")
```

**Sample output**

<div class="cf-example-gallery">
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/07_term_structure.png" width="2202" height="942" alt="Term structure on 2017-07-05" loading="lazy">
    <figcaption>Risk-neutral bounds on 5 July 2017 for target maturities of 7, 14 and 30 days, with K = 0.90.</figcaption>
  </figure>
  <figure class="cf-example-figure" id="figure-threshold-profile">
    <img src="../assets/images/examples/08_threshold_profile.png" width="2202" height="942" alt="Threshold profile on the 2017-07-05 14-day cross-section" loading="lazy">
    <a class="cf-figure-code" href="#term-threshold-series">View code <span aria-hidden="true">↑</span></a>
    <figcaption>Risk-neutral bounds at four thresholds from 0.80 to 0.95 for the 14-day expiry on 5 July 2017.</figcaption>
  </figure>
  <figure class="cf-example-figure" id="figure-time-series-prob">
    <img src="../assets/images/examples/09_time_series_prob.png" width="2214" height="978" alt="Weekly crash probability in early January 2017" loading="lazy">
    <a class="cf-figure-code" href="#term-threshold-series">View code <span aria-hidden="true">↑</span></a>
    <figcaption>Weekly probability bounds from 4 to 18 January 2017. Each observation uses K = 0.90, γ = 0 and an expiry close to 30 days.</figcaption>
  </figure>
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/09_time_series_loss.png" width="2214" height="977" alt="Weekly expected crash loss in early January 2017" loading="lazy">
    <figcaption>Weekly expected loss in basis points for the same three dates in January 2017.</figcaption>
  </figure>
  <figure class="cf-example-figure">
    <img src="../assets/images/examples/09_time_series_depth.png" width="2214" height="978" alt="Weekly conditional depth in early January 2017" loading="lazy">
    <figcaption>Weekly conditional depth as a percentage of the forward price, 4–18 January 2017.</figcaption>
  </figure>
</div>

For a shorter test run, narrow the date range with `start` and `end`.
Leave `am_settlement` unset to consider both morning and afternoon contracts.

[Term structure](../user-guide/term-structure.md) ·
[Threshold profile](../user-guide/threshold-profile.md) ·
[Time series](../user-guide/time-series.md). For units and output files, see
[Results and export](../user-guide/results-export.md).
