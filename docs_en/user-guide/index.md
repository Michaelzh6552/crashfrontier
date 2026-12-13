# User guide {#analysis-guide}

Start with a single expiry. Once you have a frontier, you can test a scenario,
compare quote sets or follow the bounds over time.

## Core frontiers

- [Select a cross-section](select-cross-section.md) Pick an expiry and settlement session for a trading date.
- [Risk-neutral frontier](risk-neutral.md) Bound probability and expected loss with the linear program for γ = 0.
- [Physical frontier](physical.md) Compare the power-utility models for γ = 1 and γ = 2.
- [Quote sets](quote-sets.md) Measure how the bounds change as you add strikes and calls.

## Diagnostics and reporting

- [Figures and reports](reports.md) Plot the quotes, frontier, conditional depth and dual certificate.
- [Scenario checks](scenario.md) Test a proposed probability and loss against the observed prices.
- [Export results](results-export.md) Save the tables and convert the units for publication.
- [Troubleshooting](troubleshooting.md) Identify data errors, infeasible models and solver failures.

## Profiles and series

- [Term structure](term-structure.md) Compare several expiries on one trading date.
- [Threshold profile](threshold-profile.md) Vary the threshold while holding the quotes fixed.
- [Time series](time-series.md) Track the same specification across trading dates.

## Output convention

The [first example](../getting-started/first-frontier.md) generates its own
put quotes. To reproduce the historical SPX figures, you need a market
data extract covering the dates and contracts shown.

Data preparation and vendor fields are covered in [Market data](../getting-started/data.md).
