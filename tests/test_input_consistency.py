from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from crashfrontier import (
    CrossSection,
    Dataset,
    binding_quotes,
    compute_frontier,
    frontier_series,
    nested_frontiers,
    portfolio_bound,
    scenario_check,
    term_structure,
    threshold_profile,
)
from crashfrontier.data import source
from crashfrontier.data.forwards import ForwardColumn, ForwardTable, ParityForward
from crashfrontier.data.rates import SeriesRate, ZeroCurveRate
from crashfrontier.data.spot import SpotTable
from crashfrontier.errors import SchemaError

DATE = "2024-01-17"
EXPIRY = "2024-01-31"


@pytest.fixture
def panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": DATE,
            "expiry": EXPIRY,
            "forward_price": 1.0,
            "strike": [0.80, 0.85, 0.95, 1.0],
            "bid": [0.01, 0.02, 0.04, 0.06],
            "ask": [0.02, 0.03, 0.06, 0.08],
            "cp_flag": "P",
            "volume": 10,
        }
    )


def _series(ds, path=None, **kwargs):
    return frontier_series(
        ds, dates=[DATE], days=14, on_error="raise", cache_path=path, **kwargs
    ).iloc[0]


@pytest.mark.parametrize("gamma", [0.5, 1.5, -0.01, np.nan, np.inf, True, "0.5"])
def test_gamma_checked_before_selecting_a_model_or_reading_cache(panel, gamma, tmp_path):
    ds = Dataset.from_frames(panel, rates=0.0)
    cs = ds.cross_section(DATE, days=14)
    path = tmp_path / "summary.csv"
    for function, args in (
        (compute_frontier, (cs,)),
        (nested_frontiers, (cs,)),
        (scenario_check, (cs, 0.9, 0.0, 0.0)),
        (binding_quotes, (cs, 0.9)),
        (portfolio_bound, (cs, 0.9, 1.0, 0.0)),
        (threshold_profile, (cs, [])),
        (term_structure, (ds, DATE)),
        (_series, (ds, path)),
    ):
        with pytest.raises(ValueError, match="gamma"):
            function(*args, gamma=gamma)
    assert not path.exists()


@pytest.mark.parametrize("field", ["forward", "strike_scale"])
@pytest.mark.parametrize("invalid", [0, -1, float("inf"), float("nan")])
def test_invalid_normalization(panel, field, invalid):
    args = {"forward": 1.0, "strike_scale": 1.0, field: invalid}
    with pytest.raises(SchemaError, match=field):
        CrossSection.from_quotes(panel, date=DATE, expiry=EXPIRY, **args)
    with pytest.raises(SchemaError, match=field):
        if field == "strike_scale":
            Dataset(panel, strike_scale=invalid)
        else:
            Dataset(panel, rates=0.0).cross_section(DATE, days=14, forward=invalid)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_settlement_labels_are_order_independent(panel, order):
    rows = panel.iloc[:2].assign(settlement=["AM", "pm"], forward_price=[1.05, 1.0]).iloc[order]
    for resolver in (ForwardTable(rows), ForwardColumn(rows)):
        assert resolver.forward(DATE, EXPIRY, 1) == 1.05
        assert resolver.forward(DATE, EXPIRY, 0) == 1.0
    options = pd.concat([panel.assign(settlement=s) for s in ("AM", "PM")], ignore_index=True)
    ds = Dataset(options, forwards=rows, rates=0.0)
    assert ds.cross_section(DATE, days=14, am_settlement=1).forward == 1.05
    assert ds.cross_section(DATE, days=14, am_settlement=0).forward == 1.0


def test_forward_column_groups_by_root_and_settlement(panel):
    groups = [
        panel.assign(root=root, settlement=settlement, forward_price=price)
        for root, settlement, price in [("AA", "PM", 1.0), ("AA", "AM", 1.2), ("BB", "PM", 2.0)]
    ]
    ds = Dataset(pd.concat(groups, ignore_index=True), rates=0.0)
    assert ds.cross_section(DATE, days=14, root="AA", am_settlement=0).forward == 1.0
    assert ds.cross_section(DATE, days=14, root="AA", am_settlement=1).forward == 1.2
    assert ds.cross_section(DATE, days=14, root="BB").forward == 2.0


def test_explicit_files_override_duplicate_auxiliary_tables(panel, tmp_path):
    panel.to_csv(tmp_path / "quotes.csv", index=False)
    for i in (1, 2):
        pd.DataFrame(dict(date=[DATE], expiry=EXPIRY, forward_price=i)).to_csv(
            tmp_path / f"forwards{i}.csv", index=False
        )
        pd.DataFrame(dict(date=[DATE], rate=i)).to_csv(tmp_path / f"rates{i}.csv", index=False)
        pd.DataFrame(dict(date=[DATE], price=i)).to_csv(tmp_path / f"spot{i}.csv", index=False)
    with pytest.raises(SchemaError, match="multiple forwards"):
        Dataset.from_directory(tmp_path)
    ds = Dataset.from_directory(
        tmp_path,
        forwards=tmp_path / "forwards1.csv",
        rates=tmp_path / "rates2.csv",
        spot=tmp_path / "spot1.csv",
    )
    cs = ds.cross_section(DATE, days=14)
    assert (cs.forward, cs.rate, cs.spot) == (1.0, 0.02, 1.0)
    ds = Dataset.from_directory(tmp_path, forwards=None, rates=0.0, spot=None)
    assert ds.cross_section(DATE, days=14).forward_source == "column"


def test_expiry_disambiguates_observation_date_and_lookups(panel):
    rows = panel.assign(date="05/07/2021", expiry="19/07/2021")
    for date in ("05/07/2021", "2021-07-05"):
        cs = CrossSection.from_quotes(rows, date=date, expiry="2021-07-19", forward=1.0)
        assert cs.days == 14 and len(cs.quotes) == len(rows)
    forwards = ForwardTable(rows)
    assert forwards.forward("05/07/2021", "19/07/2021", 0) == 1.0
    assert forwards.prices_on("05/07/2021") == [1.0]

    rows = rows.assign(date="19/06/2021", expiry="05/07/2021")
    calls = rows.assign(cp_flag="C", bid=1 - rows.strike + rows.bid, ask=1 - rows.strike + rows.ask)
    parity = ParityForward(pd.concat([rows, calls], ignore_index=True), discount=1.0)
    for resolver in (ForwardColumn(rows), parity):
        assert resolver.forward("19/06/2021", "05/07/2021", 0) == pytest.approx(1.0)


def test_auxiliary_lookups_reuse_date_order():
    dates = ["05/07/2021", "19/07/2021"]
    rates = pd.DataFrame(dict(date=dates, rate=[1.0, 2.0]))
    for curve in (SeriesRate(rates), ZeroCurveRate(rates.assign(days=30))):
        assert curve.rate(dates[0], 30) == pytest.approx(0.01)
    spot = SpotTable(pd.DataFrame(dict(date=dates, close=[100.0, 110.0])))
    assert spot.spot(dates[0]) == 100.0


def test_invalid_column_forward_does_not_hide_spot_for_strike_scaling(panel):
    rows = panel.assign(forward_price=0.0, strike=panel.strike * 100_000)
    ds = Dataset(rows, spot=pd.DataFrame(dict(date=[DATE], price=100.0)), rates=0.0)
    assert ds.describe()["strike_scale"] == 1000.0
    assert ds.option_rows(DATE).strike.tolist() == [80.0, 85.0, 95.0, 100.0]


@pytest.mark.parametrize("kind", ["frame", "csv", "csv.gz", "parquet"])
def test_calendar_and_expiry_inference_across_days(panel, tmp_path, kind, monkeypatch):
    frame = pd.concat(
        [
            panel.assign(date="11/06/2024", expiry="05/07/2024"),
            panel.assign(date="13/06/2024", expiry="17/07/2024"),
        ],
        ignore_index=True,
    )
    options = frame
    if kind != "frame":
        options = tmp_path / f"quotes.{kind}"
        if kind == "parquet":
            pytest.importorskip("pyarrow")
            frame.to_parquet(options, index=False)
        else:
            frame.to_csv(options, index=False)
    if kind == "csv.gz":
        reader = source.iter_table

        def chunks(*args, **kwargs):
            for batch in reader(*args, **kwargs):
                yield batch.iloc[:4]
                yield batch.iloc[4:]

        monkeypatch.setattr(source, "iter_table", chunks)
    for _ in range(2):
        ds = Dataset(options, rates=0.0, memory_limit=0, cache_dir=tmp_path)
        assert ds.available_dates() == [pd.Timestamp("2024-06-11"), pd.Timestamp("2024-06-13")]
        assert ds.describe()["date_format"] == "%d/%m/%Y"
        rows = ds.option_rows("11/06/2024")
        assert rows.date.eq(ds.available_dates()[0]).all()
        assert rows.expiry.eq(pd.Timestamp("2024-07-05")).all()
        assert rows.days.eq(24).all()


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_quoted_csv_record_offsets_and_strike_units(panel, tmp_path, separator):
    frame = panel.assign(
        strike=panel.strike.map(lambda k: f"${round(k * 1_000_000):,}"),
        bid=panel.bid * 1000,
        ask=panel.ask * 1000,
        forward_price=1000.0,
    )
    frame.insert(0, "issuer", f'上海{separator}"Alpha"\r\nHoldings')
    frame["note"] = f"after{separator}date\nsecond line"
    frame.loc[1, "date"] = "2024-01-18"
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig", sep=separator, lineterminator="\r\n")
    indexed = Dataset(path, rates=0.0, memory_limit=0, cache_dir=tmp_path)
    small = Dataset(path, rates=0.0)
    assert indexed.describe()["strike_scale"] == 1000.0
    for day in indexed.available_dates():
        pd.testing.assert_frame_equal(indexed.option_rows(day), small.option_rows(day))
    assert indexed.option_rows(DATE).strike.tolist() == [800.0, 950.0, 1000.0]


@pytest.mark.parametrize("memory_limit", [0, 1024 * 1024])
def test_resume_reloads_changed_file_even_with_same_size_and_mtime(panel, tmp_path, memory_limit):
    path, cache = tmp_path / "options.csv", tmp_path / "result.csv"
    panel.to_csv(path, index=False)
    ds = Dataset(path, rates=0.0, memory_limit=memory_limit, cache_dir=tmp_path)
    original = _series(ds, cache)
    before = path.stat()
    panel.assign(ask=[0.03, 0.04, 0.07, 0.09]).to_csv(path, index=False)
    assert path.stat().st_size == before.st_size
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    current = _series(ds, cache)
    assert current.prob_hi != pytest.approx(original.prob_hi)
    assert current.prob_hi == pytest.approx(_series(Dataset(path, rates=0.0)).prob_hi)


def test_resume_tracks_auxiliary_frames_and_parse_settings(panel, tmp_path):
    cache = tmp_path / "summary.csv"
    rates = pd.DataFrame(dict(date=[DATE], rate=0.01))
    spot = pd.DataFrame(dict(date=[DATE], price=1.0))
    forwards = pd.DataFrame(dict(date=[DATE], expiry=EXPIRY, forward_price=1.0))

    def run(**kwargs):
        ds = Dataset.from_frames(panel, rates=rates, forwards=forwards, spot=spot, **kwargs)
        return _series(ds, cache)

    assert run().rate == pytest.approx(0.0001)
    assert run(rate_unit="decimal").rate == pytest.approx(0.01)
    rates["rate"] = 2.0
    assert run().rate == pytest.approx(0.02)
    spot["price"] = 1.2
    assert run().spot == pytest.approx(1.2)
    forwards["forward_price"] = 1.01
    assert run().forward == pytest.approx(1.01)
    assert _series(Dataset(panel, rates=0.0), cache).rate == 0.0
    assert _series(Dataset(panel, rates=0.05), cache).rate == pytest.approx(0.05)


def test_resume_with_mixed_file_and_memory_sources(panel, tmp_path):
    path, cache = tmp_path / "forwards.csv", tmp_path / "summary.csv"
    panel[["date", "expiry", "forward_price"]].to_csv(path, index=False)
    ds = Dataset(panel, rates=0.0, forwards=path)
    assert _series(ds, cache).forward == 1.0
    panel[["date", "expiry", "forward_price"]].assign(forward_price=1.01).to_csv(path, index=False)
    assert _series(ds, cache).forward == pytest.approx(1.01)
