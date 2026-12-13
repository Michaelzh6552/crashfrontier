"""Regression coverage for quote feasibility and inconclusive solves."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult

from crashfrontier import (
    ConicSettings,
    CrossSection,
    LPSettings,
    compute_frontier,
    frontier_series,
    nested_frontiers,
    scenario_check,
)
from crashfrontier.errors import InfeasibleCrossSectionError, SolverFailure
from crashfrontier.physical import ConicOutcome, Gamma1Model, Gamma2Model
from crashfrontier.physical.solve import depth_cut_decision
from crashfrontier.riskneutral import lp


def _puts(strikes, bids, asks) -> CrossSection:
    quotes = pd.DataFrame(dict(strike=strikes, cp_flag="P", bid=bids, ask=asks))
    return CrossSection.from_quotes(
        quotes, date="2024-01-17", expiry="2024-01-31", forward=1.0
    )


def test_unbounded_closure_cannot_hide_disjoint_quotes() -> None:
    section = _puts([0.8, 0.8, 0.95], [0.01, 0.10, 0.14], [0.02, 0.11, 0.16])
    with pytest.raises(InfeasibleCrossSectionError) as raised:
        scenario_check(section, 0.9, 0.0, 0.0, gamma=2, support_cap=None)
    error = raised.value
    assert (error.date, error.expiry) == (section.date, section.expiry)
    assert (error.gamma, error.quote_set, error.support_cap) == (2, "full_otm", None)
    assert error.status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}
    with pytest.raises(InfeasibleCrossSectionError, match="put_pair"):
        nested_frontiers(section, 0.9, gamma=2, support_cap=None)


def test_unbounded_model_checks_different_strikes_before_using_closure() -> None:
    # A call cannot increase in value as the strike rises.
    quotes = pd.DataFrame(
        dict(x=[0.8, 0.95], norm_l=[0.21, 0.30], norm_u=[0.22, 0.31])
    )
    model = Gamma2Model(quotes, 0.9, support_cap=None)
    assert not model.support([1, 0]).ok
    assert not model.scenario_feasible(0.0, 0.0)
    assert not model.interior_margin()[0]
    assert np.isnan(model.m2_bounds()[:2]).all()


def test_touching_quote_intervals_are_valid_but_a_small_gap_is_not() -> None:
    # The common put price 0.02 gives a valid zero-width interval at x=0.8.
    section = _puts([0.8, 0.8, 0.95], [0.01, 0.02, 0.04], [0.02, 0.03, 0.06])
    assert Gamma2Model(section.quotes, 0.9, support_cap=None).feasibility().ok
    split = _puts([0.8, 0.8, 0.95], [0.01, 0.0200001, 0.04], [0.02, 0.03, 0.06])
    assert not Gamma2Model(split.quotes, 0.9, support_cap=None).feasibility().ok


def test_unbounded_valid_quotes_keep_the_zero_limit(atomic_quotes, monkeypatch) -> None:
    model = Gamma2Model(atomic_quotes, 0.9, support_cap=None)
    check = model._unit_mass_problem
    assert check is not None
    calls = 0
    solve = check.solve

    def count(**kwargs):
        nonlocal calls
        calls += 1
        return solve(**kwargs)

    monkeypatch.setattr(check, "solve", count)
    assert model.feasibility().ok
    attempts = calls
    assert attempts > 0
    assert model.scenario_feasible(0.0, 0.0)
    assert model.bounds("prob")[0] < 1e-3
    assert np.isinf(model.m2_bounds()[1])
    assert calls == attempts


@pytest.mark.parametrize("gamma", [0, 1, 2])
@pytest.mark.parametrize("strike", [1.5, 1.6])
def test_cap_rejects_negative_call_ask_after_put_conversion(gamma, strike) -> None:
    section = _puts([0.8, 0.95, strike], [0.01, 0.04, 0.1], [0.02, 0.06, 0.2])
    expected = InfeasibleCrossSectionError if gamma == 0 else ValueError
    with pytest.raises(expected, match="negative call ask"):
        compute_frontier(section, gamma=gamma, quote_set="full_panel", support_cap=1.5)


@pytest.mark.parametrize("mode", ["hard", "relaxed"])
def test_incompatible_cap_is_checked_before_slack_budget(mode) -> None:
    section = _puts([0.8, 0.95, 1.6], [0.01, 0.04, 0.1], [0.02, 0.06, 0.2])
    with pytest.raises(InfeasibleCrossSectionError, match="negative call ask"):
        compute_frontier(
            section, quote_set="full_panel", support_cap=1.5, mode=mode, budget=1.0
        )


@pytest.mark.parametrize("build", [lp.build_problem, Gamma1Model, Gamma2Model])
def test_redundant_cap_quotes_respect_roundoff(build, atomic_quotes) -> None:
    extra = atomic_quotes.iloc[:3].copy()
    extra["x"] = [5.0, 5.1, 5.2]
    extra["norm_l"] = [-0.01, -0.01, 5e-11]
    extra["norm_u"] = [0.01, -5e-11, 0.01]
    panel = pd.concat([atomic_quotes, extra], ignore_index=True)
    result = build(panel, 0.9, support_cap=5.0)
    pd.testing.assert_frame_equal(result.quotes, atomic_quotes.reset_index(drop=True))


def test_too_few_strikes_after_cap_is_an_input_error() -> None:
    section = _puts([0.8, 1.6], [0.01, 0.59], [0.02, 0.61])
    with pytest.raises(ValueError, match="fewer than two strikes"):
        compute_frontier(section, quote_set="full_panel", support_cap=1.5)


@pytest.mark.parametrize("fail_at, stage", [(1, "minimum slack"), (2, "hard"), (3, "support-cap")])
def test_lp_timeout_never_activates_relaxation(monkeypatch, fail_at, stage) -> None:
    section = _puts([0.8, 0.95], [0.01, 0.04], [0.02, 0.06])
    real_solve = lp.solve_lp
    calls = 0

    def solve(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            return OptimizeResult(success=False, status=1, message="time limit")
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(lp, "solve_lp", solve)
    with pytest.raises(SolverFailure, match=f"{stage}.*time limit"):
        nested_frontiers(section, 0.9, sets=("put_wing",), support_cap=1.5)
    assert calls == fail_at


def test_uncertified_minimum_slack_cannot_set_the_relaxed_budget(atomic_quotes, monkeypatch):
    problem = lp.build_problem(atomic_quotes, 0.9)
    invalid = OptimizeResult(
        success=True, status=0, message="optimal", x=np.zeros_like(problem.p_target), fun=0.0
    )
    monkeypatch.setattr(lp, "minimum_slack", lambda *args: invalid)
    with pytest.raises(SolverFailure, match="minimum slack.*validation"):
        lp.configure_constraints(problem, LPSettings(), "relaxed")


@pytest.mark.parametrize("status", [0, 1, 2, 3, 4])
def test_only_infeasible_status_rejects_lp_scenario(monkeypatch, atomic_quotes, status) -> None:
    settings = LPSettings()
    problem = lp.build_problem(atomic_quotes, 0.9)
    system = lp.configure_constraints(problem, settings, "hard")
    # Even a nominal success must satisfy unit mass and the target equalities.
    result = OptimizeResult(
        success=status == 0,
        status=status,
        message="test result",
        x=np.zeros_like(problem.slack_objective),
        fun=0.0,
    )
    monkeypatch.setattr(lp, "solve_lp", lambda *args: result)
    if status == 2:
        assert not lp.scenario_feasible(system, settings, 0.0, 0.0)
    else:
        with pytest.raises(SolverFailure, match="scenario"):
            lp.scenario_feasible(system, settings, 0.0, 0.0)


def test_failed_lp_bounds_retain_runtime_error_compatibility(monkeypatch, atomic_quotes) -> None:
    settings = LPSettings()
    system = lp.configure_constraints(lp.build_problem(atomic_quotes, 0.9), settings, "hard")
    timeout = OptimizeResult(success=False, status=1, message="time limit")
    monkeypatch.setattr(lp, "solve_lp", lambda *args: timeout)
    for call, args in [(lp.marginal_bounds, ()), (lp.portfolio_bounds, (1.0, 0.0))]:
        with pytest.raises(SolverFailure, match="time limit") as raised:
            call(system, settings, *args)
        assert isinstance(raised.value, RuntimeError)


@pytest.mark.parametrize("gamma, cap", [(1, 5.0), (2, 5.0), (2, None)])
def test_missing_solver_is_inconclusive(gamma, cap) -> None:
    section = _puts([0.8, 0.95], [0.01, 0.04], [0.02, 0.06])
    settings = ConicSettings(solver="NONEXISTENT", fallbacks=())
    with pytest.raises(SolverFailure, match="NONEXISTENT.*solver_error"):
        compute_frontier(section, gamma=gamma, support_cap=cap, conic_settings=settings)


@pytest.mark.parametrize(
    "status",
    [
        cp.USER_LIMIT,
        cp.UNBOUNDED,
        cp.OPTIMAL,
        "uncertified_infeasible_inaccurate",
        "uncertified_optimal_inaccurate",
    ],
)
def test_inconclusive_conic_result_never_rejects_quotes_or_depth_cut(monkeypatch, status) -> None:
    section = _puts([0.8, 0.95], [0.01, 0.04], [0.02, 0.06])
    outcome = ConicOutcome(False, np.nan, status, "TEST", 0.01, 1, 0.0)
    monkeypatch.setattr(
        "crashfrontier.physical.gamma1.solve_with_rescue", lambda *args, **kwargs: outcome
    )
    with pytest.raises(SolverFailure, match=f"status={status}"):
        compute_frontier(section, gamma=1)
    assert depth_cut_decision(outcome, 0.0, "max", 0.1, tolerance=1e-8) == "failure"


def test_series_retains_solver_failure_and_retries_failed_rows(dataset, tmp_path, monkeypatch):
    kwargs = dict(dates=["2021-07-21"], days=14, cache_path=tmp_path / "result.csv")
    with monkeypatch.context() as patch:
        timeout = OptimizeResult(success=False, status=1, message="time limit")
        patch.setattr(lp, "solve_lp", lambda *args: timeout)
        failed = frontier_series(dataset, on_error="skip", **kwargs).iloc[0]
        assert "time limit" in failed.error and "infeasible" not in failed.error
        assert pd.isna(failed.prob_hi)
        with pytest.raises(SolverFailure, match="time limit"):
            frontier_series(dataset, on_error="raise", **kwargs)
    recovered = frontier_series(dataset, on_error="raise", **kwargs).iloc[0]
    assert not recovered.error and np.isfinite(recovered.prob_hi)


def test_resume_recomputes_results_from_older_feasibility_checks(dataset, tmp_path, monkeypatch):
    cache = tmp_path / "previous.csv"
    kwargs = dict(dates=["2021-07-21"], days=14, cache_path=cache, on_error="raise")
    with monkeypatch.context() as patch:
        patch.setattr("crashfrontier.series._FEASIBILITY_VERSION", 1)
        previous = frontier_series(dataset, **kwargs)
    stale = pd.read_csv(cache)
    stale["prob_hi"] = 0.0
    stale.to_csv(cache, index=False)
    current = frontier_series(dataset, **kwargs)
    assert current.prob_hi.iloc[0] > 0.0
    assert current.prob_hi.iloc[0] == pytest.approx(previous.prob_hi.iloc[0])


@pytest.mark.parametrize("gamma", [0, 1, 2])
def test_backend_timeout_does_not_reject_compatible_quotes(gamma, monkeypatch) -> None:
    section = _puts([0.8, 0.95], [0.01, 0.04], [0.02, 0.06])

    def timeout(*args, **kwargs):
        raise TimeoutError("deadline exceeded")

    if gamma == 0:
        monkeypatch.setattr(lp, "linprog", timeout)
    else:
        monkeypatch.setattr(cp.Problem, "solve", timeout)
    with pytest.raises(SolverFailure, match="timed out|user_limit"):
        compute_frontier(section, gamma=gamma, support_cap=None)
