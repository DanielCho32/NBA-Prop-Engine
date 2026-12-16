"""Copula and market-implied correlation mathematical identities."""

from __future__ import annotations

import math

import pytest

from nba_sgp.copula import joint_prob_from_correlation, solve_implied_correlation


def test_implied_correlation_independence_is_zero() -> None:
    p_a, p_b = 0.52, 0.48
    indep_decimal_odds = 1.0 / (p_a * p_b)
    rho = solve_implied_correlation(p_a, p_b, indep_decimal_odds)
    assert math.isclose(rho, 0.0, abs_tol=1e-12)


def test_implied_correlation_roundtrip() -> None:
    p_a, p_b, true_rho = 0.55, 0.45, 0.25
    joint_p = joint_prob_from_correlation(p_a, p_b, true_rho)
    fair_odds = 1.0 / joint_p
    recovered_rho = solve_implied_correlation(p_a, p_b, fair_odds)
    assert math.isclose(recovered_rho, true_rho, abs_tol=1e-12)


def test_joint_prob_respects_frechet_bounds() -> None:
    p_a, p_b = 0.8, 0.7
    low = joint_prob_from_correlation(p_a, p_b, -1.0)
    high = joint_prob_from_correlation(p_a, p_b, 1.0)
    assert math.isclose(low, max(0.0, p_a + p_b - 1.0), abs_tol=1e-12)
    assert math.isclose(high, min(p_a, p_b), abs_tol=1e-12)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        solve_implied_correlation(0.0, 0.5, 3.0)
    with pytest.raises(ValueError):
        solve_implied_correlation(0.5, 0.5, 1.0)
