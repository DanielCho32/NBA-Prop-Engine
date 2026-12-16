"""Stage D: Lineup-conditioned Gaussian/Student-t Copula & implied-correlation back-solver."""

from __future__ import annotations

import math


def solve_implied_correlation(
    leg_a_prob: float,
    leg_b_prob: float,
    sgp_decimal_odds: float,
) -> float:
    """Back-solve market-implied Bernoulli correlation rho* from a 2-leg SGP decimal price.

    rho* = (1/O - p_A * p_B) / sqrt(p_A * (1 - p_A) * p_B * (1 - p_B))
    """
    if not (0.0 < leg_a_prob < 1.0 and 0.0 < leg_b_prob < 1.0):
        raise ValueError("Leg probabilities must be strictly in (0, 1).")
    if sgp_decimal_odds <= 1.0:
        raise ValueError("SGP decimal odds must be > 1.0.")

    joint_implied = 1.0 / sgp_decimal_odds
    denom = math.sqrt(leg_a_prob * (1.0 - leg_a_prob) * leg_b_prob * (1.0 - leg_b_prob))
    return (joint_implied - leg_a_prob * leg_b_prob) / denom


def joint_prob_from_correlation(
    leg_a_prob: float,
    leg_b_prob: float,
    correlation: float,
) -> float:
    """Compute valid joint Bernoulli probability P(A=1, B=1) clipped to Frechet bounds."""
    if not (0.0 < leg_a_prob < 1.0 and 0.0 < leg_b_prob < 1.0):
        raise ValueError("Leg probabilities must be strictly in (0, 1).")
    if not (-1.0 <= correlation <= 1.0):
        raise ValueError("Correlation must be in [-1, 1].")

    denom = math.sqrt(leg_a_prob * (1.0 - leg_a_prob) * leg_b_prob * (1.0 - leg_b_prob))
    raw_joint = leg_a_prob * leg_b_prob + correlation * denom
    lower = max(0.0, leg_a_prob + leg_b_prob - 1.0)
    upper = min(leg_a_prob, leg_b_prob)
    return min(max(raw_joint, lower), upper)
