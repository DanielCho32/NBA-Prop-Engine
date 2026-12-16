"""Stage D unit & API tests: Gaussian/Student-t Copula bounds and FastAPI endpoints."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_sgp.copula.sgp_copula import (
    LineupConditionedCopula,
    gaussian_copula_joint_over_prob,
    student_t_copula_joint_over_prob,
)


def test_gaussian_and_student_t_copula_monotonicity() -> None:
    p_a, p_b = 0.50, 0.50
    p_neg = gaussian_copula_joint_over_prob(p_a, p_b, -0.30)
    p_zero = gaussian_copula_joint_over_prob(p_a, p_b, 0.0)
    p_pos = gaussian_copula_joint_over_prob(p_a, p_b, 0.30)

    assert math.isclose(p_zero, p_a * p_b, abs_tol=1e-6)
    assert p_neg < p_zero < p_pos

    # Student-t copula also preserves sign monotonicity
    t_neg = student_t_copula_joint_over_prob(p_a, p_b, -0.30, df_nu=8.0, n_mc=4000, seed=1)
    t_pos = student_t_copula_joint_over_prob(p_a, p_b, 0.30, df_nu=8.0, n_mc=4000, seed=1)
    assert t_neg < p_zero < t_pos


def test_lineup_conditioned_copula_fit_and_predict_signs() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(300):
        z1 = float(rng.standard_normal())
        # Negative correlation for teammate pts-pts
        z2_neg = -0.25 * z1 + math.sqrt(1 - 0.25**2) * float(rng.standard_normal())
        # Positive correlation for teammate pts-ast
        z2_pos = 0.25 * z1 + math.sqrt(1 - 0.25**2) * float(rng.standard_normal())
        rows.append(
            {
                "category": "same_team_pts_pts",
                "min_prod_norm": 0.8,
                "role_prod": 0.5,
                "z_a": z1,
                "z_b": z2_neg,
            }
        )
        rows.append(
            {
                "category": "same_team_pts_ast",
                "min_prod_norm": 0.8,
                "role_prod": 0.5,
                "z_a": z1,
                "z_b": z2_pos,
            }
        )
    df = pd.DataFrame(rows)
    cop = LineupConditionedCopula(alpha_ridge=10.0).fit(df)

    rho_pp = cop.predict_pair_rho(
        same_player=False,
        same_team=True,
        stat_a="pts",
        stat_b="pts",
        min_a=32.0,
        min_b=32.0,
        usage_a=0.25,
        usage_b=0.22,
        playmaking_a=0.15,
        playmaking_b=0.15,
    )
    rho_pa = cop.predict_pair_rho(
        same_player=False,
        same_team=True,
        stat_a="pts",
        stat_b="ast",
        min_a=32.0,
        min_b=32.0,
        usage_a=0.25,
        usage_b=0.18,
        playmaking_a=0.15,
        playmaking_b=0.30,
    )
    assert rho_pp < 0.0
    assert rho_pa > 0.0


@pytest.mark.skipif(
    not Path("data/processed/artifacts/stage_d_copula.joblib").exists(),
    reason="Requires locally trained Stage B/C/D artifacts in data/processed/.",
)
def test_fastapi_endpoints_end_to_end() -> None:
    from fastapi.testclient import TestClient

    from nba_sgp.api.main import app

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

    teams_resp = client.get("/teams")
    assert teams_resp.status_code == 200
    teams = teams_resp.json()["teams"]
    assert len(teams) == 30

    sim_resp = client.post(
        "/simulate-matchup",
        json={"home_tricode": teams[0], "away_tricode": teams[1], "inactive_player_ids": []},
    )
    assert sim_resp.status_code == 200
    payload = sim_resp.json()
    home_mins = sum(p["pred_min_mean"] for p in payload["home_players"])
    away_mins = sum(p["pred_min_mean"] for p in payload["away_players"])
    assert math.isclose(home_mins, 240.0, abs_tol=1e-4)
    assert math.isclose(away_mins, 240.0, abs_tol=1e-4)

    p_a = payload["home_players"][0]
    p_b = payload["home_players"][1]
    sgp_resp = client.post(
        "/sgp-quote",
        json={
            "home_tricode": teams[0],
            "away_tricode": teams[1],
            "inactive_player_ids": [],
            "player_a_id": p_a["player_id"],
            "stat_a": "pts",
            "line_a": max(0.5, float(p_a["fair_line_pts"])),
            "player_b_id": p_b["player_id"],
            "stat_b": "ast",
            "line_b": max(0.5, float(p_b["fair_line_ast"])),
            "sportsbook_sgp_decimal_odds": 3.50,
        },
    )
    assert sgp_resp.status_code == 200
    sgp_data = sgp_resp.json()
    assert -1.0 <= sgp_data["model_correlation"] <= 1.0
    assert sgp_data["fair_decimal_odds"] > 1.0

    rt_resp = client.get("/recency-trap")
    assert rt_resp.status_code == 200
    assert len(rt_resp.json()["hot_fade_candidates"]) == 15
