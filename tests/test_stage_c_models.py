"""Stage C unit tests: Proper scoring rules, PyTorch structural conservation, and 3-tier smoke tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from nba_sgp.evaluation.metrics import (
    nb_crps,
    nb_randomized_pit,
    pinball_loss,
    propagate_minutes_variance_to_nb_alpha,
)
from nba_sgp.models.baseline import Tier1RateBaseline
from nba_sgp.models.lgbm_model import Tier2LightGBMModel
from nba_sgp.models.pytorch_structural import (
    PLAYER_STRUCT_FEATURES,
    TEAM_CONTEXT_FEATURES,
    StructuralNBAEquationNet,
    Tier3PyTorchStructuralModel,
)


def test_proper_scoring_rules_and_minutes_variance_propagation() -> None:
    y = np.array([15, 22, 8, 30, 12])
    mu_good = np.array([16.0, 21.0, 9.0, 28.0, 13.0])
    mu_bad = np.array([5.0, 5.0, 35.0, 5.0, 30.0])

    assert nb_crps(y, mu_good, 0.1) < nb_crps(y, mu_bad, 0.1)
    assert pinball_loss(y, mu_good, 0.5) < pinball_loss(y, mu_bad, 0.5)

    pit = nb_randomized_pit(y, mu_good, 0.1)
    assert np.all((pit > 0.0) & (pit < 1.0))

    # Propagating positive minutes std must strictly increase effective NB dispersion alpha
    a_zero = propagate_minutes_variance_to_nb_alpha(mu_good, 0.08, np.full(5, 30.0), np.zeros(5))
    a_unc = propagate_minutes_variance_to_nb_alpha(mu_good, 0.08, np.full(5, 30.0), np.full(5, 6.0))
    assert np.all(a_unc > a_zero)


def test_pytorch_structural_net_usage_and_assist_share_conservation() -> None:
    net = StructuralNBAEquationNet(
        n_player_feats=len(PLAYER_STRUCT_FEATURES),
        n_team_feats=len(TEAM_CONTEXT_FEATURES),
        hidden_dim=16,
    )
    B, P = 4, 15
    x_p = torch.randn(B, P, len(PLAYER_STRUCT_FEATURES))
    x_t = torch.randn(B, len(TEAM_CONTEXT_FEATURES))
    mins = torch.rand(B, P) * 35.0 + 2.0
    mask = torch.zeros(B, P, dtype=torch.bool)
    mask[:, :9] = True  # 9 active players per team

    out = net(x_p, x_t, mins, mask)

    # Usage share and assist share must sum to 1.0 across active players and be 0 for padded slots
    usg_sums = out["usage_share"].sum(dim=1)
    ast_sums = out["ast_share"].sum(dim=1)
    assert torch.allclose(usg_sums, torch.ones(B), atol=1e-5)
    assert torch.allclose(ast_sums, torch.ones(B), atol=1e-5)
    assert torch.all(out["usage_share"][:, 9:] == 0.0)
    assert torch.all(out["ast_share"][:, 9:] == 0.0)


def test_three_tier_models_fit_and_predict_smoke() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for g in range(25):
        for slot in range(8):
            m = float(34 - slot * 3)
            rows.append(
                {
                    "game_id": f"0022400{g:03d}",
                    "team_id": 1610612745,
                    "player_id": slot + 1,
                    "actual_min": m,
                    "pred_min_mean": m,
                    "pred_min_std": 4.0,
                    "eb_min": m,
                    "vacated_min_w": 1.0,
                    "actual_pts": int(max(0, rng.poisson(max(1.0, m * 0.5)))),
                    "actual_ast": int(max(0, rng.poisson(max(0.5, m * 0.15)))),
                    "eb_pts_36": 18.0,
                    "eb_fga_36": 14.0,
                    "eb_fg3a_36": 5.0,
                    "eb_fta_36": 4.0,
                    "eb_ast_36": 5.0,
                    "eb_pf_36": 2.5,
                    "eb_tov_36": 2.0,
                    "eb_fg2_pct": 0.54,
                    "eb_3p_pct": 0.36,
                    "eb_ft_pct": 0.80,
                    "eb_ts_pct": 0.58,
                    "actual_pts_l5": 15.0,
                    "eb_xpts_l5": 14.5,
                    "shooting_luck_l5": 0.5,
                    "shooting_luck_l10": 0.2,
                    "spacing_gravity_proxy": 1.8,
                    "teammate_gravity_weighted": 1.7,
                    "self_creation_idx": 0.55,
                    "fg3_rate": 0.35,
                    "ft_draw_rate": 0.28,
                    "team_eb_pace": 100.0,
                    "opp_eb_pace": 99.5,
                    "matchup_pace_avg": 99.75,
                    "opp_eb_pts_allowed": 114.0,
                    "opp_eb_def_rtg": 114.5,
                    "opp_rim_deterrence": 0.1,
                    "playmaking_load": 0.22,
                    "teammate_cs_efg": 0.54,
                    "foul_trouble_exposure": 2.5,
                    "days_rest": 2,
                    "is_b2b": False,
                    "is_3in4": False,
                    "is_altitude": False,
                    "is_home": True,
                    "expected_margin": 3.0,
                    "blowout_risk": 3.0,
                    "prior_games_played": 20,
                }
            )
    df = pd.DataFrame(rows)

    t1 = Tier1RateBaseline(target="actual_pts").fit(df)
    mu1, a1 = t1.predict_nb(df)
    assert len(mu1) == len(df) and np.all(mu1 > 0) and np.all(a1 > 0)

    t2 = Tier2LightGBMModel(target="actual_pts", n_estimators=15).fit(df)
    mu2, a2 = t2.predict_nb(df)
    assert len(mu2) == len(df) and np.all(mu2 > 0) and np.all(a2 > 0)

    t3 = Tier3PyTorchStructuralModel(hidden_dim=16, epochs=3, batch_size=16).fit(df)
    out3 = t3.predict_nb(df)
    assert len(out3["mu_pts"]) == len(df) and np.all(out3["mu_pts"] > 0)
    assert len(out3["mu_ast"]) == len(df) and np.all(out3["mu_ast"] > 0)
