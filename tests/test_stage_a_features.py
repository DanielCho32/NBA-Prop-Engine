"""Stage A unit tests: EB shrinkage, 9 custom factors, and bit-for-bit zero-leakage invariance."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sgp.features.empirical_bayes import point_in_time_eb_ewma, point_in_time_eb_ratio
from nba_sgp.features.store import build_feature_store


def _make_synthetic_dataset(n_games: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a realistic 2-team, 6-player synthetic schedule + box score dataset."""
    start = date(2024, 10, 22)
    # Mix of B2B and normal rest days
    day_offsets = [0, 1, 3, 4, 7, 9, 10, 12, 15, 17, 18, 21][:n_games]
    games_rows = []
    box_rows = []

    for g_idx, offset in enumerate(day_offsets):
        g_date = start + timedelta(days=offset)
        gid = f"0022400{g_idx:03d}"
        is_den_home = g_idx % 2 == 0
        home_tid, away_tid = (1610612743, 1610612745) if is_den_home else (1610612745, 1610612743)
        home_tri, away_tri = ("DEN", "HOU") if is_den_home else ("HOU", "DEN")

        games_rows.append(
            {
                "game_id": gid,
                "season": "2024-25",
                "game_date": g_date,
                "home_team_id": home_tid,
                "away_team_id": away_tid,
                "home_tricode": home_tri,
                "away_tricode": away_tri,
                "home_pts": 112 + g_idx,
                "away_pts": 105 + (g_idx % 3),
                "is_overtime": False,
                "ot_periods": 0,
            }
        )

        # 3 players per team
        for tid, tri in ((home_tid, home_tri), (away_tid, away_tri)):
            for p_slot in range(3):
                pid = tid * 10 + p_slot
                pts = 20 + p_slot * 4 + (g_idx % 5)
                fga = 14 + p_slot * 2
                fgm = 7 + p_slot
                fg3a = 5 + p_slot
                fg3m = 2 + (g_idx % 2)
                fta = 4
                ftm = 3
                box_rows.append(
                    {
                        "SEASON_ID": "22024",
                        "PLAYER_ID": pid,
                        "PLAYER_NAME": f"Player_{pid}",
                        "TEAM_ID": tid,
                        "TEAM_ABBREVIATION": tri,
                        "TEAM_NAME": tri,
                        "GAME_ID": gid,
                        "GAME_DATE": g_date.isoformat(),
                        "MATCHUP": f"{tri} vs. OPP",
                        "WL": "W",
                        "MIN": 32.0 - p_slot * 4.0,
                        "FGM": fgm,
                        "FGA": fga,
                        "FG_PCT": fgm / fga,
                        "FG3M": fg3m,
                        "FG3A": fg3a,
                        "FG3_PCT": fg3m / fg3a,
                        "FTM": ftm,
                        "FTA": fta,
                        "FT_PCT": ftm / fta,
                        "OREB": 1,
                        "DREB": 5,
                        "REB": 6,
                        "AST": 4 + p_slot,
                        "STL": 1,
                        "BLK": 1,
                        "TOV": 2,
                        "PF": 2,
                        "PTS": pts,
                        "PLUS_MINUS": 5,
                        "season": "2024-25",
                    }
                )

    return pd.DataFrame(games_rows), pd.DataFrame(box_rows)


def test_point_in_time_eb_ewma_never_uses_current_row() -> None:
    s1 = pd.Series([10.0, 20.0, 30.0, 40.0])
    s2 = pd.Series([10.0, 20.0, 999.0, 999.0])

    r1 = point_in_time_eb_ewma(s1, prior_mean=15.0, n0=5.0, halflife=10.0)
    r2 = point_in_time_eb_ewma(s2, prior_mean=15.0, n0=5.0, halflife=10.0)

    # Index 0, 1, 2 must be identical because index 2 only sees indices 0 and 1
    assert np.allclose(r1.iloc[:3], r2.iloc[:3], atol=1e-12)
    assert r1.iloc[0] == 15.0  # Pure prior on debut


def test_point_in_time_eb_ratio_shrinkage_strength() -> None:
    # A player goes 5-for-5 from 3 in Game 0; strong prior (n0=100) shrinks aggressively
    makes = pd.Series([5.0, 0.0])
    atts = pd.Series([5.0, 5.0])
    eb_3p = point_in_time_eb_ratio(makes, atts, prior_mean=0.36, n0=100.0, halflife=50.0)

    assert eb_3p.iloc[0] == 0.36
    # After 5/5, shrunk estimate should stay close to league average (~0.39), NOT jump to 1.0
    assert 0.38 < eb_3p.iloc[1] < 0.41


def test_zero_leakage_future_perturbation_invariance(tmp_path: Path) -> None:
    """Gold-standard quant leakage test: mutating future games (>= cutoff) leaves earlier features bit-identical."""
    games_df, box_df = _make_synthetic_dataset(n_games=10)
    cutoff_date = games_df["game_date"].iloc[5]

    # Run 1: Original dataset
    dir_a = tmp_path / "run_a"
    dir_a.mkdir()
    games_df.to_parquet(dir_a / "games.parquet", index=False)
    box_df.to_parquet(dir_a / "player_box_traditional.parquet", index=False)
    feats_a, _ = build_feature_store(processed_dir=dir_a, train_seasons=frozenset({"2024-25"}))

    # Run 2: Perturb ALL future stats strictly on games >= cutoff_date (using fixed priors from run_a)
    games_b = games_df.copy()
    box_b = box_df.copy()
    future_gids = set(games_b.loc[games_b["game_date"] >= cutoff_date, "game_id"])
    games_b.loc[games_b["game_id"].isin(future_gids), "home_pts"] = 250
    box_b.loc[box_b["GAME_ID"].isin(future_gids), "PTS"] = 99
    box_b.loc[box_b["GAME_ID"].isin(future_gids), "AST"] = 40
    box_b.loc[box_b["GAME_ID"].isin(future_gids), "MIN"] = 48.0

    # Reuse run_a priors so we specifically test feature-construction leakage (priors are frozen on train)
    from nba_sgp.features.factors import (
        compute_opponent_defensive_profiles,
        compute_player_point_in_time_features,
        compute_team_schedule_and_context,
    )

    _, priors_a = build_feature_store(processed_dir=dir_a, train_seasons=frozenset({"2024-25"}))
    ctx_b = compute_team_schedule_and_context(games_b)
    opp_b = compute_opponent_defensive_profiles(box_b, ctx_b)
    feats_b = compute_player_point_in_time_features(box_b, ctx_b, opp_b, priors_a)

    # Every pre-game feature on date == cutoff_date must be bit-for-bit identical!
    feature_cols = [
        "eb_min",
        "eb_fga_36",
        "eb_ast_36",
        "eb_3p_pct",
        "eb_ts_pct",
        "shooting_luck_l5",
        "spacing_gravity_proxy",
        "teammate_gravity_weighted",
        "self_creation_idx",
        "opp_rim_deterrence",
        "playmaking_load",
        "teammate_cs_efg",
        "foul_trouble_exposure",
        "days_rest",
        "is_b2b",
        "is_3in4",
        "is_altitude",
        "blowout_risk",
    ]
    sub_a = feats_a[feats_a["game_date"] == cutoff_date].sort_values(["game_id", "player_id"]).reset_index(drop=True)
    sub_b = feats_b[feats_b["game_date"] == cutoff_date].sort_values(["game_id", "player_id"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(sub_a[feature_cols], sub_b[feature_cols], check_exact=False, rtol=1e-12, atol=1e-12)

    # Also verify rest/B2B/altitude invariants on the synthetic schedule
    assert (feats_a["feature_as_of_date"] < feats_a["game_date"]).all()
    assert feats_a["is_b2b"].any()
    assert feats_a["is_3in4"].any()
    assert feats_a["is_altitude"].any()
