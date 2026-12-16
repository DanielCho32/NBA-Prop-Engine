"""Stage B unit tests: PositionalOverlapMatrix W, exact 240-min conservation, and injury toggles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_sgp.minutes.allocator import ConstrainedMinutesAllocator
from nba_sgp.minutes.overlap import PositionalOverlapMatrix


def test_overlap_matrix_direct_substitution_prefers_backup() -> None:
    # Player 5 (starting C) repeatedly subs out for Player 6 (backup C)
    stints_df = pd.DataFrame(
        [
            {"game_id": "g1", "period": 1, "stint_id": 0, "home_lineup": [1, 2, 3, 4, 5], "away_lineup": [11, 12, 13, 14, 15]},
            {"game_id": "g1", "period": 1, "stint_id": 1, "home_lineup": [1, 2, 3, 4, 6], "away_lineup": [11, 12, 13, 14, 15]},
            {"game_id": "g1", "period": 2, "stint_id": 2, "home_lineup": [1, 2, 3, 4, 5], "away_lineup": [11, 12, 13, 14, 15]},
            {"game_id": "g1", "period": 2, "stint_id": 3, "home_lineup": [1, 2, 3, 4, 6], "away_lineup": [11, 12, 13, 14, 15]},
            {"game_id": "g1", "period": 3, "stint_id": 4, "home_lineup": [1, 2, 3, 4, 5], "away_lineup": [11, 12, 13, 14, 15]},
            {"game_id": "g1", "period": 3, "stint_id": 5, "home_lineup": [1, 2, 3, 4, 6], "away_lineup": [11, 12, 13, 14, 15]},
        ]
    )
    W = PositionalOverlapMatrix.fit_from_stints(stints_df, prior_strength=1.0)
    active_ids = [1, 2, 3, 4, 6, 7]
    base_min = np.array([34.0, 32.0, 30.0, 28.0, 16.0, 14.0])
    weights = W.replacement_weights(absent_player_id=5, active_player_ids=active_ids, active_base_minutes=base_min)

    assert np.isclose(weights.sum(), 1.0, atol=1e-12)
    # Player 6 (index 4) must receive the largest share of Player 5's vacated minutes
    assert int(np.argmax(weights)) == 4
    assert weights[4] > 0.5


def test_interactive_roster_toggle_conserves_240_minutes() -> None:
    # Build synthetic training data for the allocator
    rng = np.random.default_rng(42)
    rows = []
    for g in range(30):
        raw_eb = np.array([35.0, 33.0, 31.0, 29.0, 27.0, 22.0, 20.0, 18.0, 15.0, 10.0])
        actual = raw_eb + rng.normal(0.0, 2.5, size=10)
        actual = np.clip(actual, 2.0, 44.0)
        actual = actual * (240.0 / actual.sum())
        for slot in range(10):
            rows.append(
                {
                    "game_id": f"g_{g}",
                    "team_id": 1,
                    "player_id": slot + 1,
                    "eb_min": raw_eb[slot],
                    "vacated_min_w": 0.0,
                    "eb_min_simplex": raw_eb[slot],
                    "blowout_risk": 4.0,
                    "blowout_starter_interact": 4.0 * (raw_eb[slot] - 20.0),
                    "foul_trouble_exposure": 2.5,
                    "is_b2b": False,
                    "is_3in4": False,
                    "is_altitude": False,
                    "is_home": True,
                    "is_b2b_num": 0.0,
                    "is_3in4_num": 0.0,
                    "is_altitude_num": 0.0,
                    "is_home_num": 1.0,
                    "fg3_rate": 0.35,
                    "playmaking_load": 0.20,
                    "self_creation_idx": 0.45,
                    "actual_min": actual[slot],
                }
            )
    train_df = pd.DataFrame(rows)
    alloc = ConstrainedMinutesAllocator().fit(train_df)

    # Toggle Star #1 OUT (index 0) on a 10-man roster
    roster = train_df[train_df["game_id"] == "g_0"].copy().reset_index(drop=True)
    active_mask = np.array([False] + [True] * 9)
    res = alloc.allocate_interactive_roster(
        roster_df=roster,
        active_mask=active_mask,
        overlap_matrix=PositionalOverlapMatrix(),
    )

    assert len(res) == 9
    assert np.isclose(res["pred_min_mean"].sum(), 240.0, atol=1e-9)
    assert (res["pred_min_p10"] <= res["pred_min_mean"]).all()
    assert (res["pred_min_mean"] <= res["pred_min_p90"]).all()
