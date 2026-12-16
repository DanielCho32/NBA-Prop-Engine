"""Unit tests for GameRotation stint builder and The Odds API payload parser."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from nba_sgp.ingestion.odds_logger import devig_two_way_multiplicative, parse_prop_event_payload
from nba_sgp.ingestion.stints import build_stints_from_game_rotation


def test_build_stints_from_game_rotation_exact_quarter() -> None:
    away_df = pd.DataFrame(
        [
            {"PERSON_ID": 1, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 2, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 3, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 4, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 5, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 3600},
            {"PERSON_ID": 6, "IN_TIME_REAL": 3600, "OUT_TIME_REAL": 7200},
        ]
    )
    home_df = pd.DataFrame(
        [
            {"PERSON_ID": 11, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 12, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 13, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 14, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
            {"PERSON_ID": 15, "IN_TIME_REAL": 0, "OUT_TIME_REAL": 7200},
        ]
    )

    stints = build_stints_from_game_rotation("0022600001", away_df, home_df)
    assert len(stints) == 2
    assert sum(s.duration_sec for s in stints) == 720.0
    assert stints[0].away_lineup == [1, 2, 3, 4, 5]
    assert stints[1].away_lineup == [1, 2, 3, 4, 6]


def test_devig_and_parse_prop_event_payload() -> None:
    assert abs(devig_two_way_multiplicative(1.91, 1.91) - 0.5) < 1e-12

    payload = {
        "id": "evt_123",
        "commence_time": "2026-12-16T00:00:00Z",
        "bookmakers": [
            {
                "key": "draftkings",
                "markets": [
                    {
                        "key": "player_points",
                        "outcomes": [
                            {"name": "Over", "description": "Alperen Sengun", "price": 1.87, "point": 20.5},
                            {"name": "Under", "description": "Alperen Sengun", "price": 1.95, "point": 20.5},
                        ],
                    }
                ],
            }
        ],
    }
    recs = parse_prop_event_payload(payload, snapshot_ts=datetime(2026, 12, 15, 22, 30, tzinfo=UTC))
    assert len(recs) == 1
    assert recs[0].player_name == "Alperen Sengun"
    assert recs[0].line == 20.5
    assert 0.50 < recs[0].devig_over_prob < 0.53
