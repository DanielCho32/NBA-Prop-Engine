"""Zero-leakage invariants: strictly point-in-time feature_as_of_date < game_date."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from nba_sgp.schemas import PlayerGameFeatureRecord


def _base_feature_kwargs() -> dict:
    return {
        "game_id": "0022600367",
        "season": "2026-27",
        "game_date": date(2026, 12, 15),
        "feature_as_of_date": date(2026, 12, 14),
        "player_id": 1630578,
        "team_id": 1610612745,
        "opp_team_id": 1610612747,
        "is_home": True,
        "is_starter": True,
        "eb_min": 33.5,
        "eb_fga_36": 15.2,
        "eb_touches_36": 72.0,
        "eb_pot_ast_36": 10.4,
        "eb_ts_pct": 0.595,
        "eb_3p_pct": 0.34,
    }


def test_valid_point_in_time_feature_record() -> None:
    rec = PlayerGameFeatureRecord(**_base_feature_kwargs())
    assert rec.feature_as_of_date < rec.game_date


def test_rejects_same_day_lookahead_leakage() -> None:
    kwargs = _base_feature_kwargs()
    kwargs["feature_as_of_date"] = kwargs["game_date"]
    with pytest.raises(ValidationError, match="Look-ahead leakage"):
        PlayerGameFeatureRecord(**kwargs)


def test_rejects_future_lookahead_leakage() -> None:
    kwargs = _base_feature_kwargs()
    kwargs["feature_as_of_date"] = date(2026, 12, 16)
    with pytest.raises(ValidationError, match="Look-ahead leakage"):
        PlayerGameFeatureRecord(**kwargs)
