"""Typed Pydantic v2 contracts for Parquet tables and FastAPI inference payloads."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class GameRecord(BaseModel):
    """Schema for games.parquet (1 row per regular-season game)."""

    game_id: str = Field(..., min_length=10, max_length=10)
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    home_team_id: int
    away_team_id: int
    home_pts: int = Field(..., ge=0)
    away_pts: int = Field(..., ge=0)
    pace: float = Field(..., gt=0.0)
    is_overtime: bool = False
    ot_periods: int = Field(0, ge=0)
    vegas_spread_home: float | None = None
    vegas_total: float | None = None


class StintRecord(BaseModel):
    """Schema for stints.parquet (1 row per continuous 10-man on-court stint)."""

    game_id: str = Field(..., min_length=10, max_length=10)
    stint_id: int = Field(..., ge=0)
    period: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    duration_sec: float = Field(..., gt=0.0)
    home_lineup: list[int] = Field(..., min_length=5, max_length=5)
    away_lineup: list[int] = Field(..., min_length=5, max_length=5)
    home_poss: float = Field(0.0, ge=0.0)
    away_poss: float = Field(0.0, ge=0.0)
    home_pts: int = Field(0, ge=0)
    away_pts: int = Field(0, ge=0)

    @field_validator("home_lineup", "away_lineup")
    @classmethod
    def check_unique_five(cls, v: list[int]) -> list[int]:
        if len(set(v)) != 5:
            raise ValueError("Each lineup must contain 5 distinct player IDs.")
        return sorted(v)


class PlayerGameFeatureRecord(BaseModel):
    """Schema for player_game_features.parquet (strictly point-in-time pre-tip features)."""

    game_id: str = Field(..., min_length=10, max_length=10)
    season: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    game_date: date
    feature_as_of_date: date
    player_id: int
    team_id: int
    opp_team_id: int
    is_home: bool
    is_starter: bool

    # Ground-truth targets (populated post-game; never used as features for date <= game_date)
    actual_min: float | None = Field(None, ge=0.0)
    actual_pts: int | None = Field(None, ge=0)
    actual_ast: int | None = Field(None, ge=0)

    # Stage A: Empirical Bayes shrunk role & efficiency
    eb_min: float = Field(..., ge=0.0)
    eb_fga_36: float = Field(..., ge=0.0)
    eb_touches_36: float = Field(..., ge=0.0)
    eb_pot_ast_36: float = Field(..., ge=0.0)
    eb_ts_pct: float = Field(..., ge=0.0, le=1.5)
    eb_3p_pct: float = Field(..., ge=0.0, le=1.0)
    shooting_luck_l5: float = 0.0
    shooting_luck_l10: float = 0.0

    # 9 Custom Basketball Factors
    spacing_gravity_proxy: float = 0.0
    teammate_gravity_weighted: float = 0.0
    self_creation_idx: float = Field(0.0, ge=0.0, le=1.0)
    rim_freq: float = Field(0.0, ge=0.0, le=1.0)
    mid_freq: float = Field(0.0, ge=0.0, le=1.0)
    corner3_freq: float = Field(0.0, ge=0.0, le=1.0)
    atb3_freq: float = Field(0.0, ge=0.0, le=1.0)
    opp_rim_deterrence: float = 0.0
    playmaking_load: float = Field(0.0, ge=0.0)
    teammate_cs_efg: float = Field(0.0, ge=0.0, le=1.5)
    ft_draw_rate: float = Field(0.0, ge=0.0)
    foul_trouble_exposure: float = Field(0.0, ge=0.0)
    days_rest: int = Field(2, ge=0)
    is_b2b: bool = False
    is_3in4: bool = False
    is_altitude: bool = False
    blowout_risk: float = 0.0

    # Official NBA Optical Gravity (2025-26+; null for earlier seasons)
    nba_gravity_overall: float | None = None
    nba_gravity_onball: float | None = None
    nba_gravity_offball: float | None = None

    # Stage B out-of-fold predicted minutes
    pred_min_mean: float | None = Field(None, ge=0.0)
    pred_min_std: float | None = Field(None, ge=0.0)

    @field_validator("feature_as_of_date")
    @classmethod
    def check_strictly_point_in_time(cls, v: date, info) -> date:
        game_dt = info.data.get("game_date")
        if game_dt is not None and v >= game_dt:
            raise ValueError(
                f"Look-ahead leakage detected: feature_as_of_date ({v}) >= game_date ({game_dt})."
            )
        return v


class PropLineRecord(BaseModel):
    """Schema for prop_lines.parquet (daily closing/pre-tip sportsbook lines)."""

    game_id: str | None = None
    event_id: str
    commence_time: datetime
    player_name: str
    player_id: int | None = None
    market: Literal["player_points", "player_assists"]
    sportsbook: str
    line: float = Field(..., gt=0.0)
    over_odds: float = Field(..., gt=1.0)
    under_odds: float = Field(..., gt=1.0)
    devig_over_prob: float = Field(..., gt=0.0, lt=1.0)
    snapshot_ts: datetime


class SGPQuoteRequest(BaseModel):
    """API input for 2-leg SGP implied correlation vs. model correlation."""

    leg_a_prob: float = Field(..., gt=0.0, lt=1.0)
    leg_b_prob: float = Field(..., gt=0.0, lt=1.0)
    sportsbook_sgp_decimal_odds: float = Field(..., gt=1.0)
    model_correlation: float = Field(..., ge=-1.0, le=1.0)


class SGPQuoteResponse(BaseModel):
    """API output comparing market-implied correlation rho* vs. model rho_hat."""

    implied_correlation: float
    model_correlation: float
    correlation_edge: float
    fair_joint_prob: float
    fair_decimal_odds: float
    ev_pct: float
