"""Stage A Feature Store orchestrator: fits EB priors on 2022-25 and builds player_game_features.parquet."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nba_sgp.features.empirical_bayes import (
    TRAIN_SEASONS,
    StatShrinkagePrior,
    fit_empirical_bayes_priors,
)
from nba_sgp.features.factors import (
    compute_opponent_defensive_profiles,
    compute_player_point_in_time_features,
    compute_team_schedule_and_context,
)

logger = logging.getLogger(__name__)


def build_feature_store(
    processed_dir: Path = Path("data/processed"),
    train_seasons: frozenset[str] = TRAIN_SEASONS,
) -> tuple[pd.DataFrame, dict[str, StatShrinkagePrior]]:
    """Build strictly point-in-time Stage A features across all ingested seasons.

    1. Loads games.parquet, player_box_traditional.parquet, and optional gravity_leaders.parquet.
    2. Fits Empirical Bayes stabilization priors strictly on train_seasons (2022-25).
    3. Computes team context (rest/B2B/3-in-4/altitude/blowout_risk) and opponent defensive profiles.
    4. Computes per-player EB rates, 9 custom factors, and Shooting Luck / Recency Trap metrics.
    5. Asserts strict zero-leakage watermark (feature_as_of_date < game_date) on every row.
    6. Writes player_game_features.parquet and eb_priors.json into processed_dir.
    """
    games_df = pd.read_parquet(processed_dir / "games.parquet")
    player_box_df = pd.read_parquet(processed_dir / "player_box_traditional.parquet")

    gravity_path = processed_dir / "gravity_leaders.parquet"
    gravity_df = pd.read_parquet(gravity_path) if gravity_path.exists() else None

    # 1. Fit EB priors strictly on 2022-25 training split (zero val/test leakage)
    priors = fit_empirical_bayes_priors(player_box_df, train_seasons=train_seasons)

    # 2. Team schedule/context & opponent defensive profiles (all strictly game_date < t)
    team_ctx_df = compute_team_schedule_and_context(games_df)
    opp_def_df = compute_opponent_defensive_profiles(player_box_df, team_ctx_df)

    # 3. Player point-in-time EB features & 9 custom factors
    features_df = compute_player_point_in_time_features(
        player_box_df=player_box_df,
        team_ctx_df=team_ctx_df,
        opp_def_df=opp_def_df,
        priors=priors,
        gravity_df=gravity_df,
    )

    # 4. Attach strictly prior-season optical Gravity for leak-free 2026-27 ablation
    if gravity_df is not None and not gravity_df.empty and "AVGGRAVITYSCORE" in gravity_df.columns:
        prev_grav = (
            gravity_df[gravity_df["season"] == "2025-26"][
                ["PLAYERID", "AVGGRAVITYSCORE"]
            ]
            .drop_duplicates(subset=["PLAYERID"])
            .rename(
                columns={
                    "PLAYERID": "player_id",
                    "AVGGRAVITYSCORE": "prior_season_nba_gravity",
                }
            )
        )
        prev_grav["season"] = "2026-27"
        features_df = features_df.merge(prev_grav, on=["season", "player_id"], how="left")
    else:
        features_df["prior_season_nba_gravity"] = np.nan

    # 5. Hard zero-leakage invariant assertion before writing to disk
    bad_rows = features_df[features_df["feature_as_of_date"] >= features_df["game_date"]]
    if not bad_rows.empty:
        raise ValueError(
            f"Leakage invariant violated on {len(bad_rows)} rows: feature_as_of_date >= game_date!"
        )

    # 6. Persist artifacts
    out_parquet = processed_dir / "player_game_features.parquet"
    features_df.to_parquet(out_parquet, index=False)

    priors_path = processed_dir / "eb_priors.json"
    priors_path.write_text(
        json.dumps({k: v.to_dict() for k, v in priors.items()}, indent=2),
        encoding="utf-8",
    )

    logger.info("Wrote %d rows to %s", len(features_df), out_parquet)
    logger.info("Wrote Empirical Bayes priors to %s", priors_path)
    return features_df, priors
