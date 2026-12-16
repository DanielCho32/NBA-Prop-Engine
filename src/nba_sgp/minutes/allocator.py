"""Stage B: Constrained 240-minute distributional allocator with vacated-minute redistribution.

Predicts pre-tip (pred_min_mean, pred_min_std, pred_min_p10, pred_min_p90) enforcing:
- Exact 240.0 regulation team-minute conservation via simplex projection.
- Positional vacated-minute redistribution via PositionalOverlapMatrix W.
- Blowout decay (high-minute starters sit, bench plays), foul-trouble left-tail risk,
  and B2B/3-in-4/altitude fatigue.
- Strict out-of-fold predictions across 2022-25 (season-CV) and out-of-sample on 2025-26 / 2026-27.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from nba_sgp.features.empirical_bayes import TRAIN_SEASONS
from nba_sgp.minutes import enforce_240_minute_conservation
from nba_sgp.minutes.overlap import PositionalOverlapMatrix

logger = logging.getLogger(__name__)

ROLE_COLS = ("fg3_rate", "playmaking_load", "self_creation_idx")
MEAN_FEATURE_COLS = (
    "eb_min",
    "vacated_min_w",
    "eb_min_simplex",
    "blowout_starter_interact",
    "foul_trouble_exposure",
    "is_b2b_num",
    "is_3in4_num",
    "is_altitude_num",
    "is_home_num",
)
STD_FEATURE_COLS = (
    "pred_min_mean",
    "blowout_risk",
    "foul_trouble_exposure",
    "vacated_min_w",
)


@dataclass(frozen=True)
class StageBMetrics:
    split: str
    n_rows: int
    mae_stage_b: float
    rmse_stage_b: float
    mae_eb_baseline: float
    mae_injury_swap_stage_b: float
    mae_injury_swap_baseline: float
    p10_p90_coverage: float
    max_team_sum_err: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_vacated_minutes_features(
    features_df: pd.DataFrame,
    overlap_matrix: PositionalOverlapMatrix,
    lookback_team_games: int = 5,
    min_rotation_eb: float = 12.0,
) -> pd.DataFrame:
    """Compute strictly point-in-time vacated teammate minutes redistributed via W.

    For each (team_id, game_date, game_id), identifies rotation regulars who appeared in
    the team's strictly prior `lookback_team_games` with eb_min >= min_rotation_eb but
    are absent from today's active roster, and distributes their vacated minutes across
    today's active teammates using overlap_matrix W.
    """
    df = features_df.copy()
    df["game_date_dt"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["team_id", "game_date_dt", "game_id", "player_id"]).reset_index(drop=True)

    vacated_w = np.zeros(len(df), dtype=np.float64)
    team_vacated_total = np.zeros(len(df), dtype=np.float64)
    eb_min_simplex = np.zeros(len(df), dtype=np.float64)

    for _, team_df in df.groupby("team_id", sort=False):
        # Rolling memory of recent active rosters: list of dicts {pid: (eb_min, role_vec)}
        recent_rosters: list[dict[int, tuple[float, np.ndarray]]] = []

        for _, game_grp in team_df.groupby(["game_date_dt", "game_id"], sort=True):
            idx = game_grp.index.to_numpy()
            active_pids = game_grp["player_id"].astype(int).tolist()
            active_set = set(active_pids)
            active_eb = game_grp["eb_min"].astype(float).to_numpy()
            active_roles = game_grp[list(ROLE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)

            # Pure EB simplex projection (naive 240-min baseline)
            eb_proj = enforce_240_minute_conservation(np.clip(active_eb, 0.1, 48.0), target_total=240.0)
            eb_min_simplex[idx] = eb_proj

            # Identify absent regulars from strictly prior team games
            absent_map: dict[int, tuple[float, np.ndarray]] = {}
            for past_roster in recent_rosters[-lookback_team_games:]:
                for pid, (past_eb, past_role) in past_roster.items():
                    if pid not in active_set and past_eb >= min_rotation_eb:
                        if pid not in absent_map or past_eb > absent_map[pid][0]:
                            absent_map[pid] = (past_eb, past_role)

            if absent_map:
                total_vac = 0.0
                alloc = np.zeros(len(active_pids), dtype=np.float64)
                for abs_pid, (abs_eb, abs_role) in absent_map.items():
                    weights = overlap_matrix.replacement_weights(
                        absent_player_id=abs_pid,
                        active_player_ids=active_pids,
                        active_base_minutes=active_eb,
                        absent_role_vec=abs_role,
                        active_role_vecs=active_roles,
                    )
                    alloc += abs_eb * weights
                    total_vac += abs_eb
                vacated_w[idx] = alloc
                team_vacated_total[idx] = total_vac

            # Update rolling memory AFTER computing today's features (zero leakage!)
            curr_roster = {
                pid: (float(active_eb[k]), active_roles[k]) for k, pid in enumerate(active_pids)
            }
            recent_rosters.append(curr_roster)

    df["vacated_min_w"] = vacated_w
    df["team_vacated_min_total"] = team_vacated_total
    df["eb_min_simplex"] = eb_min_simplex
    df["blowout_starter_interact"] = df["blowout_risk"].fillna(0.0) * (df["eb_min"] - 20.0)
    df["is_b2b_num"] = df["is_b2b"].astype(float)
    df["is_3in4_num"] = df["is_3in4"].astype(float)
    df["is_altitude_num"] = df["is_altitude"].astype(float)
    df["is_home_num"] = df["is_home"].astype(float)
    return df.drop(columns=["game_date_dt"])


class ConstrainedMinutesAllocator:
    """Predicts exact 240-min conserved mean minutes + calibrated heteroskedastic uncertainty."""

    def __init__(self, alpha_mean: float = 50.0, alpha_std: float = 100.0) -> None:
        self.mean_model = Ridge(alpha=alpha_mean)
        self.std_model = Ridge(alpha=alpha_std)
        self.std_floor = 2.0
        self.std_ceil = 14.0

    def fit(self, train_df: pd.DataFrame) -> ConstrainedMinutesAllocator:
        X_mean = train_df[list(MEAN_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)
        y_min = train_df["actual_min"].astype(float).to_numpy()
        self.mean_model.fit(X_mean, y_min)

        # Compute in-sample projected means to fit heteroskedastic residual scale
        pred_mean = self.predict_mean_conserved(train_df)
        abs_resid = np.abs(y_min - pred_mean) * math.sqrt(math.pi / 2.0)

        std_df = train_df.copy()
        std_df["pred_min_mean"] = pred_mean
        X_std = std_df[list(STD_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)
        self.std_model.fit(X_std, abs_resid)
        return self

    def predict_mean_conserved(self, df: pd.DataFrame, target_total: float = 240.0) -> np.ndarray:
        """Predict raw minutes and project every (game_id, team_id) onto exact 240.0 minutes."""
        X_mean = df[list(MEAN_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)
        raw = np.clip(self.mean_model.predict(X_mean), 0.5, 44.0)

        out = np.empty(len(df), dtype=np.float64)
        tmp = pd.DataFrame(
            {
                "game_id": df["game_id"].to_numpy(),
                "team_id": df["team_id"].to_numpy(),
                "_pos": np.arange(len(df)),
            }
        )
        for _, grp in tmp.groupby(["game_id", "team_id"], sort=False):
            pos = grp["_pos"].to_numpy()
            out[pos] = enforce_240_minute_conservation(raw[pos], target_total=target_total)
        return out

    def predict_distribution(self, df: pd.DataFrame, target_total: float = 240.0) -> pd.DataFrame:
        """Return pred_min_mean, pred_min_std, pred_min_p10, pred_min_p90."""
        mean = self.predict_mean_conserved(df, target_total=target_total)
        std_df = df.copy()
        std_df["pred_min_mean"] = mean
        X_std = std_df[list(STD_FEATURE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)
        std = np.clip(self.std_model.predict(X_std), self.std_floor, self.std_ceil)

        z_90 = 1.28155
        p10 = np.clip(mean - z_90 * std, 0.0, 48.0)
        p90 = np.clip(mean + z_90 * std, 0.0, 48.0)
        return pd.DataFrame(
            {
                "pred_min_mean": mean,
                "pred_min_std": std,
                "pred_min_p10": p10,
                "pred_min_p90": p90,
            },
            index=df.index,
        )

    def allocate_interactive_roster(
        self,
        roster_df: pd.DataFrame,
        active_mask: np.ndarray,
        overlap_matrix: PositionalOverlapMatrix,
        target_total: float = 240.0,
    ) -> pd.DataFrame:
        """Interactive Stage D UI helper: toggle players In/Out and re-allocate exact 240 min."""
        mask = np.asarray(active_mask, dtype=bool)
        if mask.sum() < 5:
            raise ValueError("At least 5 active players are required on a roster.")

        active_df = roster_df.loc[mask].copy().reset_index(drop=True)
        absent_df = roster_df.loc[~mask].copy().reset_index(drop=True)

        active_pids = active_df["player_id"].astype(int).tolist()
        active_eb = active_df["eb_min"].astype(float).to_numpy()
        active_roles = active_df[list(ROLE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)

        vacated = np.zeros(len(active_df), dtype=np.float64)
        for _, abs_row in absent_df.iterrows():
            abs_eb = float(abs_row["eb_min"])
            if abs_eb <= 0.0:
                continue
            abs_role = abs_row[list(ROLE_COLS)].fillna(0.0).to_numpy(dtype=np.float64)
            w = overlap_matrix.replacement_weights(
                absent_player_id=int(abs_row["player_id"]),
                active_player_ids=active_pids,
                active_base_minutes=active_eb,
                absent_role_vec=abs_role,
                active_role_vecs=active_roles,
            )
            vacated += abs_eb * w

        active_df["vacated_min_w"] = vacated
        active_df["eb_min_simplex"] = enforce_240_minute_conservation(
            np.clip(active_eb, 0.1, 48.0), target_total=target_total
        )
        active_df["blowout_starter_interact"] = active_df["blowout_risk"].fillna(0.0) * (
            active_df["eb_min"] - 20.0
        )
        active_df["is_b2b_num"] = active_df["is_b2b"].astype(float)
        active_df["is_3in4_num"] = active_df["is_3in4"].astype(float)
        active_df["is_altitude_num"] = active_df["is_altitude"].astype(float)
        active_df["is_home_num"] = active_df["is_home"].astype(float)

        dist = self.predict_distribution(active_df, target_total=target_total)
        for col in dist.columns:
            active_df[col] = dist[col].to_numpy()
        return active_df


def evaluate_stage_b_split(df: pd.DataFrame, split_name: str) -> StageBMetrics:
    """Compute MAE, RMSE, P10-P90 coverage, Injury-Swap lift, and exact 240-min sum error."""
    y = df["actual_min"].astype(float).to_numpy()
    pred = df["pred_min_mean"].astype(float).to_numpy()
    base = df["eb_min"].astype(float).to_numpy()

    mae_b = float(np.mean(np.abs(y - pred)))
    rmse_b = float(np.sqrt(np.mean((y - pred) ** 2)))
    mae_base = float(np.mean(np.abs(y - base)))

    # Injury-Swap subset: games where >= 24 rotation minutes were vacated by absent regulars
    inj = df[df["team_vacated_min_total"] >= 24.0]
    if not inj.empty:
        mae_inj_b = float(np.mean(np.abs(inj["actual_min"] - inj["pred_min_mean"])))
        mae_inj_base = float(np.mean(np.abs(inj["actual_min"] - inj["eb_min"])))
    else:
        mae_inj_b = mae_b
        mae_inj_base = mae_base

    covered = (y >= df["pred_min_p10"].to_numpy()) & (y <= df["pred_min_p90"].to_numpy())
    coverage = float(np.mean(covered))

    team_sums = df.groupby(["game_id", "team_id"])["pred_min_mean"].sum()
    max_sum_err = float((team_sums - 240.0).abs().max())

    return StageBMetrics(
        split=split_name,
        n_rows=len(df),
        mae_stage_b=round(mae_b, 4),
        rmse_stage_b=round(rmse_b, 4),
        mae_eb_baseline=round(mae_base, 4),
        mae_injury_swap_stage_b=round(mae_inj_b, 4),
        mae_injury_swap_baseline=round(mae_inj_base, 4),
        p10_p90_coverage=round(coverage, 4),
        max_team_sum_err=round(max_sum_err, 9),
    )


def run_stage_b_pipeline(
    processed_dir: Path = Path("data/processed"),
    train_seasons: frozenset[str] = TRAIN_SEASONS,
) -> tuple[pd.DataFrame, list[StageBMetrics]]:
    """Build strict OOF Stage B minutes predictions across 2022-27 and persist back to Parquet."""
    feats_path = processed_dir / "player_game_features.parquet"
    features_df = pd.read_parquet(feats_path)

    stints_path = processed_dir / "stints.parquet"
    stints_df = pd.read_parquet(stints_path) if stints_path.exists() else pd.DataFrame()
    # Fit W strictly on stints from seasons <= val/test without future leakage:
    # For 2022-25/2025-26, stints aren't backfilled yet so W cleanly uses the role-similarity prior;
    # for 2026-27 games, fit W strictly on prior-month/first-half stints or use expanding W.
    overlap_matrix = PositionalOverlapMatrix.fit_from_stints(
        stints_df[stints_df["season"].isin(train_seasons)] if "season" in stints_df.columns else pd.DataFrame()
    )

    df = compute_vacated_minutes_features(features_df, overlap_matrix=overlap_matrix)

    # Strict out-of-fold predictions on 2022-25 (leave-one-season-out CV across the 3 train seasons)
    pred_cols = ["pred_min_mean", "pred_min_std", "pred_min_p10", "pred_min_p90"]
    for col in pred_cols:
        df[col] = np.nan

    train_list = sorted(train_seasons)
    for holdout_szn in train_list:
        tr_mask = df["season"].isin([s for s in train_list if s != holdout_szn])
        ho_mask = df["season"] == holdout_szn
        if tr_mask.sum() == 0 or ho_mask.sum() == 0:
            continue
        alloc = ConstrainedMinutesAllocator().fit(df.loc[tr_mask])
        preds = alloc.predict_distribution(df.loc[ho_mask])
        for col in pred_cols:
            df.loc[ho_mask, col] = preds[col].to_numpy()

    # Fit final Stage B allocator strictly on all 2022-25 train seasons for 2025-26 val & 2026-27 test
    final_alloc = ConstrainedMinutesAllocator().fit(df[df["season"].isin(train_seasons)])
    oos_mask = ~df["season"].isin(train_seasons)
    if oos_mask.any():
        oos_preds = final_alloc.predict_distribution(df.loc[oos_mask])
        for col in pred_cols:
            df.loc[oos_mask, col] = oos_preds[col].to_numpy()

    # Evaluate across Train OOF (2022-25), Val (2025-26), and Test (2026-27)
    metrics: list[StageBMetrics] = []
    for split_name, mask in (
        ("Train OOF (2022-25)", df["season"].isin(train_seasons)),
        ("Val (2025-26)", df["season"] == "2025-26"),
        ("Test (2026-27)", df["season"] == "2026-27"),
    ):
        sub = df[mask]
        if not sub.empty:
            metrics.append(evaluate_stage_b_split(sub, split_name))

    # Persist updated feature store + metrics summary
    df.to_parquet(feats_path, index=False)
    metrics_path = processed_dir / "stage_b_metrics.json"
    metrics_path.write_text(json.dumps([m.to_dict() for m in metrics], indent=2), encoding="utf-8")
    logger.info("Updated %s with Stage B OOF minutes predictions", feats_path)
    return df, metrics
