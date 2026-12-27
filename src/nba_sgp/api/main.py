"""FastAPI inference service serving cached 2026-27 snapshots, Stage B/C/D models, and SHAP."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.stats import nbinom

from nba_sgp.copula import solve_implied_correlation
from nba_sgp.copula.sgp_copula import LineupConditionedCopula, gaussian_copula_joint_over_prob
from nba_sgp.evaluation.metrics import nb_params_from_mean_alpha
from nba_sgp.features.empirical_bayes import TRAIN_SEASONS
from nba_sgp.minutes.allocator import ConstrainedMinutesAllocator
from nba_sgp.minutes.overlap import PositionalOverlapMatrix
from nba_sgp.models.baseline import Tier1RateBaseline
from nba_sgp.models.lgbm_model import Tier2LightGBMModel
from nba_sgp.models.pytorch_structural import (
    PLAYER_STRUCT_FEATURES,
    TEAM_CONTEXT_FEATURES,
    StructuralNBAEquationNet,
    Tier3PyTorchStructuralModel,
)

PROCESSED_DIR = Path("data/processed")

app = FastAPI(
    title="NBA Lineup-Aware Prop & Correlated SGP Pricing Engine",
    version="1.0.0",
)


class MatchupSimRequest(BaseModel):
    home_tricode: str = Field(..., min_length=3, max_length=3)
    away_tricode: str = Field(..., min_length=3, max_length=3)
    inactive_player_ids: list[int] = Field(default_factory=list)


class SGPPairQuoteRequest(BaseModel):
    home_tricode: str = Field(..., min_length=3, max_length=3)
    away_tricode: str = Field(..., min_length=3, max_length=3)
    inactive_player_ids: list[int] = Field(default_factory=list)
    player_a_id: int
    stat_a: Literal["pts", "ast"] = "pts"
    line_a: float = Field(..., gt=0.0)
    player_b_id: int
    stat_b: Literal["pts", "ast"] = "ast"
    line_b: float = Field(..., gt=0.0)
    sportsbook_sgp_decimal_odds: float = Field(..., gt=1.0)


class EngineState:
    """Lazy-loaded cached Parquet tables and trained Stage B/C/D models."""

    def __init__(self, processed_dir: Path = PROCESSED_DIR) -> None:
        self.processed_dir = processed_dir
        self.features_df = pd.read_parquet(processed_dir / "player_game_features.parquet")
        self.stints_df = (
            pd.read_parquet(processed_dir / "stints.parquet")
            if (processed_dir / "stints.parquet").exists()
            else pd.DataFrame()
        )
        # Fit overlap matrix W on all available 2026-27 stints for live matchup simulation
        self.overlap_matrix = PositionalOverlapMatrix.fit_from_stints(self.stints_df)

        # Fit Stage B allocator and Tier 1 linear baseline on 2022-25 train split (<0.4s)
        train_df = self.features_df[self.features_df["season"].isin(TRAIN_SEASONS)]
        self.minutes_allocator = ConstrainedMinutesAllocator().fit(train_df)
        self.t1_pts = Tier1RateBaseline(target="actual_pts").fit(train_df)
        self.t1_ast = Tier1RateBaseline(target="actual_ast").fit(train_df)

        # Latest 2026-27 snapshot per player (most recent game_date per player)
        s27 = self.features_df[self.features_df["season"] == "2026-27"].copy()
        s27 = s27.sort_values(["player_id", "game_date", "game_id"])
        self.latest_players = s27.groupby("player_id", as_index=False).last()

        artifacts = processed_dir / "artifacts"
        self.t2_pts: Tier2LightGBMModel = joblib.load(artifacts / "tier2_lgbm_pts.joblib")
        self.t2_ast: Tier2LightGBMModel = joblib.load(artifacts / "tier2_lgbm_ast.joblib")
        self.copula: LineupConditionedCopula = joblib.load(artifacts / "stage_d_copula.joblib")

        scalers = joblib.load(artifacts / "tier3_scalers.joblib")
        self.t3 = Tier3PyTorchStructuralModel(hidden_dim=32)
        self.t3.player_scaler = scalers["player_scaler"]
        self.t3.team_scaler = scalers["team_scaler"]
        self.t3.net = StructuralNBAEquationNet(
            n_player_feats=len(PLAYER_STRUCT_FEATURES),
            n_team_feats=len(TEAM_CONTEXT_FEATURES),
            hidden_dim=32,
        )
        self.t3.net.load_state_dict(
            torch.load(artifacts / "tier3_pytorch_structural.pt", map_location="cpu", weights_only=True)
        )
        self.t3.net.eval()

        cal_path = artifacts / "ensemble_calibration.json"
        if cal_path.exists():
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            self.cal_alpha_pts: float | None = float(cal["ens_alpha_pts"])
            self.cal_alpha_ast: float | None = float(cal["ens_alpha_ast"])
        else:
            self.cal_alpha_pts = None
            self.cal_alpha_ast = None

    def get_team_roster(self, tricode: str, top_n: int = 12) -> pd.DataFrame:
        sub = self.latest_players[self.latest_players["team_tricode"] == tricode.upper()].copy()
        if sub.empty:
            raise ValueError(f"Unknown team tricode: {tricode}")
        latest_dt = sub["game_date"].max()
        sub["played_last_game"] = sub["game_date"] == latest_dt
        # Exclude one-off garbage-time callups who haven't appeared recently
        days_since = (pd.to_datetime(latest_dt) - pd.to_datetime(sub["game_date"])).dt.days
        sub = sub[(sub["prior_games_played"] >= 5) | (days_since <= 7)].copy()
        return (
            sub.sort_values(["played_last_game", "eb_min"], ascending=[False, False])
            .head(top_n)
            .reset_index(drop=True)
        )

    def simulate_team(
        self,
        tricode: str,
        opp_tricode: str,
        is_home: bool,
        inactive_ids: set[int],
    ) -> pd.DataFrame:
        roster = self.get_team_roster(tricode)
        opp_roster = self.get_team_roster(opp_tricode)
        opp_def_val = float(opp_roster["opp_rim_deterrence"].mean()) if not opp_roster.empty else 0.0
        opp_pace_val = float(opp_roster["team_eb_pace"].mean()) if "team_eb_pace" in opp_roster.columns else 99.0
        opp_pts_all_val = (
            float(opp_roster["opp_eb_pts_allowed"].mean())
            if "opp_eb_pts_allowed" in opp_roster.columns
            else 114.0
        )
        opp_def_rtg_val = (
            float(opp_roster["opp_eb_def_rtg"].mean())
            if "opp_eb_def_rtg" in opp_roster.columns
            else 114.5
        )
        team_pace_val = float(roster["team_eb_pace"].mean()) if "team_eb_pace" in roster.columns else 99.0

        roster["game_id"] = f"SIM_{tricode}_{opp_tricode}"
        roster["is_home"] = is_home
        roster["is_b2b"] = False
        roster["is_3in4"] = False
        roster["is_altitude"] = (tricode.upper() in {"DEN", "UTA"}) if is_home else (opp_tricode.upper() in {"DEN", "UTA"})
        roster["opp_rim_deterrence"] = opp_def_val
        roster["opp_eb_pace"] = opp_pace_val
        roster["matchup_pace_avg"] = 0.5 * (team_pace_val + opp_pace_val)
        roster["opp_eb_pts_allowed"] = opp_pts_all_val
        roster["opp_eb_def_rtg"] = opp_def_rtg_val

        active_mask = ~roster["player_id"].isin(inactive_ids).to_numpy()
        if active_mask.sum() < 5:
            raise ValueError(f"Team {tricode} must have at least 5 active players.")

        alloc_df = self.minutes_allocator.allocate_interactive_roster(
            roster_df=roster,
            active_mask=active_mask,
            overlap_matrix=self.overlap_matrix,
            target_total=240.0,
        )
        # Stage C all 4 model tiers (Tier 1 Ridge, Tier 2 LightGBM, Tier 3 PyTorch, Ensemble)
        t1_mu_p, _ = self.t1_pts.predict_nb(alloc_df)
        t1_mu_a, _ = self.t1_ast.predict_nb(alloc_df)
        t2_mu_p, t2_a_p = self.t2_pts.predict_nb(alloc_df)
        t2_mu_a, t2_a_a = self.t2_ast.predict_nb(alloc_df)
        t3_out = self.t3.predict_nb(alloc_df)

        alloc_df["t1_mu_pts"] = t1_mu_p
        alloc_df["t1_mu_ast"] = t1_mu_a
        alloc_df["t2_mu_pts"] = t2_mu_p
        alloc_df["t2_mu_ast"] = t2_mu_a
        alloc_df["t3_mu_pts"] = t3_out["mu_pts"]
        alloc_df["t3_mu_ast"] = t3_out["mu_ast"]

        alloc_df["mu_pts"] = 0.5 * (t2_mu_p + t3_out["mu_pts"])
        alloc_df["alpha_pts"] = (
            self.cal_alpha_pts if self.cal_alpha_pts is not None else 0.5 * (t2_a_p + t3_out["alpha_pts"])
        )
        alloc_df["mu_ast"] = 0.5 * (t2_mu_a + t3_out["mu_ast"])
        alloc_df["alpha_ast"] = (
            self.cal_alpha_ast if self.cal_alpha_ast is not None else 0.5 * (t2_a_a + t3_out["alpha_ast"])
        )
        alloc_df["usage_share"] = t3_out["usage_share"]

        # Compute exact closest 50/50 half-point O/U lines
        r_p, p_p = nb_params_from_mean_alpha(alloc_df["mu_pts"].to_numpy(), alloc_df["alpha_pts"].to_numpy())
        r_a, p_a = nb_params_from_mean_alpha(alloc_df["mu_ast"].to_numpy(), alloc_df["alpha_ast"].to_numpy())

        def _exact_half_line(r_arr: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
            med = nbinom.ppf(0.50, r_arr, p_arr)
            p_over_hi = 1.0 - nbinom.cdf(med, r_arr, p_arr)
            p_over_lo = 1.0 - np.where(med > 0, nbinom.cdf(med - 1, r_arr, p_arr), 0.0)
            return np.where(
                np.abs(p_over_hi - 0.5) <= np.abs(p_over_lo - 0.5),
                med + 0.5,
                np.maximum(0.5, med - 0.5),
            )

        alloc_df["fair_line_pts"] = _exact_half_line(r_p, p_p)
        alloc_df["fair_line_ast"] = _exact_half_line(r_a, p_a)
        return alloc_df


@lru_cache(maxsize=1)
def get_engine() -> EngineState:
    return EngineState(PROCESSED_DIR)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/teams")
def list_teams() -> dict[str, list[str]]:
    eng = get_engine()
    teams = sorted(eng.latest_players["team_tricode"].dropna().unique().tolist())
    return {"teams": teams}


@app.get("/roster/{team_tricode}")
def get_roster(team_tricode: str) -> dict:
    eng = get_engine()
    try:
        df = eng.get_team_roster(team_tricode)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "team_tricode": team_tricode.upper(),
        "players": df[["player_id", "player_name", "eb_min", "eb_pts_36", "eb_ast_36"]].to_dict(orient="records"),
    }


@app.post("/simulate-matchup")
def simulate_matchup(req: MatchupSimRequest) -> dict:
    eng = get_engine()
    inactive = set(req.inactive_player_ids)
    try:
        home_df = eng.simulate_team(req.home_tricode.upper(), req.away_tricode.upper(), True, inactive)
        away_df = eng.simulate_team(req.away_tricode.upper(), req.home_tricode.upper(), False, inactive)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cols = [
        "player_id",
        "player_name",
        "team_tricode",
        "pred_min_mean",
        "pred_min_std",
        "mu_pts",
        "alpha_pts",
        "fair_line_pts",
        "mu_ast",
        "alpha_ast",
        "fair_line_ast",
        "usage_share",
        "shooting_luck_l5",
    ]
    return {
        "home_tricode": req.home_tricode.upper(),
        "away_tricode": req.away_tricode.upper(),
        "home_players": home_df[cols].to_dict(orient="records"),
        "away_players": away_df[cols].to_dict(orient="records"),
    }


@app.post("/sgp-quote")
def sgp_quote(req: SGPPairQuoteRequest) -> dict:
    eng = get_engine()
    inactive = set(req.inactive_player_ids)
    try:
        home_df = eng.simulate_team(req.home_tricode.upper(), req.away_tricode.upper(), True, inactive)
        away_df = eng.simulate_team(req.away_tricode.upper(), req.home_tricode.upper(), False, inactive)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    combined = pd.concat([home_df, away_df], ignore_index=True)
    ra = combined[combined["player_id"] == req.player_a_id]
    rb = combined[combined["player_id"] == req.player_b_id]
    if ra.empty or rb.empty:
        raise HTTPException(status_code=404, detail="Selected player(s) not active in this matchup.")

    a = ra.iloc[0]
    b = rb.iloc[0]

    def _over_prob(row: pd.Series, stat: str, line: float) -> float:
        mu = float(row[f"mu_{stat}"])
        alpha = float(row[f"alpha_{stat}"])
        r, p = nb_params_from_mean_alpha(np.array([mu]), np.array([alpha]))
        return float(np.clip(1.0 - nbinom.cdf(np.floor(line), r[0], p[0]), 1e-4, 1.0 - 1e-4))

    p_a = _over_prob(a, req.stat_a, req.line_a)
    p_b = _over_prob(b, req.stat_b, req.line_b)

    rho_hat = eng.copula.predict_pair_rho(
        same_player=(req.player_a_id == req.player_b_id),
        same_team=(str(a["team_tricode"]) == str(b["team_tricode"])),
        stat_a=req.stat_a,
        stat_b=req.stat_b,
        min_a=float(a["pred_min_mean"]),
        min_b=float(b["pred_min_mean"]),
        usage_a=float(a["usage_share"]),
        usage_b=float(b["usage_share"]),
        playmaking_a=float(a["playmaking_load"]),
        playmaking_b=float(b["playmaking_load"]),
    )
    rho_implied = solve_implied_correlation(p_a, p_b, req.sportsbook_sgp_decimal_odds)
    fair_joint_p = gaussian_copula_joint_over_prob(p_a, p_b, rho_hat)
    fair_odds = 1.0 / max(fair_joint_p, 1e-6)
    ev_pct = (fair_joint_p * req.sportsbook_sgp_decimal_odds - 1.0) * 100.0

    return {
        "leg_a_prob": round(p_a, 4),
        "leg_b_prob": round(p_b, 4),
        "model_correlation": round(rho_hat, 4),
        "implied_correlation": round(rho_implied, 4),
        "correlation_edge": round(rho_hat - rho_implied, 4),
        "fair_joint_prob": round(fair_joint_p, 4),
        "fair_decimal_odds": round(fair_odds, 3),
        "ev_pct": round(ev_pct, 2),
    }


@app.get("/recency-trap")
def recency_trap(top_n: int = 15) -> dict:
    eng = get_engine()
    qual = eng.latest_players[
        (eng.latest_players["prior_games_played"] >= 10) & (eng.latest_players["eb_min"] >= 20.0)
    ].copy()
    cols = [
        "player_id",
        "player_name",
        "team_tricode",
        "eb_min",
        "actual_pts_l5",
        "eb_xpts_l5",
        "shooting_luck_l5",
        "shooting_luck_l10",
    ]
    hot = qual.sort_values("shooting_luck_l5", ascending=False).head(top_n)[cols].to_dict(orient="records")
    cold = qual.sort_values("shooting_luck_l5", ascending=True).head(top_n)[cols].to_dict(orient="records")
    return {"hot_fade_candidates": hot, "cold_buy_low_candidates": cold}


@app.get("/model-card")
def model_card() -> dict:
    out: dict = {}
    for key, fname in (
        ("stage_b", "stage_b_metrics.json"),
        ("stage_c", "stage_c_benchmarks.json"),
        ("stage_d", "stage_d_benchmarks.json"),
    ):
        p = PROCESSED_DIR / fname
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return out
