"""Paper-trading ledger supporting standalone props and 2-leg SGPs with Quarter-Kelly sizing."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_LEDGER_PATH = Path("data/paper_trading/ledger.parquet")


class PaperBetRecord(BaseModel):
    """Single timestamped pre-tip paper bet (standalone prop or 2-leg SGP)."""

    bet_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    logged_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    game_date: date
    model_id: str = "v2.1_ensemble"
    source: Literal["streamlit_manual", "auto_odds_api"]
    bet_type: Literal["single", "sgp_2leg"]
    sportsbook: str = "draftkings"

    # Leg A (always populated)
    player_a_id: int
    player_a_name: str
    team_a: str
    opp_team: str | None = None
    is_home: bool | None = None
    stat_a: Literal["pts", "ast"]
    side_a: Literal["over", "under"] = "over"
    line_a: float = Field(..., gt=0.0)

    # Leg B (populated only for sgp_2leg)
    player_b_id: int | None = None
    player_b_name: str | None = None
    team_b: str | None = None
    stat_b: Literal["pts", "ast"] | None = None
    side_b: Literal["over", "under"] | None = None
    line_b: float | None = None

    # Pricing & sizing (locked strictly pre-tip)
    decimal_odds: float = Field(..., gt=1.0)
    model_prob: float = Field(..., gt=0.0, lt=1.0)
    book_implied_prob: float = Field(..., gt=0.0, lt=1.0)
    ev_pct: float
    kelly_stake_units: float = Field(..., ge=0.0)
    flat_stake_units: float = Field(1.0, gt=0.0)

    # Settlement fields (populated post-game by paper-grade)
    status: Literal["PENDING", "WIN", "LOSS", "PUSH", "VOID"] = "PENDING"
    actual_a: float | None = None
    actual_b: float | None = None
    pnl_flat_units: float | None = None
    pnl_kelly_units: float | None = None
    graded_at_utc: datetime | None = None


@dataclass(frozen=True)
class PaperTradingSummary:
    total_bets: int
    graded_bets: int
    pending_bets: int
    wins: int
    losses: int
    pushes_or_voids: int
    win_rate: float
    flat_staked: float
    flat_pnl: float
    flat_roi_pct: float
    kelly_staked: float
    kelly_pnl: float
    kelly_roi_pct: float
    model_brier: float | None
    book_brier: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def fractional_kelly_units(
    model_prob: float,
    decimal_odds: float,
    *,
    fraction: float = 0.25,
    bankroll_units: float = 100.0,
    max_units: float = 5.0,
) -> float:
    """Compute fractional Kelly stake in units (default: Quarter-Kelly on 100-unit bankroll)."""
    b = decimal_odds - 1.0
    if b <= 0.0:
        return 0.0
    p = float(np.clip(model_prob, 1e-4, 1.0 - 1e-4))
    q = 1.0 - p
    full_kelly = (b * p - q) / b
    if full_kelly <= 0.0:
        return 0.0
    stake = full_kelly * fraction * bankroll_units
    return round(float(min(stake, max_units)), 3)


def compute_ev_pct(model_prob: float, decimal_odds: float) -> float:
    """Expected Value % = (p * decimal_odds - 1) * 100."""
    return round((model_prob * decimal_odds - 1.0) * 100.0, 2)


def load_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> pd.DataFrame:
    if not ledger_path.exists():
        return pd.DataFrame(columns=list(PaperBetRecord.model_fields.keys()))
    df = pd.read_parquet(ledger_path)
    if "model_id" not in df.columns:
        df["model_id"] = "v2.1_ensemble"
    else:
        df["model_id"] = df["model_id"].fillna("v2.1_ensemble")
    if "opp_team" not in df.columns:
        df["opp_team"] = None
    if "is_home" not in df.columns:
        df["is_home"] = None
    return df


def save_ledger(df: pd.DataFrame, ledger_path: Path = DEFAULT_LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ledger_path, index=False)


def append_paper_bets(
    bets: list[PaperBetRecord],
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    deduplicate: bool = True,
) -> int:
    """Append new PaperBetRecords to ledger.parquet, skipping exact same-day duplicates."""
    if not bets:
        return 0
    existing = load_ledger(ledger_path)
    new_df = pd.DataFrame([b.model_dump() for b in bets])

    if deduplicate and not existing.empty:
        dedup_keys = [
            "game_date",
            "model_id",
            "bet_type",
            "player_a_id",
            "stat_a",
            "side_a",
            "player_b_id",
            "stat_b",
        ]
        def _row_keys(frame: pd.DataFrame) -> pd.Series:
            parts = []
            for col in dedup_keys:
                s = frame[col]
                if col in ("player_a_id", "player_b_id"):
                    s = s.apply(lambda v: "NONE" if pd.isna(v) else str(int(v)))
                else:
                    s = s.apply(lambda v: "NONE" if pd.isna(v) else str(v))
                parts.append(s)
            key = parts[0]
            for p in parts[1:]:
                key = key + "|" + p
            return key

        ex_keys = set(_row_keys(existing))
        new_keys = _row_keys(new_df)
        new_df = new_df[~new_keys.isin(ex_keys)].reset_index(drop=True)

    if new_df.empty:
        return 0

    combined = new_df if existing.empty else pd.concat([existing, new_df], ignore_index=True)
    save_ledger(combined, ledger_path)
    return len(new_df)


def _eval_leg(actual_val: float, line: float, side: str) -> Literal["WIN", "LOSS", "PUSH"]:
    if actual_val == line:
        return "PUSH"
    if side == "over":
        return "WIN" if actual_val > line else "LOSS"
    return "WIN" if actual_val < line else "LOSS"


def grade_ledger_against_box_scores(
    box_scores_df: pd.DataFrame,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> tuple[pd.DataFrame, int]:
    """Grade all PENDING bets whose game_date has completed box scores.

    box_scores_df must have columns: GAME_DATE, PLAYER_ID, MIN, PTS, AST.
    Players who played 0 minutes (DNP) are graded VOID (stake returned, 0 PnL).
    """
    ledger = load_ledger(ledger_path)
    if ledger.empty or box_scores_df.empty:
        return ledger, 0

    bx = box_scores_df.copy()
    bx["_gdate"] = pd.to_datetime(bx["GAME_DATE"]).dt.date
    # Index by (game_date, player_id)
    lookup: dict[tuple[date, int], tuple[float, float, float]] = {}
    for _, r in bx.iterrows():
        lookup[(r["_gdate"], int(r["PLAYER_ID"]))] = (
            float(r["MIN"]),
            float(r["PTS"]),
            float(r["AST"]),
        )
    available_dates = set(bx["_gdate"].unique())

    graded_now = 0
    now_utc = datetime.now(UTC)

    for idx, row in ledger.iterrows():
        if row["status"] != "PENDING":
            continue
        gdate = pd.to_datetime(row["game_date"]).date()
        if gdate not in available_dates:
            continue

        pid_a = int(row["player_a_id"])
        rec_a = lookup.get((gdate, pid_a))
        if rec_a is None or rec_a[0] <= 0.0:
            # Player did not play -> VOID
            ledger.at[idx, "status"] = "VOID"
            ledger.at[idx, "pnl_flat_units"] = 0.0
            ledger.at[idx, "pnl_kelly_units"] = 0.0
            ledger.at[idx, "graded_at_utc"] = now_utc
            graded_now += 1
            continue

        val_a = rec_a[1] if row["stat_a"] == "pts" else rec_a[2]
        res_a = _eval_leg(val_a, float(row["line_a"]), str(row["side_a"]))
        ledger.at[idx, "actual_a"] = val_a

        if row["bet_type"] == "single":
            final_status = res_a
        else:
            pid_b = int(row["player_b_id"])
            rec_b = lookup.get((gdate, pid_b))
            if rec_b is None or rec_b[0] <= 0.0:
                ledger.at[idx, "status"] = "VOID"
                ledger.at[idx, "pnl_flat_units"] = 0.0
                ledger.at[idx, "pnl_kelly_units"] = 0.0
                ledger.at[idx, "graded_at_utc"] = now_utc
                graded_now += 1
                continue
            val_b = rec_b[1] if row["stat_b"] == "pts" else rec_b[2]
            res_b = _eval_leg(val_b, float(row["line_b"]), str(row["side_b"] or "over"))
            ledger.at[idx, "actual_b"] = val_b

            if res_a == "WIN" and res_b == "WIN":
                final_status = "WIN"
            elif res_a == "LOSS" or res_b == "LOSS":
                final_status = "LOSS"
            else:
                final_status = "PUSH"

        odds = float(row["decimal_odds"])
        f_stake = float(row["flat_stake_units"])
        k_stake = float(row["kelly_stake_units"])

        if final_status == "WIN":
            pnl_f = f_stake * (odds - 1.0)
            pnl_k = k_stake * (odds - 1.0)
        elif final_status == "LOSS":
            pnl_f = -f_stake
            pnl_k = -k_stake
        else:
            pnl_f = 0.0
            pnl_k = 0.0

        ledger.at[idx, "status"] = final_status
        ledger.at[idx, "pnl_flat_units"] = round(pnl_f, 4)
        ledger.at[idx, "pnl_kelly_units"] = round(pnl_k, 4)
        ledger.at[idx, "graded_at_utc"] = now_utc
        graded_now += 1

    if graded_now > 0:
        save_ledger(ledger, ledger_path)
    return ledger, graded_now


def summarize_ledger(ledger: pd.DataFrame) -> PaperTradingSummary:
    """Compute financial & statistical Brier score scorecard from the paper-trading ledger."""
    if ledger.empty:
        return PaperTradingSummary(0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None)

    settled = ledger[ledger["status"].isin(["WIN", "LOSS"])]
    pending = ledger[ledger["status"] == "PENDING"]
    pv = ledger[ledger["status"].isin(["PUSH", "VOID"])]

    wins = int((settled["status"] == "WIN").sum())
    losses = int((settled["status"] == "LOSS").sum())
    n_decided = wins + losses

    f_staked = float(settled["flat_stake_units"].sum()) if n_decided else 0.0
    f_pnl = float(settled["pnl_flat_units"].sum()) if n_decided else 0.0
    k_staked = float(settled["kelly_stake_units"].sum()) if n_decided else 0.0
    k_pnl = float(settled["pnl_kelly_units"].sum()) if n_decided else 0.0

    if n_decided > 0:
        y = (settled["status"] == "WIN").astype(float).to_numpy()
        p_mod = settled["model_prob"].astype(float).to_numpy()
        p_book = settled["book_implied_prob"].astype(float).to_numpy()
        model_brier = round(float(np.mean((y - p_mod) ** 2)), 5)
        book_brier = round(float(np.mean((y - p_book) ** 2)), 5)
    else:
        model_brier = None
        book_brier = None

    return PaperTradingSummary(
        total_bets=len(ledger),
        graded_bets=n_decided + len(pv),
        pending_bets=len(pending),
        wins=wins,
        losses=losses,
        pushes_or_voids=len(pv),
        win_rate=round(wins / n_decided, 4) if n_decided else 0.0,
        flat_staked=round(f_staked, 3),
        flat_pnl=round(f_pnl, 3),
        flat_roi_pct=round((f_pnl / f_staked) * 100.0, 2) if f_staked > 0 else 0.0,
        kelly_staked=round(k_staked, 3),
        kelly_pnl=round(k_pnl, 3),
        kelly_roi_pct=round((k_pnl / k_staked) * 100.0, 2) if k_staked > 0 else 0.0,
        model_brier=model_brier,
        book_brier=book_brier,
    )


def summarize_by_model(ledger: pd.DataFrame) -> pd.DataFrame:
    """Build a Champion-Challenger leaderboard comparing all models in ledger.parquet."""
    if ledger.empty:
        return pd.DataFrame()
    work = ledger.copy()
    if "model_id" not in work.columns:
        work["model_id"] = "v2.1_ensemble"

    rows: list[dict] = []
    for mid, grp in work.groupby("model_id", sort=True):
        s = summarize_ledger(grp)
        brier_edge = (
            round(s.book_brier - s.model_brier, 5)
            if s.model_brier is not None and s.book_brier is not None
            else None
        )
        rows.append(
            {
                "model_id": str(mid),
                "total_bets": s.total_bets,
                "graded": s.graded_bets,
                "pending": s.pending_bets,
                "record": f"{s.wins}-{s.losses}",
                "win_rate_pct": round(s.win_rate * 100.0, 1),
                "flat_pnl_u": round(s.flat_pnl, 2),
                "flat_roi_pct": s.flat_roi_pct,
                "kelly_pnl_u": round(s.kelly_pnl, 2),
                "model_brier": s.model_brier,
                "book_brier": s.book_brier,
                "brier_edge": brier_edge,
            }
        )
    return pd.DataFrame(rows).sort_values("flat_roi_pct", ascending=False).reset_index(drop=True)
