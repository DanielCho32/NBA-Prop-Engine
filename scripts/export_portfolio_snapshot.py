"""Export a lightweight, zero-extra-API-credit JSON snapshot for dcho.ca.

Reads your already-computed Stage A/B/C Parquet & JSON artifacts plus your
live DraftKings paper-trading ledger and writes a compact JSON file for the
portfolio's interactive NBA Prop Engine embed.

Usage:
    .venv/bin/python scripts/export_portfolio_snapshot.py \
        --out "/Users/danielcho/.gemini/antigravity/scratch/dcho-portfolio/public/data/nba_engine_snapshot.json"
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
PORTFOLIO_REPO = Path("/Users/danielcho/.gemini/antigravity/scratch/dcho-portfolio")
DEFAULT_OUT = PORTFOLIO_REPO / "public" / "data" / "nba_engine_snapshot.json"

CORE_MODEL_LABELS: dict[str, str] = {
    "v2.1_ensemble": "v2.1 Ensemble (Tier 3+2)",
    "tier3_pytorch": "Tier 3 PyTorch Structural",
    "tier2_lgbm": "Tier 2 LightGBM Poisson",
    "tier1_eb_ridge": "Tier 1 EB Ridge Baseline",
    "v2.0_wide_alpha": "v2.0 Wide-Alpha (Prev)",
}


ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

ESPN_TEAM_TO_TRICODE: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def _norm_name(name: str) -> str:
    """Normalize player name (strip accents, punctuation, Jr./III) for cross-API matching."""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()
    ascii_str = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", ascii_str)
    return re.sub(r"[^a-z0-9]+", " ", ascii_str).strip()


def fetch_espn_injuries() -> dict[str, list[dict[str, str]]]:
    """Fetch public ESPN NBA injury report keyed by NBA 3-letter tricode (safe offline fallback)."""
    try:
        resp = requests.get(ESPN_INJURIES_URL, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("ESPN injuries fetch failed (%s); continuing without live injuries.", exc)
        return {}

    by_team: dict[str, list[dict[str, str]]] = {}
    for team_obj in payload.get("injuries", []):
        tricode = ESPN_TEAM_TO_TRICODE.get(str(team_obj.get("displayName", "")).strip())
        if not tricode:
            continue
        entries: list[dict[str, str]] = []
        for inj in team_obj.get("injuries", []):
            athlete = inj.get("athlete") or {}
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            status = str(inj.get("status") or "").strip()
            if not name or not status:
                continue

            details = inj.get("details") or {}
            side = str(details.get("side") or "").strip()
            inj_type = str(details.get("type") or "").strip()
            detail = str(details.get("detail") or "").strip()
            parts = [p for p in (side, inj_type, detail) if p and p.lower() != "not specified"]
            reason = " ".join(parts).strip()
            if not reason:
                reason = str(inj.get("shortComment") or status).strip()

            entries.append({"name": name, "status": status, "reason": reason})
        by_team[tricode] = entries
    return by_team


def _clean_float(val: Any, digits: int = 2, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return round(f, digits)
    except (TypeError, ValueError):
        return default


def build_paper_trading_summary(
    ledger: pd.DataFrame,
    game_matchups: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    if ledger.empty:
        return {"by_model": [], "recent_bets": [], "equity_curves": {}, "date_range": {"start": "", "end": ""}}

    by_model: list[dict[str, Any]] = []
    for model_id, grp in ledger.groupby("model_id", sort=False):
        graded = grp[grp["status"].isin(["WIN", "LOSS"])]
        wins = int((graded["status"] == "WIN").sum())
        losses = int((graded["status"] == "LOSS").sum())
        pending = int((grp["status"] == "PENDING").sum())
        n_graded = wins + losses

        flat_staked = float(graded["flat_stake_units"].sum()) if n_graded else 0.0
        flat_pnl = float(graded["pnl_flat_units"].fillna(0.0).sum()) if n_graded else 0.0
        kelly_staked = float(graded["kelly_stake_units"].sum()) if n_graded else 0.0
        kelly_pnl = float(graded["pnl_kelly_units"].fillna(0.0).sum()) if n_graded else 0.0

        model_brier: float | None = None
        book_brier: float | None = None
        if n_graded > 0:
            y = (graded["status"] == "WIN").astype(float).to_numpy()
            pm = graded["model_prob"].astype(float).to_numpy()
            pb = graded["book_implied_prob"].astype(float).to_numpy()
            model_brier = round(float(np.mean((pm - y) ** 2)), 4)
            book_brier = round(float(np.mean((pb - y) ** 2)), 4)

        by_model.append(
            {
                "model_id": str(model_id),
                "total_bets": int(len(grp)),
                "graded_bets": n_graded,
                "pending_bets": pending,
                "wins": wins,
                "losses": losses,
                "win_rate": round(wins / n_graded, 4) if n_graded else 0.0,
                "flat_pnl": round(flat_pnl, 2),
                "flat_roi_pct": round((flat_pnl / flat_staked) * 100.0, 2) if flat_staked > 0 else 0.0,
                "kelly_pnl": round(kelly_pnl, 2),
                "kelly_roi_pct": round((kelly_pnl / kelly_staked) * 100.0, 2) if kelly_staked > 0 else 0.0,
                "model_brier": model_brier,
                "book_brier": book_brier,
            }
        )

    # Sort with v2.1_ensemble first, then by total_bets desc
    by_model.sort(key=lambda r: (0 if r["model_id"] == "v2.1_ensemble" else 1, -r["total_bets"]))

    # Recent pre-tip DraftKings picks (prefer v2.1_ensemble)
    v21 = ledger[ledger["model_id"] == "v2.1_ensemble"].copy()
    src = v21 if not v21.empty else ledger.copy()
    src = src.sort_values(["game_date", "ev_pct"], ascending=[False, False]).head(10)
    matchups = game_matchups or {}
    recent_bets = []
    for _, r in src.iterrows():
        gdate = str(r["game_date"])
        team_code = str(r["team_a"])
        opp_code: str | None = None
        venue: str | None = None
        if "opp_team" in r.index and pd.notna(r.get("opp_team")):
            opp_code = str(r["opp_team"])
            venue = "home" if bool(r.get("is_home", True)) else "away"
        elif (gdate, team_code) in matchups:
            opp_code, venue = matchups[(gdate, team_code)]
        matchup_label = (
            f"{team_code} {'vs' if venue == 'home' else '@'} {opp_code}"
            if opp_code
            else None
        )
        recent_bets.append(
            {
                "game_date": gdate,
                "model_id": str(r["model_id"]),
                "player": str(r["player_a_name"]),
                "team": team_code,
                "opponent": opp_code,
                "venue": venue,
                "matchup": matchup_label,
                "stat": str(r["stat_a"]).upper(),
                "side": str(r["side_a"]).upper(),
                "line": _clean_float(r["line_a"], 1),
                "decimal_odds": _clean_float(r["decimal_odds"], 2),
                "model_prob": _clean_float(r["model_prob"], 3),
                "book_prob": _clean_float(r["book_implied_prob"], 3),
                "ev_pct": _clean_float(r["ev_pct"], 1),
                "status": str(r["status"]),
            }
        )

    # Build chronological cumulative PnL equity curves per model (with date stamps)
    equity_curves: dict[str, list[dict[str, Any]]] = {}
    graded_all = ledger[ledger["status"].isin(["WIN", "LOSS"])].copy()
    date_range = {"start": "", "end": ""}
    if not graded_all.empty:
        graded_all["game_date_str"] = graded_all["game_date"].astype(str)
        date_range = {
            "start": str(graded_all["game_date_str"].min()),
            "end": str(graded_all["game_date_str"].max()),
        }
        sort_cols = ["game_date_str"]
        if "logged_at_utc" in graded_all.columns:
            sort_cols.append("logged_at_utc")
        for model_id, grp in graded_all.groupby("model_id", sort=False):
            g_sorted = grp.sort_values(sort_cols)
            flat_cum = g_sorted["pnl_flat_units"].fillna(0.0).cumsum().to_numpy(dtype=float)
            kelly_cum = g_sorted["pnl_kelly_units"].fillna(0.0).cumsum().to_numpy(dtype=float)
            dates = g_sorted["game_date_str"].tolist()
            pts = [{"d": dates[0], "f": 0.0, "k": 0.0}]
            for i in range(len(dates)):
                pts.append(
                    {
                        "d": dates[i],
                        "f": round(float(flat_cum[i]), 2),
                        "k": round(float(kelly_cum[i]), 2),
                    }
                )
            equity_curves[str(model_id)] = pts

    return {
        "by_model": by_model,
        "recent_bets": recent_bets,
        "equity_curves": equity_curves,
        "date_range": date_range,
    }


def build_snapshot(out_path: Path) -> bool:
    features = pd.read_parquet(DATA_DIR / "processed" / "player_game_features.parquet")
    preds = pd.read_parquet(DATA_DIR / "processed" / "stage_c_predictions.parquet")
    stage_b_metrics = json.loads((DATA_DIR / "processed" / "stage_b_metrics.json").read_text())
    stage_c_benchmarks = json.loads((DATA_DIR / "processed" / "stage_c_benchmarks.json").read_text())
    eb_priors = json.loads((DATA_DIR / "processed" / "eb_priors.json").read_text())

    ledger_path = DATA_DIR / "paper_trading" / "ledger.parquet"
    ledger = pd.read_parquet(ledger_path) if ledger_path.exists() else pd.DataFrame()
    if not ledger.empty and "model_id" not in ledger.columns:
        ledger["model_id"] = "v2.1_ensemble"

    # Also include archived v1 ledger (Dec 16-20) so the equity curve shows full v1 -> v2.0 -> v2.1 iteration
    v1_path = DATA_DIR / "paper_trading" / "ledger_v1_stale.parquet"
    ledger_with_v1 = ledger
    if v1_path.exists():
        v1_df = pd.read_parquet(v1_path)
        if not v1_df.empty:
            v1_df = v1_df.copy()
            v1_df["model_id"] = "v1_archived"
            ledger_with_v1 = (
                v1_df if ledger.empty else pd.concat([v1_df, ledger], ignore_index=True)
            )

    # Latest DraftKings lines per (player_id, stat) from paper trading ledger
    dk_lines: dict[tuple[int, str], dict[str, Any]] = {}
    if not ledger.empty:
        l_sorted = ledger.sort_values("game_date", ascending=False)
        for _, r in l_sorted.iterrows():
            key = (int(r["player_a_id"]), str(r["stat_a"]).lower())
            if key not in dk_lines:
                dk_lines[key] = {
                    "line": _clean_float(r["line_a"], 1),
                    "side": str(r["side_a"]).lower(),
                    "decimal_odds": _clean_float(r["decimal_odds"], 2),
                    "book_prob": _clean_float(r["book_implied_prob"], 3),
                    "game_date": str(r["game_date"]),
                }

    # Lookup exact game matchups from games.parquet + latest inactive players per team
    games_path = DATA_DIR / "processed" / "games.parquet"
    inact_path = DATA_DIR / "processed" / "inactive_players.parquet"
    game_matchups: dict[tuple[str, str], tuple[str, str]] = {}
    latest_game_id_by_team: dict[int, str] = {}
    if games_path.exists():
        games_df = pd.read_parquet(games_path)
        games_df["game_date_str"] = pd.to_datetime(games_df["game_date"]).dt.strftime("%Y-%m-%d")
        games_sorted = games_df.sort_values(["game_date_str", "game_id"])
        for _, gr in games_sorted.iterrows():
            gd = str(gr["game_date_str"])
            ht = str(gr["home_tricode"])
            at = str(gr["away_tricode"])
            gid = str(gr["game_id"])
            game_matchups[(gd, ht)] = (at, "home")
            game_matchups[(gd, at)] = (ht, "away")
            latest_game_id_by_team[int(gr["home_team_id"])] = gid
            latest_game_id_by_team[int(gr["away_team_id"])] = gid

    inactive_by_game_team: dict[tuple[str, int], list[int]] = {}
    if inact_path.exists():
        inact_df = pd.read_parquet(inact_path)
        for _, ir in inact_df.iterrows():
            key = (str(ir["gameId"]), int(ir["teamId"]))
            inactive_by_game_team.setdefault(key, []).append(int(ir["personId"]))

    # Filter to latest season (2026-27)
    latest_season = str(features["season"].max())
    f_cur = features[features["season"] == latest_season].copy()
    f_cur["game_date"] = pd.to_datetime(f_cur["game_date"])
    p_cur = preds[preds["season"] == latest_season].copy()
    p_cur["game_date"] = pd.to_datetime(p_cur["game_date"])

    # Latest row per player in 2026-27 + true forward-looking Last-5 (including latest finished game)
    f_sorted = f_cur.sort_values(["game_date", "game_id"])
    f_latest = f_sorted.groupby("player_id", as_index=False).last()

    l5_lookup: dict[int, tuple[float, float, float]] = {}
    for pid_key, pgrp in f_sorted.groupby("player_id", sort=False):
        tail5 = pgrp.tail(5)
        l5_actual = float(tail5["actual_pts"].mean())
        l5_xpts = float((tail5["eb_pts_36"] * tail5["actual_min"] / 36.0).mean())
        l5_lookup[int(pid_key)] = (l5_actual, l5_xpts, l5_actual - l5_xpts)
    p_latest = (
        p_cur.sort_values(["game_date", "game_id"])
        .groupby("player_id", as_index=False)
        .last()[
            [
                "player_id",
                "t3_mu_pts",
                "t3_mu_ast",
                "t3_usage_share",
                "t2_mu_pts",
                "t2_mu_ast",
                "ens_mu_pts",
                "ens_mu_ast",
            ]
        ]
    )

    merged = f_latest.merge(p_latest, on="player_id", how="left")
    as_of_date = str(f_cur["game_date"].max().date())

    # Latest defensive rating per team_id (from rows where that team is the opponent)
    def_rtg_by_team_id: dict[int, float] = {}
    if "opp_team_id" in f_sorted.columns and "opp_eb_def_rtg" in f_sorted.columns:
        opp_latest = (
            f_sorted.dropna(subset=["opp_team_id", "opp_eb_def_rtg"])
            .groupby("opp_team_id", as_index=False)
            .last()
        )
        for _, orow in opp_latest.iterrows():
            def_rtg_by_team_id[int(orow["opp_team_id"])] = _clean_float(
                orow["opp_eb_def_rtg"], 1, 114.5
            )

    # Fetch live ESPN NBA injury report (safe fallback to {} when offline)
    espn_injuries = fetch_espn_injuries()

    # Build 30-team rosters (top 8 rotation players per team, normalized to 240.0 min)
    teams: list[dict[str, Any]] = []
    for tricode, tgrp in merged.groupby("team_tricode", sort=True):
        # Prioritize players who played recently and have highest projected minutes
        tgrp = tgrp.sort_values(["pred_min_mean", "eb_min"], ascending=False).head(8).copy()
        if len(tgrp) < 5:
            continue

        raw_mins = tgrp["pred_min_mean"].fillna(tgrp["eb_min"]).clip(lower=6.0).to_numpy(dtype=float)
        norm_mins = raw_mins * (240.0 / raw_mins.sum())

        team_name = str(tgrp["TEAM_NAME"].iloc[0]) if "TEAM_NAME" in tgrp.columns else str(tricode)
        team_id_val = int(tgrp["team_id"].iloc[0])
        team_pace = _clean_float(tgrp["team_eb_pace"].median(), 1, 99.0)
        team_def_rtg = def_rtg_by_team_id.get(team_id_val, 114.5)

        roster_list: list[dict[str, Any]] = []
        for idx, (_, r) in enumerate(tgrp.iterrows()):
            pid = int(r["player_id"])
            base_min = round(float(norm_mins[idx]), 1)
            eb_pts_36 = _clean_float(r["eb_pts_36"], 1, 14.0)
            eb_ast_36 = _clean_float(r["eb_ast_36"], 1, 3.0)
            t1_pts = round(base_min * eb_pts_36 / 36.0, 1)
            t1_ast = round(base_min * eb_ast_36 / 36.0, 1)

            t2_pts = _clean_float(r.get("t2_mu_pts"), 1, t1_pts)
            t2_ast = _clean_float(r.get("t2_mu_ast"), 1, t1_ast)
            t3_pts = _clean_float(r.get("t3_mu_pts"), 1, t1_pts)
            t3_ast = _clean_float(r.get("t3_mu_ast"), 1, t1_ast)
            ens_pts = _clean_float(r.get("ens_mu_pts"), 1, round(0.5 * (t2_pts + t3_pts), 1))
            ens_ast = _clean_float(r.get("ens_mu_ast"), 1, round(0.5 * (t2_ast + t3_ast), 1))

            # Scale model base projections slightly if raw_min differed from normalized base_min
            raw_m = max(float(r.get("pred_min_mean") or base_min), 1.0)
            scale = base_min / raw_m

            dk_pts = dk_lines.get((pid, "pts"))
            dk_ast = dk_lines.get((pid, "ast"))

            roster_list.append(
                {
                    "id": pid,
                    "name": str(r["player_name"]),
                    "starter": idx < 5,
                    "base_min": base_min,
                    "eb_min": _clean_float(r["eb_min"], 1, base_min),
                    "usage": _clean_float(r.get("t3_usage_share"), 3, 0.18),
                    "eb_pts_36": eb_pts_36,
                    "eb_ast_36": eb_ast_36,
                    "l5_pts": _clean_float(l5_lookup.get(pid, (t1_pts, t1_pts, 0.0))[0], 1, t1_pts),
                    "xpts_l5": _clean_float(l5_lookup.get(pid, (t1_pts, t1_pts, 0.0))[1], 1, t1_pts),
                    "shooting_luck_l5": _clean_float(l5_lookup.get(pid, (t1_pts, t1_pts, 0.0))[2], 2, 0.0),
                    "models": {
                        "v2.1_ensemble": {
                            "pts": round(ens_pts * scale, 1),
                            "ast": round(ens_ast * scale, 1),
                        },
                        "tier3_pytorch": {
                            "pts": round(t3_pts * scale, 1),
                            "ast": round(t3_ast * scale, 1),
                        },
                        "tier2_lgbm": {
                            "pts": round(t2_pts * scale, 1),
                            "ast": round(t2_ast * scale, 1),
                        },
                        "tier1_eb_ridge": {
                            "pts": t1_pts,
                            "ast": t1_ast,
                        },
                    },
                    "dk_pts": dk_pts,
                    "dk_ast": dk_ast,
                }
            )

        # Ensure exact 240.0 sum after rounding
        drift = round(240.0 - sum(p["base_min"] for p in roster_list), 1)
        if roster_list and abs(drift) > 0:
            roster_list[0]["base_min"] = round(roster_list[0]["base_min"] + drift, 1)

        latest_gid = latest_game_id_by_team.get(team_id_val, "")
        team_inactive_set = set(inactive_by_game_team.get((latest_gid, team_id_val), []))
        team_injuries = espn_injuries.get(str(tricode), [])
        out_names = {
            _norm_name(inj["name"])
            for inj in team_injuries
            if inj["status"].strip().lower() == "out"
        }
        roster_inactive_ids = [
            p["id"]
            for p in roster_list
            if (p["id"] in team_inactive_set) or (_norm_name(p["name"]) in out_names)
        ]

        teams.append(
            {
                "tricode": str(tricode),
                "name": team_name,
                "pace": team_pace,
                "def_rtg": team_def_rtg,
                "injuries": team_injuries,
                "inactive_ids": roster_inactive_ids,
                "roster": roster_list,
            }
        )

    # Filter Stage C benchmarks to Test (2026-27) main 4 models
    test_benchmarks = [
        b
        for b in stage_c_benchmarks
        if b.get("split") == "Test (2026-27)"
        and b.get("model_name")
        in ("Tier1_EB_Ridge", "Tier2_LightGBM", "Tier3_PyTorch_Struct", "Tier3+2_Ensemble")
    ]
    stage_b_test = next(
        (m for m in stage_b_metrics if m.get("split") == "Test (2026-27)"),
        stage_b_metrics[-1],
    )

    paper_trading = build_paper_trading_summary(ledger_with_v1, game_matchups=game_matchups)

    # Core 4 roster-simulator models + any additional models tracked in ledger.parquet (e.g. v2.0, v2.2, v3.0)
    core_ids = ["v2.1_ensemble", "tier3_pytorch", "tier2_lgbm", "tier1_eb_ridge"]
    extra_ids = [
        row["model_id"]
        for row in paper_trading["by_model"]
        if row["model_id"] not in core_ids
    ]
    available_models = [
        {"id": mid, "label": CORE_MODEL_LABELS.get(mid, mid.replace("_", " ").title())}
        for mid in core_ids + extra_ids
    ]

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "season": latest_season,
        "as_of_date": as_of_date,
        "available_models": available_models,
        "stage_b_test": stage_b_test,
        "stage_c_test": test_benchmarks,
        "eb_priors": eb_priors,
        "paper_trading": paper_trading,
        "teams": teams,
    }

    # Skip rewriting if substantive content (ignoring generated_at_utc) is unchanged
    if out_path.exists():
        try:
            old_payload = json.loads(out_path.read_text(encoding="utf-8"))
            old_cmp = {k: v for k, v in old_payload.items() if k != "generated_at_utc"}
            new_cmp = {k: v for k, v in payload.items() if k != "generated_at_utc"}
            if old_cmp == new_cmp:
                logger.info("Portfolio snapshot unchanged (%s); skipping write.", as_of_date)
                print(f"Snapshot unchanged ({as_of_date}); skipped write.")
                return False
        except (json.JSONDecodeError, OSError):
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {len(teams)} NBA teams ({as_of_date}) to {out_path} ({size_kb:.1f} KB)")
    return True


def git_push_snapshot_if_changed(
    out_path: Path = DEFAULT_OUT,
    portfolio_repo: Path = PORTFOLIO_REPO,
) -> bool:
    """Commit and push public/data/nba_engine_snapshot.json if modified in the portfolio repo."""
    if not (portfolio_repo / ".git").exists():
        logger.warning("Portfolio git repo not found at %s; skipping git push.", portfolio_repo)
        return False

    rel_path = str(out_path.resolve().relative_to(portfolio_repo.resolve()))
    status = subprocess.run(
        ["git", "status", "--porcelain", rel_path],
        cwd=portfolio_repo,
        capture_output=True,
        text=True,
        check=True,
    )
    if not status.stdout.strip():
        logger.info("No git diff for %s in %s; skipping commit/push.", rel_path, portfolio_repo)
        return False

    subprocess.run(["git", "add", rel_path], cwd=portfolio_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "Update NBA Prop Engine snapshot"],
        cwd=portfolio_repo,
        check=True,
    )
    subprocess.run(["git", "push"], cwd=portfolio_repo, check=True)
    logger.info("Committed and pushed %s to %s (Cloudflare auto-deploy triggered).", rel_path, portfolio_repo)
    return True


def publish_portfolio_snapshot(
    out_path: Path = DEFAULT_OUT,
    portfolio_repo: Path = PORTFOLIO_REPO,
    push: bool = True,
) -> bool:
    """Export snapshot JSON and optionally commit + push to the dcho.ca portfolio repo."""
    changed = build_snapshot(out_path)
    if push and (changed or (portfolio_repo / ".git").exists()):
        return git_push_snapshot_if_changed(out_path=out_path, portfolio_repo=portfolio_repo)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--push",
        action="store_true",
        help="Commit and push the updated snapshot to the portfolio repo if changed.",
    )
    args = parser.parse_args()
    publish_portfolio_snapshot(out_path=args.out, push=args.push)


if __name__ == "__main__":
    main()
