"""CLI entrypoint: Automated pre-tip paper-bet scanner using The Odds API (free tier).

v2 Guardrails (from Dec 16-20 post-mortem):
1. Auto-refreshes 2026-27 bulk games + player logs and rebuilds Stage A & B before scanning
   so rosters and EB stats are always up-to-date (never stale).
2. Strict pre-tip guard: skips any event whose commence_time <= now + 5 min (never bets live lines).
3. Injury-trap EV cap: requires min_ev_pct (4.0%) <= EV <= max_ev_pct (18.0%) so extreme
   discrepancies caused by late-breaking injury news are skipped rather than blindly bet.
4. Conservative Quarter-Kelly cap: max 2.0u per bet (prevents single-game bankroll swings).
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import torch
from dotenv import load_dotenv
from scipy.stats import nbinom

from nba_sgp.api.main import EngineState
from nba_sgp.evaluation.metrics import nb_params_from_mean_alpha
from nba_sgp.features.store import build_feature_store
from nba_sgp.ingestion.espn_injuries import fetch_espn_injuries, resolve_inactive_player_ids
from nba_sgp.ingestion.nba_pipeline import (
    IngestionConfig,
    consolidate_processed_tables,
    ingest_season_bulk,
)
from nba_sgp.ingestion.odds_logger import (
    MARKETS,
    ODDS_API_BASE,
    SPORT_KEY,
    parse_prop_event_payload,
)
from nba_sgp.minutes.allocator import run_stage_b_pipeline
from nba_sgp.paper_trading.ledger import (
    DEFAULT_LEDGER_PATH,
    PaperBetRecord,
    append_paper_bets,
    compute_ev_pct,
    fractional_kelly_units,
)

# Map The Odds API full team names to NBA tricodes
TEAM_NAME_TO_TRICODE: dict[str, str] = {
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
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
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


def is_eligible_pre_tip_event(
    commence_time_utc: datetime,
    now_utc: datetime,
    min_lead_minutes: int = 5,
    max_lead_hours: int = 24,
) -> bool:
    """Return True iff game has not tipped off yet (>=5m away) and is within next 24h."""
    delta = commence_time_utc - now_utc
    return timedelta(minutes=min_lead_minutes) <= delta <= timedelta(hours=max_lead_hours)


def is_eligible_ev(ev_pct: float, min_ev_pct: float = 4.0, max_ev_pct: float = 18.0) -> bool:
    """Filter out low-edge noise (<min_ev_pct) and breaking-injury traps (>max_ev_pct)."""
    return min_ev_pct <= ev_pct <= max_ev_pct


def refresh_current_season_snapshot(season: str = "2026-27") -> None:
    """Fast (~5s) refresh of current-season games/box-logs + Stage A & Stage B features."""
    logging.info("Refreshing %s NBA games & player box logs before scanning odds...", season)
    cfg = IngestionConfig(seasons=(season,))
    ingest_season_bulk(season=season, cfg=cfg)
    consolidate_processed_tables(cfg)
    build_feature_store(processed_dir=cfg.processed_dir)
    run_stage_b_pipeline(processed_dir=cfg.processed_dir)
    logging.info("Snapshot refresh complete.")


def _get_json_with_retry(
    url: str,
    params: dict[str, Any],
    *,
    timeout: int = 30,
    max_retries: int = 3,
) -> Any:
    """HTTP GET JSON with exponential backoff so transient timeouts never skip a slate."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            wait = 2.0 * (2**attempt)
            logging.warning(
                "Odds API request failed (attempt %d/%d): %s — retrying in %.0fs",
                attempt + 1,
                max_retries,
                exc,
                wait,
            )
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated pre-tip NBA prop paper-betting scanner (v2)")
    parser.add_argument("--max-events", type=int, default=6, help="Max pre-tip games to query (2 credits/game)")
    parser.add_argument("--min-ev-pct", type=float, default=4.0, help="Min +EV%% threshold (default: 4.0)")
    parser.add_argument("--max-ev-pct", type=float, default=18.0, help="Max +EV%% injury-trap cap (default: 18.0)")
    parser.add_argument("--max-kelly-units", type=float, default=2.0, help="Max Quarter-Kelly units/bet (default: 2.0)")
    parser.add_argument("--book", type=str, default="draftkings", help="Preferred sportsbook key (default: draftkings)")
    parser.add_argument("--skip-refresh", action="store_true", help="Skip pre-scan 2026-27 nba_api snapshot refresh")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    load_dotenv()
    torch.set_num_threads(1)
    args = parse_args()

    api_key = os.getenv("THE_ODDS_API_KEY", "").strip()
    if not api_key:
        print(
            "THE_ODDS_API_KEY is not set. Add it to .env (free key at https://the-odds-api.com) "
            "or use the 1-Click Paper Bet Logger inside Streamlit (`make app`)."
        )
        return

    if not args.skip_refresh:
        try:
            refresh_current_season_snapshot(season="2026-27")
        except Exception as exc:
            logging.warning("Pre-scan snapshot refresh failed (%s); continuing with cached snapshot.", exc)

    eng = EngineState(Path("data/processed"))
    espn_injuries = fetch_espn_injuries()
    if espn_injuries:
        logging.info("Loaded live ESPN NBA injury report for %d teams.", len(espn_injuries))
    snapshot_ts = datetime.now(UTC)

    events_json = _get_json_with_retry(
        f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events",
        params={"apiKey": api_key},
    )

    # Strictly keep ONLY pre-tip events (not yet started, within next 24h)
    upcoming_events = []
    for ev in events_json:
        ct = datetime.fromisoformat(str(ev["commence_time"]).replace("Z", "+00:00"))
        if is_eligible_pre_tip_event(ct, snapshot_ts):
            upcoming_events.append(ev)
    events = upcoming_events[: args.max_events]
    logging.info("Scanning %d upcoming pre-tip NBA events (~%d API credits)...", len(events), len(events) * len(MARKETS))

    new_bets: list[PaperBetRecord] = []
    raw_slate_rows: list[dict[str, Any]] = []
    checked_sides = 0
    skipped_alt_odds = 0
    skipped_low_ev = 0
    skipped_high_ev_trap = 0

    for ev in events:
        home_tri = TEAM_NAME_TO_TRICODE.get(str(ev.get("home_team", "")))
        away_tri = TEAM_NAME_TO_TRICODE.get(str(ev.get("away_team", "")))
        if not home_tri or not away_tri:
            continue

        try:
            odds_payload = _get_json_with_retry(
                f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events/{ev['id']}/odds",
                params={
                    "apiKey": api_key,
                    "regions": "us",
                    "markets": ",".join(MARKETS),
                    "oddsFormat": "decimal",
                },
            )
        except requests.RequestException as exc:
            logging.warning("Skipping event %s after retries failed: %s", ev["id"], exc)
            continue
        prop_lines = parse_prop_event_payload(odds_payload, snapshot_ts)
        if not prop_lines:
            continue

        book_lines = [p for p in prop_lines if p.sportsbook == args.book] or prop_lines

        h_ros = eng.get_team_roster(home_tri)
        a_ros = eng.get_team_roster(away_tri)
        inactive = resolve_inactive_player_ids(h_ros, home_tri, espn_injuries) | resolve_inactive_player_ids(
            a_ros, away_tri, espn_injuries
        )
        sim_h = eng.simulate_team(home_tri, away_tri, True, inactive)
        sim_a = eng.simulate_team(away_tri, home_tri, False, inactive)
        sim_all = {str(r["player_name"]).lower(): r for _, r in sim_h.iterrows()}
        sim_all.update({str(r["player_name"]).lower(): r for _, r in sim_a.iterrows()})

        # NBA official GAME_DATE is US Eastern Time
        game_dt = (
            datetime.fromisoformat(str(ev["commence_time"]).replace("Z", "+00:00"))
            .astimezone(ZoneInfo("America/New_York"))
            .date()
        )

        # Archive full unfiltered sportsbook slate (0 extra API credits) for future model backtests
        for pl_raw in prop_lines:
            row_dict = pl_raw.model_dump()
            row_dict["game_date"] = game_dt
            row_dict["home_tricode"] = home_tri
            row_dict["away_tricode"] = away_tri
            raw_slate_rows.append(row_dict)

        # Champion-Challenger Arena: score all 6 models (4 v2.1 tiers + v2.0 + v1_archived)
        # on the exact same pre-tip DraftKings lines (0 extra Odds API credits).
        # Format: (model_id, mu_prefix, alpha_pts_ovr, alpha_ast_ovr, min_ev, max_ev, max_kelly)
        arena_models: tuple[tuple[str, str, float | None, float | None, float, float, float], ...] = (
            ("v2.1_ensemble", "mu", None, None, args.min_ev_pct, args.max_ev_pct, args.max_kelly_units),
            ("tier3_pytorch", "t3_mu", None, None, args.min_ev_pct, args.max_ev_pct, args.max_kelly_units),
            ("tier2_lgbm", "t2_mu", None, None, args.min_ev_pct, args.max_ev_pct, args.max_kelly_units),
            ("tier1_eb_ridge", "t1_mu", None, None, args.min_ev_pct, args.max_ev_pct, args.max_kelly_units),
            ("v2.0_wide_alpha", "mu", 0.3034, 0.08918, args.min_ev_pct, args.max_ev_pct, args.max_kelly_units),
            ("v1_archived", "mu", 0.3034, 0.25, 3.0, 999.0, 5.0),
        )

        for pl in book_lines:
            prow = sim_all.get(pl.player_name.lower())
            if prow is None:
                continue
            stat = "pts" if pl.market == "player_points" else "ast"
            default_alpha = float(prow[f"alpha_{stat}"])

            for model_id, mu_prefix, a_pts_ovr, a_ast_ovr, min_ev, max_ev, max_k in arena_models:
                mu_val = float(prow[f"{mu_prefix}_{stat}"])
                alpha_val = (
                    a_pts_ovr if (stat == "pts" and a_pts_ovr is not None)
                    else a_ast_ovr if (stat == "ast" and a_ast_ovr is not None)
                    else default_alpha
                )
                r_nb, p_nb = nb_params_from_mean_alpha(np.array([mu_val]), np.array([alpha_val]))
                p_over = float(
                    np.clip(1.0 - nbinom.cdf(np.floor(pl.line), r_nb[0], p_nb[0]), 1e-4, 1.0 - 1e-4)
                )
                p_under = 1.0 - p_over

                for side, mod_p, dec_odds, book_p in (
                    ("over", p_over, pl.over_odds, pl.devig_over_prob),
                    ("under", p_under, pl.under_odds, 1.0 - pl.devig_over_prob),
                ):
                    checked_sides += 1
                    # Skip extreme longshot/heavy-juice alt lines outside standard main-line range
                    if not (1.50 <= dec_odds <= 2.50):
                        skipped_alt_odds += 1
                        continue
                    ev_pct = compute_ev_pct(mod_p, dec_odds)
                    if ev_pct < min_ev:
                        skipped_low_ev += 1
                        continue
                    if ev_pct > max_ev:
                        skipped_high_ev_trap += 1
                        continue
                    team_tri = str(prow["team_tricode"])
                    player_is_home = team_tri == home_tri
                    opp_tri = away_tri if player_is_home else home_tri
                    new_bets.append(
                        PaperBetRecord(
                            game_date=game_dt,
                            model_id=model_id,
                            source="auto_odds_api",
                            bet_type="single",
                            sportsbook=pl.sportsbook,
                            player_a_id=int(prow["player_id"]),
                            player_a_name=str(prow["player_name"]),
                            team_a=team_tri,
                            opp_team=opp_tri,
                            is_home=player_is_home,
                            stat_a=stat,
                            side_a=side,  # type: ignore[arg-type]
                            line_a=pl.line,
                            decimal_odds=dec_odds,
                            model_prob=round(mod_p, 4),
                            book_implied_prob=round(book_p, 4),
                            ev_pct=ev_pct,
                            kelly_stake_units=fractional_kelly_units(
                                mod_p, dec_odds, max_units=max_k
                            ),
                        )
                    )

    # Persist full unfiltered daily odds slate to data/raw/odds/ (gitignored, 0 extra API credits)
    if raw_slate_rows:
        try:
            slate_dir = Path("data/raw/odds")
            slate_dir.mkdir(parents=True, exist_ok=True)
            slate_date = str(raw_slate_rows[0]["game_date"])
            slate_path = slate_dir / f"slate_{slate_date}.parquet"
            new_slate_df = pd.DataFrame(raw_slate_rows)
            if slate_path.exists():
                old_slate_df = pd.read_parquet(slate_path)
                combined_slate = pd.concat([old_slate_df, new_slate_df], ignore_index=True)
                combined_slate = combined_slate.drop_duplicates(
                    subset=["event_id", "player_name", "market", "sportsbook", "line"],
                    keep="last",
                )
            else:
                combined_slate = new_slate_df
            combined_slate.to_parquet(slate_path, index=False)
            logging.info("Archived %d full unfiltered prop lines to %s", len(combined_slate), slate_path)
        except Exception as exc:
            logging.warning("Failed archiving raw daily odds slate: %s", exc)

    added = append_paper_bets(new_bets, ledger_path=args.ledger)
    if added > 0:
        logging.info("Logged %d new v2 +EV paper bets to %s", added, args.ledger)
    elif not events:
        logging.info("No bets logged: 0 upcoming pre-tip NBA games in the next 24h.")
    elif not new_bets:
        logging.info(
            "No eligible bets found (%d player-sides checked: %d below min EV%%, "
            "%d skipped as >max EV%% injury traps, %d outside 1.50-2.50 main-line odds).",
            checked_sides,
            skipped_low_ev,
            skipped_high_ev_trap,
            skipped_alt_odds,
        )
    else:
        logging.info(
            "No new bets added: all %d eligible +EV bets were already logged in %s.",
            len(new_bets),
            args.ledger,
        )

    # Auto-export & push updated JSON snapshot to dcho.ca portfolio repo (0 extra API credits)
    try:
        from export_portfolio_snapshot import publish_portfolio_snapshot

        publish_portfolio_snapshot(push=True)
    except Exception as exc:
        logging.warning("Portfolio snapshot export/push skipped or failed: %s", exc)


if __name__ == "__main__":
    main()
