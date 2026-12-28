"""CLI entrypoint: Auto-grade PENDING paper bets against official 2026-27 NBA box scores."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import LeagueGameLog

from nba_sgp.paper_trading.ledger import (
    DEFAULT_LEDGER_PATH,
    grade_ledger_against_box_scores,
    summarize_by_model,
    summarize_ledger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-grade pending paper bets via official NBA box scores")
    parser.add_argument("--season", type=str, default="2026-27")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Grade using local data/processed/player_box_traditional.parquet without hitting nba_api.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    args = parse_args()

    if args.offline:
        box_df = pd.read_parquet("data/processed/player_box_traditional.parquet")
    else:
        logging.info("Fetching latest %s regular-season box scores (1 free nba_api call)...", args.season)
        try:
            box_df = LeagueGameLog(
                season=args.season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="P",
                league_id="00",
                timeout=30,
            ).get_data_frames()[0]
        except Exception as exc:
            logging.warning("Live LeagueGameLog failed (%s); falling back to local Parquet.", exc)
            box_df = pd.read_parquet("data/processed/player_box_traditional.parquet")

    ledger, newly_graded = grade_ledger_against_box_scores(box_df, ledger_path=args.ledger)
    summary = summarize_ledger(ledger)

    print(f"\n=== Paper-Trading Financial Scorecard ({newly_graded} newly graded) ===")
    print(f"Total Bets:   {summary.total_bets}  (Graded: {summary.graded_bets} | Pending: {summary.pending_bets})")
    print(f"Record:       {summary.wins}W - {summary.losses}L ({summary.pushes_or_voids} Push/Void) | Win Rate: {summary.win_rate:.1%}")
    print(f"Flat 1-Unit:  PnL = {summary.flat_pnl:+.2f}u on {summary.flat_staked:.1f}u staked | ROI = {summary.flat_roi_pct:+.2f}%")
    print(f"Quarter-Kelly: PnL = {summary.kelly_pnl:+.2f}u on {summary.kelly_staked:.2f}u staked | ROI = {summary.kelly_roi_pct:+.2f}%")
    if summary.model_brier is not None and summary.book_brier is not None:
        print(f"Brier Score:  Model = {summary.model_brier:.5f} vs. Sportsbook = {summary.book_brier:.5f} (lower = better)")

    lb = summarize_by_model(ledger)
    if not lb.empty:
        print("\n=== Champion-Challenger Model Leaderboard ===")
        print(lb.to_string(index=False))

    # Auto-export & push updated JSON snapshot to dcho.ca portfolio repo (0 extra API credits)
    try:
        from export_portfolio_snapshot import publish_portfolio_snapshot

        publish_portfolio_snapshot(push=True)
    except Exception as exc:
        logging.warning("Portfolio snapshot export/push skipped or failed: %s", exc)


if __name__ == "__main__":
    main()
