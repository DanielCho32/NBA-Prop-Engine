"""CLI entrypoint for checkpointed 2022-27 NBA Parquet ingestion.

Examples:
    # Quick 3-game smoke test on 2026-27
    .venv/bin/python scripts/ingest_nba.py --seasons 2026-27 --limit 3

    # Bulk-only pull for all 5 seasons (games, player traditional logs, GravityLeaders)
    .venv/bin/python scripts/ingest_nba.py --seasons all --bulk-only

    # Full resumable per-game backfill (safe to Ctrl+C and re-run anytime)
    .venv/bin/python scripts/ingest_nba.py --seasons all
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nba_sgp.ingestion.nba_pipeline import (
    DEFAULT_SEASONS,
    IngestionConfig,
    consolidate_processed_tables,
    ingest_season_bulk,
    ingest_season_games_checkpointed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checkpointed 2022-27 NBA Parquet ingestion pipeline")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=["2026-27"],
        help="Season strings (e.g. 2025-26 2026-27) or 'all' for 2022-23 through 2026-27.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on per-game fetches per season (useful for smoke tests).",
    )
    parser.add_argument(
        "--bulk-only",
        action="store_true",
        help="Only pull season-level bulk tables (games, player game logs, GravityLeaders).",
    )
    parser.add_argument(
        "--consolidate-only",
        action="store_true",
        help="Skip API calls and consolidate existing raw Parquet chunks into data/processed/.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=25,
        help="Flush raw Parquet chunks and checkpoint IDs every N games (default: 25).",
    )
    parser.add_argument(
        "--pacing-sec",
        type=float,
        default=0.85,
        help="Minimum pause between stats.nba.com requests in seconds (default: 0.85).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/nba"),
        help="Directory for checkpointed raw Parquet chunks.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for deduplicated consolidated Parquet tables.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    seasons = DEFAULT_SEASONS if args.seasons == ["all"] else tuple(args.seasons)

    cfg = IngestionConfig(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        pacing_sec=args.pacing_sec,
        flush_every=args.flush_every,
        seasons=seasons,
    )

    if not args.consolidate_only:
        for season in seasons:
            logging.info("=== Ingesting season %s ===", season)
            games_df = ingest_season_bulk(season=season, cfg=cfg)
            if args.bulk_only or games_df.empty:
                continue

            # Fetch oldest-to-newest (or newest-to-oldest when testing with --limit)
            ordered_ids = (
                games_df.sort_values("game_date", ascending=(args.limit is None))["game_id"]
                .tolist()
            )
            stats = ingest_season_games_checkpointed(
                season=season,
                game_ids=ordered_ids,
                cfg=cfg,
                limit=args.limit,
            )
            logging.info("Season %s per-game stats: %s", season, stats)

    summary = consolidate_processed_tables(cfg)
    logging.info("=== Consolidated data/processed/ Parquet Summary ===")
    for table, count in sorted(summary.items()):
        logging.info("  %-26s %8d rows", f"{table}.parquet", count)


if __name__ == "__main__":
    main()
