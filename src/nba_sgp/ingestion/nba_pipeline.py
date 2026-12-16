"""Checkpointed, resumable 2022-27 NBA Parquet ingestion pipeline.

Uses:
- Bulk season endpoints (1 call/season): LeagueGameFinder, LeagueGameLog, GravityLeaders (2025-26+)
- Checkpointed per-game endpoints (resumable, flushed every N games):
  GameRotation (exact 10-man stints), BoxScoreSummaryV3 (Table 5 InactivePlayers),
  BoxScoreAdvancedV3 (pace, usage, TS%), and BoxScorePlayerTrackV3 (guarded for 24h lag).
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import pandas as pd
from nba_api.stats.endpoints import (
    BoxScoreAdvancedV3,
    BoxScorePlayerTrackV3,
    BoxScoreSummaryV3,
    GameRotation,
    GravityLeaders,
    LeagueGameFinder,
    LeagueGameLog,
)

from nba_sgp.ingestion.stints import build_stints_from_game_rotation

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_SEASONS: tuple[str, ...] = (
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
)
GRAVITY_SEASONS: frozenset[str] = frozenset({"2025-26", "2026-27"})

# Use nba_api's built-in Akamai-compatible STATS_HEADERS by default (overriding headers
# without x-nba-stats-origin/Accept triggers silent Akamai read timeouts on stats.nba.com).


@dataclass(frozen=True)
class IngestionConfig:
    raw_dir: Path = Path("data/raw/nba")
    processed_dir: Path = Path("data/processed")
    pacing_sec: float = 0.85
    timeout_sec: int = 30
    max_retries: int = 4
    flush_every: int = 25
    seasons: tuple[str, ...] = field(default_factory=lambda: DEFAULT_SEASONS)


def fetch_with_retry(
    fn: Callable[[], T],
    *,
    pacing_sec: float = 0.85,
    max_retries: int = 4,
    label: str = "nba_api",
) -> T:
    """Call an nba_api endpoint with polite pacing and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        time.sleep(pacing_sec + random.uniform(0.0, 0.25))
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            backoff = (2.0**attempt) * 2.0 + random.uniform(0.0, 1.0)
            logger.warning(
                "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                label,
                attempt + 1,
                max_retries + 1,
                exc,
                backoff,
            )
            time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def build_games_table_from_finder(team_games_df: pd.DataFrame, season: str) -> pd.DataFrame:
    """Collapse LeagueGameFinder's 2-rows-per-game DataFrame into 1-row-per-game schema."""
    if team_games_df.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for gid, grp in team_games_df.groupby("GAME_ID", sort=True):
        if len(grp) != 2:
            continue
        home_rows = grp[grp["MATCHUP"].str.contains(r"vs\.", regex=True, na=False)]
        away_rows = grp[grp["MATCHUP"].str.contains(r"@", regex=False, na=False)]
        if len(home_rows) != 1 or len(away_rows) != 1:
            continue

        h = home_rows.iloc[0]
        a = away_rows.iloc[0]
        total_min = float(h.get("MIN", 240.0) or 240.0)
        ot_periods = max(0, round((total_min - 240.0) / 25.0))
        rows.append(
            {
                "game_id": str(gid),
                "season": season,
                "game_date": pd.to_datetime(h["GAME_DATE"]).date(),
                "home_team_id": int(h["TEAM_ID"]),
                "away_team_id": int(a["TEAM_ID"]),
                "home_tricode": str(h["TEAM_ABBREVIATION"]),
                "away_tricode": str(a["TEAM_ABBREVIATION"]),
                "home_pts": int(h["PTS"]),
                "away_pts": int(a["PTS"]),
                "is_overtime": ot_periods > 0,
                "ot_periods": ot_periods,
            }
        )
    return pd.DataFrame(rows)


def load_checkpoint_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def append_checkpoint_ids(path: Path, game_ids: list[str]) -> None:
    if not game_ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for gid in game_ids:
            f.write(f"{gid}\n")


def _write_chunk(df: pd.DataFrame, chunk_dir: Path, prefix: str) -> Path | None:
    if df.empty:
        return None
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    out_path = chunk_dir / f"{prefix}_{ts}.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def ingest_season_bulk(season: str, cfg: IngestionConfig) -> pd.DataFrame:
    """Pull season-level bulk tables (1 API call each): games, player game logs, GravityLeaders."""
    bulk_dir = cfg.raw_dir / "bulk" / season
    bulk_dir.mkdir(parents=True, exist_ok=True)

    # 1. Games schedule & scores
    games_path = bulk_dir / "games.parquet"
    lgf_df = fetch_with_retry(
        lambda: LeagueGameFinder(
            season_nullable=season,
            season_type_nullable="Regular Season",
            league_id_nullable="00",
            timeout=cfg.timeout_sec,
        ).get_data_frames()[0],
        pacing_sec=cfg.pacing_sec,
        max_retries=cfg.max_retries,
        label=f"LeagueGameFinder({season})",
    )
    games_df = build_games_table_from_finder(lgf_df, season=season)
    if not games_df.empty:
        games_df.to_parquet(games_path, index=False)
        logger.info("Saved %d regular-season games for %s", len(games_df), season)

    # 2. Bulk player traditional box scores (1 call for the entire season!)
    pgl_path = bulk_dir / "player_box_traditional.parquet"
    pgl_df = fetch_with_retry(
        lambda: LeagueGameLog(
            season=season,
            season_type_all_star="Regular Season",
            player_or_team_abbreviation="P",
            league_id="00",
            timeout=cfg.timeout_sec,
        ).get_data_frames()[0],
        pacing_sec=cfg.pacing_sec,
        max_retries=cfg.max_retries,
        label=f"LeagueGameLog({season})",
    )
    if not pgl_df.empty:
        pgl_df["season"] = season
        pgl_df.to_parquet(pgl_path, index=False)
        logger.info("Saved %d player game-log rows for %s", len(pgl_df), season)

    # 3. Official NBA Optical Gravity (2025-26+)
    if season in GRAVITY_SEASONS:
        grav_path = bulk_dir / "gravity_leaders.parquet"
        grav_df = fetch_with_retry(
            lambda: GravityLeaders(
                season=season,
                timeout=cfg.timeout_sec,
            ).get_data_frames()[0],
            pacing_sec=cfg.pacing_sec,
            max_retries=cfg.max_retries,
            label=f"GravityLeaders({season})",
        )
        if not grav_df.empty:
            grav_df["season"] = season
            grav_df.to_parquet(grav_path, index=False)
            logger.info("Saved %d GravityLeaders rows for %s", len(grav_df), season)

    return games_df


def _fetch_single_game_payloads(
    game_id: str,
    season: str,
    cfg: IngestionConfig,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Fetch per-game GameRotation, BoxScoreSummaryV3, BoxScoreAdvancedV3, and PlayerTrackV3."""
    # 1. Exact 10-man stints via GameRotation
    rot_dfs = fetch_with_retry(
        lambda: GameRotation(
            game_id=game_id,
            timeout=cfg.timeout_sec,
        ).get_data_frames(),
        pacing_sec=cfg.pacing_sec,
        max_retries=cfg.max_retries,
        label=f"GameRotation({game_id})",
    )
    stint_records = build_stints_from_game_rotation(
        game_id=game_id,
        away_rot_df=rot_dfs[0],
        home_rot_df=rot_dfs[1],
    )
    stint_dicts = [{**rec.model_dump(), "season": season} for rec in stint_records]

    # 2. InactivePlayers via BoxScoreSummaryV3 (Table 5)
    sum_dfs = fetch_with_retry(
        lambda: BoxScoreSummaryV3(
            game_id=game_id,
            timeout=cfg.timeout_sec,
        ).get_data_frames(),
        pacing_sec=cfg.pacing_sec,
        max_retries=cfg.max_retries,
        label=f"BoxScoreSummaryV3({game_id})",
    )
    inactive_df = sum_dfs[5].copy() if len(sum_dfs) > 5 else pd.DataFrame()
    if not inactive_df.empty:
        inactive_df["season"] = season

    # 3. Advanced box score (pace, usage, TS%, official minutes)
    adv_dfs = fetch_with_retry(
        lambda: BoxScoreAdvancedV3(
            game_id=game_id,
            timeout=cfg.timeout_sec,
        ).get_data_frames(),
        pacing_sec=cfg.pacing_sec,
        max_retries=cfg.max_retries,
        label=f"BoxScoreAdvancedV3({game_id})",
    )
    adv_player_df = adv_dfs[0].copy() if len(adv_dfs) > 0 else pd.DataFrame()
    if not adv_player_df.empty:
        adv_player_df["season"] = season

    # 4. Player tracking (touches, passes, secondary/potential assists) — guarded for 24h lag
    track_missing = False
    try:
        track_dfs = fetch_with_retry(
            lambda: BoxScorePlayerTrackV3(
                game_id=game_id,
                timeout=cfg.timeout_sec,
            ).get_data_frames(),
            pacing_sec=cfg.pacing_sec,
            max_retries=1,
            label=f"BoxScorePlayerTrackV3({game_id})",
        )
        track_df = track_dfs[0].copy() if len(track_dfs) > 0 else pd.DataFrame()
        if not track_df.empty:
            track_df["season"] = season
    except AttributeError:
        logger.warning(
            "BoxScorePlayerTrackV3(%s) not settled yet (nba_api NoneType team_stats); queued for retry.",
            game_id,
        )
        track_df = pd.DataFrame()
        track_missing = True

    return stint_dicts, inactive_df, adv_player_df, track_df, track_missing


def ingest_season_games_checkpointed(
    season: str,
    game_ids: list[str],
    cfg: IngestionConfig,
    limit: int | None = None,
) -> dict[str, int]:
    """Ingest per-game endpoints for a season with automatic checkpointing & resume."""
    ckpt_dir = cfg.raw_dir / "checkpoints"
    done_path = ckpt_dir / f"{season}_done.txt"
    missing_track_path = ckpt_dir / f"{season}_track_missing.txt"

    done_ids = load_checkpoint_ids(done_path)
    pending_ids = [gid for gid in game_ids if gid not in done_ids]
    if limit is not None:
        pending_ids = pending_ids[:limit]

    logger.info(
        "Season %s: %d total games | %d already checkpointed | %d to fetch",
        season,
        len(game_ids),
        len(done_ids),
        len(pending_ids),
    )

    stint_buf: list[dict] = []
    inactive_buf: list[pd.DataFrame] = []
    adv_buf: list[pd.DataFrame] = []
    track_buf: list[pd.DataFrame] = []
    done_buf: list[str] = []
    missing_track_buf: list[str] = []
    failed_count = 0

    def flush_buffers() -> None:
        if stint_buf:
            _write_chunk(pd.DataFrame(stint_buf), cfg.raw_dir / "chunks" / "stints" / season, "stints")
            stint_buf.clear()
        if inactive_buf:
            _write_chunk(
                pd.concat(inactive_buf, ignore_index=True),
                cfg.raw_dir / "chunks" / "inactive_players" / season,
                "inactive",
            )
            inactive_buf.clear()
        if adv_buf:
            _write_chunk(
                pd.concat(adv_buf, ignore_index=True),
                cfg.raw_dir / "chunks" / "player_box_advanced" / season,
                "adv",
            )
            adv_buf.clear()
        if track_buf:
            _write_chunk(
                pd.concat(track_buf, ignore_index=True),
                cfg.raw_dir / "chunks" / "player_tracking" / season,
                "track",
            )
            track_buf.clear()
        if done_buf:
            append_checkpoint_ids(done_path, done_buf)
            done_buf.clear()
        if missing_track_buf:
            append_checkpoint_ids(missing_track_path, missing_track_buf)
            missing_track_buf.clear()

    fetched_count = 0
    for idx, gid in enumerate(pending_ids, start=1):
        try:
            stints, inactive_df, adv_df, track_df, track_missing = _fetch_single_game_payloads(
                game_id=gid,
                season=season,
                cfg=cfg,
            )
            stint_buf.extend(stints)
            if not inactive_df.empty:
                inactive_buf.append(inactive_df)
            if not adv_df.empty:
                adv_buf.append(adv_df)
            if not track_df.empty:
                track_buf.append(track_df)
            if track_missing:
                missing_track_buf.append(gid)
            done_buf.append(gid)
            fetched_count += 1
        except Exception as exc:
            failed_count += 1
            logger.error("Failed ingesting game %s (%s): %s", gid, season, exc)

        if idx % cfg.flush_every == 0:
            flush_buffers()
            logger.info("Flushed checkpoint at %d/%d games for %s", idx, len(pending_ids), season)

    flush_buffers()
    return {
        "fetched": fetched_count,
        "skipped_checkpoint": len(done_ids),
        "failed": failed_count,
    }


def consolidate_processed_tables(cfg: IngestionConfig) -> dict[str, int]:
    """Merge bulk and chunked raw Parquet files into deduplicated data/processed/ tables."""
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}

    bulk_specs: dict[str, list[str]] = {
        "games": ["game_id"],
        "player_box_traditional": ["GAME_ID", "PLAYER_ID"],
        "gravity_leaders": ["season", "PLAYERID"],
    }
    for table, dedup_cols in bulk_specs.items():
        paths = sorted((cfg.raw_dir / "bulk").glob(f"*/{table}.parquet"))
        if not paths:
            continue
        df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        present_cols = [c for c in dedup_cols if c in df.columns]
        if present_cols:
            df = df.drop_duplicates(subset=present_cols, keep="last")
        out_path = cfg.processed_dir / f"{table}.parquet"
        df.to_parquet(out_path, index=False)
        summary[table] = len(df)

    chunk_specs: dict[str, list[str]] = {
        "stints": ["game_id", "stint_id"],
        "inactive_players": ["gameId", "personId"],
        "player_box_advanced": ["gameId", "personId"],
        "player_tracking": ["gameId", "personId"],
    }
    for table, dedup_cols in chunk_specs.items():
        paths = sorted((cfg.raw_dir / "chunks" / table).glob("*/*.parquet"))
        if not paths:
            continue
        df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        present_cols = [c for c in dedup_cols if c in df.columns]
        if present_cols:
            df = df.drop_duplicates(subset=present_cols, keep="last")
        out_path = cfg.processed_dir / f"{table}.parquet"
        df.to_parquet(out_path, index=False)
        summary[table] = len(df)

    return summary
