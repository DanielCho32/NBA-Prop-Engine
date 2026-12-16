"""Unit tests for the checkpointed 2022-27 NBA Parquet ingestion pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_sgp.ingestion import nba_pipeline as np_mod


def test_build_games_table_from_finder_regular_and_ot() -> None:
    df = pd.DataFrame(
        [
            {
                "GAME_ID": "0022600001",
                "GAME_DATE": "2026-10-22",
                "TEAM_ID": 1610612745,
                "TEAM_ABBREVIATION": "HOU",
                "MATCHUP": "HOU vs. LAL",
                "PTS": 115,
                "MIN": 240,
            },
            {
                "GAME_ID": "0022600001",
                "GAME_DATE": "2026-10-22",
                "TEAM_ID": 1610612747,
                "TEAM_ABBREVIATION": "LAL",
                "MATCHUP": "LAL @ HOU",
                "PTS": 108,
                "MIN": 240,
            },
            {
                "GAME_ID": "0022600002",
                "GAME_DATE": "2026-10-23",
                "TEAM_ID": 1610612738,
                "TEAM_ABBREVIATION": "BOS",
                "MATCHUP": "BOS vs. NYK",
                "PTS": 124,
                "MIN": 265,
            },
            {
                "GAME_ID": "0022600002",
                "GAME_DATE": "2026-10-23",
                "TEAM_ID": 1610612752,
                "TEAM_ABBREVIATION": "NYK",
                "MATCHUP": "NYK @ BOS",
                "PTS": 121,
                "MIN": 265,
            },
        ]
    )

    games = np_mod.build_games_table_from_finder(df, season="2026-27")
    assert len(games) == 2

    g1 = games[games["game_id"] == "0022600001"].iloc[0]
    assert g1["home_tricode"] == "HOU"
    assert g1["away_tricode"] == "LAL"
    assert not g1["is_overtime"]
    assert g1["ot_periods"] == 0

    g2 = games[games["game_id"] == "0022600002"].iloc[0]
    assert g2["is_overtime"]
    assert g2["ot_periods"] == 1


def test_checkpoint_resume_and_consolidation(tmp_path: Path, monkeypatch) -> None:
    cfg = np_mod.IngestionConfig(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        pacing_sec=0.0,
        flush_every=2,
    )

    # Pre-seed checkpoint for game 0022600001 so it gets skipped
    done_path = cfg.raw_dir / "checkpoints" / "2026-27_done.txt"
    np_mod.append_checkpoint_ids(done_path, ["0022600001"])

    called_ids: list[str] = []

    def fake_fetch(game_id: str, season: str, cfg: np_mod.IngestionConfig):
        called_ids.append(game_id)
        stints = [
            {
                "game_id": game_id,
                "stint_id": 0,
                "period": 1,
                "start_sec": 720.0,
                "end_sec": 0.0,
                "duration_sec": 720.0,
                "home_lineup": [1, 2, 3, 4, 5],
                "away_lineup": [6, 7, 8, 9, 10],
                "home_poss": 0.0,
                "away_poss": 0.0,
                "home_pts": 0,
                "away_pts": 0,
                "season": season,
            }
        ]
        inactive_df = pd.DataFrame([{"gameId": game_id, "personId": 99, "season": season}])
        adv_df = pd.DataFrame([{"gameId": game_id, "personId": 1, "pace": 100.5, "season": season}])
        # Simulate tracking missing on game 0022600002
        if game_id == "0022600002":
            return stints, inactive_df, adv_df, pd.DataFrame(), True
        track_df = pd.DataFrame([{"gameId": game_id, "personId": 1, "touches": 55, "season": season}])
        return stints, inactive_df, adv_df, track_df, False

    monkeypatch.setattr(np_mod, "_fetch_single_game_payloads", fake_fetch)

    stats = np_mod.ingest_season_games_checkpointed(
        season="2026-27",
        game_ids=["0022600001", "0022600002", "0022600003"],
        cfg=cfg,
    )
    assert stats == {"fetched": 2, "skipped_checkpoint": 1, "failed": 0}
    assert called_ids == ["0022600002", "0022600003"]

    missing_track_ids = np_mod.load_checkpoint_ids(cfg.raw_dir / "checkpoints" / "2026-27_track_missing.txt")
    assert missing_track_ids == {"0022600002"}

    summary = np_mod.consolidate_processed_tables(cfg)
    assert summary["stints"] == 2
    assert summary["inactive_players"] == 2
    assert summary["player_box_advanced"] == 2
    assert summary["player_tracking"] == 1
    assert (cfg.processed_dir / "stints.parquet").exists()
