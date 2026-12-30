"""Unit tests for the Paper-Trading Ledger, Quarter-Kelly sizing, and auto-grader."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from nba_sgp.paper_trading.ledger import (
    PaperBetRecord,
    append_paper_bets,
    compute_ev_pct,
    fractional_kelly_units,
    grade_ledger_against_box_scores,
    summarize_by_model,
    summarize_ledger,
)


def test_kelly_and_ev_math() -> None:
    # Negative EV -> 0 stake
    assert fractional_kelly_units(0.45, 1.91) == 0.0
    assert compute_ev_pct(0.45, 1.91) < 0.0

    # Positive EV (60% at 2.00 decimal -> full Kelly = 20%, quarter Kelly on 100u = 5.0u)
    assert math.isclose(fractional_kelly_units(0.60, 2.00, fraction=0.25, bankroll_units=100.0), 5.0, abs_tol=1e-6)
    assert math.isclose(compute_ev_pct(0.60, 2.00), 20.0, abs_tol=1e-6)


def test_append_dedup_and_grade_singles_and_sgps(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.parquet"
    gdate = date(2026, 12, 16)

    bet_win = PaperBetRecord(
        game_date=gdate,
        source="streamlit_manual",
        bet_type="single",
        player_a_id=101,
        player_a_name="Victor Wembanyama",
        team_a="SAS",
        stat_a="pts",
        side_a="over",
        line_a=31.5,
        decimal_odds=1.91,
        model_prob=0.58,
        book_implied_prob=0.5236,
        ev_pct=10.78,
        kelly_stake_units=2.95,
    )
    bet_loss = PaperBetRecord(
        game_date=gdate,
        source="auto_odds_api",
        bet_type="single",
        player_a_id=102,
        player_a_name="Stephon Castle",
        team_a="SAS",
        stat_a="ast",
        side_a="over",
        line_a=5.5,
        decimal_odds=1.91,
        model_prob=0.55,
        book_implied_prob=0.5236,
        ev_pct=5.05,
        kelly_stake_units=1.38,
    )
    bet_sgp_win = PaperBetRecord(
        game_date=gdate,
        source="streamlit_manual",
        bet_type="sgp_2leg",
        player_a_id=101,
        player_a_name="Victor Wembanyama",
        team_a="SAS",
        stat_a="pts",
        side_a="over",
        line_a=31.5,
        player_b_id=103,
        player_b_name="Devin Vassell",
        team_b="SAS",
        stat_b="pts",
        side_b="over",
        line_b=13.5,
        decimal_odds=3.60,
        model_prob=0.32,
        book_implied_prob=0.2778,
        ev_pct=15.2,
        kelly_stake_units=1.46,
    )
    bet_void = PaperBetRecord(
        game_date=gdate,
        source="streamlit_manual",
        bet_type="single",
        player_a_id=999,
        player_a_name="DNP Player",
        team_a="SAS",
        stat_a="pts",
        side_a="over",
        line_a=10.5,
        decimal_odds=1.91,
        model_prob=0.55,
        book_implied_prob=0.5236,
        ev_pct=5.05,
        kelly_stake_units=1.38,
    )

    # First append adds all 4; duplicate re-append adds 0
    assert append_paper_bets([bet_win, bet_loss, bet_sgp_win, bet_void], ledger_path=ledger_path) == 4
    assert append_paper_bets([bet_win], ledger_path=ledger_path) == 0

    box_df = pd.DataFrame(
        [
            {"GAME_DATE": "2026-12-16", "PLAYER_ID": 101, "MIN": 35.0, "PTS": 34, "AST": 4},
            {"GAME_DATE": "2026-12-16", "PLAYER_ID": 102, "MIN": 32.0, "PTS": 18, "AST": 4},
            {"GAME_DATE": "2026-12-16", "PLAYER_ID": 103, "MIN": 34.0, "PTS": 16, "AST": 3},
            {"GAME_DATE": "2026-12-16", "PLAYER_ID": 999, "MIN": 0.0, "PTS": 0, "AST": 0},
        ]
    )

    graded, count = grade_ledger_against_box_scores(box_df, ledger_path=ledger_path)
    assert count == 4
    assert graded["status"].tolist() == ["WIN", "LOSS", "WIN", "VOID"]

    summ = summarize_ledger(graded)
    assert summ.wins == 2
    assert summ.losses == 1
    assert summ.pushes_or_voids == 1
    assert summ.pending_bets == 0
    assert summ.flat_pnl > 0.0
    assert summ.model_brier is not None and summ.book_brier is not None
    assert summ.model_brier < summ.book_brier


def test_v2_pre_tip_and_ev_guardrails() -> None:
    import sys
    from datetime import UTC, datetime, timedelta

    sys.path.insert(0, str(Path("scripts").resolve()))
    from paper_bet import is_eligible_ev, is_eligible_pre_tip_event

    now = datetime(2026, 12, 21, 23, 0, tzinfo=UTC)
    # Already started -> rejected (no live in-game lines!)
    assert not is_eligible_pre_tip_event(now - timedelta(minutes=10), now)
    # Starting in 2 minutes -> rejected
    assert not is_eligible_pre_tip_event(now + timedelta(minutes=2), now)
    # Starting in 45 minutes -> eligible
    assert is_eligible_pre_tip_event(now + timedelta(minutes=45), now)
    # Starting in 48 hours -> rejected
    assert not is_eligible_pre_tip_event(now + timedelta(hours=48), now)

    # EV guardrails: 4% <= EV <= 18%
    assert not is_eligible_ev(2.5)
    assert is_eligible_ev(6.5)
    assert is_eligible_ev(15.0)
    assert not is_eligible_ev(35.0)  # Breaking-news injury trap rejected


def test_multi_model_arena_dedup_and_leaderboard(tmp_path: Path) -> None:
    """Two different models can log the exact same player/line and appear separately on the leaderboard."""
    ledger_path = tmp_path / "arena.parquet"
    gdate = date(2026, 12, 27)
    base_kwargs = {
        "game_date": gdate,
        "source": "auto_odds_api",
        "bet_type": "single",
        "player_a_id": 101,
        "player_a_name": "Victor Wembanyama",
        "team_a": "SAS",
        "stat_a": "pts",
        "side_a": "over",
        "line_a": 30.5,
        "decimal_odds": 1.91,
        "book_implied_prob": 0.5236,
        "ev_pct": 8.0,
        "kelly_stake_units": 1.5,
    }
    b_ens = PaperBetRecord(model_id="v2.1_ensemble", model_prob=0.60, **base_kwargs)
    b_t3 = PaperBetRecord(model_id="tier3_pytorch", model_prob=0.58, **base_kwargs)

    assert append_paper_bets([b_ens, b_t3], ledger_path=ledger_path) == 2
    assert append_paper_bets([b_ens], ledger_path=ledger_path) == 0

    box_df = pd.DataFrame([{"GAME_DATE": "2026-12-27", "PLAYER_ID": 101, "MIN": 35.0, "PTS": 34, "AST": 4}])
    graded, count = grade_ledger_against_box_scores(box_df, ledger_path=ledger_path)
    assert count == 2

    lb = summarize_by_model(graded)
    assert set(lb["model_id"]) == {"v2.1_ensemble", "tier3_pytorch"}
    assert (lb["win_rate_pct"] == 100.0).all()


def test_espn_injury_resolver_handles_scratches_and_returns() -> None:
    from nba_sgp.ingestion.espn_injuries import resolve_inactive_player_ids

    roster = pd.DataFrame(
        [
            {"player_id": 1, "player_name": "Luka Dončić", "game_date": date(2026, 12, 28), "played_last_game": True},
            {"player_id": 2, "player_name": "Kyrie Irving", "game_date": date(2026, 12, 26), "played_last_game": False},
            {"player_id": 3, "player_name": "Cooper Flagg", "game_date": date(2026, 12, 28), "played_last_game": True},
        ]
    )
    # Luka ruled Out same-day; Kyrie NOT listed Out (returning from 1-game rest!)
    espn = {"DAL": [{"name": "Luka Doncic", "status": "Out", "reason": "Left Calf Strain"}]}
    inactive = resolve_inactive_player_ids(roster, "DAL", espn)
    assert inactive == {1}

    # Offline fallback (empty dict) falls back to ~played_last_game
    assert resolve_inactive_player_ids(roster, "DAL", {}) == {2}
