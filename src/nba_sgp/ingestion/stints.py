"""Exact 10-man stint reconstruction from nba_api GameRotation."""

from __future__ import annotations

import pandas as pd

from nba_sgp.schemas.data_models import StintRecord


def _period_from_elapsed_tenths(t_tenths: float) -> tuple[int, float]:
    """Map elapsed game time in tenths of a second to (period, period_start_tenths)."""
    if t_tenths < 28800.0:
        period = int(t_tenths // 7200.0) + 1
        return period, (period - 1) * 7200.0
    ot_elapsed = t_tenths - 28800.0
    ot_num = int(ot_elapsed // 3000.0)
    return 5 + ot_num, 28800.0 + ot_num * 3000.0


def build_stints_from_game_rotation(
    game_id: str,
    away_rot_df: pd.DataFrame,
    home_rot_df: pd.DataFrame,
) -> list[StintRecord]:
    """Convert nba_api GameRotation away/home DataFrames into validated 10-man StintRecords.

    GameRotation provides exact (IN_TIME_REAL, OUT_TIME_REAL) intervals in tenths of a second
    from tip-off (0..28800 for regulation, +3000 per OT). Sweeping all interval endpoints yields
    exact 10-man stints matching BoxScoreAdvancedV3 to within ~0.1s MAE.
    """
    away_df = away_rot_df[["PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL"]].copy()
    home_df = home_rot_df[["PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL"]].copy()

    # Include period boundaries so stints never straddle quarter/OT breaks
    max_time = max(
        float(away_df["OUT_TIME_REAL"].max()),
        float(home_df["OUT_TIME_REAL"].max()),
    )
    boundaries: set[float] = set(away_df["IN_TIME_REAL"].astype(float))
    boundaries.update(away_df["OUT_TIME_REAL"].astype(float))
    boundaries.update(home_df["IN_TIME_REAL"].astype(float))
    boundaries.update(home_df["OUT_TIME_REAL"].astype(float))

    for reg_mark in (0.0, 7200.0, 14400.0, 21600.0, 28800.0):
        if reg_mark <= max_time:
            boundaries.add(reg_mark)
    ot_mark = 31800.0
    while ot_mark <= max_time:
        boundaries.add(ot_mark)
        ot_mark += 3000.0

    sorted_times = sorted(boundaries)
    records: list[StintRecord] = []
    stint_idx = 0

    for t0, t1 in zip(sorted_times[:-1], sorted_times[1:], strict=True):
        if t1 <= t0:
            continue
        mid = 0.5 * (t0 + t1)
        home_active = sorted(
            home_df.loc[
                (home_df["IN_TIME_REAL"] <= t0) & (home_df["OUT_TIME_REAL"] >= t1),
                "PERSON_ID",
            ]
            .astype(int)
            .unique()
            .tolist()
        )
        away_active = sorted(
            away_df.loc[
                (away_df["IN_TIME_REAL"] <= t0) & (away_df["OUT_TIME_REAL"] >= t1),
                "PERSON_ID",
            ]
            .astype(int)
            .unique()
            .tolist()
        )

        if len(home_active) != 5 or len(away_active) != 5:
            raise ValueError(
                f"Game {game_id} interval [{t0}, {t1}] did not have 5v5 "
                f"(home={len(home_active)}, away={len(away_active)})."
            )

        period, period_start = _period_from_elapsed_tenths(mid)
        period_len = 7200.0 if period <= 4 else 3000.0
        start_sec = (period_len - (t0 - period_start)) / 10.0
        end_sec = (period_len - (t1 - period_start)) / 10.0

        records.append(
            StintRecord(
                game_id=game_id,
                stint_id=stint_idx,
                period=period,
                start_sec=round(start_sec, 2),
                end_sec=round(end_sec, 2),
                duration_sec=round((t1 - t0) / 10.0, 2),
                home_lineup=home_active,
                away_lineup=away_active,
            )
        )
        stint_idx += 1

    return records
