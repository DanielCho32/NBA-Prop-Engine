"""Week 1 Data Feasibility Spike for the NBA Prop & SGP Pricing Engine.

Verifies:
1. nba_api version and V3 + GravityLeaders endpoint availability.
2. Live pulls for GravityLeaders, BoxScoreSummaryV3 (inactive players),
   BoxScorePlayerTrackV3, BoxScoreTraditionalV3, BoxScoreAdvancedV3, PlayByPlayV3.
3. Custom PlayByPlayV3 stint reconstruction accuracy vs. BoxScoreAdvancedV3 minutes
   across a sample of recent regular-season games.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any

import nba_api
import pandas as pd
from nba_api.stats.endpoints import (
    BoxScoreAdvancedV3,
    BoxScorePlayerTrackV3,
    BoxScoreSummaryV3,
    BoxScoreTraditionalV3,
    LeagueGameFinder,
    PlayByPlayV3,
)

PACING_SEC = 0.85


def parse_iso_clock(clock_str: str) -> float:
    """Convert PlayByPlayV3 ISO clock like 'PT11M42.00S' to seconds remaining."""
    if not isinstance(clock_str, str):
        return 0.0
    match = re.match(r"PT(\d+)M([\d.]+)S", clock_str.strip())
    if match:
        return int(match.group(1)) * 60.0 + float(match.group(2))
    return 0.0


def parse_box_minutes(min_str: Any) -> float:
    """Convert BoxScore minutes ('34:12', 'PT34M12.00S', or float) to seconds."""
    if pd.isna(min_str) or str(min_str).strip() in ("", "0", "0.0"):
        return 0.0
    s = str(min_str).strip()
    if s.startswith("PT"):
        return parse_iso_clock(s)
    if ":" in s:
        parts = s.split(":")
        return float(parts[0]) * 60.0 + float(parts[1])
    return float(s) * 60.0


def period_length_sec(period: int) -> float:
    return 720.0 if period <= 4 else 300.0


def match_player_by_name(name_str: str, team_box: pd.DataFrame) -> int | None:
    """Match a PlayByPlayV3 player name fragment to personId on the same team."""
    target = name_str.strip().lower()
    for _, brow in team_box.iterrows():
        fam = str(brow.get("familyName", "")).strip().lower()
        first = str(brow.get("firstName", "")).strip().lower()
        name_i = str(brow.get("nameI", "")).strip().lower()
        full = f"{first} {fam}".strip()
        if target in (fam, name_i, full):
            return int(brow["personId"])
    # Fallback: partial suffix match (e.g. "G. Payton II" vs "Payton II")
    for _, brow in team_box.iterrows():
        fam = str(brow.get("familyName", "")).strip().lower()
        name_i = str(brow.get("nameI", "")).strip().lower()
        if target and (target in fam or fam in target or target in name_i):
            return int(brow["personId"])
    return None


def reconstruct_stints_from_pbp(
    pbp_df: pd.DataFrame,
    box_trad_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Reconstruct 10-man stints from PlayByPlayV3 and sum player seconds."""
    player_team: dict[int, int] = {}
    p1_starters: dict[int, set[int]] = defaultdict(set)
    team_boxes: dict[int, pd.DataFrame] = {}
    for tid, tdf in box_trad_df.groupby("teamId"):
        tid_int = int(tid)
        team_boxes[tid_int] = tdf
        for _, row in tdf.iterrows():
            pid = int(row["personId"])
            player_team[pid] = tid_int
            pos = str(row.get("position", "") or "").strip()
            if pos:
                p1_starters[tid_int].add(pid)

    team_ids = sorted(p1_starters.keys())
    stints: list[dict[str, Any]] = []
    player_seconds: dict[int, float] = defaultdict(float)

    for period, pdf in pbp_df.groupby("period", sort=True):
        period_int = int(period)
        pdf = pdf.sort_values("actionNumber").reset_index(drop=True)

        # Infer period starters for each team:
        # In PlayByPlayV3, substitution personId is the OUTGOING player ("SUB: <In> FOR <Out>").
        if period_int == 1 and all(len(p1_starters[t]) == 5 for t in team_ids):
            on_court: dict[int, set[int]] = {t: set(p1_starters[t]) for t in team_ids}
        else:
            on_court = {t: set() for t in team_ids}
            subbed_in: set[int] = set()

            for _, ev in pdf.iterrows():
                action_type = str(ev.get("actionType", "")).lower()
                pid = int(ev["personId"]) if pd.notna(ev.get("personId")) and int(ev["personId"]) > 0 else 0
                tid = int(ev["teamId"]) if pd.notna(ev.get("teamId")) and int(ev["teamId"]) > 0 else 0
                desc = str(ev.get("description", ""))

                if action_type == "substitution" and tid in team_boxes:
                    # Outgoing player (pid) must have started if not previously subbed in
                    if pid in player_team and pid not in subbed_in:
                        on_court[tid].add(pid)
                    m = re.match(r"SUB:\s*(.+?)\s+FOR\s+", desc)
                    if m:
                        pid_in = match_player_by_name(m.group(1), team_boxes[tid])
                        if pid_in is not None:
                            subbed_in.add(pid_in)
                else:
                    if pid in player_team and pid not in subbed_in:
                        t = player_team[pid]
                        on_court[t].add(pid)

        # Walk events to accumulate stint durations
        prev_clock = period_length_sec(period_int)
        i = 0
        n = len(pdf)
        while i < n:
            ev = pdf.iloc[i]
            action_type = str(ev.get("actionType", "")).lower()
            if action_type == "substitution":
                cur_clock = parse_iso_clock(ev.get("clock", ""))
                dur = max(0.0, prev_clock - cur_clock)
                if dur > 0:
                    for t in team_ids:
                        for pid in on_court[t]:
                            player_seconds[pid] += dur
                    stints.append(
                        {
                            "period": period_int,
                            "start_sec": prev_clock,
                            "end_sec": cur_clock,
                            "duration_sec": dur,
                            "lineup_sizes": [len(on_court[t]) for t in team_ids],
                        }
                    )
                prev_clock = cur_clock

                # Process all simultaneous substitutions at this exact clock
                while (
                    i < n
                    and str(pdf.iloc[i].get("actionType", "")).lower() == "substitution"
                    and parse_iso_clock(pdf.iloc[i].get("clock", "")) == cur_clock
                ):
                    sub_ev = pdf.iloc[i]
                    desc = str(sub_ev.get("description", ""))
                    pid_out = int(sub_ev["personId"]) if pd.notna(sub_ev.get("personId")) else 0
                    tid = int(sub_ev["teamId"]) if pd.notna(sub_ev.get("teamId")) else 0
                    if tid in on_court:
                        if pid_out > 0:
                            on_court[tid].discard(pid_out)
                        m = re.match(r"SUB:\s*(.+?)\s+FOR\s+", desc)
                        if m:
                            pid_in = match_player_by_name(m.group(1), team_boxes[tid])
                            if pid_in is not None:
                                on_court[tid].add(pid_in)
                    i += 1
            else:
                i += 1

        # End of period stint
        if prev_clock > 0:
            for t in team_ids:
                for pid in on_court[t]:
                    player_seconds[pid] += prev_clock
            stints.append(
                {
                    "period": period_int,
                    "start_sec": prev_clock,
                    "end_sec": 0.0,
                    "duration_sec": prev_clock,
                    "lineup_sizes": [len(on_court[t]) for t in team_ids],
                }
            )

    return pd.DataFrame(stints), dict(player_seconds)


def main() -> None:
    print(f"=== NBA API Feasibility Spike ===")
    print(f"nba_api version: {nba_api.__version__}")

    # 1. Check GravityLeaders availability
    print("\n--- 1. Testing GravityLeaders ---")
    try:
        from nba_api.stats.endpoints import GravityLeaders

        for szn in ["2025-26", "2026-27"]:
            time.sleep(PACING_SEC)
            try:
                gl = GravityLeaders(season=szn)
                df_gl = gl.get_data_frames()[0]
                print(f"GravityLeaders ({szn}): {len(df_gl)} rows | cols={list(df_gl.columns)[:12]}...")
            except Exception as e:
                print(f"GravityLeaders ({szn}) error: {e}")
    except ImportError as e:
        print(f"GravityLeaders NOT importable: {e}")

    # 2. Fetch recent regular-season games
    print("\n--- 2. Fetching Recent Regular-Season Games ---")
    games_df = pd.DataFrame()
    chosen_season = None
    for szn in ["2026-27", "2025-26"]:
        time.sleep(PACING_SEC)
        try:
            lgf = LeagueGameFinder(
                season_nullable=szn,
                season_type_nullable="Regular Season",
                league_id_nullable="00",
            )
            df = lgf.get_data_frames()[0]
            if len(df) > 0:
                games_df = df
                chosen_season = szn
                print(f"Found {len(df)} team-game rows for {szn} ({df['GAME_ID'].nunique()} unique games).")
                break
        except Exception as e:
            print(f"LeagueGameFinder ({szn}) error: {e}")

    if games_df.empty:
        print("ERROR: Could not fetch any games.")
        return

    sample_game_ids = (
        games_df.sort_values("GAME_DATE", ascending=False)["GAME_ID"]
        .drop_duplicates()
        .head(5)
        .tolist()
    )
    print(f"Sample 5 game IDs ({chosen_season}): {sample_game_ids}")

    # 3. Inspect V3 schemas on first game
    gid0 = sample_game_ids[0]
    print(f"\n--- 3. Inspecting V3 Endpoints on Game {gid0} ---")
    time.sleep(PACING_SEC)
    bs_sum = BoxScoreSummaryV3(game_id=gid0)
    sum_dfs = bs_sum.get_data_frames()
    print(f"BoxScoreSummaryV3 returned {len(sum_dfs)} tables; shapes={[d.shape for d in sum_dfs]}")
    for idx, d in enumerate(sum_dfs):
        print(f"  Table {idx} {d.shape} cols: {list(d.columns)[:10]}")

    for test_gid in [sample_game_ids[0], sample_game_ids[-1]]:
        time.sleep(PACING_SEC)
        try:
            bs_track = BoxScorePlayerTrackV3(game_id=test_gid)
            track_df = bs_track.get_data_frames()[0]
            print(f"BoxScorePlayerTrackV3 ({test_gid}): {track_df.shape} | sample cols={list(track_df.columns)[:12]}")
            break
        except Exception as e:
            print(f"BoxScorePlayerTrackV3 ({test_gid}) error: {type(e).__name__}: {e}")

    # 4. Run PlayByPlayV3 stint reconstruction vs BoxScoreAdvancedV3 across sample games
    print(f"\n--- 4. PlayByPlayV3 Stint Reconstruction vs BoxScoreAdvancedV3 ({len(sample_game_ids)} games) ---")
    all_errors: list[float] = []
    for idx, gid in enumerate(sample_game_ids):
        time.sleep(PACING_SEC)
        pbp_df = PlayByPlayV3(game_id=gid).get_data_frames()[0]
        time.sleep(PACING_SEC)
        box_trad_df = BoxScoreTraditionalV3(game_id=gid).get_data_frames()[0]
        time.sleep(PACING_SEC)
        box_adv_df = BoxScoreAdvancedV3(game_id=gid).get_data_frames()[0]

        if idx == 0:
            subs = pbp_df[pbp_df["actionType"].str.lower() == "substitution"]
            print(f"PlayByPlayV3 cols: {list(pbp_df.columns)}")
            print(f"Sample substitution rows:\n{subs[['period', 'clock', 'teamId', 'personId', 'playerNameI', 'description']].head(3)}")

        stints_df, recon_sec = reconstruct_stints_from_pbp(pbp_df, box_trad_df)

        game_errs = []
        for _, row in box_adv_df.iterrows():
            pid = int(row["personId"])
            official_sec = parse_box_minutes(row["minutes"])
            pred_sec = recon_sec.get(pid, 0.0)
            if official_sec > 0 or pred_sec > 0:
                game_errs.append(abs(official_sec - pred_sec))

        mae_sec = sum(game_errs) / max(1, len(game_errs))
        max_sec = max(game_errs) if game_errs else 0.0
        bad_lineups = sum(1 for sizes in stints_df["lineup_sizes"] if sizes != [5, 5])
        all_errors.extend(game_errs)
        print(
            f"Game {gid}: {len(stints_df)} stints | bad_lineup_stints={bad_lineups} | "
            f"MAE={mae_sec:.1f}s | MaxErr={max_sec:.1f}s"
        )

    if all_errors:
        print(
            f"\nOverall Stint Reconstruction ({len(all_errors)} player-games): "
            f"MAE={sum(all_errors)/len(all_errors):.1f}s | MaxErr={max(all_errors):.1f}s"
        )


if __name__ == "__main__":
    main()
