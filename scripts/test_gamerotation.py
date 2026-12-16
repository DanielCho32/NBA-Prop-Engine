"""Quick check of GameRotation vs BoxScoreAdvancedV3 exact stint accuracy."""

from __future__ import annotations

import time
from collections import defaultdict

import pandas as pd
from data_feasibility_spike import parse_box_minutes
from nba_api.stats.endpoints import BoxScoreAdvancedV3, GameRotation

GAME_IDS = ["0022600367", "0022600366", "0022600356", "0022600358", "0022600363"]


def main() -> None:
    all_errs: list[float] = []
    for gid in GAME_IDS:
        time.sleep(0.85)
        gr = GameRotation(game_id=gid)
        dfs = gr.get_data_frames()
        rot_df = pd.concat(dfs, ignore_index=True)

        time.sleep(0.85)
        box_adv_df = BoxScoreAdvancedV3(game_id=gid).get_data_frames()[0]

        # Build exact stint intervals from IN_TIME_REAL / OUT_TIME_REAL (in tenths of a second)
        rot_sec: dict[int, float] = defaultdict(float)
        for _, r in rot_df.iterrows():
            pid = int(r["PERSON_ID"])
            dur = (float(r["OUT_TIME_REAL"]) - float(r["IN_TIME_REAL"])) / 10.0
            rot_sec[pid] += dur

        # Verify 10-man stint sweep
        events = sorted(set(rot_df["IN_TIME_REAL"]).union(set(rot_df["OUT_TIME_REAL"])))
        bad_stints = 0
        total_stints = 0
        for t0, t1 in zip(events[:-1], events[1:], strict=True):
            if t1 <= t0:
                continue
            total_stints += 1
            active = rot_df[(rot_df["IN_TIME_REAL"] <= t0) & (rot_df["OUT_TIME_REAL"] >= t1)]
            if len(active) != 10:
                bad_stints += 1

        errs = []
        for _, row in box_adv_df.iterrows():
            pid = int(row["personId"])
            off_s = parse_box_minutes(row["minutes"])
            pred_s = rot_sec.get(pid, 0.0)
            if off_s > 0 or pred_s > 0:
                errs.append(abs(off_s - pred_s))
        all_errs.extend(errs)
        print(
            f"Game {gid}: {total_stints} stints | bad_10man_stints={bad_stints} | "
            f"MAE={sum(errs)/max(1,len(errs)):.2f}s | MaxErr={max(errs) if errs else 0:.2f}s"
        )

    print(
        f"\nOverall GameRotation ({len(all_errs)} player-games): "
        f"MAE={sum(all_errs)/max(1,len(all_errs)):.2f}s | MaxErr={max(all_errs) if all_errs else 0:.2f}s"
    )


if __name__ == "__main__":
    main()
