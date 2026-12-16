"""CLI entrypoint to build the Stage A point-in-time feature store and inspect diagnostics."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from nba_sgp.features.store import build_feature_store


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    features_df, priors = build_feature_store(processed_dir=Path("data/processed"))

    print("\n=== Stage A: Empirical Bayes Stabilization Priors (Fit on 2022-25 Train Split) ===")
    print(f"{'Stat':<12} {'Category':<13} {'SplitHalf r':>11} {'LeagueMean':>11} {'n0 Weight':>10} {'EWMA HL':>9}")
    print("-" * 72)
    for p in priors.values():
        print(
            f"{p.stat_name:<12} {p.category:<13} {p.split_half_r:>11.4f} "
            f"{p.league_mean:>11.4f} {p.n0_prior_weight:>10.2f} {p.ewma_halflife_games:>9.2f}"
        )

    # Quick Recency Trap (Shooting Luck) regression-to-mean diagnostic on qualified players
    qual = features_df[(features_df["prior_games_played"] >= 10) & (features_df["eb_min"] >= 20.0)].copy()
    qual["next_game_minus_l5"] = qual["actual_pts"] - qual["actual_pts_l5"]
    hot_decile = qual[qual["shooting_luck_l5"] >= qual["shooting_luck_l5"].quantile(0.90)]
    cold_decile = qual[qual["shooting_luck_l5"] <= qual["shooting_luck_l5"].quantile(0.10)]

    print("\n=== Recency Trap Diagnostic (Prior >=10 Games, EB Min >=20) ===")
    print(
        f"Top 10% Hot-Streak Players (L5 Shooting Luck >= {qual['shooting_luck_l5'].quantile(0.90):.2f} pts/g): "
        f"Next-Game Actual - L5 Avg = {hot_decile['next_game_minus_l5'].mean():+.2f} pts (n={len(hot_decile)})"
    )
    print(
        f"Bottom 10% Cold-Streak Players (L5 Shooting Luck <= {qual['shooting_luck_l5'].quantile(0.10):.2f} pts/g): "
        f"Next-Game Actual - L5 Avg = {cold_decile['next_game_minus_l5'].mean():+.2f} pts (n={len(cold_decile)})"
    )
    corr_luck_next = float(np.corrcoef(qual["shooting_luck_l5"], qual["next_game_minus_l5"])[0, 1])
    print(f"Correlation(Shooting Luck L5, Next-Game Actual - L5 Avg): {corr_luck_next:+.4f}")

    print(f"\nTotal feature rows: {len(features_df):,} | Columns: {len(features_df.columns)}")
    print("Rows by season:\n" + features_df["season"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
