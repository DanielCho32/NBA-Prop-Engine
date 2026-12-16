"""Stage B: Stint-derived positional replacement matrix W for vacated-minute redistribution.

Uses exact 10-man stints from GameRotation to measure direct substitution pairs
(who literally checks in for whom during a game) and blends with a role-similarity
prior when stint history is sparse (e.g., rookies, trades, or unbackfilled seasons).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


class PositionalOverlapMatrix:
    """Maps an absent player_id -> normalized replacement weights over active teammates."""

    def __init__(
        self,
        sub_counts: dict[int, dict[int, float]] | None = None,
        prior_strength: float = 5.0,
    ) -> None:
        self.sub_counts: dict[int, dict[int, float]] = sub_counts or {}
        self.prior_strength = float(prior_strength)

    @classmethod
    def fit_from_stints(
        cls,
        stints_df: pd.DataFrame,
        prior_strength: float = 5.0,
    ) -> PositionalOverlapMatrix:
        """Estimate direct substitution replacement counts from stints.parquet.

        For consecutive stints within the same (game_id, period), players leaving the floor
        and players entering the floor form direct substitution links (both directions).
        """
        counts: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        if stints_df.empty:
            return cls(sub_counts={}, prior_strength=prior_strength)

        ordered = stints_df.sort_values(["game_id", "period", "stint_id"])
        for _, grp in ordered.groupby(["game_id", "period"], sort=False):
            home_list = grp["home_lineup"].tolist()
            away_list = grp["away_lineup"].tolist()
            for side_list in (home_list, away_list):
                for prev_l, curr_l in zip(side_list[:-1], side_list[1:], strict=True):
                    prev_set = set(int(x) for x in prev_l)
                    curr_set = set(int(x) for x in curr_l)
                    out_p = prev_set - curr_set
                    in_p = curr_set - prev_set
                    if not out_p or not in_p:
                        continue
                    w = 1.0 / max(len(out_p), len(in_p))
                    for p_out in out_p:
                        for p_in in in_p:
                            counts[p_out][p_in] += w
                            counts[p_in][p_out] += w

        return cls(
            sub_counts={k: dict(v) for k, v in counts.items()},
            prior_strength=prior_strength,
        )

    def replacement_weights(
        self,
        absent_player_id: int,
        active_player_ids: list[int],
        active_base_minutes: np.ndarray,
        absent_role_vec: np.ndarray | None = None,
        active_role_vecs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute normalized replacement weights summing to 1.0 over active teammates.

        Combines:
        1. Empirical direct-substitution counts from stints (W_emp).
        2. Role-similarity × headroom prior (W_prior), giving more vacated minutes to
           positional/archetype matches who aren't already capped at 40+ minutes.
        """
        n = len(active_player_ids)
        if n == 0:
            return np.array([], dtype=np.float64)

        base_m = np.asarray(active_base_minutes, dtype=np.float64)
        # Headroom prevents a 38-min star from absorbing all vacated bench minutes
        headroom = np.clip(42.0 - base_m, 2.0, 36.0)
        # Only rotation-viable players (eb_min > 0) absorb meaningful share
        viability = np.clip(base_m, 1.0, 36.0) ** 0.5
        prior_raw = headroom * viability

        if absent_role_vec is not None and active_role_vecs is not None and len(active_role_vecs) == n:
            a_norm = float(np.linalg.norm(absent_role_vec))
            b_norms = np.linalg.norm(active_role_vecs, axis=1)
            denom = np.maximum(a_norm * b_norms, 1e-6)
            cos_sim = np.clip((active_role_vecs @ absent_role_vec) / denom, 0.0, 1.0)
            # Boost positional/role matches up to 2.5x
            prior_raw = prior_raw * (0.5 + 2.0 * cos_sim)

        prior_sum = float(prior_raw.sum())
        w_prior = prior_raw / prior_sum if prior_sum > 0 else np.full(n, 1.0 / n)

        emp_map = self.sub_counts.get(int(absent_player_id), {})
        emp_raw = np.array([emp_map.get(int(pid), 0.0) for pid in active_player_ids], dtype=np.float64)
        emp_total = float(emp_raw.sum())

        if emp_total <= 0.0:
            return w_prior

        # Empirical Bayes blend between observed stint substitutions and role prior
        w_blended = emp_raw + self.prior_strength * w_prior
        return w_blended / float(w_blended.sum())
