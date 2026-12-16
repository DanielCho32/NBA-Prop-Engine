"""Stage A: Data-backed Empirical Bayes shrinkage & split-half stabilization curves.

Fits stabilization prior strengths (n0) strictly on the 2022-25 training split so
fast-stabilizing Role/Volume stats (minutes, FGA/36, AST/36) react quickly to role
changes while slow-stabilizing Shot-Making stats (3P%, 2P%, TS%) shrink aggressively
toward league/multi-season priors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRAIN_SEASONS: frozenset[str] = frozenset({"2022-23", "2023-24", "2024-25"})


@dataclass(frozen=True)
class StatShrinkagePrior:
    """Empirical Bayes prior parameters for a single basketball rate/efficiency stat."""

    stat_name: str
    league_mean: float
    split_half_r: float
    n0_prior_weight: float
    ewma_halflife_games: float
    category: str  # "role_volume" or "shot_making"

    def to_dict(self) -> dict:
        return asdict(self)


def compute_split_half_reliability(
    df: pd.DataFrame,
    stat_col: str,
    weight_col: str | None = None,
    min_games: int = 20,
) -> float:
    """Compute odd-vs-even game split-half Pearson correlation across player-seasons.

    Uses odd-indexed vs. even-indexed games within each (player_id, season) so seasonal
    trends don't inflate reliability. Higher r => faster stabilization => smaller n0.
    """
    required = ["PLAYER_ID", "season", "GAME_DATE", stat_col]
    if weight_col:
        required.append(weight_col)
    sub = df[required].dropna(subset=[stat_col]).copy()
    sub = sub.sort_values(["PLAYER_ID", "season", "GAME_DATE"])
    sub["g_idx"] = sub.groupby(["PLAYER_ID", "season"]).cumcount()
    counts = sub.groupby(["PLAYER_ID", "season"])[stat_col].transform("count")
    sub = sub[counts >= min_games]
    if sub.empty:
        return 0.5

    sub["parity"] = sub["g_idx"] % 2

    if weight_col:
        sub["_num"] = sub[stat_col] * sub[weight_col]
        agg = (
            sub.groupby(["PLAYER_ID", "season", "parity"], as_index=False)
            .agg(num=("_num", "sum"), den=(weight_col, "sum"))
        )
        agg = agg[agg["den"] > 0]
        agg["val"] = agg["num"] / agg["den"]
    else:
        agg = sub.groupby(["PLAYER_ID", "season", "parity"], as_index=False).agg(
            val=(stat_col, "mean")
        )

    piv = agg.pivot(index=["PLAYER_ID", "season"], columns="parity", values="val").dropna()
    if len(piv) < 10:
        return 0.5

    corr = float(np.corrcoef(piv[0].to_numpy(), piv[1].to_numpy())[0, 1])
    if np.isnan(corr):
        return 0.5
    return float(np.clip(corr, 0.05, 0.99))


def fit_empirical_bayes_priors(
    player_box_df: pd.DataFrame,
    train_seasons: frozenset[str] = TRAIN_SEASONS,
) -> dict[str, StatShrinkagePrior]:
    """Derive data-backed EB prior weights (n0) and EWMA half-lives on train_seasons only.

    By the Spearman-Brown prophecy formula, if split-half reliability across ~N/2 games
    is r, the effective stabilization sample size (games needed to reach r = 0.50) is:
        n_stab = (N_half) * (1 - r) / r
    We bound n0 and EWMA half-lives to sensible basketball ranges.
    """
    train = player_box_df[player_box_df["season"].isin(train_seasons)].copy()
    if train.empty:
        train = player_box_df.copy()

    # Precompute rate/efficiency columns safely
    min_safe = train["MIN"].clip(lower=1.0)
    train["_min"] = train["MIN"].astype(float)
    train["_fga_36"] = train["FGA"] * 36.0 / min_safe
    train["_fg3a_36"] = train["FG3A"] * 36.0 / min_safe
    train["_fta_36"] = train["FTA"] * 36.0 / min_safe
    train["_ast_36"] = train["AST"] * 36.0 / min_safe
    train["_pf_36"] = train["PF"] * 36.0 / min_safe
    train["_pts_36"] = train["PTS"] * 36.0 / min_safe

    fg2a = (train["FGA"] - train["FG3A"]).clip(lower=0.0)
    fg2m = (train["FGM"] - train["FG3M"]).clip(lower=0.0)
    tsa = (train["FGA"] + 0.44 * train["FTA"]).clip(lower=0.0)

    train["_fg2a"] = fg2a
    train["_fg2_pct"] = np.where(fg2a > 0, fg2m / fg2a, np.nan)
    train["_fg3_pct"] = np.where(train["FG3A"] > 0, train["FG3M"] / train["FG3A"], np.nan)
    train["_ft_pct"] = np.where(train["FTA"] > 0, train["FTM"] / train["FTA"], np.nan)
    train["_tsa"] = tsa
    train["_ts_pct"] = np.where(tsa > 0, train["PTS"] / (2.0 * tsa), np.nan)

    # Filter meaningful minute appearances (> 5 min) for rate reliability estimation
    active = train[train["MIN"] >= 5.0]

    # (stat_key, col, weight_col, category, n0_bounds, halflife_bounds)
    specs: list[tuple[str, str, str | None, str, tuple[float, float], tuple[float, float]]] = [
        ("min", "_min", None, "role_volume", (2.0, 12.0), (5.0, 15.0)),
        ("fga_36", "_fga_36", "_min", "role_volume", (3.0, 15.0), (8.0, 20.0)),
        ("fg3a_36", "_fg3a_36", "_min", "role_volume", (3.0, 15.0), (8.0, 20.0)),
        ("fta_36", "_fta_36", "_min", "role_volume", (5.0, 20.0), (10.0, 25.0)),
        ("ast_36", "_ast_36", "_min", "role_volume", (3.0, 15.0), (8.0, 20.0)),
        ("pf_36", "_pf_36", "_min", "role_volume", (5.0, 20.0), (12.0, 30.0)),
        ("pts_36", "_pts_36", "_min", "role_volume", (4.0, 18.0), (10.0, 25.0)),
        ("fg2_pct", "_fg2_pct", "_fg2a", "shot_making", (40.0, 200.0), (30.0, 80.0)),
        ("fg3_pct", "_fg3_pct", "FG3A", "shot_making", (60.0, 250.0), (40.0, 100.0)),
        ("ft_pct", "_ft_pct", "FTA", "shot_making", (30.0, 150.0), (30.0, 80.0)),
        ("ts_pct", "_ts_pct", "_tsa", "shot_making", (50.0, 220.0), (35.0, 90.0)),
    ]

    priors: dict[str, StatShrinkagePrior] = {}
    avg_half_games = 28.0  # ~56 games per qualifying player-season / 2

    for name, col, w_col, category, (n0_lo, n0_hi), (hl_lo, hl_hi) in specs:
        r = compute_split_half_reliability(active, stat_col=col, weight_col=w_col)
        if w_col is not None:
            valid = active[[col, w_col]].dropna()
            w_sum = float(valid[w_col].sum())
            league_mean = (
                float((valid[col] * valid[w_col]).sum() / w_sum)
                if w_sum > 0
                else float(valid[col].mean())
            )
        else:
            league_mean = float(active[col].mean())

        # Effective games to reach 0.50 reliability
        raw_stab_games = avg_half_games * (1.0 - r) / max(r, 0.05)

        if category == "shot_making":
            # Shot-making priors are expressed in attempt units (~5-12 attempts/game)
            attempts_per_game = float(active[w_col].mean()) if w_col else 5.0
            n0 = float(np.clip(raw_stab_games * max(attempts_per_game, 2.0), n0_lo, n0_hi))
        else:
            n0 = float(np.clip(raw_stab_games, n0_lo, n0_hi))

        hl = float(np.clip(raw_stab_games * 1.25, hl_lo, hl_hi))

        priors[name] = StatShrinkagePrior(
            stat_name=name,
            league_mean=round(league_mean, 5),
            split_half_r=round(r, 4),
            n0_prior_weight=round(n0, 2),
            ewma_halflife_games=round(hl, 2),
            category=category,
        )

    return priors


def point_in_time_eb_ewma(
    series: pd.Series,
    prior_mean: float,
    n0: float,
    halflife: float,
) -> pd.Series:
    """Strictly point-in-time (shifted by 1 game) EWMA shrunk toward prior_mean.

    For game index t, uses ONLY observations 0..t-1 (zero leakage):
        hat_y_t = (ewm_sum_{t-1} + n0 * prior_mean) / (ewm_count_{t-1} + n0)
    """
    vals = series.astype(float).to_numpy()
    n = len(vals)
    out = np.empty(n, dtype=np.float64)
    decay = 0.5 ** (1.0 / max(halflife, 1e-6))

    ewm_num = 0.0
    ewm_den = 0.0
    for i in range(n):
        out[i] = (ewm_num + n0 * prior_mean) / (ewm_den + n0)
        v = vals[i]
        if not np.isnan(v):
            ewm_num = ewm_num * decay + v
            ewm_den = ewm_den * decay + 1.0
    return pd.Series(out, index=series.index)


def point_in_time_eb_ratio(
    num_series: pd.Series,
    den_series: pd.Series,
    prior_mean: float,
    n0: float,
    halflife: float,
) -> pd.Series:
    """Strictly point-in-time (shifted by 1 game) EWMA ratio shrunk toward prior_mean.

    Ideal for shooting percentages (3PM/3PA, 2PM/2PA, FTM/FTA, PTS/(2*TSA)) and
    per-36 rates where denominator exposure (attempts or minutes) varies game-to-game.
    """
    nums = num_series.astype(float).to_numpy()
    dens = den_series.astype(float).to_numpy()
    n = len(nums)
    out = np.empty(n, dtype=np.float64)
    decay = 0.5 ** (1.0 / max(halflife, 1e-6))

    ewm_num = 0.0
    ewm_den = 0.0
    for i in range(n):
        out[i] = (ewm_num + n0 * prior_mean) / (ewm_den + n0)
        num_v = nums[i]
        den_v = dens[i]
        if not (np.isnan(num_v) or np.isnan(den_v)) and den_v > 0.0:
            ewm_num = ewm_num * decay + num_v
            ewm_den = ewm_den * decay + den_v
    return pd.Series(out, index=num_series.index)
