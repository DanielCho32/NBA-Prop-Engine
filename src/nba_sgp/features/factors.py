"""Stage A: 9 custom basketball factors + Recency Trap (Shooting Luck) strictly point-in-time.

Every feature computed for game date t uses strictly observations with game_date < t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_sgp.features.empirical_bayes import (
    StatShrinkagePrior,
    point_in_time_eb_ewma,
    point_in_time_eb_ratio,
)

ALTITUDE_TRICODES: frozenset[str] = frozenset({"DEN", "UTA"})


def compute_team_schedule_and_context(games_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly point-in-time team rest, B2B, 3-in-4, altitude, and blowout risk.

    Returns 2 rows per game: (game_id, team_id, opp_team_id, is_home, days_rest,
    is_b2b, is_3in4, is_altitude, team_eb_margin, opp_eb_margin, expected_margin, blowout_risk).
    """
    g = games_df.copy()
    g["game_date"] = pd.to_datetime(g["game_date"])

    home = pd.DataFrame(
        {
            "game_id": g["game_id"],
            "season": g["season"],
            "game_date": g["game_date"],
            "team_id": g["home_team_id"],
            "opp_team_id": g["away_team_id"],
            "team_tricode": g["home_tricode"],
            "host_tricode": g["home_tricode"],
            "is_home": True,
            "margin": (g["home_pts"] - g["away_pts"]).astype(float),
        }
    )
    away = pd.DataFrame(
        {
            "game_id": g["game_id"],
            "season": g["season"],
            "game_date": g["game_date"],
            "team_id": g["away_team_id"],
            "opp_team_id": g["home_team_id"],
            "team_tricode": g["away_tricode"],
            "host_tricode": g["home_tricode"],
            "is_home": False,
            "margin": (g["away_pts"] - g["home_pts"]).astype(float),
        }
    )
    tg = pd.concat([home, away], ignore_index=True)
    tg = tg.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)

    # Rest, B2B, and 3-in-4 computed strictly from prior game dates
    days_rest_list: list[int] = []
    is_3in4_list: list[bool] = []
    eb_margin_list: list[float] = []

    for _, grp in tg.groupby("team_id", sort=False):
        dates = grp["game_date"].to_numpy(dtype="datetime64[D]")
        eb_m = point_in_time_eb_ewma(grp["margin"], prior_mean=0.0, n0=8.0, halflife=20.0).to_numpy()
        eb_margin_list.extend(eb_m.tolist())

        for i in range(len(dates)):
            if i == 0:
                days_rest_list.append(7)
                is_3in4_list.append(False)
            else:
                diff = int((dates[i] - dates[i - 1]) / np.timedelta64(1, "D"))
                days_rest_list.append(min(max(diff, 0), 7))
                # Count strictly prior games within the last 3 calendar days
                prior_3d = 0
                j = i - 1
                while j >= 0 and int((dates[i] - dates[j]) / np.timedelta64(1, "D")) <= 3:
                    prior_3d += 1
                    j -= 1
                is_3in4_list.append(prior_3d >= 2)

    tg["days_rest"] = days_rest_list
    tg["is_b2b"] = tg["days_rest"] == 1
    tg["is_3in4"] = is_3in4_list
    tg["is_altitude"] = tg["host_tricode"].isin(ALTITUDE_TRICODES)
    tg["team_eb_margin"] = eb_margin_list

    # Attach opponent's pre-game eb_margin on the same game_id
    opp_lookup = tg[["game_id", "team_id", "team_eb_margin"]].rename(
        columns={"team_id": "opp_team_id", "team_eb_margin": "opp_eb_margin"}
    )
    tg = tg.merge(opp_lookup, on=["game_id", "opp_team_id"], how="left")

    # Home court advantage ~2.5 pts; blowout_risk = |expected_margin|
    hca = np.where(tg["is_home"], 2.5, -2.5)
    tg["expected_margin"] = tg["team_eb_margin"] - tg["opp_eb_margin"].fillna(0.0) + hca
    tg["blowout_risk"] = tg["expected_margin"].abs()
    return tg


def compute_opponent_defensive_profiles(player_box_df: pd.DataFrame, team_ctx_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly point-in-time pace, defensive rating, rim deterrence & FTA drawn.

    All metrics use strictly prior games (game_date < t) via point_in_time_eb_ewma/ratio.
    """
    pb = player_box_df.copy()
    pb["fg2a"] = (pb["FGA"] - pb["FG3A"]).clip(lower=0.0)
    pb["fg2m"] = (pb["FGM"] - pb["FG3M"]).clip(lower=0.0)
    # Standard Dean Oliver possession estimate per team-game
    pb["poss_contrib"] = pb["FGA"] + 0.44 * pb["FTA"] - pb["OREB"] + pb["TOV"]

    team_off = (
        pb.groupby(["GAME_ID", "TEAM_ID"], as_index=False)
        .agg(
            team_fg2a=("fg2a", "sum"),
            team_fg2m=("fg2m", "sum"),
            team_blk=("BLK", "sum"),
            team_fta=("FTA", "sum"),
            team_fga=("FGA", "sum"),
            team_pts=("PTS", "sum"),
            team_poss=("poss_contrib", "sum"),
        )
        .rename(columns={"GAME_ID": "game_id", "TEAM_ID": "team_id"})
    )

    merged = team_ctx_df[["game_id", "game_date", "team_id", "opp_team_id"]].merge(
        team_off[["game_id", "team_id", "team_blk", "team_fta", "team_fga", "team_poss"]],
        on=["game_id", "team_id"],
        how="left",
    )
    opp_off = team_off[
        ["game_id", "team_id", "team_fg2a", "team_fg2m", "team_fta", "team_pts", "team_poss"]
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "team_fg2a": "opp_fg2a_allowed",
            "team_fg2m": "opp_fg2m_allowed",
            "team_fta": "opp_fta_allowed",
            "team_pts": "opp_pts_allowed",
            "team_poss": "opp_poss_allowed",
        }
    )
    merged = merged.merge(opp_off, on=["game_id", "opp_team_id"], how="left")
    merged = merged.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)

    league_fg2_pct = 0.54
    league_blk_pg = 5.0
    league_fta_pg = 22.5
    league_pace = 99.0
    league_pts_pg = 114.0
    league_def_rtg = 114.5

    fg2_allowed_list: list[float] = []
    blk_pg_list: list[float] = []
    fta_drawn_list: list[float] = []
    team_pace_list: list[float] = []
    pts_allowed_list: list[float] = []
    def_rtg_list: list[float] = []

    for _, grp in merged.groupby("team_id", sort=False):
        fg2_allowed = point_in_time_eb_ratio(
            grp["opp_fg2m_allowed"], grp["opp_fg2a_allowed"], prior_mean=league_fg2_pct, n0=300.0, halflife=25.0
        )
        blk_pg = point_in_time_eb_ewma(grp["team_blk"], prior_mean=league_blk_pg, n0=10.0, halflife=20.0)
        fta_drawn = point_in_time_eb_ewma(grp["team_fta"], prior_mean=league_fta_pg, n0=10.0, halflife=20.0)
        game_poss = 0.5 * (grp["team_poss"].fillna(league_pace) + grp["opp_poss_allowed"].fillna(league_pace))
        t_pace = point_in_time_eb_ewma(game_poss, prior_mean=league_pace, n0=8.0, halflife=18.0)
        pts_all = point_in_time_eb_ewma(grp["opp_pts_allowed"], prior_mean=league_pts_pg, n0=8.0, halflife=18.0)
        d_rtg = point_in_time_eb_ratio(
            grp["opp_pts_allowed"] * 100.0,
            grp["opp_poss_allowed"].clip(lower=70.0),
            prior_mean=league_def_rtg,
            n0=800.0,
            halflife=22.0,
        )

        fg2_allowed_list.extend(fg2_allowed.tolist())
        blk_pg_list.extend(blk_pg.tolist())
        fta_drawn_list.extend(fta_drawn.tolist())
        team_pace_list.extend(t_pace.tolist())
        pts_allowed_list.extend(pts_all.tolist())
        def_rtg_list.extend(d_rtg.tolist())

    merged["team_fg2_pct_allowed"] = fg2_allowed_list
    merged["team_blk_pg"] = blk_pg_list
    merged["team_fta_drawn_pg"] = fta_drawn_list
    merged["team_eb_pace"] = team_pace_list
    merged["team_pts_allowed_pg"] = pts_allowed_list
    merged["team_def_rtg"] = def_rtg_list

    merged["rim_deterrence_score"] = (
        (league_fg2_pct - merged["team_fg2_pct_allowed"]) * 10.0
        + (merged["team_blk_pg"] - league_blk_pg) * 0.15
    )
    merged["fta_drawn_index"] = merged["team_fta_drawn_pg"] / league_fta_pg

    # Build matchup-level lookup keyed by (game_id, team_id) with both own pace & opponent pace/defense
    opp_view = merged[
        ["game_id", "team_id", "rim_deterrence_score", "fta_drawn_index", "team_eb_pace", "team_pts_allowed_pg", "team_def_rtg"]
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "rim_deterrence_score": "opp_rim_deterrence",
            "fta_drawn_index": "opp_fta_drawn_index",
            "team_eb_pace": "opp_eb_pace",
            "team_pts_allowed_pg": "opp_eb_pts_allowed",
            "team_def_rtg": "opp_eb_def_rtg",
        }
    )
    out = merged[["game_id", "team_id", "opp_team_id", "team_eb_pace"]].merge(
        opp_view, on=["game_id", "opp_team_id"], how="left"
    )
    out["matchup_pace_avg"] = 0.5 * (out["team_eb_pace"] + out["opp_eb_pace"].fillna(league_pace))
    return out[
        [
            "game_id",
            "team_id",
            "team_eb_pace",
            "opp_eb_pace",
            "matchup_pace_avg",
            "opp_eb_pts_allowed",
            "opp_eb_def_rtg",
            "opp_rim_deterrence",
            "opp_fta_drawn_index",
        ]
    ]


def compute_player_point_in_time_features(
    player_box_df: pd.DataFrame,
    team_ctx_df: pd.DataFrame,
    opp_def_df: pd.DataFrame,
    priors: dict[str, StatShrinkagePrior],
    gravity_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute all Stage A point-in-time EB rates, 9 custom factors, and Recency Trap metrics."""
    df = player_box_df.copy()
    df["game_date"] = pd.to_datetime(df["GAME_DATE"])
    df = df.rename(
        columns={
            "GAME_ID": "game_id",
            "PLAYER_ID": "player_id",
            "PLAYER_NAME": "player_name",
            "TEAM_ID": "team_id",
            "TEAM_ABBREVIATION": "team_tricode",
            "MIN": "actual_min",
            "PTS": "actual_pts",
            "AST": "actual_ast",
        }
    )
    df["fg2a"] = (df["FGA"] - df["FG3A"]).clip(lower=0.0)
    df["fg2m"] = (df["FGM"] - df["FG3M"]).clip(lower=0.0)
    df["tsa"] = (df["FGA"] + 0.44 * df["FTA"]).clip(lower=0.0)

    df = df.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)

    # 1. Per-player strictly point-in-time Empirical Bayes rates & efficiencies
    cols_to_fill: dict[str, list[float]] = {
        "eb_min": [],
        "eb_fga_36": [],
        "eb_fg3a_36": [],
        "eb_fta_36": [],
        "eb_ast_36": [],
        "eb_pf_36": [],
        "eb_tov_36": [],
        "eb_pts_36": [],
        "eb_fg2_pct": [],
        "eb_3p_pct": [],
        "eb_ft_pct": [],
        "eb_ts_pct": [],
        "actual_pts_l5": [],
        "eb_xpts_l5": [],
        "shooting_luck_l5": [],
        "shooting_luck_l10": [],
    }
    as_of_dates: list[pd.Timestamp] = []
    prior_games_played: list[int] = []

    p_min = priors["min"]
    p_fga = priors["fga_36"]
    p_fg3a = priors["fg3a_36"]
    p_fta = priors["fta_36"]
    p_ast = priors["ast_36"]
    p_pf = priors["pf_36"]
    p_pts = priors["pts_36"]
    p_fg2 = priors["fg2_pct"]
    p_fg3 = priors["fg3_pct"]
    p_ft = priors["ft_pct"]
    p_ts = priors["ts_pct"]

    for _, grp in df.groupby("player_id", sort=False):
        n = len(grp)
        dates = grp["game_date"].tolist()
        # Strict point-in-time watermark: previous game's date (or game_date - 1 day on debut)
        for i in range(n):
            if i == 0:
                as_of_dates.append(dates[0] - pd.Timedelta(days=1))
            else:
                as_of_dates.append(dates[i - 1])
        prior_games_played.extend(range(n))

        mins = grp["actual_min"].astype(float)
        mins_36 = mins / 36.0

        eb_min = point_in_time_eb_ewma(mins, p_min.league_mean, p_min.n0_prior_weight, p_min.ewma_halflife_games)
        eb_fga_36 = point_in_time_eb_ratio(grp["FGA"], mins_36, p_fga.league_mean, p_fga.n0_prior_weight, p_fga.ewma_halflife_games)
        eb_fg3a_36 = point_in_time_eb_ratio(grp["FG3A"], mins_36, p_fg3a.league_mean, p_fg3a.n0_prior_weight, p_fg3a.ewma_halflife_games)
        eb_fta_36 = point_in_time_eb_ratio(grp["FTA"], mins_36, p_fta.league_mean, p_fta.n0_prior_weight, p_fta.ewma_halflife_games)
        eb_ast_36 = point_in_time_eb_ratio(grp["actual_ast"], mins_36, p_ast.league_mean, p_ast.n0_prior_weight, p_ast.ewma_halflife_games)
        eb_pf_36 = point_in_time_eb_ratio(grp["PF"], mins_36, p_pf.league_mean, p_pf.n0_prior_weight, p_pf.ewma_halflife_games)
        eb_tov_36 = point_in_time_eb_ratio(grp["TOV"], mins_36, 2.0, 6.0, 15.0)
        eb_pts_36 = point_in_time_eb_ratio(grp["actual_pts"], mins_36, p_pts.league_mean, p_pts.n0_prior_weight, p_pts.ewma_halflife_games)

        eb_fg2_pct = point_in_time_eb_ratio(grp["fg2m"], grp["fg2a"], p_fg2.league_mean, p_fg2.n0_prior_weight, p_fg2.ewma_halflife_games)
        eb_3p_pct = point_in_time_eb_ratio(grp["FG3M"], grp["FG3A"], p_fg3.league_mean, p_fg3.n0_prior_weight, p_fg3.ewma_halflife_games)
        eb_ft_pct = point_in_time_eb_ratio(grp["FTM"], grp["FTA"], p_ft.league_mean, p_ft.n0_prior_weight, p_ft.ewma_halflife_games)
        eb_ts_pct = point_in_time_eb_ratio(grp["actual_pts"], 2.0 * grp["tsa"], p_ts.league_mean, p_ts.n0_prior_weight, p_ts.ewma_halflife_games)

        # Shooting Luck / Recency Trap: Actual PTS - xPTS over strictly prior L5 / L10 games
        game_xpts = (
            2.0 * grp["fg2a"].astype(float) * eb_fg2_pct
            + 3.0 * grp["FG3A"].astype(float) * eb_3p_pct
            + 1.0 * grp["FTA"].astype(float) * eb_ft_pct
        )
        game_luck = grp["actual_pts"].astype(float) - game_xpts

        actual_pts_l5 = grp["actual_pts"].astype(float).shift(1).rolling(5, min_periods=1).mean().fillna(0.0)
        eb_xpts_l5 = game_xpts.shift(1).rolling(5, min_periods=1).mean().fillna(0.0)
        luck_l5 = game_luck.shift(1).rolling(5, min_periods=1).mean().fillna(0.0)
        luck_l10 = game_luck.shift(1).rolling(10, min_periods=1).mean().fillna(0.0)

        cols_to_fill["eb_min"].extend(eb_min.tolist())
        cols_to_fill["eb_fga_36"].extend(eb_fga_36.tolist())
        cols_to_fill["eb_fg3a_36"].extend(eb_fg3a_36.tolist())
        cols_to_fill["eb_fta_36"].extend(eb_fta_36.tolist())
        cols_to_fill["eb_ast_36"].extend(eb_ast_36.tolist())
        cols_to_fill["eb_pf_36"].extend(eb_pf_36.tolist())
        cols_to_fill["eb_tov_36"].extend(eb_tov_36.tolist())
        cols_to_fill["eb_pts_36"].extend(eb_pts_36.tolist())
        cols_to_fill["eb_fg2_pct"].extend(eb_fg2_pct.tolist())
        cols_to_fill["eb_3p_pct"].extend(eb_3p_pct.tolist())
        cols_to_fill["eb_ft_pct"].extend(eb_ft_pct.tolist())
        cols_to_fill["eb_ts_pct"].extend(eb_ts_pct.tolist())
        cols_to_fill["actual_pts_l5"].extend(actual_pts_l5.tolist())
        cols_to_fill["eb_xpts_l5"].extend(eb_xpts_l5.tolist())
        cols_to_fill["shooting_luck_l5"].extend(luck_l5.tolist())
        cols_to_fill["shooting_luck_l10"].extend(luck_l10.tolist())

    for k, v in cols_to_fill.items():
        df[k] = v
    df["feature_as_of_date"] = as_of_dates
    df["prior_games_played"] = prior_games_played

    # 2. Merge team schedule/rest/blowout context & opponent defensive profile
    ctx_cols = [
        "game_id",
        "team_id",
        "opp_team_id",
        "is_home",
        "days_rest",
        "is_b2b",
        "is_3in4",
        "is_altitude",
        "expected_margin",
        "blowout_risk",
    ]
    df = df.merge(team_ctx_df[ctx_cols], on=["game_id", "team_id"], how="left")
    df = df.merge(opp_def_df, on=["game_id", "team_id"], how="left")

    # 3. Engineer the 9 custom basketball factors (strictly from pre-game EB features)
    fga_safe = df["eb_fga_36"].clip(lower=1.0)
    # Factor 1: Spacing / Gravity Proxy (own & teammate eb_min-weighted leave-one-out)
    df["spacing_gravity_proxy"] = df["eb_fg3a_36"] * df["eb_3p_pct"]

    # Factor 2: Self-Creation Index
    df["self_creation_idx"] = (
        (df["eb_fga_36"] + 0.44 * df["eb_fta_36"] + 0.75 * df["eb_tov_36"]) / 30.0
    ).clip(0.0, 1.0)

    # Factor 3: Shot Diet Profile
    df["fg3_rate"] = (df["eb_fg3a_36"] / fga_safe).clip(0.0, 1.0)
    df["fg2_rate"] = (1.0 - df["fg3_rate"]).clip(0.0, 1.0)
    df["ft_draw_rate"] = (df["eb_fta_36"] / fga_safe).clip(0.0, 2.0)

    # Factor 5: Playmaking Load & Teammate Catch-and-Shoot eFG proxy
    df["playmaking_load"] = df["eb_ast_36"] / (
        df["eb_fga_36"] + 0.44 * df["eb_fta_36"] + df["eb_ast_36"]
    ).clip(lower=1.0)
    df["_player_efg"] = (
        df["fg2_rate"] * df["eb_fg2_pct"] + df["fg3_rate"] * 1.5 * df["eb_3p_pct"]
    )

    # Leave-one-out teammate eb_min-weighted averages (strictly pre-game eb_min weights!)
    w = df["eb_min"].clip(lower=0.1)
    df["_w"] = w
    df["_w_grav"] = w * df["spacing_gravity_proxy"]
    df["_w_efg"] = w * df["_player_efg"]

    team_sums = df.groupby(["game_id", "team_id"])[["_w", "_w_grav", "_w_efg"]].transform("sum")
    other_w = (team_sums["_w"] - df["_w"]).clip(lower=0.1)
    df["teammate_gravity_weighted"] = (team_sums["_w_grav"] - df["_w_grav"]) / other_w
    df["teammate_cs_efg"] = (team_sums["_w_efg"] - df["_w_efg"]) / other_w

    # Factor 6: Foul-Trouble Exposure
    df["foul_trouble_exposure"] = df["eb_pf_36"] * df["opp_fta_drawn_index"].fillna(1.0)

    # 4. Optional Optical Gravity (2025-26+ only; null for earlier seasons)
    if gravity_df is not None and not gravity_df.empty:
        g_cols = [
            c
            for c in [
                "season",
                "PLAYERID",
                "AVGGRAVITYSCORE",
                "ONBALLPERIMETERGRAVITYSCORE",
                "OFFBALLGRAVITYSCORE",
            ]
            if c in gravity_df.columns
        ]
        g_sub = gravity_df[g_cols].drop_duplicates(subset=["season", "PLAYERID"]).rename(
            columns={
                "PLAYERID": "player_id",
                "AVGGRAVITYSCORE": "nba_gravity_overall",
                "ONBALLPERIMETERGRAVITYSCORE": "nba_gravity_onball",
                "OFFBALLGRAVITYSCORE": "nba_gravity_offball",
            }
        )
        df = df.merge(g_sub, on=["season", "player_id"], how="left")
    else:
        df["nba_gravity_overall"] = np.nan
        df["nba_gravity_onball"] = np.nan
        df["nba_gravity_offball"] = np.nan

    # Drop temporary scratch columns
    df = df.drop(columns=["_w", "_w_grav", "_w_efg", "_player_efg", "fg2a", "fg2m", "tsa"])

    # Convert timestamps to date for clean Parquet storage
    df["game_date"] = df["game_date"].dt.date
    df["feature_as_of_date"] = pd.to_datetime(df["feature_as_of_date"]).dt.date
    return df
