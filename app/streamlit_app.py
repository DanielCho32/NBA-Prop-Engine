"""3-View Interactive Streamlit Terminal for the NBA Lineup-Aware Prop & SGP Pricing Engine.

Views (per DESIGN.md):
1. Matchup & Lineup Simulator (pick two teams -> toggle players In/Out -> automatic minutes,
   Points/Assists histograms, fair O/U lines, and SHAP attribution waterfall; zero forced sliders).
2. SGP Correlation & Dispersion Desk (2-leg combo + sportsbook price -> Model rho_hat vs.
   Market-Implied rho*, fair SGP odds, +EV%, and 2D joint probability heatmap).
3. Recency Trap Scanner & Model Card (live 2026-27 Shooting Luck fade/buy-low table +
   Stage B, Stage C 3-tier MLflow ladder, Optical Gravity ablation, and Stage D Copula results).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from scipy.stats import nbinom, norm

from nba_sgp.api.main import EngineState
from nba_sgp.copula import solve_implied_correlation
from nba_sgp.copula.sgp_copula import gaussian_copula_joint_over_prob
from nba_sgp.evaluation.metrics import nb_params_from_mean_alpha
from nba_sgp.paper_trading.ledger import (
    PaperBetRecord,
    append_paper_bets,
    compute_ev_pct,
    fractional_kelly_units,
    load_ledger,
    summarize_by_model,
)

PRIMARY_MODELS: frozenset[str] = frozenset({"v2.1_ensemble", "v2.0_wide_alpha", "v1_archived"})

MODEL_COLORS: dict[str, str] = {
    # Primary versioned models (bright & crisp)
    "v2.1_ensemble": "#00E5A3",    # Bright Emerald Green (Champion)
    "v2.0_wide_alpha": "#C084FC",  # Bright Purple (Previous v2.0)
    "v1_archived": "#FB7185",      # Bright Rose/Red (Original v1)
    # Component / baseline benchmarks (dimmed & muted)
    "tier3_pytorch": "#4B6B99",    # Muted Steel Blue
    "tier2_lgbm": "#9A7432",       # Muted Ochre
    "tier1_eb_ridge": "#8C4A4A",   # Muted Brick
}
MODEL_LABELS: dict[str, str] = {
    "v2.1_ensemble": "v2.1 Ensemble (Champion)",
    "tier3_pytorch": "Tier 3 PyTorch Structural",
    "tier2_lgbm": "Tier 2 LightGBM",
    "tier1_eb_ridge": "Tier 1 EB + Ridge (Baseline)",
    "v2.0_wide_alpha": "v2.0 Wide-Alpha (Prev)",
    "v1_archived": "v1 Original",
}

st.set_page_config(
    page_title="NBA Lineup-Aware Prop & SGP Pricing Engine",
    layout="wide",
)


@st.cache_resource
def load_engine() -> EngineState:
    torch.set_num_threads(1)
    return EngineState(Path("data/processed"))


def american_to_decimal(odds: float) -> float:
    if odds >= 100:
        return 1.0 + odds / 100.0
    if odds <= -100:
        return 1.0 + 100.0 / abs(odds)
    return max(odds, 1.01)


def decimal_to_american(dec: float) -> str:
    if dec >= 2.0:
        return f"+{int(round((dec - 1.0) * 100))}"
    return f"{int(round(-100.0 / max(dec - 1.0, 1e-6)))}"


def main() -> None:
    st.title("NBA Lineup-Aware Player-Prop & Correlated SGP Pricing Engine")
    st.caption(
        "Constrained 240-Minute Allocation · Differentiable PyTorch Structural Equation · "
        "Lineup-Conditioned Copula · 2026–27 Cached Snapshot"
    )

    eng = load_engine()
    teams = sorted(eng.latest_players["team_tricode"].dropna().unique().tolist())

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Matchup & Lineup Simulator",
            "2. SGP Correlation & Dispersion Desk",
            "3. Recency Trap Scanner & Model Card",
        ]
    )

    # =========================================================================
    # TAB 1: MATCHUP & LINEUP SIMULATOR (Auto minutes/pace — only In/Out toggles)
    # =========================================================================
    with tab1:
        col_a, col_b = st.columns(2)
        default_home = teams.index("HOU") if "HOU" in teams else 0
        default_away = teams.index("LAL") if "LAL" in teams else 1
        with col_a:
            home_team = st.selectbox("Home Team", teams, index=default_home, key="t1_home")
        with col_b:
            away_team = st.selectbox("Away Team", teams, index=default_away, key="t1_away")

        home_roster = eng.get_team_roster(home_team)
        away_roster = eng.get_team_roster(away_team)

        st.subheader("Active Roster Toggles (Uncheck Injured / Out Players)")
        tcol1, tcol2 = st.columns(2)
        inactive_ids: set[int] = set()

        with tcol1:
            st.markdown(f"**{home_team} Active Players** *(checked = played last game)*")
            for _, r in home_roster.iterrows():
                pid = int(r["player_id"])
                status_tag = "" if r["played_last_game"] else " · Missed Last Game"
                checked = st.checkbox(
                    f"{r['player_name']} (EB {r['eb_min']:.1f}m{status_tag})",
                    value=bool(r["played_last_game"]),
                    key=f"home_chk_{home_team}_{pid}",
                )
                if not checked:
                    inactive_ids.add(pid)

        with tcol2:
            st.markdown(f"**{away_team} Active Players** *(checked = played last game)*")
            for _, r in away_roster.iterrows():
                pid = int(r["player_id"])
                status_tag = "" if r["played_last_game"] else " · Missed Last Game"
                checked = st.checkbox(
                    f"{r['player_name']} (EB {r['eb_min']:.1f}m{status_tag})",
                    value=bool(r["played_last_game"]),
                    key=f"away_chk_{away_team}_{pid}",
                )
                if not checked:
                    inactive_ids.add(pid)

        try:
            home_sim = eng.simulate_team(home_team, away_team, True, inactive_ids)
            away_sim = eng.simulate_team(away_team, home_team, False, inactive_ids)
        except ValueError as err:
            st.error(str(err))
            return

        sim_all = pd.concat([home_sim, away_sim], ignore_index=True)

        st.subheader("Projected Minutes (Exact 240-Min Conservation) & Fair Prop Lines")
        disp_cols = [
            "team_tricode",
            "player_name",
            "pred_min_mean",
            "mu_pts",
            "fair_line_pts",
            "mu_ast",
            "fair_line_ast",
            "usage_share",
            "shooting_luck_l5",
        ]
        st.dataframe(
            sim_all[disp_cols].rename(
                columns={
                    "team_tricode": "Team",
                    "player_name": "Player",
                    "pred_min_mean": "Proj Min",
                    "mu_pts": "E[PTS]",
                    "fair_line_pts": "Fair PTS O/U",
                    "mu_ast": "E[AST]",
                    "fair_line_ast": "Fair AST O/U",
                    "usage_share": "Usage Share",
                    "shooting_luck_l5": "L5 Luck",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Single-player distribution & SHAP attribution waterfall
        st.divider()
        sel_name = st.selectbox(
            "Inspect Full Distribution & SHAP Drivers",
            sim_all["player_name"].tolist(),
        )
        prow = sim_all[sim_all["player_name"] == sel_name].iloc[[0]]
        p0 = prow.iloc[0]

        c_hist1, c_hist2 = st.columns(2)
        with c_hist1:
            r_p, prob_p = nb_params_from_mean_alpha(np.array([p0["mu_pts"]]), np.array([p0["alpha_pts"]]))
            ks = np.arange(0, max(45, int(p0["mu_pts"] * 2.5)))
            pmf = nbinom.pmf(ks, r_p[0], prob_p[0])
            fig_p = px.bar(
                x=ks,
                y=pmf * 100.0,
                labels={"x": "Points", "y": "Probability (%)"},
                title=f"{sel_name} — Single-Game Points PMF (E[PTS]={p0['mu_pts']:.1f}, Fair O/U={p0['fair_line_pts']:.1f})",
            )
            fig_p.add_vline(x=p0["fair_line_pts"], line_dash="dash", line_color="red")
            st.plotly_chart(fig_p, use_container_width=True)

        with c_hist2:
            r_a, prob_a = nb_params_from_mean_alpha(np.array([p0["mu_ast"]]), np.array([p0["alpha_ast"]]))
            ks_a = np.arange(0, max(16, int(p0["mu_ast"] * 3.0)))
            pmf_a = nbinom.pmf(ks_a, r_a[0], prob_a[0])
            fig_a = px.bar(
                x=ks_a,
                y=pmf_a * 100.0,
                labels={"x": "Assists", "y": "Probability (%)"},
                title=f"{sel_name} — Single-Game Assists PMF (E[AST]={p0['mu_ast']:.1f}, Fair O/U={p0['fair_line_ast']:.1f})",
            )
            fig_a.add_vline(x=p0["fair_line_ast"], line_dash="dash", line_color="red")
            st.plotly_chart(fig_a, use_container_width=True)

        # SHAP waterfall (top 10 factors driving Points)
        shap_dict = eng.t2_pts.explain_row(prow)
        top_shap = sorted(shap_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
        fig_shap = go.Figure(
            go.Bar(
                x=[v for _, v in reversed(top_shap)],
                y=[k for k, _ in reversed(top_shap)],
                orientation="h",
                marker_color=["#2ca02c" if v > 0 else "#d62728" for _, v in reversed(top_shap)],
            )
        )
        fig_shap.update_layout(
            title=f"{sel_name} — Top 10 SHAP Drivers (Points Log-Rate Attribution)",
            xaxis_title="SHAP Value (Log-Rate Impact)",
            height=360,
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        # 1-Click Paper Bet Logger for Standalone Props
        with st.expander(f"Log Paper Bet for {sel_name} (Auto-Graded Next Morning via `make paper-grade`)"):
            pb1, pb2, pb3, pb4, pb5 = st.columns(5)
            with pb1:
                pb_stat = st.selectbox("Stat", ["pts", "ast"], key="pb_single_stat")
            with pb2:
                pb_side = st.selectbox("Side", ["over", "under"], key="pb_single_side")
            with pb3:
                pb_line = st.number_input(
                    "Sportsbook Line",
                    min_value=0.5,
                    max_value=60.5,
                    value=float(p0[f"fair_line_{pb_stat}"]),
                    step=1.0,
                    key="pb_single_line",
                )
            with pb4:
                pb_amer = st.number_input("American Odds", value=-110.0, step=5.0, key="pb_single_odds")
            with pb5:
                pb_date = st.date_input("Game Date", value=date.today(), key="pb_single_date")

            pb_dec = american_to_decimal(pb_amer)
            r_pb, pr_pb = nb_params_from_mean_alpha(
                np.array([float(p0[f"mu_{pb_stat}"])]), np.array([float(p0[f"alpha_{pb_stat}"])])
            )
            p_over_pb = float(np.clip(1.0 - nbinom.cdf(np.floor(pb_line), r_pb[0], pr_pb[0]), 1e-4, 1.0 - 1e-4))
            mod_p_pb = p_over_pb if pb_side == "over" else (1.0 - p_over_pb)
            ev_pb = compute_ev_pct(mod_p_pb, pb_dec)
            kelly_pb = fractional_kelly_units(mod_p_pb, pb_dec)

            st.caption(
                f"Model Prob: **{mod_p_pb:.1%}** | Implied Prob: **{1/pb_dec:.1%}** | "
                f"EV: **{ev_pb:+.2f}%** | Quarter-Kelly Stake: **{kelly_pb:.2f}u**"
            )
            if st.button("Log Standalone Paper Bet", key="btn_log_single"):
                rec = PaperBetRecord(
                    game_date=pb_date,
                    source="streamlit_manual",
                    bet_type="single",
                    player_a_id=int(p0["player_id"]),
                    player_a_name=str(p0["player_name"]),
                    team_a=str(p0["team_tricode"]),
                    stat_a=pb_stat,  # type: ignore[arg-type]
                    side_a=pb_side,  # type: ignore[arg-type]
                    line_a=pb_line,
                    decimal_odds=pb_dec,
                    model_prob=round(mod_p_pb, 4),
                    book_implied_prob=round(1.0 / pb_dec, 4),
                    ev_pct=ev_pb,
                    kelly_stake_units=kelly_pb,
                )
                added = append_paper_bets([rec])
                if added:
                    st.success(f"Logged {sel_name} {pb_side.upper()} {pb_line} {pb_stat.upper()} ({pb_amer:+.0f})!")
                else:
                    st.info("This exact bet was already logged for today.")

    # =========================================================================
    # TAB 2: SGP CORRELATION & DISPERSION DESK
    # =========================================================================
    with tab2:
        st.subheader("2-Leg SGP Implied Correlation Solver (Model ρ̂ vs. Market ρ*)")
        sc1, sc2, sc3 = st.columns(3)
        names = sim_all["player_name"].tolist()
        with sc1:
            pa_name = st.selectbox("Leg A Player", names, index=0, key="sgp_pa")
            sa = st.radio("Leg A Stat", ["pts", "ast"], horizontal=True, key="sgp_sa")
            row_a = sim_all[sim_all["player_name"] == pa_name].iloc[0]
            line_a = st.number_input(
                "Leg A Over Line",
                min_value=0.5,
                max_value=60.5,
                value=float(row_a[f"fair_line_{sa}"]),
                step=1.0,
            )
        with sc2:
            pb_name = st.selectbox("Leg B Player", names, index=min(1, len(names) - 1), key="sgp_pb")
            sb = st.radio("Leg B Stat", ["pts", "ast"], index=1, horizontal=True, key="sgp_sb")
            row_b = sim_all[sim_all["player_name"] == pb_name].iloc[0]
            line_b = st.number_input(
                "Leg B Over Line",
                min_value=0.5,
                max_value=60.5,
                value=float(row_b[f"fair_line_{sb}"]),
                step=1.0,
            )
        with sc3:
            odds_fmt = st.radio("Sportsbook SGP Odds Format", ["American", "Decimal"], horizontal=True)
            if odds_fmt == "American":
                raw_odds = st.number_input("Sportsbook SGP Price (e.g. +260)", value=260.0, step=10.0)
                dec_odds = american_to_decimal(raw_odds)
            else:
                dec_odds = st.number_input("Sportsbook SGP Decimal Odds", min_value=1.05, value=3.60, step=0.05)

        r_a_nb, p_a_nb = nb_params_from_mean_alpha(np.array([row_a[f"mu_{sa}"]]), np.array([row_a[f"alpha_{sa}"]]))
        r_b_nb, p_b_nb = nb_params_from_mean_alpha(np.array([row_b[f"mu_{sb}"]]), np.array([row_b[f"alpha_{sb}"]]))
        prob_a = float(np.clip(1.0 - nbinom.cdf(np.floor(line_a), r_a_nb[0], p_a_nb[0]), 1e-4, 1.0 - 1e-4))
        prob_b = float(np.clip(1.0 - nbinom.cdf(np.floor(line_b), r_b_nb[0], p_b_nb[0]), 1e-4, 1.0 - 1e-4))

        rho_hat = eng.copula.predict_pair_rho(
            same_player=(int(row_a["player_id"]) == int(row_b["player_id"])),
            same_team=(str(row_a["team_tricode"]) == str(row_b["team_tricode"])),
            stat_a=sa,
            stat_b=sb,
            min_a=float(row_a["pred_min_mean"]),
            min_b=float(row_b["pred_min_mean"]),
            usage_a=float(row_a["usage_share"]),
            usage_b=float(row_b["usage_share"]),
            playmaking_a=float(row_a["playmaking_load"]),
            playmaking_b=float(row_b["playmaking_load"]),
        )
        rho_star = solve_implied_correlation(prob_a, prob_b, dec_odds)
        fair_joint = gaussian_copula_joint_over_prob(prob_a, prob_b, rho_hat)
        fair_dec = 1.0 / max(fair_joint, 1e-6)
        ev_pct = (fair_joint * dec_odds - 1.0) * 100.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Model Correlation ρ̂", f"{rho_hat:+.3f}")
        m2.metric("Market-Implied ρ*", f"{rho_star:+.3f}", delta=f"Edge {rho_hat - rho_star:+.3f}")
        m3.metric("Fair Joint Prob", f"{fair_joint:.1%}")
        m4.metric("Fair SGP Price", f"{fair_dec:.2f} ({decimal_to_american(fair_dec)})")
        m5.metric("Expected Value (+EV%)", f"{ev_pct:+.1f}%")

        # 2D Joint Distribution Heatmap via Gaussian Copula simulation
        rng = np.random.default_rng(42)
        n_sim = 10000
        z1 = rng.standard_normal(n_sim)
        z2 = rho_hat * z1 + np.sqrt(max(1.0 - rho_hat**2, 1e-6)) * rng.standard_normal(n_sim)
        sim_a = nbinom.ppf(np.clip(norm.cdf(z1), 1e-5, 1.0 - 1e-5), r_a_nb[0], p_a_nb[0])
        sim_b = nbinom.ppf(np.clip(norm.cdf(z2), 1e-5, 1.0 - 1e-5), r_b_nb[0], p_b_nb[0])

        fig_hm = px.density_heatmap(
            x=sim_a,
            y=sim_b,
            nbinsx=20,
            nbinsy=15,
            labels={"x": f"{pa_name} ({sa.upper()})", "y": f"{pb_name} ({sb.upper()})"},
            title=f"Simulated 10,000-Game Correlated Joint Density (ρ̂ = {rho_hat:+.3f})",
        )
        fig_hm.add_vline(x=line_a, line_dash="dash", line_color="red")
        fig_hm.add_hline(y=line_b, line_dash="dash", line_color="red")
        st.plotly_chart(fig_hm, use_container_width=True)

        # 1-Click Paper Bet Logger for 2-Leg SGPs
        sgp_date = st.date_input("SGP Game Date", value=date.today(), key="pb_sgp_date")
        if st.button("Log 2-Leg SGP Paper Bet", key="btn_log_sgp"):
            kelly_sgp = fractional_kelly_units(fair_joint, dec_odds)
            rec_sgp = PaperBetRecord(
                game_date=sgp_date,
                source="streamlit_manual",
                bet_type="sgp_2leg",
                player_a_id=int(row_a["player_id"]),
                player_a_name=str(row_a["player_name"]),
                team_a=str(row_a["team_tricode"]),
                stat_a=sa,  # type: ignore[arg-type]
                side_a="over",
                line_a=line_a,
                player_b_id=int(row_b["player_id"]),
                player_b_name=str(row_b["player_name"]),
                team_b=str(row_b["team_tricode"]),
                stat_b=sb,  # type: ignore[arg-type]
                side_b="over",
                line_b=line_b,
                decimal_odds=dec_odds,
                model_prob=round(fair_joint, 4),
                book_implied_prob=round(1.0 / dec_odds, 4),
                ev_pct=round(ev_pct, 2),
                kelly_stake_units=kelly_sgp,
            )
            added = append_paper_bets([rec_sgp])
            if added:
                st.success(f"Logged 2-Leg SGP ({pa_name} O{line_a} {sa.upper()} + {pb_name} O{line_b} {sb.upper()})!")
            else:
                st.info("This exact SGP was already logged for today.")

    # =========================================================================
    # TAB 3: RECENCY TRAP SCANNER & MODEL CARD
    # =========================================================================
    with tab3:
        st.subheader("Live 2026–27 Recency Trap Scanner (L5 Shooting Luck = Actual PTS − xPTS)")
        qual = eng.latest_players[
            (eng.latest_players["prior_games_played"] >= 10) & (eng.latest_players["eb_min"] >= 20.0)
        ].copy()
        rt_cols = ["player_name", "team_tricode", "eb_min", "actual_pts_l5", "eb_xpts_l5", "shooting_luck_l5"]

        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**Top 15 Hot-Streak Fade Candidates (Unsustainable Over-Performance)**")
            st.dataframe(
                qual.sort_values("shooting_luck_l5", ascending=False).head(15)[rt_cols],
                use_container_width=True,
                hide_index=True,
            )
        with rc2:
            st.markdown("**Top 15 Cold-Streak Buy-Low Candidates (Positive Regression Expected)**")
            st.dataframe(
                qual.sort_values("shooting_luck_l5", ascending=True).head(15)[rt_cols],
                use_container_width=True,
                hide_index=True,
            )

        st.divider()
        st.subheader("Quantitative Model Card (Strict Chronological Out-of-Sample Benchmarks)")
        pdir = Path("data/processed")
        if (pdir / "stage_b_metrics.json").exists():
            st.markdown("**Stage B — Constrained 240-Minute Allocator**")
            st.dataframe(pd.DataFrame(json.loads((pdir / "stage_b_metrics.json").read_text())), use_container_width=True, hide_index=True)
        if (pdir / "stage_c_benchmarks.json").exists():
            st.markdown("**Stage C — 3-Tier MLflow Ladder & Optical Gravity Ablation**")
            st.dataframe(pd.DataFrame(json.loads((pdir / "stage_c_benchmarks.json").read_text())), use_container_width=True, hide_index=True)
        if (pdir / "stage_d_benchmarks.json").exists():
            d_data = json.loads((pdir / "stage_d_benchmarks.json").read_text())
            st.markdown("**Stage D — Lineup-Conditioned Copula vs. Independence (`2026–27` Test)**")
            st.dataframe(pd.DataFrame(d_data.get("test_metrics", [])), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Paper-Trading Champion–Challenger Arena & Color-Coded Equity Curves")
        ledger_df = load_ledger()
        v1_path = Path("data/paper_trading/ledger_v1_stale.parquet")
        if v1_path.exists():
            show_v1 = st.checkbox(
                "Include Archived v1 Stale Baseline (Dec 16–20, 332 bets)",
                value=False,
                key="show_v1_baseline",
            )
            if show_v1:
                v1_df = pd.read_parquet(v1_path)
                v1_df["model_id"] = "v1_archived"
                ledger_df = pd.concat([v1_df, ledger_df], ignore_index=True)
        if ledger_df.empty:
            st.info(
                "No paper bets logged yet. Log a bet in Tab 1 or Tab 2 (or run `make paper-bet`), "
                "then run `make paper-grade` the next morning to auto-grade against official NBA box scores."
            )
        else:
            # Leaderboard across all competing models
            lb_df = summarize_by_model(ledger_df)
            if not lb_df.empty:
                st.markdown("**Champion–Challenger Model Leaderboard (Apples-to-Apples on Same DraftKings Lines)**")
                st.dataframe(
                    lb_df.rename(
                        columns={
                            "model_id": "Model",
                            "total_bets": "Total",
                            "graded": "Graded",
                            "pending": "Pending",
                            "record": "Record",
                            "win_rate_pct": "Win %",
                            "flat_pnl_u": "Flat PnL (u)",
                            "flat_roi_pct": "Flat ROI %",
                            "kelly_pnl_u": "1/4-Kelly PnL (u)",
                            "model_brier": "Model Brier",
                            "book_brier": "Book Brier",
                            "brier_edge": "Brier Edge (+ = Better)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            graded_df = ledger_df[ledger_df["status"].isin(["WIN", "LOSS"])].copy()
            if not graded_df.empty:
                pnl_mode = st.radio(
                    "Equity Curve Mode",
                    ["Flat 1-Unit PnL", "Quarter-Kelly PnL"],
                    horizontal=True,
                    key="arena_pnl_mode",
                )
                pnl_col = "pnl_flat_units" if pnl_mode == "Flat 1-Unit PnL" else "pnl_kelly_units"

                fig_eq = go.Figure()
                # Draw dimmed benchmark sub-models first so primary versioned models sit cleanly on top
                ordered_mids = sorted(
                    graded_df["model_id"].unique().tolist(),
                    key=lambda m: (1 if m in PRIMARY_MODELS else 0, m),
                )
                for mid in ordered_mids:
                    sub = graded_df[graded_df["model_id"] == mid].sort_values(
                        ["game_date", "logged_at_utc"]
                    ).reset_index(drop=True)
                    cum_pnl = sub[pnl_col].cumsum()
                    color = MODEL_COLORS.get(mid, "#64748B")
                    label = MODEL_LABELS.get(mid, mid)
                    is_primary = mid in PRIMARY_MODELS
                    fig_eq.add_trace(
                        go.Scatter(
                            x=list(range(1, len(sub) + 1)),
                            y=cum_pnl,
                            mode="lines+markers" if is_primary else "lines",
                            name=label,
                            opacity=1.0 if is_primary else 0.35,
                            line={
                                "color": color,
                                "width": 3.2 if mid == "v2.1_ensemble" else (2.4 if is_primary else 1.5),
                            },
                            marker={"size": 4, "color": color} if is_primary else None,
                        )
                    )
                fig_eq.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.7)
                fig_eq.update_layout(
                    title=f"Multi-Model Color-Coded Equity Curve ({pnl_mode})",
                    xaxis_title="Settled Bet # (Per Model)",
                    yaxis_title="Cumulative Units",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                    height=420,
                )
                st.plotly_chart(fig_eq, use_container_width=True)

                # Side-by-side color-coded ROI % and Brier Edge bars
                if len(lb_df) > 0:
                    bc1, bc2 = st.columns(2)
                    colors_list = [MODEL_COLORS.get(m, "#A855F7") for m in lb_df["model_id"]]
                    labels_list = [MODEL_LABELS.get(m, m) for m in lb_df["model_id"]]
                    with bc1:
                        fig_roi = go.Figure(
                            go.Bar(
                                x=labels_list,
                                y=lb_df["flat_roi_pct"],
                                marker_color=colors_list,
                                text=[f"{v:+.1f}%" for v in lb_df["flat_roi_pct"]],
                                textposition="outside",
                            )
                        )
                        fig_roi.add_hline(y=0.0, line_dash="dash", line_color="gray")
                        fig_roi.update_layout(title="Flat 1-Unit ROI % by Model", yaxis_title="ROI (%)", height=340)
                        st.plotly_chart(fig_roi, use_container_width=True)
                    with bc2:
                        b_vals = lb_df["brier_edge"].fillna(0.0)
                        fig_br = go.Figure(
                            go.Bar(
                                x=labels_list,
                                y=b_vals,
                                marker_color=colors_list,
                                text=[f"{v:+.4f}" for v in b_vals],
                                textposition="outside",
                            )
                        )
                        fig_br.add_hline(y=0.0, line_dash="dash", line_color="gray")
                        fig_br.update_layout(
                            title="Brier Edge vs. DraftKings (+ = Beats Book)",
                            yaxis_title="Book Brier − Model Brier",
                            height=340,
                        )
                        st.plotly_chart(fig_br, use_container_width=True)

            # Filterable recent bets table
            model_opts = ["All Models"] + sorted(ledger_df["model_id"].unique().tolist())
            sel_model = st.selectbox("Filter Recent Bets by Model", model_opts, key="ledger_model_filter")
            view_df = ledger_df if sel_model == "All Models" else ledger_df[ledger_df["model_id"] == sel_model]
            show_cols = [
                "game_date",
                "model_id",
                "bet_type",
                "player_a_name",
                "stat_a",
                "side_a",
                "line_a",
                "decimal_odds",
                "model_prob",
                "ev_pct",
                "kelly_stake_units",
                "status",
                "actual_a",
                "pnl_flat_units",
            ]
            st.dataframe(view_df[show_cols].tail(60), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
