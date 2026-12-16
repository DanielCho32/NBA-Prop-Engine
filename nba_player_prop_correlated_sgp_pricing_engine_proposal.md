# Project Proposal: Lineup-Aware NBA Player-Prop & Correlated SGP Pricing Engine

**Status:** Finalized v1.0 (Archived — Superseded by [DESIGN.md](./DESIGN.md))  
**Target Timeline:** 4 Weeks (MVP + Backtest + Interactive App)  
**Primary Objective:** Quant/ML portfolio & research engine (automated paper trading parked for v2)  
**Budget:** \$0 / Free-Tier Only  
**Primary Stack:** Python (`PyTorch`, `LightGBM`, `Scikit-learn`, `SciPy`, `Pandas`, `NumPy`, `Pydantic`, `pytest`), `MLflow`, `FastAPI`, `Streamlit`, `Parquet`

---

## 1. Problem Statement & Core Thesis

Standard NBA points-per-game (PPG) predictors treat scoring as an independent tabular regression on rolling box-score averages. That approach fails on three real-world mechanics:

1. **The "One Basketball" Violation:** Independent models ignore possession conservation. Putting five high-usage players on the floor causes naive regressions to hallucinate impossible team scoring totals rather than modeling usage cannibalization.
2. **Recency Bias (The "Last 5 Games" Trap):** Sportsbook UIs highlight 5-game hit rates despite massive single-game scoring variance ($\sigma \approx 6\text{--}8$ points, yielding a 5-game standard error of $\approx 3$ points). Raw 5-game shooting streaks behave largely like roulette noise, whereas role/volume shifts (minutes, touches, injury replacements) contain real signal.
3. **Unpriced Teammate Correlation:** Standalone player props are heavily scrutinized by sharp markets, whereas Same-Game Parlays (SGPs) depend on complex joint distributions across teammates—such as usage cannibalization (Points–Points negative pull) versus playmaking/pace synergy (Points–Assists positive pull).

**Project Goal:** Build an end-to-end quantitative pricing engine where a user picks two current NBA rosters (with injury/lineup In/Out toggles—while minutes, pace, and cached daily spreads are predicted/loaded automatically) and receives calibrated **full single-game Points & Assists distributions**, **fair Over/Under lines**, **Recency Trap diagnostics**, and **correlated SGP pricing (model correlation vs. market-implied correlation)**.

---

## 2. Proposed System Architecture

The engine separates scoring into four modular, independently testable stages logged in `MLflow`:

### Stage A: Point-in-Time Feature Store & Empirical Bayes Shrinkage
* Strictly chronological data pipeline using expanding trailing windows so zero future game information leaks into pre-tip predictions.
* **Stat-Specific Shrinkage:** Separates fast-stabilizing **Role/Volume** signals (minutes, touches, drives, FGA/36, potential assists—weighted heavily on recent games) from slow-stabilizing **Shot-Making** noise (raw 3P%, mid-range FG%, L5 hit rates—shrunk aggressively toward multi-season priors and context-only expected points).
* **Recency Trap Metric:** Computes $\text{Shooting Luck}_{L5} = \text{Actual Points}_{L5} - \widehat{xPTS}_{L5}$ to flag inflated lines driven by unsustainable hot streaks rather than role expansion.

### Stage B: Constrained 240-Minute Allocation Module
* Enforces the regulation **240 total team-minutes conservation law** ($\sum_{i \in \text{Active}} \hat{M}_i = 240$, plus overtime tail adjustment).
* **Positional Redistribution:** Uses a historical stint-derived overlap matrix $W$ to allocate vacated minutes to actual positional replacements when a starter sits.
* **Game-Script & Left-Tail Modifiers:** Adjusts starter minute distributions for blowout risk (via pre-game Vegas point spread), foul-trouble exposure (player foul rate multiplied by opponent rim/free-throw rate), and rest/back-to-back fatigue.

### Stage C: Custom Matchup Scoring & Gravity Core
Instead of predicting raw PPG directly, expected scoring is factored into conserved possessions and matchup efficiency:

$$\mathbb{E}[\text{Points}_i \mid L_{\text{off}}, L_{\text{def}}] = \hat{M}_i \times \widehat{\text{Pace}}(L_{\text{off}}, L_{\text{def}}) \times \underbrace{\frac{\exp(u_i)}{\sum_{k \in \text{Team}} \exp(u_k)}}_{\text{Usage Share (Sums to 1)}} \times \underbrace{\text{PPP}_i(\text{Skill}_i, \text{Gravity}_{-i}, \text{Defense}_{\text{opp}})}_{\text{Matchup Efficiency}}$$

* Incorporates custom basketball factors (off-ball spacing/gravity, self-creation rate, rim deterrence, defensive matchups) alongside NBA's official optical tracking Gravity metrics (Overall, On-Ball, and Off-Ball Gravity, published starting in the 2025–26 season).
* Outputs **full predictive distributions** (Negative Binomial / Quantile predictions) rather than single point estimates.

### Stage D: Prop Pricing, Implied Correlation & Interactive Terminal
* **Standalone Pricing:** Converts predicted scoring distributions into fair Over/Under lines, de-vigs live sportsbook odds, and outputs Expected Value (+EV%) and fractional Kelly sizing.
* **SGP Implied-Correlation Engine:** Back-solves the market-implied correlation $\rho^*$ from any 2-leg SGP decimal price $O$ and de-vigged leg probabilities $p_A, p_B$:

$$\rho^* = \frac{1/O - p_A p_B}{\sqrt{p_A(1 - p_A)\,p_B(1 - p_B)}}$$

Compares $\rho^*$ against the engine's simulated structural correlation $\hat{\rho}$ to surface mispriced teammate correlations (mathematically analogous to equity dispersion trading).
* **UI (`Streamlit` + `FastAPI`, 3 Core Views):** (1) **Matchup & Lineup Simulator** with active-roster In/Out toggles (minutes, pace, and daily spreads auto-computed with no required sliders), probability histograms, and SHAP attribution waterfalls; (2) **SGP Correlation & Dispersion Desk** with manual sportsbook SGP price input and joint probability heatmaps; and (3) **Recency Trap Scanner & Model Card**.

---

## 3. Decisions Already Made

| Area | Locked-In Decision | Rationale |
| :--- | :--- | :--- |
| **Domain & Product Angle** | Lineup-aware **NBA Player-Prop & Correlated SGP Pricing Engine** (not a static season-PPG predictor). | Differentiates from generic GitHub box-score regressors and connects directly to quantitative pricing/derivatives intuition. |
| **Target Granularity** | Single-game scoring **probability distributions** (fair O/U lines + quantiles/intervals), trained on stint/game-level data. | Enables proper scoring rules (CRPS, Pinball Loss, ECE) and direct benchmarking against sportsbook lines. |
| **Possession Conservation** | Decompose scoring into $\text{Minutes} \times \text{Pace} \times \text{Constrained Usage Share (Softmax)} \times \text{Matchup Efficiency}$. | Prevents impossible "superteam" predictions and explicitly models usage cannibalization when stars share the floor. |
| **Minutes Modeling** | Enforce a **240-minute team constraint** with positional redistribution, Vegas spread blowout decay, and foul-trouble tail risk. | Captures the highest-leverage driver of single-game points variance while allowing manual UI overrides. |
| **Coach Variable** | **Exclude `coach_id`** as a categorical feature. | Nearly 100% collinear with roster; replace with measurable scheme proxies (pace, 3PA rate, pass-to-shot ratio, defensive drop/switch proxies). |
| **Recency Handling** | **Empirical Bayes shrinkage** separating fast-stabilizing Role/Volume metrics from slow-stabilizing Shot-Making noise + "Recency Trap Scanner." | Directly tests and exploits the sportsbook "Last 5 Games" behavioral trap without ignoring genuine rotation changes. |
| **NBA Data APIs** | Use `nba_api` **V3 endpoints** (`PlayByPlayV3`, `ScoreboardV3`, `BoxScoreSummaryV3`, `BoxScoreTraditionalV3`, `BoxScoreAdvancedV3`, `BoxScorePlayerTrackV3`) and `GravityLeaders`. | `PlayByPlayV2` and `ScoreboardV2` are deprecated and return empty payloads for 2025–26+ games; `GravityLeaders` was added in `nba_api` v1.11.5. |
| **Validation Discipline** | Strict **chronological out-of-time splits** (train earlier seasons, tune/calibrate next season, test/paper-trade on 2026–27) + **Traded-Player / Injury-Swap validation** + **Gravity ablation study**. | Eliminates look-ahead leakage and directly validates causal lineup/gravity shifts. |
| **Tech Stack** | `Python`, `LightGBM`, `PyTorch`, `Scikit-learn`, `SciPy`, `MLflow`, `FastAPI`, `Streamlit`, local `Parquet` storage. | Aligns with target quant/ML resume stack and ensures reproducible experiment tracking. |

---

## 4. Design Review Decisions (Finalized for v1.0)

All previously pending choices have been locked in and carried forward into [DESIGN.md](./DESIGN.md):

1. **Primary Objective & Packaging:** Quant/ML portfolio & research centerpiece packaged as a clean modular `src/` Python repo (`Pydantic`, `pytest` invariants, `MLflow`, `FastAPI`, `Streamlit`, lightweight GitHub Actions). Automated paper trading is parked for v2.
2. **Joint Correlation Architecture (SGP Engine):** **Stage C Marginals + Lineup-Conditioned Parametric Copula** comparing **Gaussian vs. Student-$t$ Copula** on out-of-fold PIT residuals (avoiding the scope duplication of a separate 5-submodel possession simulator).
3. **Core Modeling Progression & Training Granularity:** **Game-level training with stint-derived lineup features** across a 3-tier `MLflow` ladder: **(1) Empirical Bayes + Linear RAPM $\to$ (2) LightGBM Quantile (+ SHAP) $\to$ (3) Differentiable PyTorch Structural Equation** (Negative Binomial NLL). Per-minute rate mechanics train on actual minutes, while all end-to-end backtests, calibration, and Copula fitting run strictly on Stage B out-of-fold predicted minutes $(\hat{M}_i, \hat{\sigma}_{M,i})$.
4. **Stat Scope for v1:** **Points + Assists** (unlocking opposite-sign `Pts–Pts` cannibalization and `Pts–Ast` playmaker synergy).
5. **Season Scope, Splits & Gravity Strategy:** **Regular Season only** (`2022–23` through `2026–27`; main split `Train: 2022–25`, `Val/Calibrate: 2025–26`, `Test: 2026–27`) with a custom play-by-play spacing/gravity proxy across all seasons plus a dedicated **`2025–26` $\to$ `2026–27` ablation** for official NBA `GravityLeaders`.
6. **Custom Factor List (9 Locked Factors):** Spacing/Gravity Proxy, Self-Creation Index, Shot Diet Profile, Rim Deterrence, Playmaking Load & Conversion, FT Draw & Foul-Trouble Exposure, Shooting Luck (Recency Trap), Rest/Travel/Altitude Fatigue, and Game-Script Blowout Risk.
7. **Odds Budget:** Strictly **\$0 / free-tier** (proper scoring rules + free daily 2026–27 closing-line GitHub Actions cron + selective free historical slice + manual SGP odds paste-in).
8. **Second Portfolio Project (Finance Track):** Parked until this basketball engine is complete.

---

## 5. What’s Open (Technical Unknowns & Action Plan to Solve Them)

| Open Question / Risk | Why It Matters | Concrete Next Step to Solve |
| :--- | :--- | :--- |
| **1. `PlayByPlayV3` Lineup Reconstruction vs. `pbpstats`** | `pbpstats` has not seen major upstream commits in roughly two years and historically expected `V2` schemas, whereas 2025–26+ games require `PlayByPlayV3`. Accurate 10-man on-court stints are mandatory for positional minute matrices and lineup-level training. | Run a 1-hour spike script on 10 recent 2026–27 games: test whether reshaping `PlayByPlayV3` into `pbpstats` works cleanly or write a lightweight custom stint parser validated to the second against `BoxScoreAdvancedV3` official minutes. |
| **2. Historical & Live Prop Odds Data Sourcing** | `The Odds API` free tier provides 500 credits/month, but historical queries consume 10x credits (~50 single-market calls) and some historical prop access may require paid tiers. `OddsPapi` offers 250 free requests/month including historical odds with no multiplier. | Test free keys on both `The Odds API` (for live daily `player_points` / `player_assists` snapshots) and `OddsPapi` (for historical closing lines). Set up a free daily GitHub Actions cron job immediately to log 2026–27 closing lines and spreads into Parquet. |
| **3. SGP Market Odds Availability** | Standard public odds APIs rarely expose live multi-leg SGP prices programmatically, which are needed to back-solve market-implied correlation $\rho^*$. | For the **Streamlit UI**, add a manual "Sportsbook SGP Odds Input" box so users can paste any live DraftKings/FanDuel SGP price and instantly view $\rho^*$ vs. $\hat{\rho}$. For the **backtest**, evaluate joint probability calibration (multivariate Brier/log-loss) against an independence baseline ($p_A p_B$) plus a manually logged validation set of 50–100 real 2-leg SGPs. |
| **4. `stats.nba.com` Rate Limits & Timeouts** | `stats.nba.com` intermittently throttles or times out on bulk requests, which can stall dataset builds and break live Streamlit demos. | Build an offline ingestion script with exponential backoff, custom headers, 0.7s–1.0s pacing, and checkpointed Parquet writes. Serve the Streamlit app strictly from cached daily Parquet/SQLite snapshots rather than hitting `nba_api` live on page load. |
| **5. Empirical Stabilization Half-Lives** | Hard-coding arbitrary lookback windows (e.g., "last 10 games") weakens the Empirical Bayes narrative. | Compute split-half reliability / autocorrelation curves on historical 2023–25 data for each feature (minutes, FGA/36, touches, rim%, 3P%) to derive data-backed shrinkage weights mathematically. |
| **6. Exact Injury-Status Ingestion for Live Slate** | Knowing who is *Questionable/Out* before tip-off is required for realistic live paper-trading. | Inspect NBA official daily injury report PDFs/JSON feeds or `BoxScoreSummaryV3` inactive lists for historical backfill, and pair with manual UI toggles for live pre-game scenarios. |

---

## 6. Next Steps to Make This Project Proposal Complete

Complete these five milestones in order before starting full-scale modeling so the proposal becomes a locked-in engineering specification (`DESIGN.md`):

1. **Lock the 4 Pending Decisions (30 minutes):**
   * Choose **Monte Carlo vs. Copula** for the correlation layer.
   * Choose **Points-only vs. Points + Assists** for MVP scope.
   * Choose the **exact model progression** (e.g., Rolling Baseline $\to$ Custom Structural PyTorch / LightGBM $\to$ Correlation Layer).
   * Write down your exact **custom basketball factor formulas** (8–12 core factors).
2. **Run a 2-Hour Data Feasibility Spike (De-Risking):**
   * Verify `nba_api` v1.11.6+ pulls cleanly for `GravityLeaders`, `PlayByPlayV3`, `ShotChartDetail`, and `BoxScorePlayerTrackV3`.
   * Verify stint reconstruction accuracy against `BoxScoreAdvancedV3` minutes on a 10-game sample.
   * Confirm free-tier prop/spread availability via `The Odds API` and `OddsPapi` and launch a nightly GitHub Action to start collecting real 2026–27 closing lines right away (every day it runs expands your live out-of-sample test set).
3. **Define Exact Data Schema & Split Boundaries:**
   * Document final Parquet table schemas (`games`, `stints`, `player_game_features`, `prop_lines`) and freeze train / validation / test season cutoffs (e.g., Train: 2023–25, Val/Calibrate: 2025–26, Test/Paper-Trade: 2026–27).
4. **Formalize Success Criteria & Evaluation Benchmarks:**
   * Lock target evaluation metrics upfront in the spec: **MAE**, **CRPS**, **Pinball Loss (P10–P90)**, **ECE**, **Brier Skill Score vs. Closing Line**, **Gravity Ablation Lift**, **Recency-Trap Fade ROI**, and **Joint SGP Log-Loss vs. Independence**.
5. **Freeze Repository Architecture & 4-Week Milestone Tracker:**
   * Finalize folder structure (`data_pipeline/`, `features/`, `models/`, `simulation/`, `api/`, `app/`, `tests/`), MLflow experiment naming conventions, and weekly deliverables, then transition directly into Week 1 ingestion.