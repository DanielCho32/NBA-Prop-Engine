# Engineering Design Specification: Lineup-Aware NBA Player-Prop & Correlated SGP Pricing Engine

**Status:** Locked v1.0 (Ready for Week 1 Data Spike & Implementation)  
**Target Timeline:** 4 Weeks (MVP + Backtest + Interactive App)  
**Primary Objective:** Quant/ML portfolio & research engine showcasing disciplined ML engineering, domain-constrained PyTorch modeling, probabilistic calibration, and copula-based correlation pricing. *(Automated paper-trading execution is explicitly parked for v2.)*  
**Budget:** \$0 / Free-Tier Only  
**Supersedes:** [nba_player_prop_correlated_sgp_pricing_engine_proposal.md](./nba_player_prop_correlated_sgp_pricing_engine_proposal.md)

---

## 1. Executive Summary & Core Thesis

Standard NBA player-prop regressors predict rolling box-score averages independently per player. That breaks down on three core basketball and market mechanics:

1. **The "One Basketball" Violation:** Independent regressions ignore possession conservation, predicting impossible team totals when multiple high-usage players share the floor instead of modeling usage cannibalization.
2. **Recency Bias (The "Last 5 Games" Trap):** Single-game scoring variance is large ($\sigma \approx 6\text{--}8$ points), so 5-game shooting streaks are mostly noise, whereas role/volume shifts (minutes, touches, injury replacements) carry real signal.
3. **Unpriced Teammate Correlation:** Same-Game Parlays (SGPs) depend on joint distributions across teammates—negative usage cannibalization (`Pts–Pts`) versus positive playmaker/pace synergy (`Pts–Ast`).

**v1 Stat Scope:** **Points + Assists** (unlocks opposite-sign correlations on the same roster, e.g., playmaker Assists Over + slasher Points Over vs. two ball-dominant scorers).

---

## 2. Data Scope, Chronological Splits & Leakage Controls

### 2.1 Season Scope & Splits (Regular Season Only)
Playoff games are excluded because shortened 7–8 man rotations and series-specific adjustments distort regular-season minute allocation physics.

| Track | Train | Validation / Calibration | Out-of-Sample Test |
| :--- | :--- | :--- | :--- |
| **Main Engine (5 Seasons)** | `2022–23`, `2023–24`, `2024–25` | `2025–26` (full season) | `2026–27` (YTD + ongoing daily) |
| **Optical Gravity Ablation** | `2025–26` (full season) | Temporal inner split (first 75% / last 25% of `2025–26`) | `2026–27` (YTD + ongoing daily) |

### 2.2 Zero-Leakage Invariants (Enforced by `pytest`)
1. **Strict Point-in-Time Features:** For any game on date $t$, every rolling feature, Empirical Bayes prior, and stint-derived matrix $W$ uses strictly games with $\text{game\_date} < t$.
2. **Pre-Tip Active Roster Discipline:** Historical active rosters exclude only official pre-tip `InactivePlayers` from `BoxScoreSummaryV3`. Healthy DNP-CDs remain in the Stage B candidate pool.
3. **Zero-Leakage Minutes Propagation:**
   * Stage C per-minute rate equations (`Usage`, `PPP`, `AstShare`, `AstConversion`) are trained on **actual historical minutes** so the structural equations learn true on-court basketball mechanics.
   * **All end-to-end backtesting, probability calibration (CRPS, Pinball Loss, ECE, PIT), and Stage D Copula fitting run strictly on Stage B’s out-of-fold predicted minutes** $(\hat{M}_i, \hat{\sigma}_{M,i})$ with minutes uncertainty propagated into the final game-level Points and Assists distributions.

### 2.3 Data Sources (\$0 / Free-Tier)
* **NBA Stats (`nba_api` v1.12.0+ — verified in Data Feasibility Spike):**
  * V3 & Rotation endpoints: `GameRotation` (exact 10-man stint intervals), `PlayByPlayV3`, `ScoreboardV3`, `BoxScoreSummaryV3` (Table 5 = `InactivePlayers`), `BoxScoreTraditionalV3`, `BoxScoreAdvancedV3`, `BoxScorePlayerTrackV3` (note: wrap with 24h retry/guard because `nba_api` 1.12.0 raises `AttributeError` when `team_stats` is `None` on newly finished games before optical tracking settles).
  * Optical Gravity (2025–26+): `GravityLeaders` (verified live: 234 players in `2025–26`, 280 players in `2026–27`).
  * Shot Locations: `ShotChartDetail` (for expected points $\widehat{xPTS}$ and shot diet).
  * Ingestion discipline: Offline batched scripts with `0.85s` pacing, custom headers, exponential backoff, and checkpointed Parquet writes. The Streamlit UI never hits `stats.nba.com` live.
* **Market Odds & Spreads (\$0):**
  * Daily free GitHub Actions cron job logging `2026–27` pre-game spreads and `player_points` / `player_assists` closing lines via `The Odds API` (free tier: 500 credits/mo) and/or `OddsPapi` (250 free calls/mo).
  * Selective free historical calls for a targeted closing-line benchmark slice.
  * Manual sportsbook SGP price paste-in in the Streamlit UI for live $\rho^*$ vs. $\hat{\rho}$ comparison.

---

## 3. Parquet Data Schemas

All datasets are stored locally under `data/processed/` as partitioned Parquet files validated by `Pydantic` schemas:

### 3.1 `games.parquet` (1 row per game)
| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id` | `string` | Official NBA 10-digit game ID (PK) |
| `season` | `string` | e.g., `"2024-25"` |
| `game_date` | `date` | Local tip-off date |
| `home_team_id`, `away_team_id` | `int64` | NBA team IDs |
| `home_pts`, `away_pts` | `int32` | Final score |
| `pace` | `float32` | Official game pace (`BoxScoreAdvancedV3`) |
| `is_overtime` | `bool` | Whether game exceeded 48 regulation minutes |
| `ot_periods` | `int8` | Number of OT periods (0 for regulation) |
| `vegas_spread_home` | `float32` | Pre-game home spread (nullable; net-rating proxy fallback) |
| `vegas_total` | `float32` | Pre-game O/U total (nullable) |

### 3.2 `stints.parquet` (1 row per continuous 10-man on-court stint)
| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id` | `string` | FK to `games` |
| `stint_id` | `int32` | Chronological stint index within game |
| `period` | `int8` | Quarter / OT period |
| `start_sec`, `end_sec`, `duration_sec` | `float32` | Stint clock bounds and duration in seconds |
| `home_lineup` | `list<int64>` | Sorted 5 home `player_id`s on floor |
| `away_lineup` | `list<int64>` | Sorted 5 away `player_id`s on floor |
| `home_poss`, `away_poss` | `float32` | Estimated possessions in stint |
| `home_pts`, `away_pts` | `int16` | Points scored during stint |

### 3.3 `player_game_features.parquet` (1 row per active `(game_id, player_id)`)
| Column Group | Key Columns |
| :--- | :--- |
| **Keys & Targets** | `game_id`, `season`, `game_date`, `player_id`, `team_id`, `opp_team_id`, `is_home`, `is_starter`, `actual_min`, `actual_pts`, `actual_ast` |
| **Stage A (Shrunk Role & Efficiency)** | `eb_min`, `eb_fga_36`, `eb_touches_36`, `eb_pot_ast_36`, `eb_ts_pct`, `eb_3p_pct`, `eb_xpts_l5`, `shooting_luck_l5`, `shooting_luck_l10` |
| **9 Custom Basketball Factors** | `spacing_gravity_proxy`, `teammate_gravity_weighted`, `self_creation_idx`, `rim_freq`, `mid_freq`, `corner3_freq`, `atb3_freq`, `opp_rim_deterrence`, `playmaking_load`, `teammate_cs_efg`, `ft_draw_rate`, `foul_trouble_exposure`, `days_rest`, `is_b2b`, `is_3in4`, `is_altitude`, `blowout_risk` |
| **Optical Gravity (2025–27)** | `nba_gravity_overall`, `nba_gravity_onball`, `nba_gravity_offball` (null pre-2025–26) |
| **Stage B Outputs (OOF)** | `pred_min_mean`, `pred_min_std`, `pred_min_p10`, `pred_min_p90` |

### 3.4 `prop_lines.parquet` (1 row per `(game_id, player_id, market, sportsbook, snapshot_ts)`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id`, `player_id` | `string`, `int64` | Mapped keys |
| `market` | `string` | `"player_points"` or `"player_assists"` |
| `line` | `float32` | Sportsbook O/U threshold (e.g., `24.5`) |
| `over_odds`, `under_odds` | `float32` | Decimal odds |
| `devig_over_prob` | `float32` | Shin/power de-vigged implied Over probability |
| `snapshot_ts` | `timestamp` | UTC capture timestamp |

---

## 4. Four-Stage System Architecture

### Stage A: Point-in-Time Feature Store & Empirical Bayes Shrinkage
* **Data-Backed Stabilization Half-Lives:** Compute split-half reliability / autocorrelation curves on `2022–25` to derive Empirical Bayes shrinkage weights mathematically per stat:
  * *Fast-stabilizing (Role/Volume):* minutes, touches/36, FGA/36, potential assists/36 (heavier recent weight).
  * *Slow-stabilizing (Shot-Making):* 3P%, mid-range FG%, raw L5 PPG (aggressive shrinkage toward multi-season prior and shot-location $\widehat{xPTS}$).
* **9 Locked Custom Basketball Factors (v1 Spec):**
  1. **Spacing / Gravity Proxy:** Weighted teammate `3PA/36 × EB(3P%) + C&S share` (2022–27), ablated against official `GravityLeaders` (2025–27).
  2. **Self-Creation Index:** Unassisted FGM % + pull-up FGA share.
  3. **Shot Diet Profile:** Rim, mid-range, corner-3, and above-the-break-3 frequency shares.
  4. **Rim Deterrence:** Opponent rim FG% allowed vs. league average + active opponent bigs' block/contest rates.
  5. **Playmaking Load & Conversion:** Potential assists/36, pass-to-shot ratio, and active teammates' catch-and-shoot eFG%.
  6. **FT Draw & Foul-Trouble Exposure:** Player FTA/FGA, personal fouls/36, and opponent foul/rim rate.
  7. **Shooting Luck (Recency Trap):** $\text{Actual PTS}_{L5} - \widehat{xPTS}_{L5}$ (and L10).
  8. **Rest & Travel/Altitude Fatigue:** Days rest, B2B flag, 3-in-4 flag, Denver/Utah altitude indicator.
  9. **Game-Script Blowout Risk:** Pre-game Vegas spread (or team net-rating differential proxy when spread is unavailable).
* **Coach Variable:** Exclude `coach_id` (collinear with roster); use measurable scheme proxies (team pace, 3PA rate, pass-to-shot ratio).

### Stage B: Constrained 240-Minute Allocation Module
* **Conservation Law:** Enforces $\sum_{i \in \text{Active}} \hat{M}_i = 240$ regulation team minutes (plus an overtime tail multiplier conditioned on spread closeness).
* **Positional Redistribution Matrix $W$:** Derived from `stints.parquet` positional/lineup co-occurrence so vacated minutes from an injured starter flow to actual positional backups rather than uniformly across the roster.
* **Distributional Minutes Output:** Predicts $(\hat{M}_i, \hat{\sigma}_{M,i})$ incorporating blowout decay (via spread), foul-trouble left-tail risk, and B2B fatigue.

### Stage C: Game-Level Scoring & Assists Marginals (3-Tier MLflow Ladder)
Trained at the **game level** using **stint-derived lineup features** (weighted teammate gravity/usage, opponent rim deterrence):

1. **Tier 1 — Baseline:** Empirical Bayes rolling rates + Ridge/Linear RAPM adjustment.
2. **Tier 2 — Tabular ML (`LightGBM`):** Quantile & Poisson/Tweedie distributional models over the 9 custom factors + set-aggregated lineup features. Also powers **SHAP attribution waterfalls** in the UI.
3. **Tier 3 — Custom Deep Learning (`PyTorch` Differentiable Structural Equation):**
   * **Points Head:**
     $$\mu_{\text{pts}, i} = M_i \times \widehat{\text{Pace}}(L_{\text{off}}, L_{\text{def}}) \times \frac{\exp(u_i)}{\sum_{k \in \text{Team}} \exp(u_k)} \times \text{PPP}_i(\text{Skill}_i, \text{Gravity}_{-i}, \text{Defense}_{\text{opp}})$$
   * **Assists Head:**
     $$\mu_{\text{ast}, i} = M_i \times \widehat{\text{Pace}}(L_{\text{off}}, L_{\text{def}}) \times \frac{\exp(a_i)}{\sum_{k \in \text{Team}} \exp(a_k)} \times \text{Conv}_i(\text{Playmaking}_i, \text{TeammateShooting}_{-i}, \text{Defense}_{\text{opp}})$$
   * Trained end-to-end with **Negative Binomial NLL** (learning both mean $\mu$ and dispersion $\alpha$ per player/stat). At inference/backtest time, minutes uncertainty $(\hat{M}_i, \hat{\sigma}_{M,i})$ is propagated via Monte Carlo / compound mixture draws to yield calibrated full single-game PMFs.

### Stage D: Lineup-Conditioned Copula & Interactive Terminal
* **Parametric Copula Comparison (Gaussian vs. Student-$t$):**
  * Convert out-of-fold Stage C marginal predictions into Probability Integral Transform (PIT) residuals $u_{i,s} = F_{i,s}(y_{i,s})$ (with randomized tie-breaking for discrete counts).
  * Model pairwise residual correlation $\hat{\rho}_{(i,s_1),(j,s_2)}$ as a structured function of **shared-floor minutes overlap**, **stat-pair type** (`Pts–Pts`, `Pts–Ast`, `Ast–Ast`, same-team vs. opponent), and **usage/playmaking role product**.
  * Compare **Gaussian Copula** vs. **Student-$t$ Copula** ($\nu$ degrees of freedom) to test whether blowouts and overtimes induce fat-tailed joint extremes.
* **Market-Implied Correlation Back-Solver:** Given any 2-leg SGP decimal price $O$ and de-vigged leg probabilities $p_A, p_B$:
  $$\rho^* = \frac{1/O - p_A p_B}{\sqrt{p_A(1 - p_A)\,p_B(1 - p_B)}}$$
  Compare $\rho^*$ against simulated $\hat{\rho}$ to surface mispriced teammate correlations, fair SGP odds, and +EV%.
* **Interactive UI (`FastAPI` + `Streamlit`, 3 Core Views):**
  1. **Matchup & Lineup Simulator:** Pick two teams $\to$ toggle injured players In/Out $\to$ view automatically predicted minutes, pace, Points & Assists histograms, fair O/U lines, and SHAP waterfalls. *(No required manual sliders for minutes/pace/spread; cached daily spread loads automatically.)*
  2. **SGP Correlation & Dispersion Desk:** Pick any 2-leg combo (`Pts–Pts`, `Pts–Ast`, `Ast–Ast`), paste a sportsbook SGP price, and inspect $\hat{\rho}$ vs. $\rho^*$, fair price, +EV%, and joint probability heatmap.
  3. **Recency Trap Scanner & Model Card:** Ranked Shooting Luck table ($\text{Actual PTS}_{L5} - \widehat{xPTS}_{L5}$) + static Model Card displaying the MLflow benchmark ladder, calibration plots (ECE/PIT), and Gravity ablation results.

---

## 5. Evaluation Metrics & Success Criteria

All experiments are tracked in `MLflow` under consistent experiment names (`stage_b_minutes`, `stage_c_marginals`, `stage_c_gravity_ablation`, `stage_d_copula`):

| Component | Primary Metrics | Benchmark / Pass Criterion |
| :--- | :--- | :--- |
| **Stage B (Minutes)** | MAE, RMSE, P10–P90 Coverage, Sum-to-240 Error | Exact 240.00 regulation sum (`pytest`); beat rolling-average minutes MAE on injury-swap games |
| **Stage C (Marginals)** | **CRPS**, **Pinball Loss (P10–P90)**, **MAE**, **ECE / PIT Uniformity** | Tier 3 (PyTorch Structural) + Tier 2 (LightGBM) beat Tier 1 baseline on CRPS and Traded-Player / Injury-Swap subsets |
| **Gravity Ablation** | Out-of-sample CRPS & MAE lift (`2025–26` $\to$ `2026–27`) | Quantified lift (or honest null finding) of official `GravityLeaders` over custom spacing proxy |
| **Recency Trap** | Calibration & hypothetical fade ROI on top-decile Shooting Luck | Demonstrate measurable regression-to-mean on high $\text{Shooting Luck}_{L5}$ players |
| **Stage D (Copula)** | **Joint Brier Score & Multivariate Log-Loss** vs. Independence ($p_A p_B$) | Lineup-conditioned Copula strictly beats independence baseline on 2026–27 teammate pairs |

---

## 6. Repository Architecture & SWE Standards

```text
nba-prop-sgp-engine/
├── .github/workflows/
│   ├── ci.yml                     # ruff + mypy + pytest invariants on push/PR
│   └── nightly_odds_logger.yml    # Free daily cron logging 2026-27 spreads & prop lines
├── data/
│   ├── raw/                       # Checkpointed API responses (gitignored)
│   └── processed/                 # Partitioned Parquet tables (gitignored)
├── src/nba_sgp/
│   ├── schemas/                   # Pydantic data & API contracts
│   ├── ingestion/                 # nba_api V3 fetchers, stint parser, odds logger
│   ├── features/                  # Point-in-time EB shrinkage + 9 custom factors
│   ├── minutes/                   # Stage B 240-min allocator & overlap matrix W
│   ├── models/                    # Tier 1 RAPM, Tier 2 LightGBM, Tier 3 PyTorch Structural
│   ├── copula/                    # Stage D Gaussian/Student-t Copula & rho* solver
│   ├── evaluation/                # CRPS, Pinball, ECE, PIT, joint log-loss, ablations
│   └── api/                       # FastAPI inference service
├── app/
│   └── streamlit_app.py           # 3-view interactive terminal
├── scripts/                       # Reproducible CLI entrypoints (spike, train, backtest)
├── tests/
│   ├── test_conservation.py       # Asserts exact 240-min & usage-softmax sum = 1
│   ├── test_no_leakage.py         # Asserts strictly game_date < t for all features
│   └── test_copula_math.py        # Asserts valid PSD correlation & rho* identities
├── DESIGN.md
├── Makefile
└── pyproject.toml
```

---

## 7. 4-Week Execution Roadmap

* **Week 1 — Data Feasibility Spike, Ingestion & Stage A Features:**
  * Run 10-game `nba_api` V3 + `GravityLeaders` + stint reconstruction spike.
  * Launch nightly GitHub Actions odds logger immediately.
  * Build checkpointed `2022–27` Parquet pipeline, `stints.parquet`, split-half EB shrinkage curves, and the 9 custom factors + `test_no_leakage.py`.
* **Week 2 — Stage B (240-Min Allocator) & Stage C Tier 1–2 Baselines:**
  * Build positional overlap matrix $W$ and constrained 240-min distributional allocator + `test_conservation.py`.
  * Train Tier 1 (EB + Linear RAPM) and Tier 2 (LightGBM Quantile + SHAP) logged in `MLflow` using OOF predicted minutes.
* **Week 3 — Stage C Tier 3 (PyTorch Structural Equation), Gravity Ablation & Stage D Copula:**
  * Implement and train Differentiable PyTorch Structural Equation (Points + Assists, Negative Binomial NLL).
  * Run `2025–26 -> 2026–27` `GravityLeaders` ablation and Traded-Player / Injury-Swap validation.
  * Fit and compare Gaussian vs. Student-$t$ Copula on OOF PIT residuals + `test_copula_math.py`.
* **Week 4 — FastAPI + Streamlit 3-View Terminal & Resume Polish:**
  * Build `FastAPI` endpoints serving cached daily Parquet snapshots and `Streamlit` 3-view app.
  * Generate final Model Card plots, ablation tables, architecture diagram, and polished `README.md`.
