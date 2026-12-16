# Lineup-Aware NBA Player-Prop & Correlated SGP Pricing Engine

An end-to-end quantitative ML pricing engine that models **lineup-aware single-game NBA Points & Assists probability distributions**, **Recency Trap diagnostics**, and **correlated Same-Game Parlay (SGP) pricing** ($\hat{\rho}$ vs. market-implied $\rho^*$).

See [DESIGN.md](./DESIGN.md) for the locked-in engineering specification, Parquet schemas, and mathematical equations.

---

## Architecture Overview

1. **Stage A — Point-in-Time Feature Store & Empirical Bayes Shrinkage:** Strictly chronological (`game_date < t`) expanding windows fit exclusively on `2022–25`, separating fast-stabilizing Role/Volume signals (`min` $r=0.978$, `fga/36` $r=0.946$) from noisy Shot-Making (`3P%` $r=0.261$) + 9 custom basketball factors and the **Recency Trap** (`Shooting Luck L5 = Actual PTS - xPTS`).
2. **Stage B — Constrained 240-Minute Distributional Allocation:** Stint-derived positional replacement matrix $W$ (from exact `GameRotation` 10-man stints, `0.08s` MAE vs. official box scores) enforcing exact `240.00` team-minute conservation with blowout decay and foul-trouble variance.
3. **Stage C — 3-Tier MLflow Modeling Ladder (Points + Assists):** Evaluated strictly on Stage B out-of-fold predicted minutes with analytical Law-of-Total-Variance propagation into Negative Binomial dispersion:
   * Tier 1: Empirical Bayes + Ridge RAPM-style rate baseline
   * Tier 2: LightGBM Poisson + NB dispersion (+ SHAP waterfalls)
   * Tier 3: **Differentiable PyTorch Structural Equation** enforcing masked softmax usage & assist-share conservation per team-game, trained end-to-end with Negative Binomial NLL
4. **Stage D — Lineup-Conditioned Copula & 3-View Interactive Terminal:** Gaussian vs. Student-$t$ Copula on out-of-fold PIT residuals, market-implied correlation back-solver $\rho^*$, served via `FastAPI` + `Streamlit`.

---

## Out-of-Sample Benchmarks (`2026–27` Holdout, Zero Leakage)

| Stage / Model | Target | MAE | CRPS / Joint Brier | Key Finding |
| :--- | :--- | ---: | ---: | :--- |
| **Stage A — Recency Trap** | `Shooting Luck L5` | — | $r = -0.233$ | Top-decile hot streaks drop **−3.40 pts** next game; cold decile rebounds **+2.56 pts** ($n=69{,}980$) |
| **Stage B — 240-Min Allocator** | Minutes (`2026–27`) | **4.965** | `MaxSumErr = 0.00` | **−10.3% MAE** vs. EB baseline (`5.537`); **81.8%** P10–P90 coverage |
| **Stage C — `Tier1_EB_Ridge`** | Points (`2026–27`) | 4.573 | 3.188 CRPS | Linear baseline |
| **Stage C — `Tier2_LightGBM`** | Points (`2026–27`) | 4.501 | 3.205 CRPS | Strong point accuracy + SHAP waterfalls |
| **Stage C — `Tier3_PyTorch_Struct`** | Points (`2026–27`) | 4.522 | **3.172 CRPS** | Beats LightGBM on CRPS & Pinball (`1.408` vs `1.435`) |
| **Stage C — `Tier3+2_Ensemble`** | Points / Assists | **4.484 / 1.321** | **3.165 / 0.892 CRPS** | Best overall accuracy & calibration across both stats |
| **Stage D — Gaussian Copula** | `2026–27` SGP Pairs | — | **0.52194 LogLoss** | Captures negative `Pts–Pts` ($\hat{\rho}=-0.061$) & positive `Pts–Ast` ($\hat{\rho}=+0.036$), beating Independence (`0.52213`) |

---

## Quickstart

```zsh
python3 -m venv .venv
make install-all     # install core + ML (PyTorch, LightGBM, MLflow, SHAP) + app (FastAPI, Streamlit) + dev
make ingest-bulk     # pull 5 seasons (2022-27) of NBA games, player logs, and GravityLeaders (~18s)
make stage-a         # build point-in-time feature store & EB priors
make stage-b         # run constrained 240-min OOF allocator
make stage-c         # train 3-tier MLflow ladder + Optical Gravity ablation
make stage-d         # fit & evaluate lineup-conditioned Copula
make test            # run 25 invariant & integration tests
make app             # launch 3-view interactive Streamlit terminal
make api             # launch FastAPI inference server on :8000
```
