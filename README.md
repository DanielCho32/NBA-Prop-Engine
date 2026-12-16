# Lineup-Aware NBA Player-Prop & Correlated SGP Pricing Engine

An end-to-end quantitative ML pricing engine that models **lineup-aware single-game NBA Points & Assists probability distributions**, **Recency Trap diagnostics**, and **correlated Same-Game Parlay (SGP) pricing** ($\hat{\rho}$ vs. market-implied $\rho^*$).

See [DESIGN.md](./DESIGN.md) for the full locked-in engineering specification, Parquet schemas, mathematical equations, and 4-week roadmap.

## Architecture Overview

1. **Stage A — Point-in-Time Feature Store & Empirical Bayes Shrinkage:** Strictly chronological (`game_date < t`) expanding windows separating fast-stabilizing Role/Volume signals from slow-stabilizing Shot-Making noise + 9 custom basketball factors.
2. **Stage B — Constrained 240-Minute Allocation:** Positional minute-overlap matrix $W$ derived from exact `GameRotation` 10-man stints, enforcing $\sum_{i \in \text{Active}} \hat{M}_i = 240$ regulation team minutes with blowout and foul-trouble variance.
3. **Stage C — 3-Tier MLflow Modeling Ladder (Points + Assists):**
   * Tier 1: Empirical Bayes + Linear RAPM baseline
   * Tier 2: LightGBM Quantile (+ SHAP attribution waterfalls)
   * Tier 3: Differentiable PyTorch Structural Equation (Negative Binomial NLL enforcing possession & usage-softmax conservation)
4. **Stage D — Lineup-Conditioned Copula & 3-View Interactive App:** Gaussian vs. Student-$t$ Copula on out-of-fold PIT residuals, market-implied correlation solver $\rho^*$, served via `FastAPI` + `Streamlit`.

## Quickstart

```zsh
python3 -m venv .venv
make install        # core + dev tools (pydantic, scipy, scikit-learn, pytest, ruff)
make test           # run invariant & unit tests
make lint           # run ruff linter
```
