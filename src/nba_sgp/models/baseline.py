"""Stage C Tier 1: Empirical Bayes + Linear RAPM-style rate baseline (Points & Assists).

Per DESIGN.md zero-leakage protocol:
- Per-minute rate equations are trained on actual historical minutes (learning true on-court rates).
- All end-to-end evaluation & inference uses strictly Stage B OOF predicted minutes
  (pred_min_mean, pred_min_std), propagating minutes variance into NB dispersion alpha_eff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from nba_sgp.evaluation.metrics import propagate_minutes_variance_to_nb_alpha

PTS_RATE_FEATURES = (
    "eb_pts_36",
    "eb_fga_36",
    "eb_fg3a_36",
    "eb_fta_36",
    "eb_ts_pct",
    "spacing_gravity_proxy",
    "teammate_gravity_weighted",
    "self_creation_idx",
    "opp_rim_deterrence",
    "shooting_luck_l5",
    "is_home",
    "is_b2b",
    "is_altitude",
)

AST_RATE_FEATURES = (
    "eb_ast_36",
    "playmaking_load",
    "teammate_cs_efg",
    "teammate_gravity_weighted",
    "self_creation_idx",
    "eb_fga_36",
    "opp_rim_deterrence",
    "is_home",
    "is_b2b",
    "is_altitude",
)


def fit_nb_dispersion_mle(y_true: np.ndarray, mu_pred: np.ndarray) -> float:
    """Maximum-likelihood estimate of scalar Negative Binomial dispersion alpha > 0."""
    y = np.asarray(y_true, dtype=np.float64)
    mu = np.clip(np.asarray(mu_pred, dtype=np.float64), 1e-3, 150.0)

    def nll(log_alpha: float) -> float:
        alpha = float(np.exp(log_alpha))
        r = 1.0 / alpha
        ll = (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
        return float(-np.mean(ll))

    res = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(2.0)), method="bounded")
    return float(np.exp(res.x))


class Tier1RateBaseline:
    """Ridge per-minute rate model + Negative Binomial dispersion for Points or Assists."""

    def __init__(self, target: str = "actual_pts", alpha_ridge: float = 100.0) -> None:
        if target not in ("actual_pts", "actual_ast"):
            raise ValueError("target must be 'actual_pts' or 'actual_ast'")
        self.target = target
        self.feature_cols = list(PTS_RATE_FEATURES if target == "actual_pts" else AST_RATE_FEATURES)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha_ridge)
        self.base_alpha: float = 0.08

    def fit(self, train_df: pd.DataFrame) -> Tier1RateBaseline:
        # Train per-minute rate on actual minutes (only meaningful minute rows >= 5 min)
        valid = train_df[train_df["actual_min"] >= 5.0].copy()
        X = self.scaler.fit_transform(valid[self.feature_cols].fillna(0.0).astype(float).to_numpy())
        rate_per_min = valid[self.target].astype(float).to_numpy() / valid["actual_min"].astype(float).to_numpy()
        weights = valid["actual_min"].astype(float).to_numpy()
        self.model.fit(X, rate_per_min, sample_weight=weights)

        # Fit base NB dispersion on conditional-on-actual-minutes predictions
        rate_hat = np.clip(self.model.predict(X), 0.005, 2.0)
        mu_cond = rate_hat * valid["actual_min"].astype(float).to_numpy()
        self.base_alpha = fit_nb_dispersion_mle(valid[self.target].to_numpy(), mu_cond)
        return self

    def predict_nb(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict game-level NB (mu, alpha_eff) strictly using Stage B OOF predicted minutes."""
        X = self.scaler.transform(df[self.feature_cols].fillna(0.0).astype(float).to_numpy())
        rate_hat = np.clip(self.model.predict(X), 0.005, 2.0)
        pred_min = df["pred_min_mean"].astype(float).to_numpy()
        pred_std = df["pred_min_std"].astype(float).to_numpy()

        mu = np.clip(rate_hat * pred_min, 0.05, 100.0)
        alpha_eff = propagate_minutes_variance_to_nb_alpha(
            mu=mu,
            base_alpha=self.base_alpha,
            pred_min_mean=pred_min,
            pred_min_std=pred_std,
        )
        return mu, alpha_eff
