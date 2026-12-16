"""Proper scoring rules and calibration metrics for discrete NBA prop distributions.

Implements:
- MAE / RMSE
- Pinball Loss (quantile loss across P10, P50, P90)
- Negative Binomial CRPS (exact discrete sum over support 0..K)
- Randomized PIT (Probability Integral Transform) uniformity & ECE for discrete counts
- Compound Negative Binomial sampling propagating Stage B minutes uncertainty (M_hat, sigma_M)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import nbinom


@dataclass(frozen=True)
class DistributionalMetrics:
    model_name: str
    target: str
    split: str
    n_rows: int
    mae: float
    rmse: float
    crps: float
    pinball_p10: float
    pinball_p50: float
    pinball_p90: float
    pinball_mean: float
    p10_p90_coverage: float
    pit_ks_stat: float

    def to_dict(self) -> dict:
        return asdict(self)


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss for quantile q in (0, 1)."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred_q, dtype=np.float64)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def nb_params_from_mean_alpha(
    mu: np.ndarray,
    alpha: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert NB(mean=mu, dispersion=alpha) where Var = mu + alpha * mu^2 to scipy (n, p)."""
    mu_safe = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 150.0)
    alpha_safe = np.broadcast_to(
        np.clip(np.asarray(alpha, dtype=np.float64), 1e-4, 10.0),
        mu_safe.shape,
    )
    r = 1.0 / alpha_safe
    p = r / (r + mu_safe)
    return r, p


def propagate_minutes_variance_to_nb_alpha(
    mu: np.ndarray,
    base_alpha: np.ndarray | float,
    pred_min_mean: np.ndarray,
    pred_min_std: np.ndarray,
) -> np.ndarray:
    """Propagate Stage B minutes uncertainty into effective Negative Binomial dispersion alpha_eff.

    By the Law of Total Variance for Y | M ~ NB(rate * M, alpha_0):
        Var(Y) = E[Var(Y|M)] + Var(E[Y|M])
               = mu + alpha_0 * E[M^2]/E[M]^2 * mu^2 + (sigma_M / M_hat)^2 * mu^2
        => alpha_eff = alpha_0 * (1 + cv_M^2) + cv_M^2
    """
    m_safe = np.clip(np.asarray(pred_min_mean, dtype=np.float64), 1.0, 48.0)
    s_safe = np.clip(np.asarray(pred_min_std, dtype=np.float64), 0.0, 20.0)
    cv_sq = (s_safe / m_safe) ** 2
    a0 = np.clip(np.asarray(base_alpha, dtype=np.float64), 1e-4, 5.0)
    return np.clip(a0 * (1.0 + cv_sq) + cv_sq, 1e-4, 5.0)


def nb_crps(
    y_true: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray | float,
    max_k: int = 80,
) -> float:
    """Exact discrete CRPS for Negative Binomial predictions summed over k = 0..max_k.

    CRPS(F, y) = sum_{k=0}^{max_k} (F(k) - 1{k >= y})^2
    """
    y = np.asarray(y_true, dtype=np.int64)
    r, p = nb_params_from_mean_alpha(mu, alpha)
    ks = np.arange(max_k + 1, dtype=np.int64)[None, :]  # (1, K+1)
    cdf = nbinom.cdf(ks, r[:, None], p[:, None])  # (N, K+1)
    ind = (ks >= y[:, None]).astype(np.float64)
    return float(np.mean(np.sum((cdf - ind) ** 2, axis=1)))


def nb_randomized_pit(
    y_true: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray | float,
    seed: int = 42,
) -> np.ndarray:
    """Compute Czado et al. (2009) randomized PIT for discrete counts in (0, 1).

    For well-calibrated discrete predictions, u ~ Uniform(0, 1). Also used as the
    marginal uniform transform entering Stage D's Gaussian / Student-t Copula!
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    r, p = nb_params_from_mean_alpha(mu, alpha)
    cdf_hi = nbinom.cdf(y, r, p)
    cdf_lo = np.where(y > 0, nbinom.cdf(y - 1, r, p), 0.0)
    u = cdf_lo + rng.uniform(0.0, 1.0, size=len(y)) * (cdf_hi - cdf_lo)
    return np.clip(u, 1e-6, 1.0 - 1e-6)


def ks_uniform_stat(u: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between empirical PIT values u and Uniform(0, 1)."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    n = len(u_sorted)
    if n == 0:
        return 0.0
    ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
    ecdf_lo = np.arange(0, n, dtype=np.float64) / n
    return float(max(np.max(np.abs(ecdf_hi - u_sorted)), np.max(np.abs(u_sorted - ecdf_lo))))


def evaluate_nb_predictions(
    y_true: np.ndarray,
    mu: np.ndarray,
    alpha: np.ndarray | float,
    *,
    model_name: str,
    target: str,
    split: str,
    max_k: int = 80,
) -> DistributionalMetrics:
    """Compute full suite of proper scoring rules for Negative Binomial predictions."""
    y = np.asarray(y_true, dtype=np.float64)
    mu_arr = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 150.0)
    r, p = nb_params_from_mean_alpha(mu_arr, alpha)

    q10 = nbinom.ppf(0.10, r, p)
    q50 = nbinom.ppf(0.50, r, p)
    q90 = nbinom.ppf(0.90, r, p)

    p10_loss = pinball_loss(y, q10, 0.10)
    p50_loss = pinball_loss(y, q50, 0.50)
    p90_loss = pinball_loss(y, q90, 0.90)

    cov = float(np.mean((y >= q10) & (y <= q90)))
    pit = nb_randomized_pit(y.astype(np.int64), mu_arr, alpha)

    return DistributionalMetrics(
        model_name=model_name,
        target=target,
        split=split,
        n_rows=len(y),
        mae=round(float(np.mean(np.abs(y - mu_arr))), 4),
        rmse=round(float(np.sqrt(np.mean((y - mu_arr) ** 2))), 4),
        crps=round(nb_crps(y.astype(np.int64), mu_arr, alpha, max_k=max_k), 4),
        pinball_p10=round(p10_loss, 4),
        pinball_p50=round(p50_loss, 4),
        pinball_p90=round(p90_loss, 4),
        pinball_mean=round((p10_loss + p50_loss + p90_loss) / 3.0, 4),
        p10_p90_coverage=round(cov, 4),
        pit_ks_stat=round(ks_uniform_stat(pit), 4),
    )
