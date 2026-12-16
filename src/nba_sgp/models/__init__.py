"""Stage C: 3-tier MLflow modeling ladder (EB+RAPM, LightGBM Quantile, PyTorch Structural)."""

from __future__ import annotations

import numpy as np


def constrained_usage_share(usage_logits: np.ndarray, active_mask: np.ndarray | None = None) -> np.ndarray:
    """Softmax usage share enforcing the 'One Basketball' conservation law (sum = 1)."""
    logits = np.asarray(usage_logits, dtype=np.float64)
    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool)
        if not np.any(mask):
            raise ValueError("At least one active player is required.")
        masked = np.where(mask, logits, -np.inf)
    else:
        masked = logits

    shifted = masked - np.max(masked)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)
