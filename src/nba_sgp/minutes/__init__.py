"""Stage B: Constrained 240-minute team allocation and positional overlap matrix W."""

from __future__ import annotations

import numpy as np


def enforce_240_minute_conservation(
    raw_minutes: np.ndarray,
    active_mask: np.ndarray | None = None,
    target_total: float = 240.0,
) -> np.ndarray:
    """Project positive active-player minute predictions onto the exact 240-minute simplex.

    Args:
        raw_minutes: Non-negative predicted minutes per player on the roster.
        active_mask: Optional boolean mask of active (non-inactive) players.
        target_total: Regulation team-minute total (240.0; higher for OT adjustments).

    Returns:
        Conserved minute predictions summing exactly to target_total across active players.
    """
    mins = np.asarray(raw_minutes, dtype=np.float64).copy()
    if np.any(mins < 0):
        raise ValueError("Predicted minutes must be non-negative.")

    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool)
        if mask.shape != mins.shape:
            raise ValueError("active_mask must match raw_minutes shape.")
        mins = np.where(mask, mins, 0.0)

    total = float(mins.sum())
    if total <= 0.0:
        raise ValueError("Sum of active player minutes must be strictly positive.")

    return mins * (target_total / total)
