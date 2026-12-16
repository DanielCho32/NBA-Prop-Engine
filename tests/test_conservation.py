"""Conservation invariants: 240-minute team simplex & softmax usage share = 1."""

from __future__ import annotations

import numpy as np
import pytest

from nba_sgp.minutes import enforce_240_minute_conservation
from nba_sgp.models import constrained_usage_share


def test_240_minute_conservation_active_players() -> None:
    raw = np.array([36.0, 34.0, 32.0, 28.0, 26.0, 20.0, 18.0, 14.0, 12.0, 0.0])
    active = np.array([True, True, True, True, True, True, True, True, True, False])
    conserved = enforce_240_minute_conservation(raw, active_mask=active)

    assert np.isclose(conserved.sum(), 240.0, atol=1e-9)
    assert conserved[-1] == 0.0
    assert np.all(conserved >= 0.0)


def test_240_minute_conservation_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        enforce_240_minute_conservation(np.array([30.0, -5.0, 20.0]))


def test_usage_share_sums_to_one_with_inactive_mask() -> None:
    logits = np.array([2.1, 1.5, 0.8, 0.3, -0.2, 3.0])
    active = np.array([True, True, True, True, True, False])
    shares = constrained_usage_share(logits, active_mask=active)

    assert np.isclose(shares.sum(), 1.0, atol=1e-12)
    assert shares[-1] == 0.0
    assert np.all(shares[:-1] > 0.0)
