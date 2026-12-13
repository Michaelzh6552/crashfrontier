"""Quote restrictions shared by the LP and both physical models."""

from __future__ import annotations

import numpy as np
import pandas as pd

_CAP_STRIKE_ATOL = 5e-12
_ZERO_CALL_ATOL = 1e-10


class SupportCapConflict(ValueError):
    """A normalized quote excludes the only possible call price at the cap."""


def filter_capped_quotes(
    panel: pd.DataFrame, cap: float | None, threshold: float
) -> pd.DataFrame:
    """Remove redundant quotes only after checking both ends of each interval."""
    if cap is None:
        return panel
    if not np.isfinite(cap) or cap <= max(1.0, threshold):
        raise ValueError("support_cap must be finite and exceed max(1, K)")
    outside = panel["x"].ge(cap - _CAP_STRIKE_ATOL)
    # Put-call parity can turn a positive put ask into a negative call ask.
    if (panel.loc[outside, "norm_l"] > _ZERO_CALL_ATOL).any():
        raise SupportCapConflict("positive call bid is incompatible with support cap")
    if (panel.loc[outside, "norm_u"] < -_ZERO_CALL_ATOL).any():
        raise SupportCapConflict("negative call ask is incompatible with support cap")
    remaining = panel.loc[~outside].reset_index(drop=True)
    if remaining["x"].nunique() < 2:
        raise ValueError("support cap leaves fewer than two strikes")
    return remaining
