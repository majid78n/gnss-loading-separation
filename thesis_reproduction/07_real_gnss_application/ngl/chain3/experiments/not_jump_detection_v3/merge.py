r"""
Cross-iteration candidate de-duplication ("do not double-count jumps").
"""
from __future__ import annotations

import numpy as np


def merge_new_into_existing(existing_indices: list[int], new_raw_indices: list[int],
                             date: np.ndarray, tolerance_days: int) -> tuple[list[int], list[int]]:
    """Merge `new_raw_indices` (a fresh NOT detection list) into
    `existing_indices`. Any new index within `tolerance_days` of an
    existing one is treated as the SAME event and dropped (the existing
    index is kept as canonical). Genuinely new indices (not close to
    anything already present, and not close to each other -- also
    de-duplicated among themselves) are returned separately.

    Returns (merged_all_sorted, genuinely_new_sorted).
    """
    existing_dates = [np.datetime64(date[i]).astype("datetime64[D]") for i in existing_indices]
    genuinely_new: list[int] = []
    kept_dates = list(existing_dates)

    for idx in sorted(new_raw_indices):
        d = np.datetime64(date[idx]).astype("datetime64[D]")
        close = any(abs((d - kd) / np.timedelta64(1, "D")) < tolerance_days for kd in kept_dates)
        if not close:
            genuinely_new.append(idx)
            kept_dates.append(d)

    merged_all = sorted(set(existing_indices) | set(genuinely_new))
    return merged_all, sorted(genuinely_new)
