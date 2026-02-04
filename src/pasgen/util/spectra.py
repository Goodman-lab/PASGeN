"""Shared spectral utilities."""
from __future__ import annotations

import numpy as np


def normalize_pracht(x, y, mask):
    """
    L2 (Pracht) normalization of a spectrum using the explicit grid `x`.

    Parameters
    ----------
    x : array-like, shape (k,)
        Grid (e.g., wavenumbers). Can be unsorted and non-uniform.
    y : array-like, shape (k,)
        Intensities at the k grid points.
    mask : boolean array-like, shape (k,)
        Region over which to compute/apply the normalization.

    Returns
    -------
    y_norm : np.ndarray, shape (k,)
        Normalized spectrum where the masked region satisfies:
        sqrt( ∫_mask y_norm(x)^2 dx ) == 1,
        unless the norm is zero/NaN (then the input is returned unchanged).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    if x.shape != y.shape or y.shape != mask.shape:
        raise ValueError("x, y, and mask must have the same shape")

    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    ms = mask[order]

    idx_true = np.flatnonzero(ms)
    if idx_true.size < 2:
        return y.copy()

    splits = np.where(np.diff(idx_true) > 1)[0] + 1
    runs = np.split(idx_true, splits)

    denom_sq = 0.0
    for run in runs:
        if run.size >= 2:
            denom_sq += np.trapz((ys[run] ** 2), xs[run])

    if not np.isfinite(denom_sq) or denom_sq <= 0.0:
        return y.copy()

    denom = np.sqrt(denom_sq)

    y_norm = y.copy()
    y_norm[mask] = y_norm[mask] / denom
    return y_norm
