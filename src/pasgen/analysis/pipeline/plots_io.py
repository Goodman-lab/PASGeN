"""Data loading utilities for plot generation."""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
import pandas as pd

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_common import filter_by_phase

__all__ = [
    '_agg_func',
    '_apply_fold_filter',
    '_bootstrap_dist',
    '_ensure_single_value',
    '_filter_like_for_like',
    '_point_and_ci',
    '_read_csv_maybe',
    '_try_load_with_suffix',
    'load_lift',
    'load_ranks',
    'load_raw_means',
    'load_summary',
    'load_summary_k',
    'load_summary_k_all',
]


def _read_csv_maybe(path: str, **kw) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, **kw)
    except Exception:
        return pd.read_csv(path, engine='python', **{k: v for k, v in kw.items() if k != 'engine'})


def _apply_fold_filter(df: pd.DataFrame | None, *, keep_all: bool = False) -> pd.DataFrame | None:
    if df is None:
        return df
    if cfg.FOLD_FILTER is None:
        if keep_all:
            return df.copy()
        if cfg.FOLD_COLUMN in df.columns and 'true_id' not in df.columns:
            df = df[df[cfg.FOLD_COLUMN].isna()].copy()
        return df
    if cfg.FOLD_COLUMN not in df.columns:
        print(
            f"[warn] fold column '{cfg.FOLD_COLUMN}' not found when applying fold filter; returning unfiltered results."
        )
        return df
    filtered = df[df[cfg.FOLD_COLUMN] == cfg.FOLD_FILTER].copy()
    if filtered.empty:
        print(
            f"[warn] No rows remain after applying fold filter {cfg.FOLD_FILTER} on column '{cfg.FOLD_COLUMN}'."
        )
    return filtered


def _try_load_with_suffix(
    results_dir: str,
    base: str,
    suffix: str,
    *,
    keep_all: bool = False,
    allow_fallback: bool = True,
) -> pd.DataFrame | None:
    with_suf = os.path.join(results_dir, f"{base}{suffix}.csv")
    no_suf = os.path.join(results_dir, f"{base}.csv")
    df = _read_csv_maybe(with_suf)
    if df is not None:
        return _apply_fold_filter(df, keep_all=keep_all)
    if not allow_fallback:
        return None
    df = _read_csv_maybe(no_suf)
    if df is None:
        return None
    if suffix:
        print(f"[warn] Using unfiltered {base}.csv (filtered {base}{suffix}.csv not found).")
    return _apply_fold_filter(df, keep_all=keep_all)


def load_summary(results_dir: str, suffix: str) -> pd.DataFrame | None:
    return _try_load_with_suffix(results_dir, 'summary_accuracy', suffix)


def load_summary_k(results_dir: str, suffix: str) -> pd.DataFrame | None:
    return _try_load_with_suffix(results_dir, 'summary_accuracy_k', suffix)


def load_summary_k_all(results_dir: str, suffix: str) -> pd.DataFrame | None:
    return _try_load_with_suffix(results_dir, 'summary_accuracy_k', suffix, keep_all=True)


def load_raw_means(results_dir: str, suffix: str) -> pd.DataFrame | None:
    return _try_load_with_suffix(results_dir, 'raw_mean_metrics', suffix)


def load_lift(results_dir: str, suffix: str) -> pd.DataFrame | None:
    return _try_load_with_suffix(results_dir, 'pretrain_lift', suffix)


def load_ranks(
    results_dir: str,
    suffix: str,
    *,
    phase: str | None = None,
    allow_suffix_fallback: bool = True,
) -> pd.DataFrame | None:
    df = _try_load_with_suffix(
        results_dir,
        'true_ranks',
        suffix,
        allow_fallback=allow_suffix_fallback,
    )
    if df is None or df.empty:
        return df
    if phase:
        df = filter_by_phase(df, phase)
    return df


def _filter_like_for_like(
    df: pd.DataFrame,
    metric: str,
    window: str | None,
    pred_range: str | None,
    setup: str | None,
    phase: str | None = None,
) -> pd.DataFrame:
    if 'metric' in df.columns:
        df = df[df['metric'] == metric]
    if window is not None:
        if 'wavenumber_range' not in df.columns:
            raise ValueError("wavenumber_range missing; --window supplied.")
        df = df[df['wavenumber_range'] == window]
    if pred_range is not None and 'pred_range' in df.columns:
        df = df[df['pred_range'] == pred_range]
    if setup and setup != 'any' and 'setup' in df.columns:
        df = df[df['setup'] == setup]
    if 'phase' in df.columns:
        if phase:
            df = df[df['phase'] == phase]
        else:
            df_all = df
            df = df[df['phase'].isna()]
            if df.empty and not df_all.empty:
                df = df_all
    return df


def _ensure_single_value(df: pd.DataFrame, col: str, label: str):
    if col in df.columns:
        vals = df[col].dropna().unique().tolist()
        if len(vals) > 1:
            raise ValueError(
                f"Multiple {label} in selection: {vals}. Pass --{'window' if col=='wavenumber_range' else col}."
            )


def _agg_func(name: str) -> Callable[[np.ndarray], float]:
    name = name.lower()
    if name == 'mean':
        return np.nanmean
    if name == 'median':
        return np.nanmedian
    if name == 'min':
        return np.nanmin
    if name == 'max':
        return np.nanmax
    if name == 'first':
        return lambda x: x[0] if len(x) else np.nan
    raise ValueError(f"Unknown aggregate: {name}")


def _bootstrap_dist(values: np.ndarray, agg: str, iters: int, seed: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.repeat(values, iters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    samp = values[idx]
    agg = agg.lower()
    if agg == 'mean':
        return np.nanmean(samp, axis=1)
    if agg == 'median':
        return np.nanmedian(samp, axis=1)
    if agg == 'min':
        return np.nanmin(samp, axis=1)
    if agg == 'max':
        return np.nanmax(samp, axis=1)
    return np.nanmean(samp, axis=1)


def _point_and_ci(values: np.ndarray, agg: str, ci: float, iters: int, seed: int):
    aggfn = _agg_func(agg)
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    point = float(aggfn(values)) if values.size else float('nan')
    dist = _bootstrap_dist(values, agg, iters, seed)
    if dist.size == 0:
        return point, (np.nan, np.nan)
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(dist, [alpha, 100.0 - alpha])
    return point, (float(lo), float(hi))
