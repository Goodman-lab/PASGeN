"""Win-rate matrix plot helpers."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from pasgen.analysis.pipeline.plots_common import (
    _display_model_name,
    pretty_window,
    savefig,
    _resolve_models_for_plot,
)
from pasgen.analysis.pipeline.plots_io import _agg_func, _filter_like_for_like, load_ranks


def plot_winrate_matrix(
    results_dir: str,
    plots_dir: str,
    metric: str,
    window: str | None,
    pred_range: str | None,
    setup: str | None,
    suffix: str,
    models_requested: list[str],
    rank_aggregate: str,
    *,
    phase: str | None = None,
):
    r = load_ranks(results_dir, suffix, phase=phase)
    if r is None or r.empty:
        print('No true_ranks CSV for winrate.')
        return
    r = _filter_like_for_like(r, metric, window, pred_range, setup, phase=phase)
    if r.empty:
        print('Winrate: no rows after filtering.')
        return
    window_val = r['wavenumber_range'].iloc[0] if 'wavenumber_range' in r.columns else (window or '')
    aggfn = _agg_func(rank_aggregate)
    s = r.groupby(['true_id', 'model'], as_index=False)['true_rank'].agg(aggfn)
    piv = s.pivot(index='true_id', columns='model', values='true_rank')
    models_available = list(piv.columns)
    models_in = _resolve_models_for_plot(models_available, models_requested, context='winrate', preferred_order=None)
    if not models_in:
        print('Winrate: no models available after applying selection.')
        return
    mat = np.zeros((len(models_in), len(models_in)), dtype=float)
    for i, a in enumerate(models_in):
        for j, b in enumerate(models_in):
            if i == j:
                mat[i, j] = 0.5
                continue
            col = piv[[a, b]].dropna()
            mat[i, j] = float((col[a] < col[b]).mean()) if not col.empty else np.nan

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    im = ax.imshow(mat, aspect='equal', vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(models_in)))
    ax.set_xticklabels([_display_model_name(m) for m in models_in], rotation=30, ha='right')
    ax.set_yticks(np.arange(len(models_in)))
    ax.set_yticklabels([_display_model_name(m) for m in models_in])
    ax.set_title(f"Win-rate matrix (P[A rank < B rank]) — {pretty_window(window_val)} cm$^{{-1}}$ ({metric})")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label('Win rate')
    for i in range(len(models_in)):
        for j in range(len(models_in)):
            val = mat[i, j]
            if not (isinstance(val, float) and math.isnan(val)):
                ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=9)
    stem = f"winrate_matrix_{metric}_{window_val}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)
