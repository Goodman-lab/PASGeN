"""Heatmap plots for aggregated plot outputs."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_common import (
    _add_panel_labels,
    _annotate_heatmap_values,
    _display_model_name_heatmap,
    _label_for_metric,
    _resolve_models_for_plot,
    pretty_window,
    savefig,
)
from pasgen.analysis.pipeline.plots_io import load_raw_means, load_summary


def plot_models_windows_heatmap(
    results_dir: str,
    plots_dir: str,
    metric: str,
    pred_range: str | None,
    setup: str | None,
    suffix: str,
    *,
    windows: str | None = None,
    cmap_name: str = 'Reds',
    phase: str | None = None,
    models_requested: list[str] | None = None,
):
    """Heat map with two panels: mean metric and top-1 accuracy."""
    if phase:
        raw_phase = load_raw_means(results_dir, suffix)
        sum_phase = load_summary(results_dir, suffix)
        if (
            raw_phase is not None
            and not raw_phase.empty
            and 'phase' in raw_phase.columns
            and sum_phase is not None
            and not sum_phase.empty
            and 'phase' in sum_phase.columns
        ):
            raw_phase = raw_phase.copy()
            sum_phase = sum_phase.copy()
            raw_phase = raw_phase.dropna(subset=['phase'])
            sum_phase = sum_phase.dropna(subset=['phase'])
            raw_phase = raw_phase[raw_phase['phase'] == phase]
            sum_phase = sum_phase[sum_phase['phase'] == phase]
            if raw_phase.empty or sum_phase.empty:
                print(f"[warn] Heatmap phase filter '{phase}' produced no rows.")
                return
            phase_tag = f"_{phase}"
        else:
            print('[warn] Heatmap: phase filter requested but no phase column found. Skipping.')
            return
    else:
        raw_phase = load_raw_means(results_dir, suffix)
        sum_phase = load_summary(results_dir, suffix)
        phase_tag = ''

    if raw_phase is None or sum_phase is None or raw_phase.empty or sum_phase.empty:
        print("[warn] Missing CSVs for heatmap (raw_mean_metrics or summary_accuracy). Skipping.")
        return

    raw = raw_phase.copy()
    summ = sum_phase.copy()

    if setup and setup != 'any':
        if 'setup' in raw.columns:
            raw = raw[raw['setup'] == setup]
        if 'setup' in summ.columns:
            summ = summ[summ['setup'] == setup]
    if pred_range is not None:
        if 'pred_range' in raw.columns:
            raw = raw[raw['pred_range'] == pred_range]
        if 'pred_range' in summ.columns:
            summ = summ[summ['pred_range'] == pred_range]

    if 'metric' in raw.columns:
        raw = raw[raw['metric'] == metric]
    if 'metric' in summ.columns:
        summ = summ[summ['metric'] == metric]

    if windows is not None:
        windows_list = [w.strip() for w in windows.split(',') if w.strip()]
    elif 'wavenumber_range' in raw.columns:
        windows_list = sorted(raw['wavenumber_range'].dropna().unique())
    else:
        windows_list = []
    if windows_list:
        raw = raw[raw['wavenumber_range'].isin(windows_list)]
        summ = summ[summ['wavenumber_range'].isin(windows_list)]

    if raw.empty or summ.empty:
        print('[warn] Heatmap: no rows after filtering.')
        return

    raw_dedup = raw.drop_duplicates(subset=['model', 'wavenumber_range'])
    sum_dedup = summ.drop_duplicates(subset=['model', 'wavenumber_range'])
    raw_dedup = raw_dedup[~raw_dedup['model'].isin(cfg.SKIP_MODELS)]
    sum_dedup = sum_dedup[~sum_dedup['model'].isin(cfg.SKIP_MODELS)]
    if raw_dedup.empty or sum_dedup.empty:
        print('[warn] Heatmap: no data after removing skipped models.')
        return

    win_list = (
        windows_list
        if windows_list
        else sorted(set(raw_dedup['wavenumber_range']).union(sum_dedup['wavenumber_range']))
    )

    raw_piv = (
        raw_dedup.pivot(index='model', columns='wavenumber_range', values='mean_metric')
        .reindex(columns=win_list)
    )
    acc_piv = (
        sum_dedup.pivot(index='model', columns='wavenumber_range', values='accuracy')
        .reindex(columns=win_list)
    )

    models_present = sorted(set(raw_piv.index).union(set(acc_piv.index)))
    if not models_present:
        print('[warn] Heatmap: no models present after filtering.')
        return
    model_order = _resolve_models_for_plot(
        models_present, models_requested, cfg.HEATMAP_MODEL_ORDER, context='heatmap'
    )
    if not model_order:
        print('[warn] Heatmap: no models available after applying selection.')
        return
    raw_piv = raw_piv.reindex(model_order)
    acc_piv = acc_piv.reindex(model_order)

    xlabels = [pretty_window(w) for w in win_list]
    ylabels = [_display_model_name_heatmap(m) for m in model_order]

    cmap = matplotlib.cm.get_cmap(cmap_name).copy()
    cmap.set_bad('#eeeeee')

    ttlA, cbarA, ttlB, cbarB = _label_for_metric(metric)
    ttlB = 'Top-1 Accuracy'

    n_models = len(model_order)
    fig_height = max(3.6, 0.45 * n_models + 1.2)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, fig_height), constrained_layout=True, sharey=True)
    raw_arr = np.asarray(raw_piv.values, dtype=float)
    acc_arr = np.asarray(acc_piv.values, dtype=float)
    raw_ma = np.ma.masked_invalid(raw_arr)
    acc_ma = np.ma.masked_invalid(acc_arr)

    im1 = axes[0].imshow(raw_ma, aspect='auto', cmap=cmap, interpolation='nearest')
    axes[0].set_xticks(np.arange(len(xlabels)))
    axes[0].set_xticklabels(xlabels, rotation=30, ha='right')
    axes[0].set_yticks(np.arange(len(ylabels)))
    axes[0].set_yticklabels(ylabels)
    axes[0].set_title(ttlA)
    axes[0].set_xlabel('Evaluation range / cm$^{-1}$')
    cbar1 = fig.colorbar(im1, ax=axes[0])
    cbar1.set_label(cbarA)
    _annotate_heatmap_values(axes[0], raw_ma, fmt='{:.2f}', image=im1)

    im2 = axes[1].imshow(acc_ma, aspect='auto', cmap=cmap, interpolation='nearest')
    axes[1].set_xticks(np.arange(len(xlabels)))
    axes[1].set_xticklabels(xlabels, rotation=30, ha='right')
    axes[1].set_yticks(np.arange(len(ylabels)))
    axes[1].tick_params(axis='y', labelleft=False)
    axes[1].set_title(ttlB)
    axes[1].set_xlabel('Evaluation range / cm$^{-1}$')
    cbar2 = fig.colorbar(im2, ax=axes[1])
    cbar2.set_label(cbarB)
    _annotate_heatmap_values(axes[1], acc_ma, fmt='{:.2f}', image=im2)
    _add_panel_labels(fig, axes)

    stem = f"heat_map_{metric}{phase_tag}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)


def plot_models_phase_heatmap(
    results_dir: str,
    plots_dir: str,
    metric: str,
    pred_range: str | None,
    setup: str | None,
    suffix: str,
    *,
    cmap_name: str = 'Reds',
    models_requested: list[str] | None = None,
    window: str | None = '500_3500',
) -> None:
    """Render heatmaps with phases (columns) vs models (rows)."""

    raw_df = load_raw_means(results_dir, suffix)
    sum_df = load_summary(results_dir, suffix)
    if raw_df is None or sum_df is None or raw_df.empty or sum_df.empty:
        print('[warn] Missing CSVs for phase heatmap (raw_mean_metrics or summary_accuracy). Skipping.')
        return

    raw = raw_df.copy()
    summ = sum_df.copy()

    if setup and setup != 'any':
        if 'setup' in raw.columns:
            raw = raw[raw['setup'] == setup]
        if 'setup' in summ.columns:
            summ = summ[summ['setup'] == setup]
    if pred_range is not None:
        if 'pred_range' in raw.columns:
            raw = raw[raw['pred_range'] == pred_range]
        if 'pred_range' in summ.columns:
            summ = summ[summ['pred_range'] == pred_range]

    if 'phase' not in raw.columns or 'phase' not in summ.columns:
        print('[warn] Phase heatmap requested but no phase column present in aggregates. Skipping.')
        return

    raw = raw.dropna(subset=['phase']).copy()
    summ = summ.dropna(subset=['phase']).copy()
    if raw.empty or summ.empty:
        print('[warn] Phase heatmap: no non-null phases in aggregates.')
        return

    if 'metric' in raw.columns:
        raw = raw[raw['metric'] == metric]
    if 'metric' in summ.columns:
        summ = summ[summ['metric'] == metric]
    if window is not None:
        if 'wavenumber_range' in raw.columns:
            raw = raw[raw['wavenumber_range'] == window]
        if 'wavenumber_range' in summ.columns:
            summ = summ[summ['wavenumber_range'] == window]
    if raw.empty or summ.empty:
        print('[warn] Phase heatmap: no rows after filtering by metric.')
        return

    raw_dedup = raw.groupby(['model', 'phase'], as_index=False)['mean_metric'].mean()
    sum_dedup = summ.groupby(['model', 'phase'], as_index=False)['accuracy'].mean()
    raw_dedup = raw_dedup[~raw_dedup['model'].isin(cfg.SKIP_MODELS)]
    sum_dedup = sum_dedup[~sum_dedup['model'].isin(cfg.SKIP_MODELS)]
    if raw_dedup.empty or sum_dedup.empty:
        print('[warn] Phase heatmap: no data after removing skipped models.')
        return

    phases_present = sorted(set(raw_dedup['phase']).union(sum_dedup['phase']))
    if not phases_present:
        print('[warn] Phase heatmap: no phase labels available.')
        return

    ordered_phases = [p for p in cfg.PHASE_ORDER if p in phases_present]
    tail = [p for p in phases_present if p not in ordered_phases]
    phase_list = ordered_phases + sorted(tail)

    raw_piv = (
        raw_dedup.pivot(index='model', columns='phase', values='mean_metric')
        .reindex(columns=phase_list)
    )
    acc_piv = (
        sum_dedup.pivot(index='model', columns='phase', values='accuracy')
        .reindex(columns=phase_list)
    )

    models_present = sorted(set(raw_piv.index).union(set(acc_piv.index)))
    if not models_present:
        print('[warn] Phase heatmap: no models present after pivot.')
        return

    model_order = _resolve_models_for_plot(
        models_present,
        models_requested,
        cfg.HEATMAP_MODEL_ORDER,
        context='heatmap (phase-by-phase)',
    )
    if not model_order:
        print('[warn] Phase heatmap: no models available after applying selection.')
        return

    raw_piv = raw_piv.reindex(model_order)
    acc_piv = acc_piv.reindex(model_order)

    xlabels = [phase.capitalize() for phase in phase_list]
    ylabels = [_display_model_name_heatmap(m) for m in model_order]

    cmap = matplotlib.cm.get_cmap(cmap_name).copy()
    cmap.set_bad('#eeeeee')
    ttlA, cbarA, ttlB, cbarB = _label_for_metric(metric)
    ttlB = 'Top-1 Accuracy'

    n_models = len(model_order)
    fig_height = max(3.6, 0.45 * n_models + 1.2)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, fig_height), sharey=True)
    fig.subplots_adjust(left=0.26, right=0.97, bottom=0.18, top=0.9, wspace=0.35)
    raw_ma = np.ma.masked_invalid(np.asarray(raw_piv.values, dtype=float))
    acc_ma = np.ma.masked_invalid(np.asarray(acc_piv.values, dtype=float))

    im1 = axes[0].imshow(raw_ma, aspect='auto', cmap=cmap, interpolation='nearest')
    axes[0].set_xticks(np.arange(len(xlabels)))
    axes[0].set_xticklabels(xlabels, rotation=20, ha='right')
    axes[0].set_yticks(np.arange(len(ylabels)))
    axes[0].set_yticklabels(ylabels)
    axes[0].set_title(ttlA)
    axes[0].set_xlabel('Experimental phase')
    cbar1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.set_label(cbarA)
    _annotate_heatmap_values(axes[0], raw_ma, fmt='{:.2f}', image=im1)

    im2 = axes[1].imshow(acc_ma, aspect='auto', cmap=cmap, interpolation='nearest')
    axes[1].set_xticks(np.arange(len(xlabels)))
    axes[1].set_xticklabels(xlabels, rotation=20, ha='right')
    axes[1].set_yticks(np.arange(len(ylabels)))
    axes[1].tick_params(axis='y', labelleft=False)
    axes[1].set_title(ttlB)
    axes[1].set_xlabel('Experimental phase')
    cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label(cbarB)
    _annotate_heatmap_values(axes[1], acc_ma, fmt='{:.2f}', image=im2)
    _add_panel_labels(fig, axes)

    stem = f"heat_map_{metric}_by_phase"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"

    savefig(fig, plots_dir, stem)
