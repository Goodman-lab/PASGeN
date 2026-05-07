"""Bar-style plots for aggregated plot outputs."""
from __future__ import annotations

import csv as _csv
import os
import textwrap
from dataclasses import dataclass
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_common import (
    _display_model_name,
    build_suffix,
    pretty_window,
    savefig,
    _resolve_models_for_plot,
)
from pasgen.analysis.pipeline.plots_io import (
    _agg_func,
    _ensure_single_value,
    _filter_like_for_like,
    _point_and_ci,
    load_lift,
    load_ranks,
    load_raw_means,
    load_summary,
)


def plot_top1_by_model(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    suffix,
    *,
    phase: str | None = None,
    models_requested: list[str] | None = None,
):
    if phase:
        ranks = load_ranks(results_dir, suffix, phase=phase)
        if ranks is None or ranks.empty:
            print('Top1: no true_ranks rows after applying phase filter.')
            return
        ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
        if ranks.empty:
            print('Top1: no rows after filtering for phase subset.')
            return
        ranks = ranks.copy()
        ranks['top1'] = (pd.to_numeric(ranks['true_rank'], errors='coerce') <= 1).astype(float)
        sub = ranks.groupby('model', as_index=False)['top1'].mean()
        acc = sub.set_index('model')['top1']
        available = list(acc.index)
        models = _resolve_models_for_plot(
            available, models_requested, cfg.MODEL_ORDER, context='top1 (phase)'
        )
        if not models:
            print('Top1: no models available after applying selection.')
            return
        acc = acc.reindex(models)
        wlabel = ranks.get('wavenumber_range', pd.Series([window or ''])).iloc[0]
    else:
        df = load_summary(results_dir, suffix)
        if df is None or df.empty:
            print('No summary_accuracy CSV found.')
            return
        df = _filter_like_for_like(df, metric, window, pred_range, setup)
        if df.empty:
            print('No rows after filtering for top1.')
            return
        _ensure_single_value(df, 'wavenumber_range', 'wavenumber_range')
        if 'pred_range' in df.columns:
            _ensure_single_value(df, 'pred_range', 'pred_range')
        if setup != 'any' and 'setup' in df.columns:
            _ensure_single_value(df, 'setup', 'setup')

        aggfn = _agg_func(aggregate)
        sub = df.groupby('model', as_index=False)['accuracy'].agg(aggfn)

        available = list(sub['model'].unique())
        models = _resolve_models_for_plot(
            available, models_requested, cfg.MODEL_ORDER, context='top1'
        )
        if not models:
            print('Top1: no models available after applying selection.')
            return
        acc = sub.set_index('model').reindex(models)['accuracy']
        wlabel = (
            df['wavenumber_range'].iloc[0]
            if 'wavenumber_range' in df.columns
            else (window or '')
        )

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(models))
    ax.bar(x, acc.values)
    models_disp = [_display_model_name(m) for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(models_disp, rotation=20, ha='right')
    ax.set_ylabel('Top-1 Accuracy')
    ax.set_ylim(0, 1)
    ax.set_title(f"Top-1 by Model — {pretty_window(wlabel)} cm$^{{-1}}$ ({metric})")
    for xi, v in zip(x, acc.values):
        if pd.notnull(v):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha='center', va='bottom', fontsize=10)
    stem = f"bars_top1_{metric}_{wlabel}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)


def plot_mean_metric_by_model(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    suffix,
    *,
    models_requested: list[str] | None = None,
):
    df = load_raw_means(results_dir, suffix)
    if df is None or df.empty:
        print('No raw_mean_metrics CSV found.')
        return
    df = _filter_like_for_like(df, metric, window, pred_range, setup)
    if df.empty:
        print('No rows after filtering for mean.')
        return
    _ensure_single_value(df, 'wavenumber_range', 'wavenumber_range')
    if 'pred_range' in df.columns:
        _ensure_single_value(df, 'pred_range', 'pred_range')
    if setup != 'any' and 'setup' in df.columns:
        _ensure_single_value(df, 'setup', 'setup')

    aggfn = _agg_func(aggregate)
    sub = df.groupby('model', as_index=False)['mean_metric'].agg(aggfn)

    available = list(sub['model'].unique())
    models = _resolve_models_for_plot(
        available, models_requested, cfg.MODEL_ORDER, context='mean metric'
    )
    if not models:
        print('Mean metric: no models available after applying selection.')
        return
    vals = sub.set_index('model').reindex(models)['mean_metric']
    wlabel = (
        df['wavenumber_range'].iloc[0]
        if 'wavenumber_range' in df.columns
        else (window or '')
    )

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(models))
    ax.bar(x, vals.values)
    models_disp = [_display_model_name(m) for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(models_disp, rotation=20, ha='right')
    ax.set_ylabel(f"Mean {metric}")
    ax.set_ylim(0, 1)
    ax.set_title(f"Mean {metric} by Model — {pretty_window(wlabel)} cm$^{{-1}}$")
    for xi, v in zip(x, vals.values):
        if pd.notnull(v):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha='center', va='bottom', fontsize=10)
    stem = f"bars_mean_{metric}_{wlabel}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)


def plot_pretrain_lift(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    aggregate,
    suffix,
    *,
    models_requested: list[str] | None = None,
):
    df = load_lift(results_dir, suffix)
    if df is None or df.empty:
        print('No pretrain_lift CSV found.')
        return
    sub = df[df['metric'] == metric].copy()
    if window:
        sub = sub[sub['wavenumber_range'] == window]
    if pred_range:
        sub = sub[sub['pred_range'] == pred_range]
    if sub.empty:
        print('No rows after filtering for pretrain lift.')
        return
    aggfn = _agg_func(aggregate)
    sub = (
        sub.groupby(['base_model', 'finetuned_model', 'wavenumber_range'], as_index=False)[
            'delta_accuracy'
        ].agg(aggfn)
    )

    available_models = sorted(set(sub['base_model']) | set(sub['finetuned_model']))
    selected_models = _resolve_models_for_plot(
        available_models, models_requested, cfg.MODEL_ORDER, context='pretrain lift'
    )
    if selected_models:
        sub = sub[
            sub['base_model'].isin(selected_models)
            & sub['finetuned_model'].isin(selected_models)
        ]
    if sub.empty:
        print('Pretrain lift: no rows after applying model selection.')
        return

    for window_val in sorted(sub['wavenumber_range'].unique()):
        s = sub[sub['wavenumber_range'] == window_val]
        labels = [
            f"{_display_model_name(b)} → {_display_model_name(f)}"
            for b, f in zip(s['base_model'], s['finetuned_model'])
        ]
        deltas = s['delta_accuracy'].values
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        x = np.arange(len(labels))
        ax.bar(x, deltas)
        ax.axhline(0, lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha='right')
        ax.set_ylabel('Δ Top-1 (finetuned − base)')
        ax.set_title(
            f"Pretrain→Finetune Lift — {pretty_window(window_val)} cm$^{{-1}}$ ({metric})"
        )
        for xi, v in zip(x, deltas):
            ax.text(
                xi,
                v + (0.01 if v >= 0 else -0.01),
                f"{v:+.3f}",
                ha='center',
                va='bottom' if v >= 0 else 'top',
                fontsize=10,
            )
        stem = f"bars_pretrain_lift_{metric}_{window_val}"
        if pred_range:
            stem += f"_pr{pred_range}"
        if suffix:
            stem += f"{suffix}"
        savefig(fig, plots_dir, stem)


def plot_stratified_top_bottom(
    results_dir,
    plots_dir,
    descriptor,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    suffix,
    bootstrap_iters=2000,
    bootstrap_ci=95.0,
    bootstrap_seed=0,
    *,
    models_requested: list[str] | None = None,
):
    top_df = load_summary(
        results_dir,
        build_suffix(f"top_{descriptor}", None, None, None)
        + suffix.replace(f"_{descriptor}", ''),
    )
    bot_df = load_summary(
        results_dir,
        build_suffix(f"bottom_{descriptor}", None, None, None)
        + suffix.replace(f"_{descriptor}", ''),
    )
    if top_df is None:
        top_df = load_summary(results_dir, f"_{'top_' + descriptor}{suffix}")
    if bot_df is None:
        bot_df = load_summary(results_dir, f"_{'bottom_' + descriptor}{suffix}")
    if top_df is None or bot_df is None or top_df.empty or bot_df.empty:
        print(f"Missing stratified CSVs for {descriptor}")
        return

    top_df = _filter_like_for_like(top_df, metric, window, pred_range, setup)
    bot_df = _filter_like_for_like(bot_df, metric, window, pred_range, setup)
    if top_df.empty or bot_df.empty:
        print(f"No rows after filtering {descriptor}")
        return
    _ensure_single_value(top_df, 'wavenumber_range', 'wavenumber_range')
    _ensure_single_value(bot_df, 'wavenumber_range', 'wavenumber_range')

    models_available = sorted(
        set(top_df['model'].unique()).intersection(set(bot_df['model'].unique()))
    )
    models = _resolve_models_for_plot(
        models_available,
        models_requested,
        cfg.BARS_STRAT_MODEL_ORDER,
        context=f'stratified {descriptor}',
    )
    if not models:
        print(f'Stratified {descriptor}: no overlapping models after applying selection.')
        return

    top_points, bot_points = [], []
    top_lo, top_hi, bot_lo, bot_hi = [], [], [], []
    for m in models:
        v_top = top_df[top_df['model'] == m]['accuracy'].astype(float).values
        v_bot = bot_df[bot_df['model'] == m]['accuracy'].astype(float).values
        pt_top, (lo_top, hi_top) = _point_and_ci(
            v_top, aggregate, bootstrap_ci, bootstrap_iters, bootstrap_seed
        )
        pt_bot, (lo_bot, hi_bot) = _point_and_ci(
            v_bot, aggregate, bootstrap_ci, bootstrap_iters, bootstrap_seed + 1337
        )
        top_points.append(pt_top)
        bot_points.append(pt_bot)
        top_lo.append(lo_top)
        top_hi.append(hi_top)
        bot_lo.append(lo_bot)
        bot_hi.append(hi_bot)

    top_points = np.asarray(top_points, dtype=float)
    bot_points = np.asarray(bot_points, dtype=float)
    top_lo = np.asarray(top_lo, dtype=float)
    top_hi = np.asarray(top_hi, dtype=float)
    bot_lo = np.asarray(bot_lo, dtype=float)
    bot_hi = np.asarray(bot_hi, dtype=float)

    def _deltas(points, lo, hi):
        low = np.clip(points - lo, 0, None)
        high = np.clip(hi - points, 0, None)
        low[~np.isfinite(low)] = 0.0
        high[~np.isfinite(high)] = 0.0
        return np.vstack([low, high])

    top_yerr = _deltas(top_points, top_lo, top_hi)
    bot_yerr = _deltas(bot_points, bot_lo, bot_hi)

    wlabel = (window or top_df.get('wavenumber_range', pd.Series([None])).iloc[0]) or ''
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    x = np.arange(len(models))
    w = 0.38

    ax.bar(
        x - w / 2,
        bot_points,
        width=w,
        label='Bottom subset',
        color='#f08080',
        edgecolor='black',
        linewidth=0.8,
        zorder=2,
    )
    ax.bar(
        x + w / 2,
        top_points,
        width=w,
        label='Top subset',
        color='#8b0000',
        edgecolor='black',
        linewidth=0.8,
        zorder=2,
    )

    ax.errorbar(
        x - w / 2,
        bot_points,
        yerr=bot_yerr,
        fmt='none',
        ecolor='black',
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        zorder=3,
    )
    ax.errorbar(
        x + w / 2,
        top_points,
        yerr=top_yerr,
        fmt='none',
        ecolor='black',
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        zorder=3,
    )

    models_disp = [_display_model_name(m) for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(models_disp, rotation=90)
    ax.set_ylabel('Top-1 Accuracy')
    ax.set_ylim(0, 1)
    ci_txt = f"{bootstrap_ci:.0f}% CI"
    desc_search = descriptor.lower()
    descriptor_display = (
        cfg.DESC_DISPLAY[desc_search]
        if desc_search in cfg.DESC_DISPLAY
        else descriptor.replace('_', ' ').title()
    )
    ax.set_title(
        f"{descriptor_display}: Top 20% vs Bottom 20% ({ci_txt}) — {pretty_window(wlabel)} cm$^{{-1}}$"
    )
    ax.legend(frameon=False, ncol=2)

    for xi, b, t in zip(x, bot_points, top_points):
        if np.isfinite(b) and np.isfinite(t):
            ax.text(
                xi,
                min(max(b, t) + 0.02, 0.98),
                f"Δ={t-b:+.2f}",
                ha='center',
                va='bottom',
                fontsize=9,
            )

    stem = f"bars_strat_{descriptor}_{metric}_{wlabel}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)


@dataclass
class StratifiedBarPayload:
    descriptor: str
    descriptor_display: str
    wlabel: str
    window_pretty: str
    models: list[str]
    model_labels: list[str]
    bot_points: np.ndarray
    top_points: np.ndarray
    bot_yerr: np.ndarray
    top_yerr: np.ndarray
    bootstrap_ci: float
    metric: str
    k: int


def _compute_stratified_payload(
    results_dir: str,
    descriptor: str,
    metric: str,
    window: str | None,
    pred_range: str | None,
    setup: str | None,
    suffix: str,
    descriptor_splits: Mapping[str, Mapping[str, Any]] | None,
    base_ranks: pd.DataFrame | None,
    *,
    k: int,
    bootstrap_iters: int,
    bootstrap_ci: float,
    bootstrap_seed: int,
    phase: str | None,
    models_requested: list[str] | None,
):
    split_key = descriptor.lower()
    split_info = descriptor_splits.get(split_key) if descriptor_splits else None

    top_r = load_ranks(
        results_dir,
        build_suffix(f"top_{descriptor}", None, None, None)
        + suffix.replace(f"_{descriptor}", ''),
        phase=phase,
        allow_suffix_fallback=False,
    )
    bot_r = load_ranks(
        results_dir,
        build_suffix(f"bottom_{descriptor}", None, None, None)
        + suffix.replace(f"_{descriptor}", ''),
        phase=phase,
        allow_suffix_fallback=False,
    )
    if top_r is None:
        top_r = load_ranks(
            results_dir,
            f"_{'top_' + descriptor}{suffix}",
            phase=phase,
            allow_suffix_fallback=False,
        )
    if bot_r is None:
        bot_r = load_ranks(
            results_dir,
            f"_{'bottom_' + descriptor}{suffix}",
            phase=phase,
            allow_suffix_fallback=False,
        )
    if (top_r is None or top_r.empty) and split_info and base_ranks is not None:
        ids = split_info.get('top_ids')
        if ids is not None and len(ids):
            mask = base_ranks['true_id'].isin(ids)
            subset = base_ranks.loc[mask].copy()
            if not subset.empty:
                top_r = subset
                print(
                    f"[info] Stratified {descriptor}: built top subset on the fly "
                    f"(n={split_info.get('n_top', len(ids))})."
                )
    if (bot_r is None or bot_r.empty) and split_info and base_ranks is not None:
        ids = split_info.get('bottom_ids')
        if ids is not None and len(ids):
            mask = base_ranks['true_id'].isin(ids)
            subset = base_ranks.loc[mask].copy()
            if not subset.empty:
                bot_r = subset
                print(
                    f"[info] Stratified {descriptor}: built bottom subset on the fly "
                    f"(n={split_info.get('n_bottom', len(ids))})."
                )
    if top_r is None or bot_r is None or top_r.empty or bot_r.empty:
        print(f"Missing stratified true_ranks CSVs for {descriptor}")
        return None

    top_r = _filter_like_for_like(top_r, metric, window, pred_range, setup, phase=phase)
    bot_r = _filter_like_for_like(bot_r, metric, window, pred_range, setup, phase=phase)
    if top_r.empty or bot_r.empty:
        print(f"No rows after filtering {descriptor} in true_ranks.")
        return None
    _ensure_single_value(top_r, 'wavenumber_range', 'wavenumber_range')
    _ensure_single_value(bot_r, 'wavenumber_range', 'wavenumber_range')

    models_available = sorted(
        set(top_r['model'].unique()).intersection(set(bot_r['model'].unique()))
    )
    models = _resolve_models_for_plot(
        models_available,
        models_requested,
        cfg.BARS_STRAT_MODEL_ORDER,
        context=f'stratified ranks {descriptor}',
    )
    if not models:
        print('No overlapping models across subsets for ranks after applying selection.')
        return None

    rng_top = np.random.default_rng(bootstrap_seed)
    rng_bot = np.random.default_rng(bootstrap_seed + 1337)

    def _acc_vec(df_model: pd.DataFrame) -> np.ndarray:
        dfq = df_model.drop_duplicates(subset=['true_id'], keep='first')
        return (dfq['true_rank'].to_numpy(dtype=float) <= float(k)).astype(np.float32)

    def _point_ci_from_bernoulli(y: np.ndarray, rng: np.random.Generator):
        y = np.asarray(y, dtype=np.float32)
        y = y[np.isfinite(y)]
        n = y.size
        if n == 0:
            return (np.nan, (np.nan, np.nan))
        point = float(np.mean(y))
        if n == 1:
            return (point, (point, point))
        idx = rng.integers(0, n, size=(bootstrap_iters, n))
        means = y[idx].mean(axis=1)
        alpha = (100.0 - bootstrap_ci) / 2.0
        lo, hi = np.percentile(means, [alpha, 100.0 - alpha])
        return (float(point), (float(lo), float(hi)))

    top_points, bot_points = [], []
    top_lo, top_hi, bot_lo, bot_hi = [], [], [], []

    for m in models:
        yt = _acc_vec(top_r[top_r['model'] == m])
        yb = _acc_vec(bot_r[bot_r['model'] == m])

        pt_top, (lo_top, hi_top) = _point_ci_from_bernoulli(yt, rng_top)
        pt_bot, (lo_bot, hi_bot) = _point_ci_from_bernoulli(yb, rng_bot)

        top_points.append(pt_top)
        bot_points.append(pt_bot)
        top_lo.append(lo_top)
        top_hi.append(hi_top)
        bot_lo.append(lo_bot)
        bot_hi.append(hi_bot)

    top_points = np.asarray(top_points, dtype=float)
    bot_points = np.asarray(bot_points, dtype=float)
    top_lo = np.asarray(top_lo, dtype=float)
    top_hi = np.asarray(top_hi, dtype=float)
    bot_lo = np.asarray(bot_lo, dtype=float)
    bot_hi = np.asarray(bot_hi, dtype=float)

    def _deltas(points, lo, hi):
        low = np.clip(points - lo, 0, None)
        high = np.clip(hi - points, 0, None)
        low[~np.isfinite(low)] = 0.0
        high[~np.isfinite(high)] = 0.0
        return np.vstack([low, high])

    top_yerr = _deltas(top_points, top_lo, top_hi)
    bot_yerr = _deltas(bot_points, bot_lo, bot_hi)

    wlabel = (window or top_r.get('wavenumber_range', pd.Series([None])).iloc[0]) or ''
    desc_search = descriptor.lower()
    descriptor_display = (
        cfg.DESC_DISPLAY[desc_search]
        if desc_search in cfg.DESC_DISPLAY
        else descriptor.replace('_', ' ').title()
    )
    payload = StratifiedBarPayload(
        descriptor=descriptor,
        descriptor_display=descriptor_display,
        wlabel=wlabel,
        window_pretty=pretty_window(wlabel),
        models=models,
        model_labels=[_display_model_name(m) for m in models],
        bot_points=bot_points,
        top_points=top_points,
        bot_yerr=bot_yerr,
        top_yerr=top_yerr,
        bootstrap_ci=bootstrap_ci,
        metric=metric,
        k=k,
    )
    return payload, top_r, bot_r


def render_stratified_bar(
    ax: plt.Axes,
    payload: StratifiedBarPayload,
    *,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    title_variant: str = 'descriptor',
    legend: bool = True,
):
    x = np.arange(len(payload.models))
    w = 0.38

    ax.bar(
        x - w / 2,
        payload.bot_points,
        width=w,
        label='Bottom subset',
        color='#f08080',
        edgecolor='black',
        linewidth=0.8,
        zorder=2,
    )
    ax.bar(
        x + w / 2,
        payload.top_points,
        width=w,
        label='Top subset',
        color='#8b0000',
        edgecolor='black',
        linewidth=0.8,
        zorder=2,
    )

    ax.errorbar(
        x - w / 2,
        payload.bot_points,
        yerr=payload.bot_yerr,
        fmt='none',
        ecolor='black',
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        zorder=3,
    )
    ax.errorbar(
        x + w / 2,
        payload.top_points,
        yerr=payload.top_yerr,
        fmt='none',
        ecolor='black',
        elinewidth=1.0,
        capsize=3,
        capthick=1.0,
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(payload.model_labels)
    ax.yaxis.grid(True, color='#d0d0d0', linewidth=0.6, linestyle='-', alpha=0.6)
    ax.set_axisbelow(True)

    if show_ylabel:
        ax.set_ylabel(f'Top-{payload.k} Accuracy')
    else:
        ax.set_ylabel('')
        ax.tick_params(axis='y', labelleft=False)
    if not show_xlabel:
        ax.tick_params(axis='x', labelbottom=False)
    ax.set_ylim(0, 1)
    if title_variant == 'descriptor':
        title = payload.descriptor_display
    elif title_variant == 'window':
        title = f"{payload.descriptor_display} — {payload.window_pretty} cm$^{{-1}}$"
    else:
        ci_txt = f"{payload.bootstrap_ci:.0f}% CI"
        title = (
            f"{payload.descriptor_display}: Top 20% vs Bottom 20% ({ci_txt}) — "
            f"{payload.window_pretty} cm$^{{-1}}$"
        )
    ax.set_title(textwrap.fill(title, width=34), fontsize=10)
    if legend:
        ax.legend(
            frameon=False,
            ncol=2,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.97),
            borderaxespad=0.0,
            fontsize=9,
        )

    for xi, b, t in zip(x, payload.bot_points, payload.top_points):
        if np.isfinite(b) and np.isfinite(t):
            ax.text(
                xi,
                min(max(b, t) + 0.04, 0.97),
                f"Δ={t-b:+.2f}",
                ha='center',
                va='bottom',
                fontsize=9,
            )


def plot_stratified_top_bottom_from_ranks(
    results_dir: str,
    plots_dir: str,
    descriptor: str,
    metric: str,
    window: str | None,
    pred_range: str | None,
    setup: str | None,
    suffix: str,
    *,
    k: int = 1,
    bootstrap_iters: int = 5000,
    bootstrap_ci: float = 95.0,
    bootstrap_seed: int = 0,
    did_model_3d: str = 'painn_painn_e128_h256_s32_i6_fix20260403',
    did_model_2d: str = 'mpnn_mpnn_e128_h256_s32_m4',
    phase: str | None = None,
    models_requested: list[str] | None = None,
    descriptor_splits: Mapping[str, Mapping[str, Any]] | None = None,
    base_ranks: pd.DataFrame | None = None,
):
    payload_result = _compute_stratified_payload(
        results_dir,
        descriptor,
        metric,
        window,
        pred_range,
        setup,
        suffix,
        descriptor_splits,
        base_ranks,
        k=k,
        bootstrap_iters=bootstrap_iters,
        bootstrap_ci=bootstrap_ci,
        bootstrap_seed=bootstrap_seed,
        phase=phase,
        models_requested=models_requested,
    )
    if payload_result is None:
        return
    payload, top_r, bot_r = payload_result

    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    render_stratified_bar(
        ax,
        payload,
        show_xlabel=True,
        show_ylabel=True,
        title_variant='descriptor',
        legend=True,
    )

    wlabel = payload.wlabel
    stem = f"bars_strat_from_ranks_top{k}_{descriptor}_{metric}_{wlabel}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"

    model_3d = did_model_3d
    model_2d = did_model_2d

    def _adv_vector(df_subset: pd.DataFrame, model_a: str, model_b: str) -> np.ndarray:
        sub = df_subset[df_subset['model'].isin([model_a, model_b])][
            ['true_id', 'model', 'true_rank']
        ].dropna()
        if sub.empty:
            return np.array([], dtype=float)
        piv = sub.pivot_table(
            index='true_id', columns='model', values='true_rank', aggfunc='first'
        )
        if model_a not in piv.columns or model_b not in piv.columns:
            return np.array([], dtype=float)
        ya = (piv[model_a].to_numpy(dtype=float) <= float(k)).astype(np.float32)
        yb = (piv[model_b].to_numpy(dtype=float) <= float(k)).astype(np.float32)
        mask = np.isfinite(ya) & np.isfinite(yb)
        return (ya[mask] - yb[mask]).astype(np.float32)

    d_top = _adv_vector(top_r, model_3d, model_2d)
    d_bot = _adv_vector(bot_r, model_3d, model_2d)

    csv_row = None
    if d_top.size > 0 and d_bot.size > 0:
        adv_top_point = float(np.mean(d_top))
        adv_bot_point = float(np.mean(d_bot))

        rng_did = np.random.default_rng(bootstrap_seed + 4242)
        idx_top = (
            (lambda n: rng_did.integers(0, n, size=n))
            if d_top.size > 1
            else (lambda n: np.zeros(n, dtype=int))
        )
        idx_bot = (
            (lambda n: rng_did.integers(0, n, size=n))
            if d_bot.size > 1
            else (lambda n: np.zeros(n, dtype=int))
        )
        did_dist = []
        for _ in range(bootstrap_iters):
            m_top = (
                float(np.mean(d_top[idx_top(d_top.size)])) if d_top.size else float('nan')
            )
            m_bot = (
                float(np.mean(d_bot[idx_bot(d_bot.size)])) if d_bot.size else float('nan')
            )
            did_dist.append(m_top - m_bot)
        did_dist = np.asarray(did_dist, dtype=float)
        did_point = adv_top_point - adv_bot_point
        alpha = (100.0 - bootstrap_ci) / 2.0
        did_lo, did_hi = (
            np.percentile(did_dist, [alpha, 100.0 - alpha])
            if did_dist.size
            else (np.nan, np.nan)
        )

        if did_dist.size:
            p_boot = 2.0 * min(np.mean(did_dist <= 0.0), np.mean(did_dist >= 0.0))
        else:
            p_boot = float('nan')

        csv_row = {
            'descriptor': descriptor,
            'metric': metric,
            'wavenumber_range': wlabel,
            'pred_range': pred_range or '',
            'setup': (setup or 'any'),
            'k': int(k),
            'model_3d': model_3d,
            'model_2d': model_2d,
            'n_top': int(d_top.size),
            'n_bottom': int(d_bot.size),
            'adv_top': adv_top_point,
            'adv_bottom': adv_bot_point,
            'did_point': did_point,
            'did_lo': float(did_lo),
            'did_hi': float(did_hi),
            'p_boot_two_sided': float(p_boot),
        }

    savefig(fig, plots_dir, stem)

    if csv_row is not None:
        try:
            safe_m3d = model_3d.replace('/', '-').replace(' ', '_')
            safe_m2d = model_2d.replace('/', '-').replace(' ', '_')
            csv_path = os.path.join(
                plots_dir, f"{stem}_did_{safe_m3d}_vs_{safe_m2d}.csv"
            )
            write_header = not os.path.exists(csv_path)
            with open(csv_path, 'a', newline='') as f:
                writer = _csv.DictWriter(f, fieldnames=list(csv_row.keys()))
                if write_header:
                    writer.writeheader()
                writer.writerow(csv_row)
            print(f"Saved DiD stats: {csv_path}")
        except Exception as e:
            print(f"[warn] Failed to write DiD CSV: {e}")
