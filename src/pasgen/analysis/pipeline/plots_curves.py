"""Line plots for top-k retrieval curves."""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_common import (
    _display_model_name,
    pretty_window,
    savefig,
    _resolve_models_for_plot,
)
from pasgen.analysis.pipeline.plots_io import (
    _filter_like_for_like,
    _point_and_ci,
    load_ranks,
    load_summary_k,
    load_summary_k_all,
)


@dataclass
class TopKSeries:
    model: str
    label: str
    k: np.ndarray
    mean: np.ndarray
    err_low: np.ndarray | None
    err_high: np.ndarray | None


@dataclass
class TopKPlotData:
    window_label: str
    series: list[TopKSeries]
    points_by_model: dict[str, dict[int, float]]


def _fold_mean_sd(dfk_folds: pd.DataFrame) -> pd.DataFrame:
    def _sd_sample(x):
        arr = np.asarray(x, dtype=float)
        return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0

    g = (
        dfk_folds.groupby(['model', 'k'], as_index=False)
        .agg(mean=('accuracy', 'mean'), sd=('accuracy', _sd_sample), n=('fold', 'nunique'))
    )
    g['sem'] = g['sd'] / np.sqrt(np.maximum(g['n'].astype(float), 1.0))
    return g


def _plot_mean_with_error(ax, x, y, yerr, label, **line_kwargs):
    line, = ax.plot(x, y, marker='x', markersize=3, label=label, **line_kwargs)
    ax.errorbar(x, y, yerr=yerr, fmt='none', ecolor=line.get_color(), elinewidth=1.2, capsize=3, alpha=0.95)
    return line


def _bootstrap_topk_curves(
    ranks: pd.DataFrame,
    models: list[str],
    kvals: list[int],
    *,
    bootstrap_iters: int,
    bootstrap_ci: float,
    bootstrap_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    curves: dict[str, dict[str, np.ndarray]] = {}
    for mi, m in enumerate(models):
        rm = ranks[ranks['model'] == m]
        if rm.empty:
            continue
        if 'true_id' in rm.columns:
            rm = rm.drop_duplicates(subset=['true_id'], keep='first')
        rvals = rm['true_rank'].to_numpy(dtype=float)
        pts, lows, highs = [], [], []
        for ki, k in enumerate(kvals):
            y = (rvals <= float(k)).astype(np.float32)
            pt, (lo, hi) = _point_and_ci(
                y, 'mean', bootstrap_ci, bootstrap_iters, bootstrap_seed + 17 * mi + ki
            )
            low = float(max(0.0, pt - (lo if np.isfinite(lo) else pt)))
            high = float(max(0.0, (hi if np.isfinite(hi) else pt) - pt))
            pts.append(pt)
            lows.append(low)
            highs.append(high)

        if not pts:
            continue
        curves[m] = {
            'k': np.asarray(kvals, dtype=int),
            'pts': np.asarray(pts, dtype=float),
            'yerr': np.vstack([lows, highs]),
        }
    return curves


def compute_topk_plot_data(
    results_dir,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    models_requested,
    suffix,
    *,
    bootstrap_iters: int = 1000,
    bootstrap_ci: float = 95.0,
    bootstrap_seed: int = 0,
    phase: str | None = None,
    error_mode: str = 'fold',
    error_bars: str = 'sd',
    single_fold: int | None = None,
) -> TopKPlotData | None:
    points_by_model: dict[str, dict[int, float]] = {}
    window_val = window or ''

    if phase:
        ranks = load_ranks(results_dir, suffix, phase=phase)
        if ranks is None or ranks.empty:
            print('Top-k: no true_ranks rows after applying phase filter.')
            return None
        ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
        if ranks.empty:
            print('Top-k: no rows after filtering for phase subset.')
            return None
        window_val = (
            ranks['wavenumber_range'].iloc[0]
            if 'wavenumber_range' in ranks.columns
            else (window or '')
        )
        ranks = ranks[['true_id', 'model', 'true_rank']].dropna()
        ranks['true_rank'] = pd.to_numeric(ranks['true_rank'], errors='coerce')
        ranks = ranks.dropna(subset=['true_rank'])
        models_available = sorted(ranks['model'].dropna().unique())
        models = _resolve_models_for_plot(
            models_available, models_requested, cfg.TOPK_MODEL_ORDER, context='topk (phase)'
        )
        if not models:
            print('Top-k: no models available after applying selection.')
            return None
        kvals = np.arange(1, 21)
        series: list[TopKSeries] = []
        for mi, m in enumerate(models):
            rm = ranks[ranks['model'] == m]
            if rm.empty:
                continue
            if 'true_id' in rm.columns:
                rm = rm.drop_duplicates(subset=['true_id'], keep='first')
            rvals = rm['true_rank'].to_numpy(dtype=float)
            pts: list[float] = []
            yerrs_low: list[float] = []
            yerrs_high: list[float] = []
            for ki, k in enumerate(kvals):
                y = (rvals <= float(k)).astype(np.float32)
                pt, (lo, hi) = _point_and_ci(
                    y, 'mean', bootstrap_ci, bootstrap_iters, bootstrap_seed + 17 * mi + ki
                )
                low = float(max(0.0, pt - (lo if np.isfinite(lo) else pt)))
                high = float(max(0.0, (hi if np.isfinite(hi) else pt) - pt))
                pts.append(pt)
                yerrs_low.append(low)
                yerrs_high.append(high)
            if not pts:
                continue
            pts_arr = np.asarray(pts, dtype=float)
            err_low = np.asarray(yerrs_low, dtype=float)
            err_high = np.asarray(yerrs_high, dtype=float)
            series.append(
                TopKSeries(
                    model=m,
                    label=_display_model_name(m),
                    k=kvals.astype(int),
                    mean=pts_arr,
                    err_low=err_low,
                    err_high=err_high,
                )
            )
            points_by_model[m] = {int(k): float(v) for k, v in zip(kvals, pts_arr)}
        if not series:
            print('Top-k: no models available after filtering phase data.')
            return None
        return TopKPlotData(window_label=window_val, series=series, points_by_model=points_by_model)

    dfk_all = load_summary_k_all(results_dir, suffix)
    if dfk_all is None or dfk_all.empty:
        print('No summary_accuracy_k.')
        return None
    dfk_all = dfk_all[dfk_all['k'] <= 20]
    dfk_all = _filter_like_for_like(dfk_all, metric, window, pred_range, setup, phase=phase)
    if dfk_all.empty:
        print('No rows after filtering for top-k.')
        return None

    if 'fold' in dfk_all.columns:
        dfk_folds = dfk_all.dropna(subset=['fold']).copy()
        dfk = dfk_all[dfk_all['fold'].isna()].copy()
    else:
        dfk_folds = None
        dfk = dfk_all.copy()

    dfk_models = sorted(dfk['model'].dropna().unique()) if not dfk.empty else []
    dfk_fold_models = (
        sorted(dfk_folds['model'].dropna().unique()) if dfk_folds is not None and not dfk_folds.empty else []
    )
    models_available = sorted(set(dfk_models).union(dfk_fold_models))
    models = _resolve_models_for_plot(
        models_available, models_requested, cfg.TOPK_MODEL_ORDER, context='topk'
    )
    if not models:
        print('Top-k: no models available after applying selection.')
        return None

    window_val = (
        dfk_all['wavenumber_range'].iloc[0]
        if 'wavenumber_range' in dfk_all.columns and not dfk_all.empty
        else (window or '')
    )

    series: list[TopKSeries] = []

    if error_mode == 'bootstrap':
        ranks = load_ranks(results_dir, suffix, phase=phase)
        if ranks is None or ranks.empty:
            print('Top-k bootstrap: true_ranks missing; falling back to fold error bars.')
            error_mode = 'fold'
        else:
            ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
            if ranks.empty:
                print('Top-k bootstrap: no rows after filtering ranks; falling back to fold error bars.')
                error_mode = 'fold'
            else:
                kvals = sorted(dfk_all['k'].dropna().unique())
                bootstrap_curves = _bootstrap_topk_curves(
                    ranks,
                    models,
                    kvals,
                    bootstrap_iters=bootstrap_iters,
                    bootstrap_ci=bootstrap_ci,
                    bootstrap_seed=bootstrap_seed,
                )
                for m in models:
                    curve = bootstrap_curves.get(m)
                    if not curve:
                        continue
                    kvals_arr = curve['k']
                    pts = curve['pts']
                    yerr = curve['yerr']
                    series.append(
                        TopKSeries(
                            model=m,
                            label=_display_model_name(m),
                            k=kvals_arr,
                            mean=pts,
                            err_low=yerr[0],
                            err_high=yerr[1],
                        )
                    )
                    points_by_model[m] = {int(k): float(v) for k, v in zip(kvals_arr, pts)}
                if series:
                    return TopKPlotData(window_label=window_val, series=series, points_by_model=points_by_model)
                error_mode = 'fold'

    kvals = sorted(dfk_all['k'].dropna().unique())
    bootstrap_curves: dict[str, dict[str, np.ndarray]] | None = None

    if dfk_folds is None or dfk_folds.empty:
        ranks = load_ranks(results_dir, suffix, phase=phase)
        bootstrap_available = False
        if ranks is not None and not ranks.empty:
            ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
            if not ranks.empty:
                bootstrap_curves = _bootstrap_topk_curves(
                    ranks,
                    models,
                    kvals,
                    bootstrap_iters=bootstrap_iters,
                    bootstrap_ci=bootstrap_ci,
                    bootstrap_seed=bootstrap_seed,
                )
                bootstrap_available = any(bootstrap_curves.values())
        if not bootstrap_available:
            print('Top-k: no fold-level data; plotting without error bars (bootstrap unavailable).')
        for m in models:
            curve = bootstrap_curves.get(m) if bootstrap_curves else None
            sm = dfk[dfk['model'] == m].sort_values('k')
            if sm.empty:
                continue
            if curve:
                x = curve['k']
                y = curve['pts']
                yerr = curve['yerr']
                err_low = yerr[0]
                err_high = yerr[1]
            else:
                x = sm['k'].to_numpy(int)
                y = sm['accuracy'].to_numpy(float)
                err_low = None
                err_high = None
            series.append(
                TopKSeries(
                    model=m,
                    label=_display_model_name(m),
                    k=np.asarray(x, dtype=int),
                    mean=np.asarray(y, dtype=float),
                    err_low=np.asarray(err_low, dtype=float) if err_low is not None else None,
                    err_high=np.asarray(err_high, dtype=float) if err_high is not None else None,
                )
            )
            points_by_model[m] = {int(k): float(v) for k, v in zip(x, y)}
    else:
        stats = _fold_mean_sd(dfk_folds)
        model_folds = stats[['model', 'n']].groupby('model', as_index=False)['n'].max()
        single_fold_models = set(model_folds[model_folds['n'] <= 1]['model'])
        if single_fold_models:
            ranks = load_ranks(results_dir, suffix, phase=phase)
            if ranks is not None and not ranks.empty:
                ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
                if not ranks.empty:
                    bootstrap_curves = _bootstrap_topk_curves(
                        ranks,
                        models,
                        kvals,
                        bootstrap_iters=bootstrap_iters,
                        bootstrap_ci=bootstrap_ci,
                        bootstrap_seed=bootstrap_seed,
                    )
                else:
                    bootstrap_curves = {}
            else:
                bootstrap_curves = {}
        else:
            bootstrap_curves = {}

        for m in models:
            sm = stats[stats['model'] == m].sort_values('k')
            if sm.empty:
                continue
            if single_fold is not None:
                sm_single = dfk_folds[
                    (dfk_folds['model'] == m) & (dfk_folds['fold'] == single_fold)
                ].sort_values('k')
                if sm_single.empty:
                    continue
                x = sm_single['k'].to_numpy(int)
                y = sm_single['accuracy'].to_numpy(float)
                label = f"{_display_model_name(m)} (fold {single_fold})"
                err_low = err_high = None
            else:
                x = sm['k'].to_numpy(int)
                y = sm['mean'].to_numpy(float)
                label = _display_model_name(m)
                if m in single_fold_models and bootstrap_curves:
                    curve = bootstrap_curves.get(m)
                    if curve:
                        x = curve['k']
                        y = curve['pts']
                        err_low = curve['yerr'][0]
                        err_high = curve['yerr'][1]
                        series.append(
                            TopKSeries(
                                model=m,
                                label=label,
                                k=x,
                                mean=y,
                                err_low=err_low,
                                err_high=err_high,
                            )
                        )
                        points_by_model[m] = {int(k): float(v) for k, v in zip(x, y)}
                        continue
                if error_bars.lower() == 'sem':
                    yerr = sm['sem'].to_numpy(float)
                else:
                    yerr = sm['sd'].to_numpy(float)
                err_low = err_high = yerr

            series.append(
                TopKSeries(
                    model=m,
                    label=label,
                    k=np.asarray(x, dtype=int),
                    mean=np.asarray(y, dtype=float),
                    err_low=np.asarray(err_low, dtype=float) if err_low is not None else None,
                    err_high=np.asarray(err_high, dtype=float) if err_high is not None else None,
                )
            )
            points_by_model[m] = {int(k): float(v) for k, v in zip(x, y)}

    if not series:
        print('Top-k: no models available after applying selection.')
        return None

    return TopKPlotData(window_label=window_val, series=series, points_by_model=points_by_model)


def plot_topk_curves(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    models_requested,
    suffix,
    *,
    bootstrap_iters: int = 1000,
    bootstrap_ci: float = 95.0,
    bootstrap_seed: int = 0,
    sig_pair: tuple[str, str] | None = None,
    sig_ci: float | None = None,
    phase: str | None = None,
    error_mode: str = 'fold',
    error_bars: str = 'sd',
    single_fold: int | None = None,
    ax=None,
    save: bool = True,
    figsize: tuple[float, float] = (5.5, 3.3),
    xlabel: str | None = 'k',
    ylabel: str | None = 'Top-k Accuracy',
    title: str | None = None,
    ylim: tuple[float | None, float | None] | None = (0, 1),
    legend: bool = True,
    legend_kwargs: dict | None = None,
):
    """Plot top-k retrieval curves."""
    data = compute_topk_plot_data(
        results_dir,
        metric,
        window,
        pred_range,
        setup,
        aggregate,
        models_requested,
        suffix,
        bootstrap_iters=bootstrap_iters,
        bootstrap_ci=bootstrap_ci,
        bootstrap_seed=bootstrap_seed,
        phase=phase,
        error_mode=error_mode,
        error_bars=error_bars,
        single_fold=single_fold,
    )
    if data is None:
        return None

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        fig = ax.figure

    legend_handles: list[Line2D] = []
    legend_artist = None
    for series in data.series:
        line, = ax.plot(series.k, series.mean, marker='x', markersize=3, label=series.label)
        legend_handles.append(line)
        if series.err_low is not None or series.err_high is not None:
            err_low = series.err_low if series.err_low is not None else series.err_high
            err_high = series.err_high if series.err_high is not None else series.err_low
            if err_low is not None and err_high is not None:
                yerr = np.vstack([np.asarray(err_low, dtype=float), np.asarray(err_high, dtype=float)])
                ax.errorbar(
                    series.k,
                    series.mean,
                    yerr=yerr,
                    fmt='none',
                    ecolor=line.get_color(),
                    elinewidth=1.2,
                    capsize=3,
                    alpha=0.95,
                )
    window_label = data.window_label or ''
    if window_label:
        default_title = f"Top-k Retrieval — {pretty_window(window_label)} cm$^{{-1}}$"
    else:
        default_title = 'Top-k Retrieval'
    final_title = default_title if title is None else title
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if ylim is not None:
        lo, hi = ylim
        cur_lo, cur_hi = ax.get_ylim()
        lo_val = cur_lo if lo is None else lo
        hi_val = cur_hi if hi is None else hi
        ax.set_ylim(lo_val, hi_val)
    elif created_fig:
        ax.set_ylim(0, 1)
    if final_title is not None:
        ax.set_title(final_title)
    else:
        ax.set_title('')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    legend_artist = None
    if legend and legend_handles:
        legend_args = {'frameon': False, 'loc': 'center left', 'bbox_to_anchor': (1.02, 0.5)}
        if legend_kwargs:
            legend_args.update(legend_kwargs)
        legend_artist = ax.legend(**legend_args)

    if sig_pair:
        A, B = sig_pair
        points_by_model = data.points_by_model
        if A in points_by_model and B in points_by_model:
            if phase:
                ranks = load_ranks(results_dir, suffix, phase=phase)
                if ranks is not None and not ranks.empty:
                    ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup, phase=phase)
            else:
                ranks = load_ranks(results_dir, suffix)
                if ranks is not None and not ranks.empty:
                    ranks = _filter_like_for_like(ranks, metric, window, pred_range, setup)
            if ranks is not None and not ranks.empty:
                sub = ranks[ranks['model'].isin([A, B])][['true_id', 'model', 'true_rank']].dropna()
                if not sub.empty:
                    piv = sub.pivot_table(index='true_id', columns='model', values='true_rank', aggfunc='first')
                    if A in piv.columns and B in piv.columns:
                        rA = piv[A].to_numpy(dtype=float)
                        rB = piv[B].to_numpy(dtype=float)
                        kvals = sorted(set(points_by_model[A].keys()).intersection(points_by_model[B].keys()))
                        for k in kvals:
                            yA = (rA <= float(k)).astype(np.float32)
                            yB = (rB <= float(k)).astype(np.float32)
                            diff = yA - yB
                            pt, (lo, hi) = _point_and_ci(diff, 'mean', sig_ci or bootstrap_ci, bootstrap_iters, bootstrap_seed + 4242 + k)
                            if np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0):
                                higher = A if points_by_model[A][k] >= points_by_model[B][k] else B
                                ax.annotate('*', (k, points_by_model[higher][k]), textcoords='offset points', xytext=(0, 6), ha='center', color='red')

    stem = f"topk_curves_{metric}_{window_label}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    if save and plots_dir:
        savefig(fig, plots_dir, stem)
    elif save and not plots_dir:
        print('Cannot save top-k curves: plots_dir not provided.')

    return fig, ax, legend_artist, legend_handles

def plot_topk_curves_broken_x(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    setup,
    aggregate,
    models_requested,
    suffix,
    *,
    error_mode: str = 'fold',
    error_bars: str = 'sd',
    phase: str | None = None,
):
    if phase:
        print('Skipping broken-x top-k curve (phase filtering not supported for aggregate CSVs).')
        return
    if error_mode != 'fold':
        print('Broken-x Top-k: only fold-based error bars are supported; using fold statistics.')

    dfk_all = load_summary_k_all(results_dir, suffix)
    if dfk_all is None or dfk_all.empty:
        print('Broken-x Top-k: no summary_accuracy_k.')
        return
    dfk_all = dfk_all[dfk_all['k'] <= 20]
    dfk_all = _filter_like_for_like(dfk_all, metric, window, pred_range, setup)
    if dfk_all.empty:
        print('Broken-x Top-k: no rows after filtering for top-k.')
        return

    if 'fold' in dfk_all.columns:
        dfk_folds = dfk_all.dropna(subset=['fold']).copy()
        dfk = dfk_all[dfk_all['fold'].isna()].copy()
    else:
        dfk_folds = None
        dfk = dfk_all.copy()

    dfk_models = sorted(dfk['model'].dropna().unique()) if not dfk.empty else []
    dfk_fold_models = (
        sorted(dfk_folds['model'].dropna().unique()) if dfk_folds is not None and not dfk_folds.empty else []
    )
    models_available = sorted(set(dfk_models).union(dfk_fold_models))
    models = _resolve_models_for_plot(
        models_available, models_requested, cfg.TOPK_MODEL_ORDER, context='topk (broken)'
    )
    if not models:
        print('Broken-x Top-k: no models available after applying selection.')
        return

    window_val = (
        dfk_all['wavenumber_range'].iloc[0]
        if 'wavenumber_range' in dfk_all.columns and not dfk_all.empty
        else (window or '')
    )

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.4))
    left, right = axes
    points_by_model: dict[str, dict[int, float]] = {}

    if dfk_folds is None or dfk_folds.empty:
        for m in models:
            sm = dfk[dfk['model'] == m].sort_values('k')
            if sm.empty:
                continue
            x = sm['k'].to_numpy(int)
            y = sm['accuracy'].to_numpy(float)
            points_by_model[m] = {int(k): float(v) for k, v in zip(x, y)}
            left.plot(x, y, marker='x', markersize=3, label=_display_model_name(m))
            right.plot(x, y, marker='x', markersize=3, label=_display_model_name(m))
    else:
        stats = _fold_mean_sd(dfk_folds)
        for m in models:
            sm = stats[stats['model'] == m].sort_values('k')
            if sm.empty:
                continue
            x = sm['k'].to_numpy(int)
            y = sm['mean'].to_numpy(float)
            if error_bars.lower() == 'sem':
                yerr = sm['sem'].to_numpy(float)
            else:
                yerr = sm['sd'].to_numpy(float)
            _plot_mean_with_error(left, x, y, yerr, _display_model_name(m))
            _plot_mean_with_error(right, x, y, yerr, _display_model_name(m))
            points_by_model[m] = {int(k): float(v) for k, v in zip(x, y)}

    left.set_xlim(0.5, 5.5)
    right.set_xlim(4.5, 20.5)
    right.set_xticks([5, 10, 15, 20])
    left.set_xticks([1, 2, 3, 4, 5])
    for ax in axes:
        ax.set_xlabel('k')
        ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    left.set_ylabel('Top-k Accuracy')
    left.set_title(f"Top-k Retrieval (1–5) — {pretty_window(window_val)} cm$^{{-1}}$")
    right.set_title('Top-k Retrieval (5–20)')
    handles, labels = right.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)
    stem = f"topk_curve_broken_{metric}_{window_val}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)
