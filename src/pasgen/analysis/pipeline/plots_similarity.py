"""Plots that rely on pairwise aggregate NPZ files or rank CSVs."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_common import (
    _display_model_name,
    pretty_window,
    savefig,
    _resolve_models_for_plot,
)
from pasgen.analysis.pipeline.plots_io import _filter_like_for_like, load_ranks


def _load_agg(results_dir: str, model: str, metric: str, window: str, pred_range: str | None):
    agg_dir = os.path.join(results_dir, 'pairwise_aggregates')
    if pred_range is None:
        pred_tag = 'none'
    else:
        pred_tag = pred_range
    path = os.path.join(agg_dir, f"agg_{model}_{metric}_{window}_{pred_tag}.npz")
    if not os.path.exists(path):
        print(f"[warn] Aggregate NPZ not found: {path}")
        return None
    try:
        data = np.load(path)
    except Exception as exc:
        print(f"[warn] Failed to load NPZ {path}: {exc}")
        return None
    return {k: data[k] for k in data.files}


def _pcolormesh_from_counts(ax, x_edges, y_edges, counts, cmap='Reds', vmin=None, vmax=None):
    nx = len(x_edges) - 1
    ny = len(y_edges) - 1
    C = np.asarray(counts)
    if C.shape == (ny, nx):
        C_plot = C
    elif C.shape == (nx, ny):
        C_plot = C.T
    else:
        raise ValueError(
            f"counts has shape {C.shape}, but expected either {(ny, nx)} or {(nx, ny)} given edges lengths."
        )
    return ax.pcolormesh(x_edges, y_edges, C_plot, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)


def plot_hex_similarity_vs_tanimoto_agg(results_dir, plots_dir, model, metric, window, pred_range, setup):
    agg = _load_agg(results_dir, model, metric, window, pred_range)
    if not agg or 'hex_tan_score' not in agg:
        print(f"Hexbin: no aggregates for model={model}.")
        return
    tan_e = agg['tan_edges']
    sc_e = agg['score_edges']
    cnt = agg['hex_tan_score']
    fig, ax = plt.subplots(figsize=(6, 4.5))
    pm = _pcolormesh_from_counts(ax, sc_e, tan_e, cnt)
    cb = fig.colorbar(pm, ax=ax)
    cb.set_label('Count')
    ax.set_xlim(tan_e[0], tan_e[-1])
    ax.set_ylim(sc_e[0], sc_e[-1])
    ax.set_xlabel('Tanimoto similarity')
    ax.set_ylabel(f'{metric} (pred vs exp)')
    ax.set_title(f"{_display_model_name(model)}: {metric} vs Tanimoto — {pretty_window(window)} cm$^{{-1}}$")
    stem = f"hex_{metric}_vs_tanimoto_{model}_{window}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    savefig(fig, plots_dir, stem)


def plot_binned_median_vs_tanimoto_agg(results_dir, plots_dir, models, metric, window, pred_range, setup, bins_override: int | None = None):
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    any_line = False
    for m in models:
        agg = _load_agg(results_dir, m, metric, window, pred_range)
        if not agg or 'tan_median_centers' not in agg or 'tan_median' not in agg:
            print(f"Binned median: aggregates missing for model={m}.")
            continue
        centers = agg['tan_median_centers']
        med = agg['tan_median']
        cnt = agg['tan_median_counts'] if 'tan_median_counts' in agg else None
        if bins_override and bins_override < len(centers):
            group = int(np.floor(len(centers) / bins_override))
            centers = centers.reshape(-1, group).mean(axis=1)
            med = med.reshape(-1, group)
            if cnt is not None:
                cnt = cnt.reshape(-1, group)
                with np.errstate(divide='ignore', invalid='ignore'):
                    med = (med * cnt).sum(axis=1) / np.maximum(cnt.sum(axis=1), 1)
            else:
                med = np.nanmedian(med, axis=1)
        ax.plot(centers, med, marker='o', label=_display_model_name(m))
        any_line = True
    if not any_line:
        plt.close(fig)
        print('Binned median: nothing to plot.')
        return
    ax.set_xlabel('Tanimoto (bin center)')
    ax.set_ylabel(f'Median {metric}')
    ax.set_ylim(0, 1)
    ax.set_title(f"Median {metric} vs Tanimoto — {pretty_window(window)} cm$^{{-1}}$")
    ax.legend(frameon=False)
    stem = f"binned_median_{metric}_vs_tanimoto_{window}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    savefig(fig, plots_dir, stem)


def plot_empirical_ceiling_agg(results_dir, plots_dir, model, metric, window, pred_range, setup):
    agg = _load_agg(results_dir, model, metric, window, pred_range)
    if not agg or 'hex_emp_score' not in agg:
        print(f"Empirical: no aggregates for model={model}.")
        return
    emp_e = agg['emp_edges']
    sc_e = agg['score_edges']
    cnt = agg['hex_emp_score']
    fig, ax = plt.subplots(figsize=(5, 2.5))
    pm = _pcolormesh_from_counts(ax, emp_e, sc_e, cnt)
    fig.colorbar(pm, ax=ax, label='Count')
    lims = [0, 1]
    ax.plot(lims, lims, color='k', lw=1, alpha=0.25)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Empirical score (exp vs exp)')
    ax.set_ylabel('Predicted score (pred vs exp)')
    ax.set_title('Predicted vs empirical scores')
    stem = f"empirical_ceiling_{metric}_{model}_{window}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    savefig(fig, plots_dir, stem)


def _roc_pr_from_hists(pos_hist: np.ndarray, neg_hist: np.ndarray, edges: np.ndarray):
    assert len(pos_hist) == len(neg_hist) == (len(edges) - 1)
    P = float(pos_hist.sum())
    N = float(neg_hist.sum())
    if P == 0 or N == 0:
        return None

    pos_le = np.concatenate([[0], np.cumsum(pos_hist)])
    neg_le = np.concatenate([[0], np.cumsum(neg_hist)])
    TP = P - pos_le
    FP = N - neg_le
    TPR = TP / P
    FPR = FP / N
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where((TP + FP) > 0, TP / (TP + FP), 1.0)
    recall = TPR
    return {
        'fpr': FPR,
        'tpr': TPR,
        'recall': recall,
        'precision': precision,
        'thresholds': edges,
    }


def plot_micro_roc_pr_agg(results_dir, plots_dir, models, metric, window, pred_range, setup):
    curves = []
    for m in models:
        agg = _load_agg(results_dir, m, metric, window, pred_range)
        if not agg or 'pos_hist' not in agg or 'neg_hist' not in agg or 'roc_edges' not in agg:
            print(f"ROC/PR: aggregates missing for model={m}.")
            continue
        out = _roc_pr_from_hists(
            agg['pos_hist'].astype(float),
            agg['neg_hist'].astype(float),
            agg['roc_edges'].astype(float),
        )
        if out is None:
            print(f"ROC/PR: degenerate class balance for model={m}.")
            continue
        fpr, tpr, auc_val, rec, prec, ap = out
        curves.append((m, fpr, tpr, auc_val, rec, prec, ap))
    if not curves:
        print('ROC/PR: nothing to plot.')
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for (m, fpr, tpr, auc_val, _, _, _) in curves:
        ax.plot(fpr, tpr, label=f"{_display_model_name(m)}  (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f"ROC — {pretty_window(window)} cm$^{{-1}}$ ({metric})")
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(frameon=False)
    stem = f"roc_overlay_{metric}_{window}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    savefig(fig, plots_dir, stem)

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for (m, _, _, _, rec, prec, ap) in curves:
        ax.plot(rec, prec, label=f"{_display_model_name(m)}  (AP={ap:.3f})")
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f"Precision–Recall — {pretty_window(window)} cm$^{{-1}}$ ({metric})")
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(frameon=False)
    stem = f"pr_overlay_{metric}_{window}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    savefig(fig, plots_dir, stem)


def plot_macro_auc_from_ranks(
    results_dir,
    plots_dir,
    metric,
    window,
    pred_range,
    setup,
    suffix,
    models_requested,
    *,
    phase: str | None = None,
):
    r = load_ranks(results_dir, suffix, phase=phase)
    if r is None or r.empty:
        print('Macro AUC: no true_ranks CSV found.')
        return
    r = _filter_like_for_like(r, metric, window, pred_range, setup, phase=phase)
    if r.empty:
        print('Macro AUC: no rows after like-for-like filter.')
        return
    r = r.dropna(subset=['true_rank', 'cand_count'])
    r = r[r['cand_count'] > 1].copy()
    if r.empty:
        print('Macro AUC: no valid queries (cand_count <= 1).')
        return

    r['auc_q'] = 1.0 - (r['true_rank'] - 1) / (r['cand_count'] - 1)
    r['auc_q'] = r['auc_q'].clip(0, 1)

    available = list(r['model'].unique())
    models_in = _resolve_models_for_plot(available, models_requested, cfg.MODEL_ORDER, context='macro AUC')
    if not models_in:
        print('Macro AUC: no models available after applying selection.')
        return
    s = r[r['model'].isin(models_in)].groupby('model', as_index=False)['auc_q'].mean()
    s = s.set_index('model').reindex(models_in)

    window_val = r['wavenumber_range'].iloc[0] if 'wavenumber_range' in r.columns else (window or '')
    vals = s['auc_q'].values

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(models_in))
    ax.bar(x, vals)
    ax.set_xticks(x)
    ax.set_xticklabels([_display_model_name(m) for m in models_in], rotation=15, ha='right')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_ylabel('Macro ROC-AUC (query-averaged)')
    ax.set_title(f"Macro AUC — {pretty_window(window_val)} cm$^{{-1}}$ ({metric})")
    for xi, v in zip(x, vals):
        if pd.notnull(v):
            ax.text(xi, v + 0.02, f"{v:.3f}", ha='center', va='bottom', fontsize=10)
    stem = f"macro_auc_bars_{metric}_{window_val}"
    if pred_range:
        stem += f"_pr{pred_range}"
    if setup and setup != 'any':
        stem += f"_{setup}"
    if suffix:
        stem += f"{suffix}"
    savefig(fig, plots_dir, stem)
