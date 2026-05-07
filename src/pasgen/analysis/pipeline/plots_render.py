#!/usr/bin/env python3
"""
Plot suite (aggregate-only; compatible with fast pipeline)
==========================================================

Adds bootstrap error bars for stratified bars (Top/Bottom subsets).

Works with files produced by your aggregate writer:
  - CSVs in {results_dir}/: summary_accuracy.csv, summary_accuracy_k.csv,
    raw_mean_metrics.csv, true_ranks.csv, pretrain_lift.csv (+ any stratified CSVs you made)
  - NPZ plot primitives in {results_dir}/pairwise_aggregates/agg_{model}_{metric}_{window}_{pred}.npz

Generates PDF outputs in --plots_dir for:
  heatmap (models × windows),
  top1, mean, pretrain, stratified (with CI), topk (+broken-x),
  hex (tanimoto vs score), binned median (score vs tanimoto),
  empirical (empirical exp–exp vs predicted score),
  winrate (from ranks), rocpr (from pos/neg score hists),
  macroauc (from ranks).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_bars import (
    plot_mean_metric_by_model,
    plot_pretrain_lift,
    plot_stratified_top_bottom_from_ranks,
    plot_top1_by_model,
)
from pasgen.analysis.pipeline.plots_common import build_suffix
from pasgen.analysis.pipeline.plots_curves import plot_topk_curves, plot_topk_curves_broken_x
from pasgen.analysis.pipeline.plots_heatmaps import plot_models_phase_heatmap, plot_models_windows_heatmap
from pasgen.analysis.pipeline.plots_similarity import (
    plot_binned_median_vs_tanimoto_agg,
    plot_empirical_ceiling_agg,
    plot_hex_similarity_vs_tanimoto_agg,
    plot_micro_roc_pr_agg,
    plot_macro_auc_from_ranks,
)
from pasgen.analysis.pipeline.plots_winrate import plot_winrate_matrix
from pasgen.analysis.pipeline.plots_io import load_ranks


def _prepare_descriptor_splits(
    table_path: str,
    descriptors: Sequence[str],
    id_col: str,
    percent: float,
) -> dict[str, dict[str, Any]]:
    if not descriptors:
        return {}
    if percent <= 0.0 or percent >= 50.0:
        raise ValueError("--descriptor_percent must lie within (0, 50).")
    df = pd.read_csv(table_path)
    if id_col not in df.columns:
        raise ValueError(f"Descriptor CSV {table_path} must contain column '{id_col}'.")
    ids = pd.to_numeric(df[id_col], errors='coerce').astype('Int64')
    df = df.assign(__id=ids).dropna(subset=['__id']).copy()
    df['__id'] = df['__id'].astype(int)
    if df.empty:
        raise ValueError(f"No valid '{id_col}' entries remain after cleaning {table_path}.")

    splits: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for desc in descriptors:
        key = desc.lower()
        if key in seen:
            continue
        seen.add(key)
        if desc not in df.columns:
            print(f"[warn] Descriptor column '{desc}' missing in {table_path}; skipping stratified plot fallback.")
            continue
        series = pd.to_numeric(df[desc], errors='coerce')
        working = pd.DataFrame({'id': df['__id'], 'value': series}).dropna(subset=['value'])
        if working.empty:
            print(f"[warn] Descriptor '{desc}' has no numeric rows after cleaning; skipping.")
            continue
        values = working['value'].to_numpy(dtype=float)
        lo = float(np.nanpercentile(values, percent))
        hi = float(np.nanpercentile(values, 100.0 - percent))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            uniq = np.unique(values[np.isfinite(values)])
            greater = uniq[uniq > lo]
            lesser = uniq[uniq < hi]
            hi_adj = float(greater[0]) if greater.size else float('nan')
            lo_adj = float(lesser[-1]) if lesser.size else float('nan')
            if np.isfinite(hi_adj) and hi_adj > lo:
                hi = hi_adj
            elif np.isfinite(lo_adj) and lo_adj < hi:
                lo = lo_adj
            else:
                print(
                    f"[warn] Descriptor '{desc}' has degenerate percentiles (lo={lo:.3g}, hi={hi:.3g}); skipping."
                )
                continue
        bot_ids = working.loc[working['value'] <= lo, 'id'].astype(int).unique()
        top_ids = working.loc[working['value'] >= hi, 'id'].astype(int).unique()
        if bot_ids.size == 0 or top_ids.size == 0:
            print(f"[warn] Descriptor '{desc}' lacks sufficient IDs for stratified splits; skipping.")
            continue
        splits[key] = {
            'descriptor': desc,
            'bottom_ids': bot_ids,
            'top_ids': top_ids,
            'lo': lo,
            'hi': hi,
            'n_bottom': int(bot_ids.size),
            'n_top': int(top_ids.size),
        }
    return splits


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Plot suite (aggregate-aware; no pairwise CSVs).")
    ap.add_argument('--results_dir', default='./data', help='Directory with CSVs and pairwise_aggregates/')
    ap.add_argument('--plots_dir', default='analysis/pipeline/plots', help='Output directory for figures.')
    ap.add_argument('--metric', choices=['cosine', 'sis', 'cauchy'], default='cosine',
                    help='cosine->masked_cosine, sis->masked_sis, cauchy->masked_cauchy')
    ap.add_argument('--window', default='500_3500', help='wavenumber_range, e.g. 500_3500 or 500_1800_2500_3500')
    ap.add_argument('--pred_range', default='500_3500', help='pred_range, e.g. 500_3500')
    ap.add_argument('--setup', choices=['any', 'exp-only', 'pretrain-ft'], default='any')
    ap.add_argument('--aggregate', choices=['mean', 'median', 'min', 'max', 'first'], default='mean')
    ap.add_argument('--rank_agg', choices=['mean', 'min', 'max'], default='mean')
    ap.add_argument('--phase', choices=['gas', 'liquid', 'solid'], default=None,
                    help='Filter plots to a specific experimental phase.')
    ap.add_argument('--fold', type=int, default=None,
                    help="Filter all CSV-based analyses to a specific fold ID (requires fold column).")
    ap.add_argument('--fold_column', default='fold', help="Column to use when applying --fold filtering.")

    ap.add_argument('--subset', default=None, help='Subset label used by analysis (optional, for suffixed CSVs)')
    ap.add_argument('--empirical_basis', choices=['none', 'auto', 'sis', 'cosine', 'cauchy'], default='none')
    ap.add_argument('--empirical_min', type=float, default=None)
    ap.add_argument('--empirical_max', type=float, default=None)

    ap.add_argument('--plots', default='all',
                    help='Comma list: heatmap,heatmap_phase,top1,mean,pretrain,stratified,topk,hex,binned,empirical,winrate,rocpr,macroauc,all')
    ap.add_argument('--descriptors', default=','.join([
        'tpsa', 'logp', 'hbd', 'hba', 'mw_exact', 'n_heavy', 'n_valence_e',
        'n_halogens', 'n_s', 'n_p',
        'n_arom_rings', 'n_arom_hetero', 'n_arom_carb',
        'n_sat_rings', 'n_aliph_hetero', 'n_aliph_carb',
        'frac_heavy_atoms_in_ring', 'frac_heavy_atoms_in_aliphatic_ring',
        'bertz', 'balabanJ', 'hallkier',
        'kappa1', 'kappa2', 'kappa3', 'chi0v', 'chi1v',
        'frac_sp3', 'rot_bonds',
        'rgyr', 'asphericity', 'eccentricity', 'isf', 'npr1', 'npr2', 'pbf',
        'dipole_gasteiger',
        'n_stereo_centers', 'n_stereo_centers_unspec', 'n_bridgeheads', 'n_spiro',
        'pmi1', 'pmi2', 'pmi3', 'mmff_e',
        'max_pairwise_rmsd', 'median_pairwise_rmsd', 'conf_energy_iqr',
        'n_intra_hbond', 'n_pi_pairs', 'polar_pair_frac_le_3p5',
        'median_ring_plane_rmsd'
    ]))
    ap.add_argument('--models', default=",".join(cfg.MODEL_ORDER), help='Comma list of model names to plot.')
    ap.add_argument('--descriptor_table', default=None, help='CSV with per-molecule descriptors (requires --descriptor_id_col).')
    ap.add_argument('--descriptor_id_col', default='ID', help='Column in --descriptor_table containing molecule IDs.')
    ap.add_argument('--descriptor_percent', type=float, default=20.0, help='Percentile for top/bottom descriptor splits (0-50).')
    ap.add_argument('--topk_sig_pair', default=None,
                    help='Optional: modelA,modelB to mark per-k significance on Top-k curves using paired bootstrap over true_ranks.')
    ap.add_argument('--topk_sig_ci', type=float, default=None, help='CI level for Top-k paired significance markers (defaults to --bootstrap_ci).')
    ap.add_argument('--topk_error_mode', choices=['bootstrap', 'fold'], default='fold',
                    help='How to derive error bars on Top-k curves: per-query bootstrap or across-fold variation.')
    ap.add_argument('--heat_windows', default='1000_1800,500_1800,500_1800_2500_3500,500_3500',
                    help="Comma list of window keys to include and order for the heatmap. If omitted, auto-detected.")
    ap.add_argument('--heat_cmap', default='Reds', help='Matplotlib colormap name for heatmap')
    ap.add_argument('--phase_window', default='500_3500', help='Window key to use for the phase heatmap (default 500_3500).')
    ap.add_argument('--binned_median_bins', type=int, default=None,
                    help='If set, downsample tan bins to this many for plotting only')
    ap.add_argument('--bootstrap_iters', type=int, default=1000)
    ap.add_argument('--bootstrap_ci', type=float, default=95.0)
    ap.add_argument('--bootstrap_seed', type=int, default=0)
    ap.add_argument('--did_model_3d', default='painn_painn_e128_h256_s32_i6_fix20260403',
                    help='Model considered as A in difference-in-differences analyses (for example, PaiNN).')
    ap.add_argument('--did_model_2d', default='mpnn_mpnn_e128_h256_s32_m4',
                    help='Model considered as B in difference-in-differences analyses (for example, MPNN).')
    return ap


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    _run_from_namespace(args)


def _run_from_namespace(args: argparse.Namespace) -> None:
    cfg.FOLD_FILTER = args.fold
    cfg.FOLD_COLUMN = args.fold_column
    if cfg.FOLD_FILTER is not None:
        print(f"[info] Applying fold filter: {cfg.FOLD_FILTER} (column '{cfg.FOLD_COLUMN}')")

    metric_map = {'cosine': 'masked_cosine', 'sis': 'masked_sis', 'cauchy': 'masked_cauchy'}
    metric = metric_map[args.metric]
    plots = [p.strip().lower() for p in args.plots.split(',')]
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    dedup_models: list[str] = []
    for m in models:
        if m in cfg.SKIP_MODELS:
            continue
        if m not in dedup_models:
            dedup_models.append(m)
    models = dedup_models
    descriptors = [d.strip() for d in args.descriptors.split(',') if d.strip()]
    window, pred_range, setup = args.window, args.pred_range, args.setup
    emp_min, emp_max = args.empirical_min, args.empirical_max
    phase = args.phase.lower() if args.phase else None

    suffix = build_suffix(args.subset, args.empirical_basis, emp_min, emp_max)
    plots_path = Path(args.plots_dir)
    if phase and plots_path.name.lower() != phase:
        plots_path = plots_path / phase
    plots_dir = str(plots_path)

    if 'all' in plots:
        plots = ['heatmap', 'heatmap_phase', 'top1', 'mean', 'pretrain', 'stratified', 'topk',
                 'hex', 'binned', 'empirical', 'winrate', 'rocpr', 'macroauc']

    if 'heatmap' in plots:
        plot_models_windows_heatmap(
            args.results_dir,
            plots_dir,
            metric,
            args.pred_range,
            setup,
            suffix,
            windows=args.heat_windows,
            cmap_name=args.heat_cmap,
            phase=phase,
            models_requested=models,
        )

    if 'heatmap_phase' in plots:
        plot_models_phase_heatmap(
            args.results_dir,
            plots_dir,
            metric,
            args.pred_range,
            setup,
            suffix,
            cmap_name=args.heat_cmap,
            models_requested=models,
            window=args.phase_window,
        )

    if 'top1' in plots:
        plot_top1_by_model(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            setup,
            args.aggregate,
            suffix,
            phase=phase,
            models_requested=models,
        )

    if 'mean' in plots and not phase:
        plot_mean_metric_by_model(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            setup,
            args.aggregate,
            suffix,
            models_requested=models,
        )
    elif 'mean' in plots and phase:
        print('Skipping mean-metric bars (phase filtering requires per-query metric data).')

    if 'pretrain' in plots and not phase:
        plot_pretrain_lift(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            args.aggregate,
            suffix,
            models_requested=models,
        )
    elif 'pretrain' in plots and phase:
        print('Skipping pretrain lift (phase filtering not supported).')

    descriptor_splits: dict[str, dict[str, Any]] | None = None
    base_ranks_for_strat: pd.DataFrame | None = None
    if 'stratified' in plots and args.descriptor_table:
        try:
            descriptor_splits = _prepare_descriptor_splits(
                args.descriptor_table,
                descriptors,
                args.descriptor_id_col,
                args.descriptor_percent,
            )
            if descriptor_splits:
                base_ranks_for_strat = load_ranks(args.results_dir, suffix, phase=phase)
                if base_ranks_for_strat is None or base_ranks_for_strat.empty:
                    print('[warn] Failed to load base true_ranks for stratified fallback; disabling descriptor table fallback.')
                    base_ranks_for_strat = None
                    descriptor_splits = None
        except FileNotFoundError:
            print(f"[warn] Descriptor table not found: {args.descriptor_table}")
        except Exception as exc:
            print(f"[warn] Could not prepare descriptor splits: {exc}")
            descriptor_splits = None
            base_ranks_for_strat = None

    if 'stratified' in plots:
        for desc in descriptors:
            plot_stratified_top_bottom_from_ranks(
                args.results_dir,
                plots_dir,
                desc,
                metric,
                window,
                pred_range,
                setup,
                suffix,
                bootstrap_iters=args.bootstrap_iters,
                bootstrap_ci=args.bootstrap_ci,
                bootstrap_seed=args.bootstrap_seed,
                did_model_3d=args.did_model_3d,
                did_model_2d=args.did_model_2d,
                phase=phase,
                models_requested=models,
                descriptor_splits=descriptor_splits,
                base_ranks=base_ranks_for_strat,
            )

    if 'topk' in plots:
        sig_pair = None
        if args.topk_sig_pair:
            parts = [p.strip() for p in args.topk_sig_pair.split(',') if p.strip()]
            if len(parts) == 2:
                sig_pair = (parts[0], parts[1])
        plot_topk_curves(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            setup,
            args.aggregate,
            models,
            suffix,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_ci=args.bootstrap_ci,
            bootstrap_seed=args.bootstrap_seed,
            sig_pair=sig_pair,
            sig_ci=args.topk_sig_ci,
            phase=phase,
            error_mode=args.topk_error_mode,
        )
        if not phase:
            plot_topk_curves_broken_x(
                args.results_dir,
                plots_dir,
                metric,
                window,
                pred_range,
                setup,
                args.aggregate,
                models,
                suffix,
                error_mode=args.topk_error_mode,
            )

    if 'hex' in plots and not phase:
        for m in models:
            plot_hex_similarity_vs_tanimoto_agg(args.results_dir, plots_dir, m, metric, window, pred_range, setup)
    elif 'hex' in plots and phase:
        print('Skipping hex plots (phase filtering not supported for aggregated histograms).')

    if 'binned' in plots and not phase:
        plot_binned_median_vs_tanimoto_agg(
            args.results_dir,
            plots_dir,
            models,
            metric,
            window,
            pred_range,
            setup,
            bins_override=args.binned_median_bins,
        )
    elif 'binned' in plots and phase:
        print('Skipping binned-median plots (phase filtering not supported for aggregated histograms).')

    if 'empirical' in plots and not phase:
        for m in models:
            plot_empirical_ceiling_agg(args.results_dir, plots_dir, m, metric, window, pred_range, setup)
    elif 'empirical' in plots and phase:
        print('Skipping empirical ceiling plots (phase filtering not supported for aggregated histograms).')

    if 'winrate' in plots:
        plot_winrate_matrix(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            setup,
            suffix,
            models,
            rank_aggregate=args.rank_agg,
            phase=phase,
        )

    if 'rocpr' in plots and not phase:
        plot_micro_roc_pr_agg(args.results_dir, plots_dir, models, metric, window, pred_range, setup)
    elif 'rocpr' in plots and phase:
        print('Skipping ROC/PR overlays (phase filtering not supported for aggregated histograms).')

    if 'macroauc' in plots:
        plot_macro_auc_from_ranks(
            args.results_dir,
            plots_dir,
            metric,
            window,
            pred_range,
            setup,
            args.rank_agg,
            suffix,
            phase=phase,
            models_requested=models,
        )


def run_with_options(options: Mapping[str, Any]) -> None:
    parser = build_arg_parser()
    args = parser.parse_args([])
    list_join_keys = {'plots', 'models', 'descriptors', 'heat_windows'}
    for key, value in options.items():
        if key not in vars(args):
            raise ValueError(f"Unrecognized plots option: {key}")
        if key in list_join_keys and isinstance(value, (list, tuple)):
            value = ','.join(str(v) for v in value)
        setattr(args, key, value)
    _run_from_namespace(args)


if __name__ == "__main__":
    main()
