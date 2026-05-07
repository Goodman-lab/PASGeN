#!/usr/bin/env python3
"""Assemble a multi-panel stratified Top-1 bar plot directly from ranks."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline.plots_bars import _compute_stratified_payload, render_stratified_bar
from pasgen.analysis.pipeline.plots_common import build_suffix
from pasgen.analysis.pipeline.plots_io import load_ranks
from pasgen.analysis.pipeline.plots_render import _prepare_descriptor_splits


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compose a panel of stratified Top-1 bar plots.")
    ap.add_argument("--results_dir", default="analysis/pipeline/data", help="Directory containing summary CSVs.")
    ap.add_argument(
        "--descriptors",
        required=True,
        help="Comma list of descriptor names, e.g. frac_sp3,hallkier,...",
    )
    ap.add_argument("--metric", default="masked_cosine", help="Metric key (default masked_cosine).")
    ap.add_argument("--window", default="500_3500", help="Wavenumber window key.")
    ap.add_argument("--pred_range", default="500_3500", help="Prediction range key.")
    ap.add_argument("--setup", default="any", help="Setup label (any, exp-only, pretrain-ft).")
    ap.add_argument("--subset", default=None, help="Subset label suffix (optional).")
    ap.add_argument("--empirical_basis", default="none", help="Empirical suffix basis.")
    ap.add_argument("--empirical_min", type=float, default=None)
    ap.add_argument("--empirical_max", type=float, default=None)
    ap.add_argument("--phase", default=None, help="Optional phase filter (gas/liquid/solid).")
    ap.add_argument(
        "--models",
        default="painn_painn_e128_h256_s32_i6_10_folds_fix20260403,mpnn_mpnn_e128_h256_s32_m4_10_folds",
    )
    ap.add_argument("--descriptor_table", required=True, help="CSV with descriptor values (must include ID col).")
    ap.add_argument("--descriptor_id_col", default="ID", help="ID column name in descriptor table.")
    ap.add_argument("--descriptor_percent", type=float, default=20.0, help="Percentile for top/bottom splits.")
    ap.add_argument("--bootstrap_iters", type=int, default=5000)
    ap.add_argument("--bootstrap_ci", type=float, default=95.0)
    ap.add_argument("--bootstrap_seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=1, help="Top-k cutoff (default 1).")
    ap.add_argument("--output", default="manuscript/figures/descriptor_stratified_panel.pdf")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--figsize", default="8,6", help="Figure size in inches formatted as 'width,height'.")
    ap.add_argument("--ncols", type=int, default=2, help="Number of columns in the panel (default 2).")
    ap.add_argument("--fold", type=int, default=None, help="Optional fold filter.")
    ap.add_argument("--fold_column", default="fold", help="Fold column name for filtering.")
    return ap.parse_args()


def _parse_figsize(spec: str) -> tuple[float, float]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Invalid figsize specification: {spec!r}")
    return float(parts[0]), float(parts[1])


def main() -> None:
    args = parse_args()
    cfg.FOLD_FILTER = args.fold
    cfg.FOLD_COLUMN = args.fold_column

    descriptors = [d.strip() for d in args.descriptors.split(",") if d.strip()]
    if not descriptors:
        raise SystemExit("No descriptors supplied.")
    figsize = _parse_figsize(args.figsize)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    suffix = build_suffix(args.subset, args.empirical_basis, args.empirical_min, args.empirical_max)
    descriptor_splits = _prepare_descriptor_splits(
        args.descriptor_table,
        descriptors,
        args.descriptor_id_col,
        args.descriptor_percent,
    )
    if not descriptor_splits:
        raise SystemExit("No descriptor splits available.")

    base_ranks = load_ranks(args.results_dir, suffix, phase=(args.phase.lower() if args.phase else None))
    if base_ranks is None or base_ranks.empty:
        raise SystemExit("Failed to load base true_ranks for stratified composite.")

    ncols = max(1, args.ncols)
    nrows = math.ceil(len(descriptors) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if isinstance(axes, np.ndarray):
        axes_list = axes.ravel().tolist()
    elif isinstance(axes, (list, tuple)):
        axes_list = list(axes)
    else:
        axes_list = [axes]

    for ax in axes_list[len(descriptors) :]:
        ax.axis("off")

    for idx, (ax, descriptor) in enumerate(zip(axes_list, descriptors)):
        payload_result = _compute_stratified_payload(
            args.results_dir,
            descriptor,
            args.metric,
            args.window,
            args.pred_range,
            args.setup,
            suffix,
            descriptor_splits,
            base_ranks,
            k=args.k,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_ci=args.bootstrap_ci,
            bootstrap_seed=args.bootstrap_seed,
            phase=(args.phase.lower() if args.phase else None),
            models_requested=models,
        )
        if payload_result is None:
            ax.axis("off")
            continue
        payload, _, _ = payload_result
        row = idx // ncols
        col = idx % ncols
        show_ylabel = col == 0
        show_xlabel = row == (nrows - 1)
        legend = idx == 0
        render_stratified_bar(
            ax,
            payload,
            show_xlabel=show_xlabel,
            show_ylabel=show_ylabel,
            title_variant='descriptor',
            legend=legend,
        )

    plt.subplots_adjust(
        wspace=0.08,
        hspace=0.18,
        left=0.08,
        right=0.995,
        top=0.92,
        bottom=0.08,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved composite: {out_path}")


if __name__ == "__main__":
    main()
