#!/usr/bin/env python3
"""Compare spectra predicted by two models against experiment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import types
from typing import Optional

try:
    import dotenv  # type: ignore
except Exception:
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *_, **__: None
    sys.modules["dotenv"] = dotenv
else:
    dotenv.load_dotenv()

from pasgen.paths import repo_root
from pasgen.analysis.pipeline.plots_fast import (  # noqa: E402
    SpectraBatch,
    fft_convolve_same_batch,
    gaussian_kernel,
    load_model_arrays,
    cosine_scores_block,
    sis_scores_block,
)

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem import rdDepictor

    HAS_RDKIT = True
except Exception as exc:  # pragma: no cover - RDKit optional
    raise SystemExit(
        "RDKit is required for structure rendering in plot_model_comparison.py. "
        "Install rdkit-pypi or a compatible build and rerun."
    ) from exc

try:
    from PIL import Image

    HAS_PIL = True
except Exception:  # pragma: no cover - PIL optional
    HAS_PIL = False

DEFAULT_MPNN_MODEL = "mpnn_mpnn_e128_h256_s32_m4_10_folds"
DEFAULT_PAINN_MODEL = "painn_painn_e128_h256_s32_i6_10_folds_fix20260403"
DEFAULT_METRIC = "masked_cosine"
DEFAULT_PRED_RANGE = "500_3500"
DEFAULT_WINDOW = "500_3500"
DEFAULT_OUTPUT_DIR = Path("analysis/pipeline/plots/comparison_plots")
DEFAULT_TRUE_RANKS = Path("analysis/pipeline/data_painn_manuscript/true_ranks.csv")
CALCULATIONS_DIR = os.getenv("CALCULATIONS_DIR")
DEFAULT_MOLS_DIR = (
    Path(CALCULATIONS_DIR) / "mols"
    if CALCULATIONS_DIR
    else Path(repo_root()) / "data" / "ir" / "nist" / "mols"
)

MODEL_DISPLAY = {
    "mpnn_mpnn_e128_h256_s32_m4_10_folds": "MPNN",
    "painn_painn_e128_h256_s32_i6_10_folds_fix20260403": "PaiNN",
}

DEFAULT_STRUCTURE_COORDS = (0.6, 0.5)
STRUCTURE_ZOOM = 0.8
DEFAULT_LEGEND_LOC = "upper right"
DEFAULT_INFO_BOX_COORDS = (0.98, 0.98)


def parse_window_ranges(window: str) -> list[tuple[int, int]]:
    parts = [int(x) for x in window.split("_") if x]
    if len(parts) % 2 != 0:
        raise ValueError(f"Window '{window}' must contain an even number of bounds.")
    return [(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]


def window_label(window: str) -> str:
    parts = [int(x) for x in window.split("_") if x]
    if len(parts) == 2:
        return f"{parts[0]}-{parts[1]}"
    return "-".join(str(p) for p in parts)


def masked_cosine(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float | None:
    mask_bool = mask.astype(bool)
    valid = mask_bool & np.isfinite(a) & np.isfinite(b)
    if not np.any(valid):
        return None
    a_sel = a[valid]
    b_sel = b[valid]
    denom = float(np.linalg.norm(a_sel) * np.linalg.norm(b_sel))
    if denom == 0.0:
        return None
    return float(np.dot(a_sel, b_sel) / denom)


def load_batch(
    pasgen_dir: Path,
    model: str,
    pred_range: str,
    loss_function: str,
    windows: list[tuple[int, int]],
) -> SpectraBatch:
    return load_model_arrays(
        str(pasgen_dir),
        model,
        pred_range,
        loss_function,
        windows,
    )


def compute_similarity(
    metric: str,
    batch: SpectraBatch,
    idx: int,
    sis_pred: np.ndarray | None,
    sis_truth: np.ndarray | None,
    sigma: float,
) -> float | None:
    mask = batch.mask[idx]
    if metric == "masked_cosine":
        return masked_cosine(batch.y_true[idx], batch.y_pred[idx], mask)
    if metric == "masked_cauchy":
        cos = masked_cosine(batch.y_true[idx], batch.y_pred[idx], mask)
        return None if cos is None else float(cos * cos)
    if metric == "masked_sis":
        if sis_pred is None or sis_truth is None:
            dx = float(batch.x[1] - batch.x[0])
            kernel = gaussian_kernel(dx, sigma)
            sis = fft_convolve_same_batch(batch.y_pred, kernel)
            truth = fft_convolve_same_batch(batch.y_true, kernel)
        else:
            sis = sis_pred
            truth = sis_truth
        scores = sis_scores_block(
            sis[idx : idx + 1],
            truth[idx : idx + 1],
            batch.mask[idx : idx + 1],
        )
        return float(scores[0, 0])
    raise ValueError(f"Unsupported metric '{metric}'")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_ranks(
    ranks_csv: Path,
    models: Iterable[str],
    metric: str,
    wavenumber_key: str,
    pred_range: str,
) -> pd.DataFrame:
    df = pd.read_csv(ranks_csv)
    subset = df[
        (df["model"].isin(models))
        & (df["metric"] == metric)
        & (df["pred_range"] == pred_range)
        & (df["wavenumber_range"] == wavenumber_key)
    ][["model", "true_id", "true_rank", "phase"]]
    subset = subset.drop_duplicates(subset=["model", "true_id"], keep="first")
    return subset


def draw_structure_image(mol_id: int, mols_dir: Path, out_path: Path) -> bool:
    if not HAS_RDKIT:
        return False
    sdf_path = mols_dir / f"{mol_id}conf001.sdf"
    if not sdf_path.exists():
        return False
    try:
        mol = Chem.MolFromMolFile(str(sdf_path), sanitize=True, removeHs=False)
        if mol is None:
            return False
        mol = Chem.RemoveHs(mol, implicitOnly=False, updateExplicitCount=True)
        rdDepictor.Compute2DCoords(mol)
        Draw.MolToFile(mol, str(out_path), size=(250, 250))
        if HAS_PIL:
            try:
                img = Image.open(str(out_path)).convert('RGBA')
                datas = img.getdata()
                new_data = []
                for item in datas:
                    if item[0] > 250 and item[1] > 250 and item[2] > 250:
                        new_data.append((255, 255, 255, 0))
                    else:
                        new_data.append(item)
                img.putdata(new_data)
                img.save(str(out_path))
            except Exception:
                pass
        return True
    except Exception:
        return False


def render_comparison(
    ax: matplotlib.axes.Axes,
    x: np.ndarray,
    mask: np.ndarray,
    exp: np.ndarray,
    mpnn_pred: np.ndarray,
    dimenet_pred: np.ndarray,
    mpnn_sim: float | None,
    dimenet_sim: float | None,
    mpnn_rank: int | None,
    dimenet_rank: int | None,
    metric: str,
    true_id: int,
    model_labels: dict[str, str],
    phase: str | None,
    mol_img: Path | None,
    *,
    add_structure: bool,
    show_xlabel: bool,
    show_axis_legend: bool,
    show_ylabel: bool,
    info_box_coords: Tuple[float, float] | None,
    structure_coords: Tuple[float, float] | None,
    structure_zoom: float,
    legend_loc: str,
    subplot_label: str | None,
) -> None:
    mask_bool = mask.astype(bool)

    def apply_mask(arr: np.ndarray) -> np.ndarray:
        return np.where(mask_bool, arr, np.nan)

    ax.plot(
        x,
        apply_mask(exp),
        label="Experimental",
        color="black",
        linewidth=1.5,
        linestyle="--",
        alpha=0.9,
    )
    label_mpnn = model_labels["mpnn"]
    label_dim = model_labels["dimenet"]

    metric_key = metric.lower()
    metric_abbrev_lookup = {
        "cosine": "CS",
        "masked_cosine": "CS",
    }
    metric_abbrev = metric_abbrev_lookup.get(metric_key, metric.upper())

    mpnn_info = []
    if mpnn_rank is not None:
        mpnn_info.append(f"Rk={mpnn_rank}")
    if mpnn_sim is not None:
        mpnn_info.append(f"{metric_abbrev}={mpnn_sim:.3f}")
    dim_info = []
    if dimenet_rank is not None:
        dim_info.append(f"Rk={dimenet_rank}")
    if dimenet_sim is not None:
        dim_info.append(f"{metric_abbrev}={dimenet_sim:.3f}")
    ax.plot(
        x,
        apply_mask(mpnn_pred),
        label=label_mpnn,
        color="tab:blue",
        linewidth=1.5,
        linestyle="--",
        alpha=0.9,
    )
    ax.plot(
        x,
        apply_mask(dimenet_pred),
        label=label_dim,
        color="tab:orange",
        linewidth=1.5,
        linestyle="--",
        alpha=0.9,
    )

    ymin, ymax = ax.get_ylim()
    in_gap = False
    start_val = None
    for idx, flagged in enumerate(mask_bool):
        if not flagged and not in_gap:
            in_gap = True
            start_val = x[idx]
        elif flagged and in_gap:
            ax.axvspan(start_val, x[idx - 1], color="0.85", alpha=0.35, zorder=0.1)
            in_gap = False
            start_val = None
    if in_gap and start_val is not None:
        ax.axvspan(start_val, x[-1], color="0.85", alpha=0.35, zorder=0.1)
    ax.set_ylim(ymin, ymax)

    if show_xlabel:
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    else:
        ax.set_xlabel("")
    if show_ylabel:
        ax.set_ylabel("Normalised intensity")
    else:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    phase_label = phase if phase else "unknown"
    ax.set_title(f"{true_id} ({phase_label})")

    info_lines = []
    if mpnn_info:
        info_lines.append(f"{label_mpnn}: {', '.join(mpnn_info)}")
    if dim_info:
        info_lines.append(f"{label_dim}: {', '.join(dim_info)}")
    if info_lines:
        info_x, info_y = info_box_coords if info_box_coords else DEFAULT_INFO_BOX_COORDS
        ha = "right" if info_x >= 0.5 else "left"
        va = "top" if info_y >= 0.5 else "bottom"
        ax.text(
            info_x,
            info_y,
            "\n".join(info_lines),
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75, edgecolor="none"),
        )
    if show_axis_legend:
        ax.legend(loc=legend_loc or DEFAULT_LEGEND_LOC, fontsize=12)
    ax.grid(alpha=0.3)
    if subplot_label:
        ax.text(
            0.015,
            0.95,
            subplot_label,
            transform=ax.transAxes,
            fontsize=24,
            fontweight="bold",
            va="top",
            ha="left",
        )
    if add_structure and mol_img is not None and mol_img.exists():
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox

        arr_img = plt.imread(str(mol_img))
        coords = structure_coords if structure_coords else DEFAULT_STRUCTURE_COORDS
        imagebox = OffsetImage(arr_img, zoom=structure_zoom)
        ab = AnnotationBbox(
            imagebox,
            coords,
            xycoords="axes fraction",
            frameon=True,
            boxcoords="axes fraction",
            box_alignment=(0.5, 0.5),
            bboxprops=dict(facecolor="white", edgecolor="none", alpha=0),
        )
        ax.add_artist(ab)

    if not show_xlabel:
        ax.label_outer()


def plot_comparison(
    out_path: Path,
    x: np.ndarray,
    mask: np.ndarray,
    exp: np.ndarray,
    mpnn_pred: np.ndarray,
    dimenet_pred: np.ndarray,
    mpnn_sim: float | None,
    dimenet_sim: float | None,
    mpnn_rank: int | None,
    dimenet_rank: int | None,
    metric: str,
    true_id: int,
    model_labels: dict[str, str],
    phase: str | None,
    mol_img: Path | None,
    structure_coords: Tuple[float, float] | None,
    structure_zoom: float = STRUCTURE_ZOOM,
    info_box_coords: Tuple[float, float] | None = None,
    legend_loc: str = DEFAULT_LEGEND_LOC,
    subplot_label: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    render_comparison(
        ax,
        x,
        mask,
        exp,
        mpnn_pred,
        dimenet_pred,
        mpnn_sim,
        dimenet_sim,
        mpnn_rank,
        dimenet_rank,
        metric,
        true_id,
        model_labels,
        phase,
        mol_img,
        add_structure=mol_img is not None,
        show_xlabel=True,
        show_axis_legend=True,
        show_ylabel=True,
        info_box_coords=info_box_coords,
        structure_coords=structure_coords,
        structure_zoom=structure_zoom,
        legend_loc=legend_loc,
        subplot_label=subplot_label,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    if out_path.suffix.lower() == ".pdf":
        fig.savefig(out_path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_combined_comparison(
    out_path: Path,
    payloads: Iterable[Dict[str, Any]],
    metric: str,
    model_labels: dict[str, str],
) -> None:
    payload_list = list(payloads)
    n = len(payload_list)
    if n == 0:
        return
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig_width = 11
    fig_height = 3.6 * nrows
    fig, axes = plt.subplots(nrows, ncols, sharex=True, figsize=(fig_width, fig_height))
    axes = np.atleast_2d(axes)
    axes_flat = axes.flatten()
    for idx, (ax, payload) in enumerate(zip(axes_flat, payload_list)):
        row_idx = idx // ncols
        col_idx = idx % ncols
        render_comparison(
            ax,
            payload["x"],
            payload["mask"],
            payload["exp"],
            payload["mpnn_pred"],
            payload["dimenet_pred"],
            payload["mpnn_sim"],
            payload["dimenet_sim"],
            payload["mpnn_rank"],
            payload["dimenet_rank"],
            metric,
            payload["true_id"],
            model_labels,
            payload.get("phase"),
            payload.get("mol_img"),
            add_structure=payload.get("mol_img") is not None,
            show_xlabel=(row_idx == nrows - 1),
            show_axis_legend=False,
            show_ylabel=(col_idx == 0),
            info_box_coords=payload.get("info_box_coords"),
            structure_coords=payload.get("structure_coords"),
            structure_zoom=payload.get("structure_zoom", STRUCTURE_ZOOM),
            legend_loc=payload.get("legend_loc", DEFAULT_LEGEND_LOC),
            subplot_label=payload.get("subplot_label"),
        )
    for extra_ax in axes_flat[n:]:
        extra_ax.set_visible(False)
    for row_idx in range(nrows):
        row_axes = []
        start = row_idx * ncols
        for offset, ax in enumerate(axes_flat[start:start + ncols]):
            if start + offset >= n:
                continue
            if not ax.get_visible():
                continue
            row_axes.append(ax)
        if not row_axes:
            continue
        y_limits = [ax.get_ylim() for ax in row_axes]
        row_min = min(y[0] for y in y_limits)
        row_max = max(y[1] for y in y_limits)
        for ax in row_axes:
            ax.set_ylim(row_min, row_max)
    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    primary_ax = axes_flat[0] if axes_flat.size else None
    if primary_ax is not None:
        seen_labels: set[str] = set()
        for line in primary_ax.get_lines():
            label = line.get_label()
            if label.startswith("_"):
                continue
            if label in seen_labels:
                continue
            seen_labels.add(label)
            legend_handles.append(line)
            legend_labels.append(label)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            ncol=len(legend_handles),
            frameon=False,
            fontsize=16,
            handlelength=2.5,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    if out_path.suffix.lower() == ".pdf":
        fig.savefig(out_path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"[write] {out_path}")
    if out_path.suffix.lower() == ".pdf":
        print(f"[write] {out_path.with_suffix('.png')}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot spectra from two models alongside experiment.")
    parser.add_argument(
        "--true-id",
        type=int,
        nargs="+",
        default=None,
        help="One or more true structure IDs. If omitted, plots are generated for the full test set.",
    )
    parser.add_argument("--mpnn-model", default=DEFAULT_MPNN_MODEL, help="MPNN model identifier.")
    parser.add_argument("--painn-model", dest="dimenet_model", default=DEFAULT_PAINN_MODEL, help="PaiNN model identifier.")
    parser.add_argument("--dimenet-model", dest="dimenet_model", help=argparse.SUPPRESS)
    parser.add_argument("--metric", default=DEFAULT_METRIC, choices=["masked_cosine", "masked_cauchy", "masked_sis"])
    parser.add_argument("--pred_range", default=DEFAULT_PRED_RANGE)
    parser.add_argument("--loss_function", default="mse_pearson")
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument("--disagreements-only", action="store_true", help="Plot only molecules where model ranks differ.")
    parser.add_argument("--sis_sigma", type=float, default=10.0, help="Sigma used when metric=masked_sis.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pasgen_dir", type=Path, default=Path("."), help="Base PASGeN directory (default cwd).")
    parser.add_argument("--true_ranks_csv", type=Path, default=DEFAULT_TRUE_RANKS)
    parser.add_argument("--mols_dir", type=Path, default=DEFAULT_MOLS_DIR, help="Directory containing conf001 SDF files.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing plots.")
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=None,
        help="If provided, write a 2x3 grid comparison (up to six IDs) to this path.",
    )
    parser.add_argument(
        "--structure-coords",
        type=str,
        nargs="*",
        help="Optional per-ID structure positions as 'x,y' pairs matching the order of --true-id.",
    )
    parser.add_argument(
        "--structure-zooms",
        type=float,
        nargs="*",
        help="Optional per-ID structure inset zoom factors matching the order of --true-id.",
    )
    parser.add_argument(
        "--info-box-coords",
        type=str,
        nargs="*",
        help="Optional per-ID info box positions as 'x,y' pairs matching the order of --true-id.",
    )
    parser.add_argument(
        "--legend-locs",
        type=str,
        nargs="*",
        help="Optional per-ID legend locations (Matplotlib strings) matching the order of --true-id.",
    )
    parser.add_argument(
        "--subplot-labels",
        type=str,
        nargs="*",
        help="Optional per-ID subplot labels (e.g. a, b, c) matching the order of --true-id.",
    )
    args = parser.parse_args(argv)

    windows = parse_window_ranges(args.window)
    out_dir = ensure_dir(args.output_dir)

    batch_mpnn = load_batch(args.pasgen_dir, args.mpnn_model, args.pred_range, args.loss_function, windows)
    batch_dim = load_batch(args.pasgen_dir, args.dimenet_model, args.pred_range, args.loss_function, windows)

    mpnn_map = {int(mid): idx for idx, mid in enumerate(batch_mpnn.ids.tolist())}
    dim_map = {int(mid): idx for idx, mid in enumerate(batch_dim.ids.tolist())}

    ranks_df = load_ranks(
        args.true_ranks_csv,
        [args.mpnn_model, args.dimenet_model],
        args.metric,
        args.window,
        args.pred_range,
    )
    rank_lookup: Dict[tuple[str, int], int | None] = {}
    phase_lookup: Dict[int, Optional[str]] = {}
    for model in [args.mpnn_model, args.dimenet_model]:
        model_rows = ranks_df[ranks_df["model"] == model]
        for row in model_rows.itertuples():
            rank_lookup[(model, int(row.true_id))] = int(row.true_rank) if pd.notna(row.true_rank) else None
            if int(row.true_id) not in phase_lookup:
                phase_lookup[int(row.true_id)] = getattr(row, "phase", None)

    sis_cache_mpnn = sis_truth_mpnn = None
    sis_cache_dim = sis_truth_dim = None
    if args.metric == "masked_sis":
        dx_mpnn = float(batch_mpnn.x[1] - batch_mpnn.x[0])
        kernel_mpnn = gaussian_kernel(dx_mpnn, args.sis_sigma)
        sis_cache_mpnn = fft_convolve_same_batch(batch_mpnn.y_pred, kernel_mpnn)
        sis_truth_mpnn = fft_convolve_same_batch(batch_mpnn.y_true, kernel_mpnn)
        dx_dim = float(batch_dim.x[1] - batch_dim.x[0])
        kernel_dim = gaussian_kernel(dx_dim, args.sis_sigma)
        sis_cache_dim = fft_convolve_same_batch(batch_dim.y_pred, kernel_dim)
        sis_truth_dim = fft_convolve_same_batch(batch_dim.y_true, kernel_dim)

    metric_label = args.metric.replace("masked_", "")

    structure_cache: Dict[int, Optional[Path]] = {}
    payload_base_cache: Dict[int, Dict[str, Any]] = {}

    def _display_name(model_key: str) -> str:
        return MODEL_DISPLAY.get(model_key, model_key)

    model_labels = {
        "mpnn": _display_name(args.mpnn_model),
        "dimenet": _display_name(args.dimenet_model),
    }

    structure_coord_map: Dict[int, Tuple[float, float]] = {}
    structure_zoom_map: Dict[int, float] = {}
    legend_loc_map: Dict[int, str] = {}
    subplot_label_map: Dict[int, str] = {}
    info_box_coord_map: Dict[int, Tuple[float, float]] = {}

    def prepare_payload(true_id: int, include_structure: bool) -> Dict[str, Any] | None:
        if true_id not in mpnn_map:
            print(f"[warn] true ID {true_id} not found in MPNN batch.")
            return None
        if true_id not in dim_map:
            print(f"[warn] true ID {true_id} not found in PaiNN batch.")
            return None

        base = payload_base_cache.get(true_id)
        if base is None:
            idx_mpnn = mpnn_map[true_id]
            idx_dim = dim_map[true_id]
            mpnn_sim = compute_similarity(args.metric, batch_mpnn, idx_mpnn, sis_cache_mpnn, sis_truth_mpnn, args.sis_sigma)
            dim_sim = compute_similarity(args.metric, batch_dim, idx_dim, sis_cache_dim, sis_truth_dim, args.sis_sigma)
            base = {
                "true_id": true_id,
                "x": batch_mpnn.x,
                "mask": batch_mpnn.mask[idx_mpnn],
                "exp": batch_mpnn.y_true[idx_mpnn],
                "mpnn_pred": batch_mpnn.y_pred[idx_mpnn],
                "dimenet_pred": batch_dim.y_pred[idx_dim],
                "mpnn_sim": mpnn_sim,
                "dimenet_sim": dim_sim,
                "mpnn_rank": rank_lookup.get((args.mpnn_model, true_id)),
                "dimenet_rank": rank_lookup.get((args.dimenet_model, true_id)),
                "phase": phase_lookup.get(true_id),
            }
            payload_base_cache[true_id] = base

        payload = dict(base)
        mol_img: Optional[Path] = None
        if include_structure:
            mol_img = structure_cache.get(true_id)
            mols_dir = args.mols_dir
            if mol_img is None and HAS_RDKIT and mols_dir is not None and mols_dir.exists():
                struct_path = out_dir / f"{true_id}_structure.png"
                need_draw = args.overwrite or not struct_path.exists()
                if need_draw and draw_structure_image(true_id, mols_dir, struct_path):
                    mol_img = struct_path if struct_path.exists() else None
                elif struct_path.exists():
                    mol_img = struct_path
                structure_cache[true_id] = mol_img
            else:
                structure_cache.setdefault(true_id, mol_img)
        payload["mol_img"] = mol_img
        payload["structure_coords"] = structure_coord_map.get(true_id)
        payload["structure_zoom"] = structure_zoom_map.get(true_id, STRUCTURE_ZOOM)
        payload["legend_loc"] = legend_loc_map.get(true_id, DEFAULT_LEGEND_LOC)
        payload["subplot_label"] = subplot_label_map.get(true_id)
        payload["info_box_coords"] = info_box_coord_map.get(true_id)
        return payload

    if args.true_id is not None:
        target_ids = [int(tid) for tid in args.true_id]
    else:
        target_ids = sorted(set(mpnn_map).intersection(dim_map))
        print(f"[info] No --true-id supplied; generating plots for {len(target_ids)} molecules.")

    if args.disagreements_only:
        filtered = []
        for tid in target_ids:
            mp_rank = rank_lookup.get((args.mpnn_model, tid))
            dm_rank = rank_lookup.get((args.dimenet_model, tid))
            if mp_rank is None or dm_rank is None:
                continue
            if mp_rank != dm_rank:
                filtered.append(tid)
        print(f"[info] Filtered to {len(filtered)} disagreements from {len(target_ids)} total")
        target_ids = filtered

    if args.structure_coords:
        if not target_ids:
            raise SystemExit("--structure-coords provided but no target IDs available.")
        if len(args.structure_coords) != len(target_ids):
            raise SystemExit(
                f"--structure-coords expects {len(target_ids)} entries, received {len(args.structure_coords)}."
            )
        parsed_coords: list[Tuple[float, float]] = []
        for token in args.structure_coords:
            try:
                x_str, y_str = token.split(",", 1)
                parsed_coords.append((float(x_str.strip()), float(y_str.strip())))
            except ValueError as exc:
                raise SystemExit(f"Invalid structure coordinate '{token}'. Expected format 'x,y'.") from exc
        for tid, coord in zip(target_ids, parsed_coords):
            structure_coord_map[int(tid)] = coord

    if args.structure_zooms is not None:
        if not target_ids:
            raise SystemExit("--structure-zooms provided but no target IDs available.")
        if len(args.structure_zooms) != len(target_ids):
            raise SystemExit(
                f"--structure-zooms expects {len(target_ids)} entries, received {len(args.structure_zooms)}."
            )
        for tid, zoom in zip(target_ids, args.structure_zooms):
            if zoom <= 0:
                raise SystemExit("--structure-zooms values must be positive.")
            structure_zoom_map[int(tid)] = float(zoom)

    if args.info_box_coords:
        if not target_ids:
            raise SystemExit("--info-box-coords provided but no target IDs available.")
        if len(args.info_box_coords) != len(target_ids):
            raise SystemExit(
                f"--info-box-coords expects {len(target_ids)} entries, received {len(args.info_box_coords)}."
            )
        parsed_info_coords: list[Tuple[float, float]] = []
        for token in args.info_box_coords:
            try:
                x_str, y_str = token.split(",", 1)
                parsed_info_coords.append((float(x_str.strip()), float(y_str.strip())))
            except ValueError as exc:
                raise SystemExit(f"Invalid info box coordinate '{token}'. Expected format 'x,y'.") from exc
        for tid, coord in zip(target_ids, parsed_info_coords):
            info_box_coord_map[int(tid)] = coord

    if args.legend_locs:
        if not target_ids:
            raise SystemExit("--legend-locs provided but no target IDs available.")
        if len(args.legend_locs) != len(target_ids):
            raise SystemExit(
                f"--legend-locs expects {len(target_ids)} entries, received {len(args.legend_locs)}."
            )
        for tid, loc in zip(target_ids, args.legend_locs):
            legend_loc_map[int(tid)] = loc

    if args.subplot_labels:
        if not target_ids:
            raise SystemExit("--subplot-labels provided but no target IDs available.")
        if len(args.subplot_labels) != len(target_ids):
            raise SystemExit(
                f"--subplot-labels expects {len(target_ids)} entries, received {len(args.subplot_labels)}."
            )
        for tid, label in zip(target_ids, args.subplot_labels):
            subplot_label_map[int(tid)] = label

    if args.combined_output is not None:
        if len(target_ids) == 0:
            raise SystemExit("--combined-output requested but no target IDs supplied.")
        if len(target_ids) > 6:
            raise SystemExit("--combined-output supports up to six IDs for the 2x3 grid.")
        if args.combined_output.exists() and not args.overwrite:
            print(f"[skip] {args.combined_output} exists (use --overwrite to regenerate).")
        else:
            combined_payloads: list[Dict[str, Any]] = []
            for tid in target_ids:
                payload = prepare_payload(tid, include_structure=True)
                if payload is None:
                    raise SystemExit(f"Unable to assemble payload for ID {tid}; aborting combined plot.")
                combined_payloads.append(payload)
            args.combined_output.parent.mkdir(parents=True, exist_ok=True)
            plot_combined_comparison(args.combined_output, combined_payloads, metric_label, model_labels)

    for true_id in target_ids:
        out_path = out_dir / f"comparison_{true_id}_{args.metric}.pdf"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path} exists (use --overwrite to regenerate).")
            continue
        payload = prepare_payload(true_id, include_structure=True)
        if payload is None:
            continue
        plot_comparison(
            out_path,
            payload["x"],
            payload["mask"],
            payload["exp"],
            payload["mpnn_pred"],
            payload["dimenet_pred"],
            payload["mpnn_sim"],
            payload["dimenet_sim"],
            payload["mpnn_rank"],
            payload["dimenet_rank"],
            metric_label,
            payload["true_id"],
            model_labels,
            payload.get("phase"),
            payload.get("mol_img"),
            payload.get("structure_coords"),
            structure_zoom=payload.get("structure_zoom", STRUCTURE_ZOOM),
            info_box_coords=payload.get("info_box_coords"),
            legend_loc=payload.get("legend_loc", DEFAULT_LEGEND_LOC),
            subplot_label=payload.get("subplot_label"),
        )
        print(f"[write] {out_path}")


if __name__ == "__main__":
    main()
