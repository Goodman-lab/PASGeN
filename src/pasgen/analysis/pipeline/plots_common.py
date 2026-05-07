"""Shared helpers for plot generation."""
from __future__ import annotations

import json
import math
import os
from typing import Iterable

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from pasgen.analysis.pipeline import plots_config as cfg

__all__ = [
    'build_suffix',
    'filter_by_phase',
    'infer_phase',
    'phase_for_id',
    'pretty_window',
    'savefig',
    'norm_float_for_suffix',
    '_add_panel_labels',
    '_annotate_heatmap_values',
    '_display_model_name',
    '_display_model_name_heatmap',
    '_label_for_metric',
    '_lighten',
    '_resolve_models_for_plot',
]

_PHASE_CACHE: dict[int, str | None] = {}


def _lighten(color: str, amount: float = 0.5) -> tuple[float, float, float]:
    """Lighten the given color by blending toward white."""
    try:
        c = np.array(mcolors.to_rgb(color))
    except Exception:
        c = np.array([0.0, 0.0, 0.0])
    amount = np.clip(amount, 0.0, 1.0)
    return tuple(c + (1.0 - c) * amount)


def infer_phase(state: str | None) -> str | None:
    if not state:
        return None
    lowered = state.lower()
    for phase, keywords in cfg.PHASE_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return phase
    return None


def phase_for_id(mol_id: int) -> str | None:
    if mol_id in _PHASE_CACHE:
        return _PHASE_CACHE[mol_id]
    json_path = cfg.REFINED_DIR / f'{mol_id}.json'
    try:
        with open(json_path) as fh:
            payload = json.load(fh)
        phase = infer_phase(payload.get('state'))
    except FileNotFoundError:
        phase = None
    except Exception:
        phase = None
    _PHASE_CACHE[mol_id] = phase
    return phase


def filter_by_phase(df: pd.DataFrame, phase: str | None, *, id_column: str = 'true_id') -> pd.DataFrame:
    if not phase or id_column not in df.columns:
        return df
    phase = phase.lower()
    ids = pd.to_numeric(df[id_column], errors='coerce').astype('Int64')
    phases = ids.map(lambda x: phase_for_id(int(x)) if not pd.isna(x) else None)
    mask = phases == phase
    if mask.empty:
        return df.iloc[0:0]
    return df[mask.values].copy()


def _display_model_name(m: str) -> str:
    if m in cfg._MODEL_DISPLAY:
        return cfg._MODEL_DISPLAY[m]
    return m


def _display_model_name_heatmap(m: str) -> str:
    if m in cfg._MODEL_DISPLAY:
        return cfg._MODEL_DISPLAY[m]
    return m


def _resolve_models_for_plot(
    available: list[str],
    requested: list[str] | None,
    preferred_order: list[str] | None = None,
    *,
    context: str = 'plot',
) -> list[str]:
    """Return the ordered list of models to plot."""
    available = [m for m in available if m not in cfg.SKIP_MODELS]

    if requested:
        seen: set[str] = set()
        found: list[str] = []
        missing: list[str] = []
        for m in requested:
            if m in seen:
                continue
            seen.add(m)
            if m in available:
                found.append(m)
            else:
                missing.append(m)
        if found:
            if missing:
                print(f"[warn] {context}: ignoring requested models not present in data: {', '.join(sorted(set(missing)))}")
            return found
        if missing:
            print(f"[warn] {context}: none of the requested models were present ({', '.join(sorted(set(missing)))})")

    print('finished requested block')

    ordered: list[str] = []
    if preferred_order:
        ordered = [m for m in preferred_order if m in available]
    tail = [m for m in available if m not in ordered]
    return ordered + sorted(tail)


def _annotate_heatmap_values(
    ax: matplotlib.axes.Axes,
    data: np.ndarray | np.ma.MaskedArray,
    *,
    fmt: str = '{:.2f}',
    text_kwargs: dict | None = None,
    image: matplotlib.image.AxesImage | None = None,
) -> None:
    """Write numeric values into each heatmap cell, skipping masked/NaN entries."""
    if text_kwargs is None:
        text_kwargs = {}
    kw = {'ha': 'center', 'va': 'center', 'fontsize': 9}
    kw.update(text_kwargs)
    user_color = 'color' in kw
    user_path_effects = 'path_effects' in kw
    masked = np.ma.isMaskedArray(data)
    cmap = image.get_cmap() if image is not None else None
    norm = getattr(image, 'norm', None) if image is not None else None
    values = data.filled(np.nan) if masked else np.asarray(data)
    if norm is None and not user_color and cmap is not None:
        finite_vals = values[np.isfinite(values)]
        if finite_vals.size:
            vmin = float(np.nanmin(finite_vals))
            vmax = float(np.nanmax(finite_vals))
            if not math.isclose(vmin, vmax):
                norm = Normalize(vmin=vmin, vmax=vmax)
            else:
                norm = Normalize(vmin=vmin - 1e-6, vmax=vmax + 1e-6)
    for (row, col), val in np.ndenumerate(values):
        try:
            cast_val = float(val)
        except (TypeError, ValueError):
            continue
        if math.isnan(cast_val):
            continue
        if masked and np.ma.getmaskarray(data)[row, col]:
            continue
        cell_kwargs = kw.copy()
        if not user_color and cmap is not None and norm is not None:
            rgba = cmap(norm(cast_val))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = 'black' if luminance > 0.6 else 'white'
            outline_color = 'white' if text_color == 'black' else 'black'
            cell_kwargs['color'] = text_color
            if not user_path_effects:
                cell_kwargs['path_effects'] = [path_effects.withStroke(linewidth=1.5, foreground=outline_color)]
        elif not user_path_effects:
            cell_kwargs['path_effects'] = [path_effects.withStroke(linewidth=1.5, foreground='white')]
        ax.text(col, row, fmt.format(cast_val), **cell_kwargs)


def _add_panel_labels(
    fig,
    axes,
    labels: Iterable[str] = ('a', 'b'),
    *,
    x_offset: float = -0.06,
    y_offset: float = 0.01,
) -> None:
    """Place bold panel labels just outside the upper-left corner of each axes."""
    if axes is None:
        return
    if isinstance(axes, np.ndarray):
        axes_list = axes.ravel().tolist()
    elif isinstance(axes, (list, tuple)):
        axes_list = list(axes)
    else:
        axes_list = [axes]
    if not axes_list:
        return
    fig.canvas.draw()
    for ax, label in zip(axes_list, labels):
        bbox = ax.get_position()
        fig.text(
            bbox.x0 + x_offset,
            bbox.y1 + y_offset,
            label,
            fontsize=14,
            fontweight='bold',
            ha='left',
            va='bottom',
        )


def pretty_window(window_str: str) -> str:
    try:
        parts = [int(x) for x in window_str.split('_')]
        return ', '.join(f"{parts[i]}–{parts[i+1]}" for i in range(0, len(parts), 2))
    except Exception:
        return window_str


def norm_float_for_suffix(x):
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return 'na'
    return f"{x:.2f}".replace('.', 'p')


def build_suffix(
    subset_label: str | None,
    emp_basis: str | None,
    emp_min: float | None,
    emp_max: float | None,
) -> str:
    parts: list[str] = []
    if subset_label:
        parts.append(subset_label)
    if emp_basis and emp_basis != 'none' and (emp_min is not None or emp_max is not None):
        parts.append(
            f"emp_{emp_basis}_{norm_float_for_suffix(emp_min)}_{norm_float_for_suffix(emp_max)}"
        )
    if not parts:
        return ''
    return '_' + '__'.join(parts)


def savefig(fig: plt.Figure, plots_dir: str, stem: str):
    os.makedirs(plots_dir, exist_ok=True)
    pdf = os.path.join(plots_dir, f"{stem}.pdf")
    png = os.path.join(plots_dir, f"{stem}.png")
    fig.savefig(pdf, dpi=300, bbox_inches='tight')
    fig.savefig(png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")


def _label_for_metric(metric: str) -> tuple[str, str, str, str]:
    m = (metric or '').lower()
    if m == 'masked_cosine':
        return (
            'Mean Cosine Similarity',
            'Cosine similarity',
            'Top-1 accuracy (masked cosine)',
            'Top-1 accuracy',
        )
    if m == 'masked_sis':
        return (
            'Mean SIS',
            'SIS score',
            'Top-1 accuracy (SIS)',
            'Top-1 accuracy',
        )
    if m == 'masked_cauchy':
        return (
            'Mean cauchy (cos²)',
            'cos²',
            'Top-1 accuracy (masked cauchy)',
            'Top-1 accuracy',
        )
    return (f"Mean {metric}", 'Value', f"Top-1 accuracy ({metric})", 'Top-1 accuracy')
