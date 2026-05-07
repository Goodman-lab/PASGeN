#!/usr/bin/env python3
"""Update manuscript tables with the latest statistics emitted by get_stats.py."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from pasgen.analysis.pipeline.stats_pipeline import (
    ModelSpec,
    TrueRanksFilter,
    compute_mean_self_metrics,
    compute_top1_by_fold,
    compute_top1_summary,
    load_true_ranks,
)
from pasgen.paths import repo_root


TOP1_TABLE_ORDER = [
    "MPNN",
    "PaiNN",
    "Chemprop-IR",
    "DFT (B3LYP/6-31G(d))",
    "GFN2-xTB",
]

TOP1_XTB_ORDER = [
    "MPNN",
    "PaiNN",
    "Chemprop-IR",
    "DFT (B3LYP/6-31G(d))",
    "GFN2-xTB",
]

MCNEMAR_ORDER = [
    ("MPNN", "PaiNN"),
    ("MPNN", "Chemprop-IR"),
    ("PaiNN", "Chemprop-IR"),
]

MCNEMAR_XTB_ORDER = [
    ("MPNN", "PaiNN"),
    ("MPNN", "Chemprop-IR"),
    ("PaiNN", "Chemprop-IR"),
]

DISPLAY_LABEL_OVERRIDES = {
    "MPNN": "MPNN",
    "PaiNN": "PaiNN",
    "Consensus": "PaiNN+MPNN ensemble",
    "Chemprop-IR": "Chemprop-IR",
    "Original PASGeN": "Original PASGeN",
    "Contrastive learning baseline": "Contrastive learning baseline\\cite{kanakalaSpectraStructureContrastive}",
}

USE_CROSS_FOR = {
    "MPNN",
    "PaiNN",
    "Chemprop-IR",
}

CROSSVAL_FOLD_ORDER = [
    "MPNN",
    "PaiNN",
    "Chemprop-IR",
]

FIXED_PERFORMANCE_ORDER = [
    "MPNN",
    "Original PASGeN",
    "PaiNN",
    "Chemprop-IR",
]

FOLD_LABEL_OVERRIDES = {
    "MPNN": "MPNN",
    "PaiNN": "PaiNN",
    "Chemprop-IR": "Chemprop-IR",
}

MACRO_LABEL_OVERRIDES = {
    "MPNN": "MPNN",
    "PaiNN": "PaiNN",
    "Consensus": "Consensus",
    "Chemprop-IR": "ChempropIR",
    "Original PASGeN": "OriginalPASGeN",
    "DFT (B3LYP/6-31G(d))": "DFT",
    "GFN2-xTB": "XTB",
}

MAIN_PERFORMANCE_ORDER = [
    "MPNN",
    "Original PASGeN",
    "PaiNN",
    "Consensus",
    "Chemprop-IR",
    "Contrastive learning baseline",
]

MAIN_PERFORMANCE_MISSING_CV_ALLOWED = {
    "Contrastive learning baseline",
}

PASGEN_ROOT = Path(repo_root()).resolve()
PLS_SUMMARY_PATH = PASGEN_ROOT / "analysis" / "pipeline" / "plots" / "pls_bootstrap_summary.csv"
AGGREGATE_RESULTS_DIR = PASGEN_ROOT / "analysis" / "data"
CONSENSUS_CROSSVAL_SUMMARY_PATH = (
    PASGEN_ROOT / "analysis" / "pipeline" / "data_painn_consensus_tmp" / "summary_accuracy.csv"
)
CONSENSUS_CROSSVAL_RAW_MEAN_PATH = (
    PASGEN_ROOT / "analysis" / "pipeline" / "data_painn_consensus_tmp" / "raw_mean_metrics.csv"
)
CONSENSUS_FIXED_SUMMARY_PATH = (
    PASGEN_ROOT / "analysis" / "pipeline" / "fixed_test_data_painn_consensus_tmp" / "summary_accuracy.csv"
)
CONSENSUS_FIXED_RAW_MEAN_PATH = (
    PASGEN_ROOT / "analysis" / "pipeline" / "fixed_test_data_painn_consensus_tmp" / "raw_mean_metrics.csv"
)
CONSENSUS_FIXED_TRUE_RANKS_PATH = (
    PASGEN_ROOT / "analysis" / "pipeline" / "fixed_test_data_painn_consensus_tmp" / "true_ranks.csv"
)
KANAKALA_FIXED_SUMMARY_PATH = (
    PASGEN_ROOT
    / "hpc_runs"
    / "20260326_130203_kanakala_clip_fixed"
    / "results"
    / "seed_0_local"
    / "kanakala_clip_fixed_seed0_summary_accuracy.csv"
)
CONSENSUS_CROSSVAL_MODEL_KEY = "consensus_painn_mpnn_10_folds"
CONSENSUS_FIXED_MODEL_KEY = "consensus_painn_mpnn"
KANAKALA_FIXED_MODEL_KEY = "kanakala_clip_fixed_seed0"
ORIGINAL_PASGEN_LABEL = "Original PASGeN"
ORIGINAL_PASGEN_CROSSVAL_MODEL_KEY = "original_pasgen_original_recipe_mpnn_pretrained_split_10_folds_gpu_full"
ORIGINAL_PASGEN_FIXED_MODEL_KEY = "original_pasgen_original_recipe_mpnn_pretrained_fixed_split_gpu_full"
ORIGINAL_PASGEN_CROSSVAL_RESULTS_DIR = (
    PASGEN_ROOT / "analysis" / "pipeline" / "data_painn_manuscript"
)
ORIGINAL_PASGEN_FIXED_RESULTS_DIR = (
    PASGEN_ROOT / "analysis" / "pipeline" / "fixed_test_data_painn_manuscript"
)
DESCRIPTOR_FEATURE_MAP = {
    "frac_heavy_atoms_in_aliphatic_ring": "FracAliphRing",
    "frac_heavy_atoms_in_ring": "FracRing",
    "balabanJ": "BalabanJ",
    "pmi1": "PMIone",
}
PRETRAINING_MODEL_PAIRS = {
    "MPNN": {
        "pretrained": {
            "model": "mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds",
            "setup": "pretrain-ft",
        },
        "scratch": {
            "model": "mpnn_mpnn_e128_h256_s32_m4_10_folds",
            "setup": "exp-only",
        },
    },
    "PaiNN": {
        "pretrained": {
            "model": "painn_pretrained_painn_e128_h256_s32_i6_10_folds_fix20260403",
            "setup": "pretrain-ft",
        },
        "scratch": {
            "model": "painn_painn_e128_h256_s32_i6_10_folds_fix20260403",
            "setup": "exp-only",
        },
    },
}

WINDOW_ORDER = [
    "500_3500",
    "500_1800",
    "500_1800_2500_3500",
    "500_1600",
    "1250_1600",
    "1000_1800",
]
PHASE_WINDOW_DEFAULT = WINDOW_ORDER[0]

PHASE_ORDER = ["gas", "liquid", "solid"]
PHASE_DISPLAY = {
    "gas": "Gas",
    "liquid": "Liquid",
    "solid": "Solid",
}

METRIC_ALIASES = {
    "cos": "masked_cosine",
    "cosine": "masked_cosine",
    "masked_cosine": "masked_cosine",
    "sis": "masked_sis",
    "masked_sis": "masked_sis",
    "cauchy": "masked_cauchy",
    "masked_cauchy": "masked_cauchy",
}

MCNEMAR_P_DISPLAY_THRESHOLD = 1e-3


def normalize_metric_name(name: str) -> str:
    key = name.strip().lower()
    return METRIC_ALIASES.get(key, name.strip())


def metric_suffix(metric: str) -> str:
    short = metric.lower()
    if short.startswith("masked_"):
        short = short[len("masked_") :]
    short = short.replace(" ", "_")
    return "" if short in ("cosine", "") else f"_{short}"


def format_window_label(window_key: str) -> str:
    """Convert an underscore-delimited window key into TeX-friendly ranges."""
    parts = window_key.split("_")
    if len(parts) % 2 != 0:
        return window_key.replace("_", "--")
    ranges = []
    for low, high in zip(parts[0::2], parts[1::2]):
        ranges.append(f"{low}--{high}")
    return " / ".join(ranges)


def load_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Model" in df.columns:
        df = df.set_index("Model")
    return df


def load_mcnemar(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.set_index(["Model A", "Model B"])
    return df


def load_supporting_info_sources(metric: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    raw_path = AGGREGATE_RESULTS_DIR / "raw_mean_metrics.csv"
    topk_path = AGGREGATE_RESULTS_DIR / "summary_accuracy_k.csv"
    if not raw_path.exists() or not topk_path.exists():
        return None
    raw_df = pd.read_csv(raw_path)
    topk_df = pd.read_csv(topk_path)
    raw_df = raw_df[raw_df.get("metric") == metric].copy()
    topk_df = topk_df[topk_df.get("metric") == metric].copy()
    if raw_df.empty or topk_df.empty:
        return None
    return raw_df, topk_df


def load_summary_accuracy(metric: str) -> pd.DataFrame | None:
    summary_path = AGGREGATE_RESULTS_DIR / "summary_accuracy.csv"
    if not summary_path.exists():
        return None
    df = pd.read_csv(summary_path)
    df = df[df.get("metric") == metric].copy()
    if df.empty:
        return None
    return df


def _fold_top1_stats_from_summary(
    df: pd.DataFrame,
    *,
    model_key: str,
    setup: str | None,
    wavenumber_range: str,
    pred_range: str,
    window: str,
) -> tuple[float, float] | None:
    subset = df[df["model"] == model_key].copy()
    if subset.empty:
        return None
    subset = subset[
        (subset.get("wavenumber_range") == wavenumber_range)
        & (subset.get("pred_range") == pred_range)
        & (subset.get("window") == window)
    ]
    if subset.empty:
        return None
    if setup and "setup" in subset.columns:
        subset = subset[subset["setup"] == setup]
    if "phase" in subset.columns:
        subset = subset[subset["phase"].isna()]
    subset = subset.dropna(subset=["fold"])
    if subset.empty:
        return None
    subset["fold"] = subset["fold"].astype(int)
    accuracies = subset["accuracy"].astype(float).to_numpy()
    if accuracies.size == 0:
        return None
    mean = float(np.mean(accuracies))
    sd = float(np.std(accuracies, ddof=1)) if accuracies.size > 1 else 0.0
    return mean, sd


def compute_pretraining_top1_stats(
    summary_df: pd.DataFrame,
    *,
    metric: str,
    wavenumber_range: str = "500_3500",
    pred_range: str = "500_3500",
    window: str = "500-3500",
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for label, pair in PRETRAINING_MODEL_PAIRS.items():
        pre_cfg = pair["pretrained"]
        scratch_cfg = pair["scratch"]
        pre_stats = _fold_top1_stats_from_summary(
            summary_df,
            model_key=pre_cfg["model"],
            setup=pre_cfg.get("setup"),
            wavenumber_range=wavenumber_range,
            pred_range=pred_range,
            window=window,
        )
        scratch_stats = _fold_top1_stats_from_summary(
            summary_df,
            model_key=scratch_cfg["model"],
            setup=scratch_cfg.get("setup"),
            wavenumber_range=wavenumber_range,
            pred_range=pred_range,
            window=window,
        )
        if not pre_stats or not scratch_stats:
            continue
        pre_mean, pre_sd = pre_stats
        scratch_mean, scratch_sd = scratch_stats
        results[label] = {
            "mean_pre": pre_mean,
            "mean_scratch": scratch_mean,
            "sd_pre": pre_sd,
            "sd_scratch": scratch_sd,
            "mean_delta": pre_mean - scratch_mean,
            "sd_reduction": scratch_sd - pre_sd,
        }
    return results


def format_top1_row(row: pd.Series, include_se: bool = True) -> tuple[str, str, str]:
    if include_se:
        top1 = f"${row['top1_accuracy']:.3f} \\pm {row['bootstrap_se']:.3f}$"
    else:
        top1 = f"{row['top1_accuracy']:.3f}"
    ci = f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    counts = f"{int(row['correct_at_1'])}/{int(row['total'])}"
    return top1, ci, counts


def build_top1_table(
    cross_top1: pd.DataFrame,
    fixed_top1: pd.DataFrame,
    order: list[str],
    include_se: bool,
) -> str:
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & " + ("Top-1 $\\pm$ SE" if include_se else "Top-1") + " & 95\\% CI & Correct/Total \\\\ \\midrule",
    ]
    for label in order:
        if label in USE_CROSS_FOR and label in cross_top1.index:
            row = cross_top1.loc[label]
        elif label in fixed_top1.index:
            row = fixed_top1.loc[label]
        else:
            raise KeyError(f"No stats for label '{label}'")
        top1, ci, counts = format_top1_row(row, include_se=include_se)
        lines.append(f"{label} & {top1} & {ci} & {counts} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)






def build_crossval_fold_table(per_fold: pd.DataFrame, order: list[str]) -> str:
    if per_fold.empty:
        raise ValueError("Per-fold Top-1 dataframe is empty")

    per_fold = per_fold.copy()
    per_fold["fold"] = per_fold["fold"].astype(int)
    pivot = per_fold.pivot_table(index="Model", columns="fold", values="top1_accuracy", aggfunc="first")
    pivot = pivot.reindex(order)

    folds = sorted(col for col in pivot.columns if pd.notna(col))
    if not folds:
        raise ValueError("No fold columns found in per-fold Top-1 dataframe")

    header_folds = " & ".join(str(fold) for fold in folds)
    n_folds = len(folds)
    col_format = "l" + "c" * (n_folds + 1)
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
    lines.append(f"Model & \\multicolumn{{{n_folds}}}{{c}}{{Fold}} & Mean $\\pm$ SD \\\\")
    lines.append(f" & {header_folds} & \\\\")
    lines.append(f"\\cmidrule(lr){{2-{n_folds + 1}}}")
    lines.append("\\midrule")

    for label in order:
        if label not in pivot.index:
            raise KeyError(f"No per-fold stats for label '{label}'")
        row = pivot.loc[label]
        entries: list[str] = []
        values: list[float] = []
        for fold in folds:
            value = row.get(fold)
            if pd.notna(value):
                entries.append(f"{value:.3f}")
                values.append(float(value))
            else:
                entries.append("--")
        if values:
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summary = f"${mean:.3f} \\pm {std:.3f}$"
        else:
            summary = "--"
        display_label = FOLD_LABEL_OVERRIDES.get(label, label)
        row_entry = " & ".join([display_label, *entries, summary])
        lines.append(f"{row_entry} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def compute_crossval_top1_stats(per_fold: pd.DataFrame) -> pd.DataFrame:
    if per_fold.empty:
        raise ValueError("Per-fold Top-1 dataframe is empty")
    stats = (
        per_fold.groupby("Model")["top1_accuracy"]
        .agg(["mean", "std"])
    )
    stats = stats.rename(columns={"std": "std"})
    return stats


def compute_crossval_mean_cosine(
    raw_mean_path: Path,
    model_lookup: Mapping[str, str],
    order: list[str],
    *,
    pred_range: str = "500_3500",
    wavenumber_range: str = "500_3500",
    window: str = "500-3500",
    metric: str = "masked_cosine",
) -> pd.DataFrame:
    df = pd.read_csv(raw_mean_path)
    mask = (
        (df["pred_range"] == pred_range)
        & (df["wavenumber_range"] == wavenumber_range)
        & (df["window"] == window)
        & (df["metric"] == metric)
    )
    mask &= df["phase"].isna()
    mask &= df["fold"].notna()
    df = df.loc[mask].copy()
    if df.empty:
        raise ValueError("No cross-validation mean cosine rows found matching the requested filters")

    records: list[dict] = []
    for label in order:
        model_key = model_lookup.get(label)
        if not model_key:
            raise KeyError(f"No model key mapping for label '{label}'")
        subset = df[df["model"] == model_key]
        if subset.empty:
            raise KeyError(f"No mean cosine entries for model key '{model_key}'")
        fold_values = subset.groupby("fold")["mean_metric"].mean()
        mean_val = float(fold_values.mean())
        std_val = float(fold_values.std(ddof=1)) if len(fold_values) > 1 else 0.0
        records.append({
            "Model": label,
            "mean_cosine": mean_val,
            "mean_cosine_std": std_val,
        })
    stats = pd.DataFrame.from_records(records).set_index("Model")
    stats = stats.reindex(order)
    return stats


def _require_columns(df: pd.DataFrame, columns: Sequence[str], *, path: Path) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in {path}: {', '.join(missing)}")


def _filter_metric_scope(
    df: pd.DataFrame,
    *,
    model_key: str,
    metric: str,
    pred_range: str = "500_3500",
    wavenumber_range: str = "500_3500",
    window: str = "500-3500",
) -> pd.DataFrame:
    subset = df[
        (df["model"] == model_key)
        & (df["metric"] == metric)
        & (df["pred_range"] == pred_range)
        & (df["wavenumber_range"] == wavenumber_range)
        & (df["window"] == window)
    ].copy()
    if "phase" in subset.columns:
        subset = subset[subset["phase"].isna()]
    return subset


def _mean_sd_from_fold_series(series: pd.Series) -> tuple[float, float]:
    values = series.astype(float).to_numpy()
    if values.size == 0:
        raise ValueError("Expected at least one fold value, found none.")
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return mean, sd


def _load_fold_accuracy_stats(
    path: Path,
    *,
    model_key: str,
    metric: str,
) -> tuple[float, float]:
    df = pd.read_csv(path)
    _require_columns(
        df,
        ["model", "metric", "pred_range", "wavenumber_range", "window", "fold", "accuracy"],
        path=path,
    )
    scoped = _filter_metric_scope(df, model_key=model_key, metric=metric)
    scoped = scoped[scoped["fold"].notna()].copy()
    if scoped.empty:
        raise ValueError(f"No fold-level accuracy rows found in {path} for model '{model_key}'.")
    scoped["fold"] = scoped["fold"].astype(int)
    fold_values = scoped.groupby("fold")["accuracy"].mean().sort_index()
    return _mean_sd_from_fold_series(fold_values)


def _load_fixed_accuracy(
    path: Path,
    *,
    model_key: str,
    metric: str,
) -> float:
    df = pd.read_csv(path)
    _require_columns(
        df,
        ["model", "metric", "pred_range", "wavenumber_range", "window", "fold", "accuracy"],
        path=path,
    )
    scoped = _filter_metric_scope(df, model_key=model_key, metric=metric)
    scoped = scoped[scoped["fold"].isna()].copy()
    if scoped.empty:
        raise ValueError(f"No fixed-test accuracy row found in {path} for model '{model_key}'.")
    if len(scoped) != 1:
        raise ValueError(
            f"Expected exactly one fixed-test accuracy row in {path} for model '{model_key}', found {len(scoped)}."
        )
    return float(scoped.iloc[0]["accuracy"])


def _load_fold_mean_metric_stats(
    path: Path,
    *,
    model_key: str,
    metric: str,
) -> tuple[float, float]:
    df = pd.read_csv(path)
    _require_columns(
        df,
        ["model", "metric", "pred_range", "wavenumber_range", "window", "fold", "mean_metric"],
        path=path,
    )
    scoped = _filter_metric_scope(df, model_key=model_key, metric=metric)
    scoped = scoped[scoped["fold"].notna()].copy()
    if scoped.empty:
        raise ValueError(f"No fold-level mean-metric rows found in {path} for model '{model_key}'.")
    scoped["fold"] = scoped["fold"].astype(int)
    fold_values = scoped.groupby("fold")["mean_metric"].mean().sort_index()
    return _mean_sd_from_fold_series(fold_values)


def _load_fixed_mean_metric(
    path: Path,
    *,
    model_key: str,
    metric: str,
) -> float:
    df = pd.read_csv(path)
    _require_columns(
        df,
        ["model", "metric", "pred_range", "wavenumber_range", "window", "fold", "mean_metric"],
        path=path,
    )
    scoped = _filter_metric_scope(df, model_key=model_key, metric=metric)
    scoped = scoped[scoped["fold"].isna()].copy()
    if scoped.empty:
        raise ValueError(f"No fixed-test mean-metric row found in {path} for model '{model_key}'.")
    if len(scoped) != 1:
        raise ValueError(
            f"Expected exactly one fixed-test mean-metric row in {path} for model '{model_key}', found {len(scoped)}."
        )
    return float(scoped.iloc[0]["mean_metric"])


def _load_true_rank_summary(
    path: Path,
    *,
    model_key: str,
    metric: str,
    pred_range: str = "500_3500",
    wavenumber_range: str = "500_3500",
    window: str = "500-3500",
) -> dict[str, float]:
    df = pd.read_csv(path)
    _require_columns(
        df,
        ["model", "metric", "pred_range", "wavenumber_range", "window", "true_rank"],
        path=path,
    )
    scoped = df[
        (df["model"] == model_key)
        & (df["metric"] == metric)
        & (df["pred_range"] == pred_range)
        & (df["wavenumber_range"] == wavenumber_range)
        & (df["window"] == window)
    ].copy()
    if scoped.empty:
        raise ValueError(f"No true-rank rows found in {path} for model '{model_key}'.")
    ranks = scoped["true_rank"].astype(float)
    total = int(len(ranks))
    correct = int((ranks <= 1.0).sum())
    mean_rank = float(ranks.mean())
    return {
        "correct_at_1": float(correct),
        "total": float(total),
        "mean_rank": mean_rank,
    }


def load_consensus_stats_for_main_table() -> dict[str, float]:
    cross_top1_mean, cross_top1_sd = _load_fold_accuracy_stats(
        CONSENSUS_CROSSVAL_SUMMARY_PATH,
        model_key=CONSENSUS_CROSSVAL_MODEL_KEY,
        metric="masked_cosine",
    )
    cross_cos_mean, cross_cos_sd = _load_fold_mean_metric_stats(
        CONSENSUS_CROSSVAL_RAW_MEAN_PATH,
        model_key=CONSENSUS_CROSSVAL_MODEL_KEY,
        metric="masked_cosine",
    )
    fixed_top1 = _load_fixed_accuracy(
        CONSENSUS_FIXED_SUMMARY_PATH,
        model_key=CONSENSUS_FIXED_MODEL_KEY,
        metric="masked_cosine",
    )
    fixed_cos = _load_fixed_mean_metric(
        CONSENSUS_FIXED_RAW_MEAN_PATH,
        model_key=CONSENSUS_FIXED_MODEL_KEY,
        metric="masked_cosine",
    )
    fixed_rank_summary = _load_true_rank_summary(
        CONSENSUS_FIXED_TRUE_RANKS_PATH,
        model_key=CONSENSUS_FIXED_MODEL_KEY,
        metric="masked_cosine",
    )
    fixed_total = int(fixed_rank_summary["total"])
    fixed_correct = int(fixed_rank_summary["correct_at_1"])
    if fixed_total <= 0:
        raise ValueError("Consensus fixed-test total query count must be positive.")
    fixed_top1_from_ranks = fixed_correct / fixed_total
    if not np.isclose(fixed_top1, fixed_top1_from_ranks):
        raise ValueError(
            "Consensus fixed-test Top-1 mismatch between summary_accuracy and true_ranks "
            f"({fixed_top1:.12f} vs {fixed_top1_from_ranks:.12f})."
        )
    return {
        "cross_top1_mean": cross_top1_mean,
        "cross_top1_sd": cross_top1_sd,
        "cross_cos_mean": cross_cos_mean,
        "cross_cos_sd": cross_cos_sd,
        "fixed_top1": fixed_top1,
        "fixed_mean_cosine": fixed_cos,
        "fixed_correct_at_1": float(fixed_correct),
        "fixed_total": float(fixed_total),
        "fixed_mean_rank": fixed_rank_summary["mean_rank"],
    }


def load_kanakala_fixed_top1() -> float:
    return _load_fixed_accuracy(
        KANAKALA_FIXED_SUMMARY_PATH,
        model_key=KANAKALA_FIXED_MODEL_KEY,
        metric="embedding_cosine",
    )


def _original_pasgen_spec(fixed: bool) -> ModelSpec:
    key = ORIGINAL_PASGEN_FIXED_MODEL_KEY if fixed else ORIGINAL_PASGEN_CROSSVAL_MODEL_KEY
    return ModelSpec(key, ORIGINAL_PASGEN_LABEL)


def _original_pasgen_filter(metric: str) -> TrueRanksFilter:
    return TrueRanksFilter(
        pred_range="500_3500",
        wavenumber_range="500_3500",
        metric=metric,
        window="500-3500",
    )


def load_original_pasgen_fixed_top1(metric: str = "masked_cosine") -> pd.DataFrame:
    path = ORIGINAL_PASGEN_FIXED_RESULTS_DIR / "true_ranks.csv"
    if not path.exists():
        raise FileNotFoundError(f"Original PASGeN fixed-test true-rank file not found: {path}")
    frame = load_true_ranks(path)
    summary = compute_top1_summary(
        frame,
        [_original_pasgen_spec(fixed=True)],
        _original_pasgen_filter(metric),
        bootstrap_iters=5000,
        bootstrap_seed=0,
        bootstrap_ci=95.0,
    ).set_index("Model")
    if summary.loc[ORIGINAL_PASGEN_LABEL, "total"] <= 0:
        raise ValueError("Original PASGeN fixed-test Top-1 summary has zero rows.")
    return summary


def load_original_pasgen_fixed_mean_cosine() -> pd.DataFrame:
    stats = compute_mean_self_metrics(
        [_original_pasgen_spec(fixed=True)],
        pred_range="500_3500",
        wavenumber_range="500_3500",
        metric="masked_cosine",
        loss_function="mse_pearson",
        pasgen_root=PASGEN_ROOT,
        sigma=10.0,
        bootstrap_iters=5000,
        bootstrap_seed=0,
        bootstrap_ci=95.0,
    ).set_index("Model")
    stats = stats.rename(
        columns={
            "mean_self_metric": "mean_cosine",
            "bootstrap_se": "mean_cosine_se",
        }
    )
    row = stats.loc[ORIGINAL_PASGEN_LABEL]
    if not np.isfinite(row["mean_cosine"]) or not np.isfinite(row["mean_cosine_se"]):
        raise ValueError("Original PASGeN fixed-test mean cosine could not be computed.")
    return stats


def load_original_pasgen_crossval_top1_stats(metric: str = "masked_cosine") -> pd.DataFrame:
    path = ORIGINAL_PASGEN_CROSSVAL_RESULTS_DIR / "true_ranks.csv"
    if not path.exists():
        raise FileNotFoundError(f"Original PASGeN cross-validation true-rank file not found: {path}")
    frame = load_true_ranks(path)
    per_fold = compute_top1_by_fold(
        frame,
        [_original_pasgen_spec(fixed=False)],
        _original_pasgen_filter(metric),
    )
    folds = set(per_fold["fold"].astype(int).tolist()) if not per_fold.empty else set()
    if folds != set(range(1, 11)):
        raise ValueError(f"Expected Original PASGeN folds 1-10, found {sorted(folds)}.")
    return compute_crossval_top1_stats(per_fold)


def load_original_pasgen_crossval_mean_cosine() -> pd.DataFrame:
    return compute_crossval_mean_cosine(
        ORIGINAL_PASGEN_CROSSVAL_RESULTS_DIR / "raw_mean_metrics.csv",
        {ORIGINAL_PASGEN_LABEL: ORIGINAL_PASGEN_CROSSVAL_MODEL_KEY},
        [ORIGINAL_PASGEN_LABEL],
        metric="masked_cosine",
    )


def append_original_pasgen_fixed_stats(
    fixed_top1: pd.DataFrame,
    fixed_mean: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if ORIGINAL_PASGEN_LABEL in fixed_top1.index:
        raise ValueError(f"'{ORIGINAL_PASGEN_LABEL}' already exists in fixed Top-1 stats.")
    if ORIGINAL_PASGEN_LABEL in fixed_mean.index:
        raise ValueError(f"'{ORIGINAL_PASGEN_LABEL}' already exists in fixed mean-cosine stats.")
    fixed_top1_out = pd.concat([fixed_top1, load_original_pasgen_fixed_top1()])
    fixed_mean_out = pd.concat([fixed_mean, load_original_pasgen_fixed_mean_cosine()])
    return fixed_top1_out, fixed_mean_out


def build_crossval_summary_table(per_fold: pd.DataFrame, order: list[str]) -> str:
    if per_fold.empty:
        raise ValueError("Per-fold Top-1 dataframe is empty")

    summary = (
        per_fold.groupby("Model")["top1_accuracy"]
        .agg(["mean", "std"])
        .reindex(order)
    )

    lines = ["\\begin{tabular}{lc}", "\\toprule", "Model & Top-1 (mean $\\pm$ SD) \\\\ \\midrule"]
    for label in order:
        if label not in summary.index or pd.isna(summary.loc[label, "mean"]):
            value = "--"
        else:
            value = f"${summary.loc[label, 'mean']:.3f} \\pm {summary.loc[label, 'std']:.3f}$"
        lines.append(f"{label} & {value} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _format_val(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.3f}"


def _format_mean_std(values: list[float]) -> str:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return "--"
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
    return f"${mean:.3f} \\pm {std:.3f}$"


def _build_window_mean_table(raw_df: pd.DataFrame, model_lookup: Mapping[str, str]) -> str | None:
    subset = raw_df.copy()
    subset = subset[subset["phase"].isna()]
    subset = subset.dropna(subset=["fold"])
    if subset.empty:
        return None
    subset["fold"] = subset["fold"].astype(int)
    subset = (
        subset.groupby(["model", "wavenumber_range", "fold"], as_index=False)["mean_metric"]
        .mean()
    )
    folds = sorted(subset["fold"].unique())
    if not folds:
        return None
    windows_with_data = [w for w in WINDOW_ORDER if (subset["wavenumber_range"] == w).any()]
    if not windows_with_data:
        return None
    col_format = "ll" + "c" * len(folds) + "c"
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
    n_cols = len(folds) + 3
    lines.append(f"\\multicolumn{{{n_cols}}}{{l}}{{\\textbf{{Per-window mean cosine (fold-level)}}}} \\\\")
    lines.append("\\midrule")
    lines.append(
        f"Model & Window / cm$^{{-1}}$ & \\multicolumn{{{len(folds)}}}{{c}}{{Fold}} & Mean $\\pm$ SD \\\\"
    )
    fold_header = " & ".join(str(fold) for fold in folds)
    lines.append(f" &  & {fold_header} & \\\\")
    lines.append(f"\\cmidrule(lr){{3-{len(folds) + 2}}}")
    lines.append("\\midrule")

    window_count = len(windows_with_data)
    for idx, window in enumerate(windows_with_data):
        window_subset = subset[subset["wavenumber_range"] == window]
        window_label = format_window_label(window)
        for label in CROSSVAL_FOLD_ORDER:
            model_key = model_lookup.get(label)
            display_label = FOLD_LABEL_OVERRIDES.get(label, label)
            if not model_key:
                row_values = ["--"] * len(folds)
                summary = "--"
            else:
                rows = window_subset[window_subset["model"] == model_key]
                fold_map = {int(row.fold): float(row.mean_metric) for row in rows.itertuples()}
                entries: list[str] = []
                vals: list[float] = []
                for fold in folds:
                    value = fold_map.get(fold)
                    entries.append(_format_val(value))
                    if value is not None and np.isfinite(value):
                        vals.append(float(value))
                row_values = entries
                summary = _format_mean_std(vals)
            row = [display_label, window_label, *row_values, summary]
            lines.append(" & ".join(row) + " \\\\")
        if idx < window_count - 1:
            lines.append("\\addlinespace")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _build_window_topk_table(topk_df: pd.DataFrame, model_lookup: Mapping[str, str]) -> str | None:
    subset = topk_df.copy()
    subset = subset[subset["phase"].isna()]
    subset = subset.dropna(subset=["fold"])
    if subset.empty:
        return None
    subset["fold"] = subset["fold"].astype(int)
    subset["k"] = subset["k"].astype(int)
    subset = (
        subset.groupby(["model", "wavenumber_range", "k", "fold"], as_index=False)["accuracy"]
        .mean()
    )
    folds = sorted(subset["fold"].unique())
    k_values = sorted(subset["k"].unique())
    windows_with_data = [w for w in WINDOW_ORDER if (subset["wavenumber_range"] == w).any()]
    if not folds or not k_values or not windows_with_data:
        return None
    col_format = "llc" + "c" * len(folds) + "c"
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
    n_cols = len(folds) + 4
    lines.append(
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textbf{{Per-window Top-$k$ accuracy (fold-level)}}}} \\\\"
    )
    lines.append("\\midrule")
    lines.append(
        f"Model & Window / cm$^{{-1}}$ & $k$ & \\multicolumn{{{len(folds)}}}{{c}}{{Fold}} & Mean $\\pm$ SD \\\\"
    )
    fold_header = " & ".join(str(fold) for fold in folds)
    lines.append(f" &  &  & {fold_header} & \\\\")
    lines.append(f"\\cmidrule(lr){{4-{len(folds) + 3}}}")
    lines.append("\\midrule")

    window_count = len(windows_with_data)
    for idx, window in enumerate(windows_with_data):
        window_subset = subset[subset["wavenumber_range"] == window]
        window_label = format_window_label(window)
        for label in CROSSVAL_FOLD_ORDER:
            model_key = model_lookup.get(label)
            display_label = FOLD_LABEL_OVERRIDES.get(label, label)
            for k in k_values:
                if not model_key:
                    row_values = ["--"] * len(folds)
                    summary = "--"
                else:
                    rows = window_subset[
                        (window_subset["model"] == model_key) & (window_subset["k"] == k)
                    ]
                    fold_map = {int(row.fold): float(row.accuracy) for row in rows.itertuples()}
                    entries: list[str] = []
                    vals: list[float] = []
                    for fold in folds:
                        value = fold_map.get(fold)
                        entries.append(_format_val(value))
                        if value is not None and np.isfinite(value):
                            vals.append(float(value))
                    row_values = entries
                    summary = _format_mean_std(vals)
                row = [display_label, window_label, f"{k}", *row_values, summary]
                if all(val == "--" for val in row_values):
                    continue
                lines.append(" & ".join(row) + " \\\\")
        if idx < window_count - 1:
            lines.append("\\addlinespace")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _build_phase_mean_table(
    raw_df: pd.DataFrame,
    model_lookup: Mapping[str, str],
    *,
    phase_window: str = PHASE_WINDOW_DEFAULT,
) -> str | None:
    subset = raw_df.copy()
    subset = subset.dropna(subset=["phase"])
    subset = subset[subset["wavenumber_range"] == phase_window]
    if subset.empty:
        return None
    window_label = format_window_label(phase_window)
    per_fold = subset.dropna(subset=["fold"]).copy()
    if per_fold.empty:
        grouped = (
            subset.groupby(["model", "phase"], as_index=False)["mean_metric"]
            .mean()
        )
        if grouped.empty:
            return None
        col_format = "llc"
        lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
        lines.append(
            f"\\multicolumn{{3}}{{l}}{{\\textbf{{Phase-stratified mean cosine ({window_label} cm$^{{-1}}$)}}}} \\\\"
        )
        lines.append("\\midrule")
        lines.append("Model & Phase & Mean cosine \\\\ \\midrule")
        for phase in PHASE_ORDER:
            phase_subset = grouped[grouped["phase"] == phase]
            if phase_subset.empty:
                continue
            phase_label = PHASE_DISPLAY.get(phase, phase.capitalize())
            for label in CROSSVAL_FOLD_ORDER:
                model_key = model_lookup.get(label)
                display_label = FOLD_LABEL_OVERRIDES.get(label, label)
                if not model_key:
                    value = "--"
                else:
                    row = phase_subset[phase_subset["model"] == model_key]
                    value = "--" if row.empty else _format_val(float(row["mean_metric"].iloc[0]))
                lines.append(f"{display_label} & {phase_label} & {value} \\\\")
            lines.append("\\addlinespace")
        lines.pop()
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        return "\n".join(lines)

    per_fold["fold"] = per_fold["fold"].astype(int)
    per_fold["phase"] = per_fold["phase"].astype(str)
    per_fold = (
        per_fold.groupby(["model", "phase", "fold"], as_index=False)["mean_metric"]
        .mean()
    )
    folds = sorted(per_fold["fold"].unique())
    phases_present = [p for p in PHASE_ORDER if (per_fold["phase"] == p).any()]
    if not folds or not phases_present:
        return None
    col_format = "ll" + "c" * len(folds) + "c"
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
    n_cols = len(folds) + 3
    lines.append(
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textbf{{Phase-stratified mean cosine ({window_label} cm$^{{-1}}$)}}}} \\\\"
    )
    lines.append("\\midrule")
    lines.append(
        f"Model & Phase & \\multicolumn{{{len(folds)}}}{{c}}{{Fold}} & Mean $\\pm$ SD \\\\"
    )
    fold_header = " & ".join(str(fold) for fold in folds)
    lines.append(f" &  & {fold_header} & \\\\")
    lines.append(f"\\cmidrule(lr){{3-{len(folds) + 2}}}")
    lines.append("\\midrule")

    phase_count = len(phases_present)
    for idx, phase in enumerate(phases_present):
        phase_subset = per_fold[per_fold["phase"] == phase]
        phase_label = PHASE_DISPLAY.get(phase, phase.capitalize())
        for label in CROSSVAL_FOLD_ORDER:
            model_key = model_lookup.get(label)
            display_label = FOLD_LABEL_OVERRIDES.get(label, label)
            if not model_key:
                row_values = ["--"] * len(folds)
                summary = "--"
            else:
                rows = phase_subset[phase_subset["model"] == model_key]
                fold_map = {int(row.fold): float(row.mean_metric) for row in rows.itertuples()}
                entries: list[str] = []
                vals: list[float] = []
                for fold in folds:
                    value = fold_map.get(fold)
                    entries.append(_format_val(value))
                    if value is not None and np.isfinite(value):
                        vals.append(float(value))
                row_values = entries
                summary = _format_mean_std(vals)
            row = [display_label, phase_label, *row_values, summary]
            lines.append(" & ".join(row) + " \\\\")
        if idx < phase_count - 1:
            lines.append("\\addlinespace")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _build_phase_topk_table(
    topk_df: pd.DataFrame,
    model_lookup: Mapping[str, str],
    *,
    phase_window: str = PHASE_WINDOW_DEFAULT,
) -> str | None:
    subset = topk_df.copy()
    subset = subset.dropna(subset=["phase", "fold"])
    subset = subset[subset["wavenumber_range"] == phase_window]
    if subset.empty:
        return None
    subset["fold"] = subset["fold"].astype(int)
    subset["phase"] = subset["phase"].astype(str)
    subset["k"] = subset["k"].astype(int)
    subset = (
        subset.groupby(["model", "phase", "k", "fold"], as_index=False)["accuracy"]
        .mean()
    )
    folds = sorted(subset["fold"].unique())
    k_values = sorted(subset["k"].unique())
    phases_present = [p for p in PHASE_ORDER if (subset["phase"] == p).any()]
    if not folds or not k_values or not phases_present:
        return None
    col_format = "llc" + "c" * len(folds) + "c"
    lines = [f"\\begin{{tabular}}{{{col_format}}}", "\\toprule"]
    n_cols = len(folds) + 4
    window_label = format_window_label(phase_window)
    lines.append(
        f"\\multicolumn{{{n_cols}}}{{l}}{{\\textbf{{Phase-stratified Top-$k$ accuracy ({window_label} cm$^{{-1}}$)}}}} \\\\"
    )
    lines.append("\\midrule")
    lines.append(
        f"Model & Phase & $k$ & \\multicolumn{{{len(folds)}}}{{c}}{{Fold}} & Mean $\\pm$ SD \\\\"
    )
    fold_header = " & ".join(str(fold) for fold in folds)
    lines.append(f" &  &  & {fold_header} & \\\\")
    lines.append(f"\\cmidrule(lr){{4-{len(folds) + 3}}}")
    lines.append("\\midrule")

    phase_count = len(phases_present)
    for idx, phase in enumerate(phases_present):
        phase_subset = subset[subset["phase"] == phase]
        phase_label = PHASE_DISPLAY.get(phase, phase.capitalize())
        for label in CROSSVAL_FOLD_ORDER:
            model_key = model_lookup.get(label)
            display_label = FOLD_LABEL_OVERRIDES.get(label, label)
            for k in k_values:
                if not model_key:
                    row_values = ["--"] * len(folds)
                    summary = "--"
                else:
                    rows = phase_subset[
                        (phase_subset["model"] == model_key) & (phase_subset["k"] == k)
                    ]
                    fold_map = {int(row.fold): float(row.accuracy) for row in rows.itertuples()}
                    entries: list[str] = []
                    vals: list[float] = []
                    for fold in folds:
                        value = fold_map.get(fold)
                        entries.append(_format_val(value))
                        if value is not None and np.isfinite(value):
                            vals.append(float(value))
                    row_values = entries
                    summary = _format_mean_std(vals)
                if all(val == "--" for val in row_values):
                    continue
                row = [display_label, phase_label, f"{k}", *row_values, summary]
                lines.append(" & ".join(row) + " \\\\")
        if idx < phase_count - 1:
            lines.append("\\addlinespace")

    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def write_supporting_tables(
    tables_root: Path,
    *,
    metric: str,
    suffix: str,
    model_lookup: Mapping[str, str],
) -> None:
    sources = load_supporting_info_sources(metric)
    if sources is None:
        print(f"[warn] Skipping supporting tables for metric '{metric}' (aggregate CSVs missing).")
        return
    raw_df, topk_df = sources
    window_tables: list[str] = []
    phase_tables: list[str] = []

    window_mean = _build_window_mean_table(raw_df, model_lookup)
    window_topk = _build_window_topk_table(topk_df, model_lookup)
    if window_mean:
        window_tables.append(window_mean)
    if window_topk:
        window_tables.append(window_topk)

    phase_mean = _build_phase_mean_table(raw_df, model_lookup)
    phase_topk = _build_phase_topk_table(topk_df, model_lookup)
    if phase_mean:
        phase_tables.append(phase_mean)
    if phase_topk:
        phase_tables.append(phase_topk)

    if window_tables:
        content = ["% Auto-generated by update_manuscript_tables.py; do not edit manually.", *window_tables]
        write_text(tables_root / f"window_metrics_full{suffix}.tex", "\n\n".join(content))
    if phase_tables:
        content = ["% Auto-generated by update_manuscript_tables.py; do not edit manually.", *phase_tables]
        write_text(tables_root / f"phase_metrics_full{suffix}.tex", "\n\n".join(content))


def format_mcnemar_row(row: pd.Series) -> str:
    def _format_p_value_for_table(value: float) -> str:
        p_value = float(value)
        if p_value < MCNEMAR_P_DISPLAY_THRESHOLD:
            return "$<0.001$"
        return f"{p_value:.1e}"

    delta = f"{row['delta_top1']:+.3f}"
    ci = f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
    n01 = int(row["n01"])
    n10 = int(row["n10"])
    discordant = int(row["discordant"])
    p_value = _format_p_value_for_table(row["mcnemar_p"])
    return delta, ci, str(n01), str(n10), str(discordant), p_value


def build_mcnemar_table(
    stats: pd.DataFrame,
    order: list[tuple[str, str]],
) -> str:
    def display_label(label: str) -> str:
        return DISPLAY_LABEL_OVERRIDES.get(label, label)

    lines = [
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Model A & Model B & $\\Delta$Top-1 & 95\\% CI & $n_{01}$ & $n_{10}$ & Discordant & McNemar $p$ \\\\ \\midrule",
    ]
    for a_label, b_label in order:
        if (a_label, b_label) in stats.index:
            row = stats.loc[(a_label, b_label)]
        elif (b_label, a_label) in stats.index:
            row = stats.loc[(b_label, a_label)]
            row = row.copy()
            row["delta_top1"] = -row["delta_top1"]
            row["ci_low"], row["ci_high"] = -row["ci_high"], -row["ci_low"]
            row["n01"], row["n10"] = row["n10"], row["n01"]
        else:
            raise KeyError(f"No McNemar stats for pair ({a_label}, {b_label})")
        delta, ci, n01, n10, discordant, p_value = format_mcnemar_row(row)
        lines.append(
            f"{display_label(a_label)} & {display_label(b_label)} & {delta} & {ci} & {n01} & {n10} & {discordant} & {p_value} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def build_fixed_performance_table(
    fixed_top1: pd.DataFrame,
    fixed_mean: pd.DataFrame,
    order: list[str],
) -> str:
    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Model & Top-1 (cosine) & Cosine similarity \\\\ \\midrule",
    ]
    for label in order:
        if label not in fixed_top1.index:
            raise KeyError(f"No Top-1 stats for '{label}'")
        if label not in fixed_mean.index:
            raise KeyError(f"No mean cosine stats for '{label}'")
        row = fixed_top1.loc[label]
        top1 = f"${row['top1_accuracy']:.3f} \\pm {row['bootstrap_se']:.3f}$"
        mean_row = fixed_mean.loc[label]
        lines.append(
            f"{label} & {top1} & ${mean_row['mean_cosine']:.3f} \\pm {mean_row['mean_cosine_se']:.3f}$ \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def _macro_name(prefix: str, label: str) -> str:
    base = MACRO_LABEL_OVERRIDES.get(label, "".join(ch for ch in label if ch.isalnum()))
    if not base:
        raise ValueError(f"Cannot build macro name for label '{label}'")
    return f"\\{prefix}{base}"


def _sanitize_label(label: str) -> str:
    return MACRO_LABEL_OVERRIDES.get(label, "".join(ch for ch in label if ch.isalnum()))


def _pair_macro_name(prefix: str, label_a: str, label_b: str) -> str:
    return f"\\{prefix}{_sanitize_label(label_a)}Vs{_sanitize_label(label_b)}"


def write_main_text_macros(
    tables_root: Path,
    fixed_top1: pd.DataFrame,
    fixed_mean: pd.DataFrame,
    *,
    mean_rank: pd.DataFrame | None = None,
    crossval_top1_stats: pd.DataFrame | None = None,
    crossval_mean_cosine: pd.DataFrame | None = None,
    mcnemar_stats: pd.DataFrame | None = None,
    descriptor_stats: Mapping[str, dict] | None = None,
    pretraining_stats: Mapping[str, dict] | None = None,
    consensus_stats: Mapping[str, float] | None = None,
) -> None:
    labels = [
        "MPNN",
        "Original PASGeN",
        "PaiNN",
        "Chemprop-IR",
        "DFT (B3LYP/6-31G(d))",
        "GFN2-xTB",
    ]
    missing = [label for label in labels if label not in fixed_top1.index]
    if missing:
        raise KeyError(f"Missing Top-1 stats for labels: {', '.join(missing)}")
    missing_mean = [label for label in FIXED_PERFORMANCE_ORDER if label not in fixed_mean.index]
    if missing_mean:
        raise KeyError(f"Missing mean cosine stats for labels: {', '.join(missing_mean)}")

    lines = [
        "% Auto-generated by update_manuscript_tables.py; do not edit manually.",
    ]

    def _percent(value: float) -> float:
        return value * 100.0

    percent_labels = labels

    for label in labels:
        macro = _macro_name("FixedTopOne", label)
        value = fixed_top1.loc[label, "top1_accuracy"]
        lines.append(f"\\providecommand{{{macro}}}{{{value:.3f}}}")
        count_macro = _macro_name("FixedCorrectCount", label)
        counts = int(fixed_top1.loc[label, "correct_at_1"])
        lines.append(f"\\providecommand{{{count_macro}}}{{{counts}}}")
    for label in percent_labels:
        macro = _macro_name("FixedTopOnePercent", label)
        value = _percent(fixed_top1.loc[label, "top1_accuracy"])
        lines.append(f"\\providecommand{{{macro}}}{{{value:.1f}}}")

    for label in FIXED_PERFORMANCE_ORDER:
        macro = _macro_name("FixedMeanCosine", label)
        mean_row = fixed_mean.loc[label]
        lines.append(f"\\providecommand{{{macro}}}{{{mean_row['mean_cosine']:.3f}}}")
        se_macro = _macro_name("FixedMeanCosineSE", label)
        lines.append(f"\\providecommand{{{se_macro}}}{{{mean_row['mean_cosine_se']:.3f}}}")

    painn_over_mpnn = int(fixed_top1.loc["PaiNN", "correct_at_1"]
                            - fixed_top1.loc["MPNN", "correct_at_1"])
    chemprop_over_painn = int(fixed_top1.loc["Chemprop-IR", "correct_at_1"]
                                 - fixed_top1.loc["PaiNN", "correct_at_1"])
    lines.append(f"\\providecommand{{\\FixedCorrectDeltaPaiNNMinusMPNN}}{{{painn_over_mpnn}}}")
    lines.append(f"\\providecommand{{\\FixedCorrectDeltaChempropMinusPaiNN}}{{{chemprop_over_painn}}}")

    if consensus_stats is not None:
        required_consensus = {
            "fixed_top1",
            "fixed_correct_at_1",
            "fixed_total",
            "fixed_mean_rank",
            "cross_top1_mean",
            "cross_top1_sd",
            "cross_cos_mean",
            "cross_cos_sd",
        }
        missing_consensus = sorted(required_consensus - set(consensus_stats.keys()))
        if missing_consensus:
            raise KeyError(
                "Consensus stats missing required fields: "
                + ", ".join(missing_consensus)
            )
        consensus_top1 = float(consensus_stats["fixed_top1"])
        consensus_correct = int(consensus_stats["fixed_correct_at_1"])
        consensus_mean_rank = float(consensus_stats["fixed_mean_rank"])
        lines.append(f"\\providecommand{{\\FixedTopOneConsensus}}{{{consensus_top1:.3f}}}")
        lines.append(f"\\providecommand{{\\FixedCorrectCountConsensus}}{{{consensus_correct}}}")
        lines.append(f"\\providecommand{{\\FixedTopOnePercentConsensus}}{{{_percent(consensus_top1):.1f}}}")
        lines.append(f"\\providecommand{{\\FixedMeanRankConsensus}}{{{consensus_mean_rank:.3f}}}")

        if "fixed_mean_cosine" in consensus_stats:
            lines.append(
                f"\\providecommand{{\\FixedMeanCosineConsensus}}{{{float(consensus_stats['fixed_mean_cosine']):.3f}}}"
            )

        painn_correct = int(fixed_top1.loc["PaiNN", "correct_at_1"])
        lines.append(
            f"\\providecommand{{\\FixedCorrectDeltaConsensusMinusPaiNN}}{{{consensus_correct - painn_correct}}}"
        )

        lines.append(
            f"\\providecommand{{\\CrossTopOneConsensus}}{{{float(consensus_stats['cross_top1_mean']):.3f}}}"
        )
        lines.append(
            f"\\providecommand{{\\CrossTopOneSDConsensus}}{{{float(consensus_stats['cross_top1_sd']):.3f}}}"
        )
        lines.append(
            f"\\providecommand{{\\CrossMeanCosineConsensus}}{{{float(consensus_stats['cross_cos_mean']):.3f}}}"
        )
        lines.append(
            f"\\providecommand{{\\CrossMeanCosineSDConsensus}}{{{float(consensus_stats['cross_cos_sd']):.3f}}}"
        )

    if mean_rank is not None:
        mean_rank = mean_rank.set_index("Model") if "Model" in mean_rank.columns else mean_rank
        for label in FIXED_PERFORMANCE_ORDER:
            if label in mean_rank.index and pd.notna(mean_rank.loc[label, "mean_rank"]):
                macro = _macro_name("FixedMeanRank", label)
                lines.append(f"\\providecommand{{{macro}}}{{{mean_rank.loc[label, 'mean_rank']:.3f}}}")

    if crossval_top1_stats is not None:
        for label in FIXED_PERFORMANCE_ORDER:
            if label in crossval_top1_stats.index:
                row = crossval_top1_stats.loc[label]
                macro = _macro_name("CrossTopOne", label)
                sd_macro = _macro_name("CrossTopOneSD", label)
                lines.append(f"\\providecommand{{{macro}}}{{{row['mean']:.3f}}}")
                lines.append(f"\\providecommand{{{sd_macro}}}{{{row['std']:.3f}}}")

    if crossval_mean_cosine is not None:
        for label in FIXED_PERFORMANCE_ORDER:
            if label in crossval_mean_cosine.index:
                row = crossval_mean_cosine.loc[label]
                macro = _macro_name("CrossMeanCosine", label)
                sd_macro = _macro_name("CrossMeanCosineSD", label)
                lines.append(f"\\providecommand{{{macro}}}{{{row['mean_cosine']:.3f}}}")
                lines.append(f"\\providecommand{{{sd_macro}}}{{{row['mean_cosine_std']:.3f}}}")

    if mcnemar_stats is not None and not mcnemar_stats.empty:
        if {"Model A", "Model B"}.issubset(mcnemar_stats.columns):
            stats_indexed = mcnemar_stats.set_index(["Model A", "Model B"])
        else:
            stats_indexed = mcnemar_stats.copy()
            if not isinstance(stats_indexed.index, pd.MultiIndex):
                raise ValueError("mcnemar_stats must have MultiIndex or Model columns")
        for (label_a, label_b) in MCNEMAR_ORDER:
            if (label_a, label_b) in stats_indexed.index:
                row = stats_indexed.loc[(label_a, label_b)]
                delta = row["delta_top1"]
                p_value = row["mcnemar_p"]
            elif (label_b, label_a) in stats_indexed.index:
                row = stats_indexed.loc[(label_b, label_a)]
                delta = -row["delta_top1"]
                p_value = row["mcnemar_p"]
            else:
                continue
            delta_macro = _pair_macro_name("McNemarDelta", label_a, label_b)
            p_macro = _pair_macro_name("McNemarP", label_a, label_b)
            lines.append(f"\\providecommand{{{delta_macro}}}{{{delta:.3f}}}")
            lines.append(f"\\providecommand{{{p_macro}}}{{{p_value:.1e}}}")

    if descriptor_stats:
        for macro_suffix, stats in descriptor_stats.items():
            coeff_macro = f"\\PLSCoeff{macro_suffix}"
            low_macro = f"\\PLSCoeff{macro_suffix}CILow"
            high_macro = f"\\PLSCoeff{macro_suffix}CIHigh"
            lines.append(f"\\providecommand{{{coeff_macro}}}{{{stats['coef_mean']:.3f}}}")
            lines.append(f"\\providecommand{{{low_macro}}}{{{stats['ci_low']:.3f}}}")
            lines.append(f"\\providecommand{{{high_macro}}}{{{stats['ci_high']:.3f}}}")

    if pretraining_stats:
        for label, stats in pretraining_stats.items():
            suffix = _sanitize_label(label)
            lines.append(f"\\providecommand{{\\PretrainTopOneMeanPre{suffix}}}{{{stats['mean_pre']:.3f}}}")
            lines.append(f"\\providecommand{{\\PretrainTopOneMeanScratch{suffix}}}{{{stats['mean_scratch']:.3f}}}")
            lines.append(f"\\providecommand{{\\PretrainTopOneDelta{suffix}}}{{{stats['mean_delta']:.3f}}}")
            lines.append(f"\\providecommand{{\\PretrainTopOneSdPre{suffix}}}{{{stats['sd_pre']:.3f}}}")
            lines.append(f"\\providecommand{{\\PretrainTopOneSdScratch{suffix}}}{{{stats['sd_scratch']:.3f}}}")
            lines.append(f"\\providecommand{{\\PretrainTopOneSdReduction{suffix}}}{{{stats['sd_reduction']:.3f}}}")

    write_text(tables_root / "main_text_numbers.tex", "\n".join(lines))


def load_descriptor_feature_stats() -> dict[str, dict]:
    if not PLS_SUMMARY_PATH.exists():
        return {}
    df = pd.read_csv(PLS_SUMMARY_PATH)
    df = df[df["target"].str.contains("reciprocal_rank_diff", na=False)]
    stats: dict[str, dict] = {}
    for feature, macro_suffix in DESCRIPTOR_FEATURE_MAP.items():
        row = df[df["feature"] == feature]
        if row.empty:
            continue
        entry = row.iloc[0]
        stats[macro_suffix] = {
            "coef_mean": float(entry["coef_mean"]),
            "ci_low": float(entry["ci_low"]),
            "ci_high": float(entry["ci_high"]),
        }
    return stats



def build_main_performance_table(
    crossval_top1_stats: pd.DataFrame,
    crossval_mean_cosine: pd.DataFrame,
    fixed_top1: Mapping[str, float],
    order: list[str],
) -> str:
    lines = [
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & Top-1 (10-fold) & Cosine similarity (10-fold) & Top-1 (fixed test) \\\\ \\midrule",
    ]
    for label in order:
        has_cross_top1 = label in crossval_top1_stats.index
        has_cross_cos = label in crossval_mean_cosine.index
        has_fixed = label in fixed_top1

        if has_cross_top1 != has_cross_cos:
            raise KeyError(
                f"Inconsistent cross-validation coverage for '{label}': "
                f"Top-1 present={has_cross_top1}, cosine present={has_cross_cos}."
            )
        if not has_fixed:
            raise KeyError(f"No fixed-test Top-1 value for '{label}'")
        if not has_cross_top1 and label not in MAIN_PERFORMANCE_MISSING_CV_ALLOWED:
            raise KeyError(f"Cross-validation values are required for '{label}'")

        if has_cross_top1:
            mean = crossval_top1_stats.loc[label, "mean"]
            std = crossval_top1_stats.loc[label, "std"]
            cos_mean = crossval_mean_cosine.loc[label, "mean_cosine"]
            cos_std = crossval_mean_cosine.loc[label, "mean_cosine_std"]
            top1_10fold = f"${mean:.3f} \\pm {std:.3f}$"
            cosine_10fold = f"${cos_mean:.3f} \\pm {cos_std:.3f}$"
        else:
            top1_10fold = "-"
            cosine_10fold = "-"
        fixed_value = fixed_top1[label]
        display_label = DISPLAY_LABEL_OVERRIDES.get(label, label)
        lines.append(
            f"{display_label} & {top1_10fold} & {cosine_10fold} & {fixed_value:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)




def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def _generate_tables_for_metric(stats_root: Path, tables_root: Path, metric: str) -> bool:
    suffix = metric_suffix(metric)
    cross_dir = stats_root / f"crossval{suffix}"
    fixed_dir = stats_root / f"fixed{suffix}"

    required = [
        cross_dir / "top1_summary.csv",
        fixed_dir / "top1_summary.csv",
        cross_dir / "top1_mcnemar.csv",
        cross_dir / "top1_by_fold.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        print(f"[warn] Skipping metric '{metric}' (missing files: {', '.join(str(p) for p in missing)})")
        return False

    cross_top1 = load_dataframe(required[0])
    fixed_top1 = load_dataframe(required[1])
    cross_mcnemar = load_mcnemar(required[2])
    crossval_per_fold = pd.read_csv(required[3])
    crossval_raw_mean_path = cross_dir / "raw_mean_metrics.csv"
    model_lookup = cross_top1["model_key"].to_dict()

    top1_table = build_top1_table(cross_top1, fixed_top1, TOP1_TABLE_ORDER, include_se=True)
    top1_xtb_table = build_top1_table(cross_top1, fixed_top1, TOP1_XTB_ORDER, include_se=False)
    mcnemar_table = build_mcnemar_table(cross_mcnemar, MCNEMAR_ORDER)
    mcnemar_xtb_table = build_mcnemar_table(cross_mcnemar, MCNEMAR_XTB_ORDER)
    crossval_fold_table = build_crossval_fold_table(crossval_per_fold, CROSSVAL_FOLD_ORDER)
    crossval_summary_table = build_crossval_summary_table(crossval_per_fold, CROSSVAL_FOLD_ORDER)
    crossval_top1_stats = compute_crossval_top1_stats(crossval_per_fold)

    write_text(tables_root / f"top1_bootstrap_summary{suffix}.tex", top1_table)
    write_text(tables_root / f"top1_bootstrap_summary_xtb{suffix}.tex", top1_xtb_table)
    write_text(tables_root / f"top1_mcnemar_summary{suffix}.tex", mcnemar_table)
    write_text(tables_root / f"top1_mcnemar_summary_xtb{suffix}.tex", mcnemar_xtb_table)
    write_text(tables_root / f"top1_crossval_folds{suffix}.tex", crossval_fold_table)
    write_text(tables_root / f"top1_crossval_summary{suffix}.tex", crossval_summary_table)

    if metric == "masked_cosine":
        fixed_mean_path = fixed_dir / "mean_cosine_summary.csv"
        mean_rank_path = fixed_dir / "mean_rank_summary.csv"
        mean_rank_df = pd.read_csv(mean_rank_path) if mean_rank_path.exists() else None
        crossval_mean_cosine = None
        consensus_stats = None
        pretraining_stats = None
        if fixed_mean_path.exists():
            fixed_mean = load_dataframe(fixed_mean_path).rename(
                columns={
                    "mean_self_metric": "mean_cosine",
                    "bootstrap_se": "mean_cosine_se",
                }
            )
            fixed_top1_for_performance, fixed_mean_for_performance = append_original_pasgen_fixed_stats(
                fixed_top1,
                fixed_mean,
            )
            fixed_table = build_fixed_performance_table(
                fixed_top1_for_performance,
                fixed_mean_for_performance,
                FIXED_PERFORMANCE_ORDER,
            )
            write_text(tables_root / "fixed_performance.tex", fixed_table)
            base_performance_order = [
                label for label in FIXED_PERFORMANCE_ORDER if label != ORIGINAL_PASGEN_LABEL
            ]
            ordered_cv_top1 = pd.concat(
                [
                    crossval_top1_stats.loc[base_performance_order],
                    load_original_pasgen_crossval_top1_stats(metric),
                ]
            ).reindex(FIXED_PERFORMANCE_ORDER)
            if crossval_raw_mean_path.exists():
                model_key_lookup = cross_top1["model_key"].to_dict()
                crossval_mean_cosine = pd.concat(
                    [
                        compute_crossval_mean_cosine(
                            crossval_raw_mean_path,
                            model_key_lookup,
                            base_performance_order,
                        ),
                        load_original_pasgen_crossval_mean_cosine(),
                    ]
                ).reindex(FIXED_PERFORMANCE_ORDER)
                consensus_stats = load_consensus_stats_for_main_table()
                kanakala_fixed_top1 = load_kanakala_fixed_top1()

                main_cv_top1 = ordered_cv_top1.copy()
                main_cv_top1.loc["Consensus", "mean"] = consensus_stats["cross_top1_mean"]
                main_cv_top1.loc["Consensus", "std"] = consensus_stats["cross_top1_sd"]

                main_cv_cosine = crossval_mean_cosine.copy()
                main_cv_cosine.loc["Consensus", "mean_cosine"] = consensus_stats["cross_cos_mean"]
                main_cv_cosine.loc["Consensus", "mean_cosine_std"] = consensus_stats["cross_cos_sd"]

                main_fixed_top1 = {
                    label: float(fixed_top1_for_performance.loc[label, "top1_accuracy"])
                    for label in FIXED_PERFORMANCE_ORDER
                }
                main_fixed_top1["Consensus"] = float(consensus_stats["fixed_top1"])
                main_fixed_top1["Contrastive learning baseline"] = float(kanakala_fixed_top1)

                main_table = build_main_performance_table(
                    main_cv_top1,
                    main_cv_cosine,
                    main_fixed_top1,
                    MAIN_PERFORMANCE_ORDER,
                )
                write_text(tables_root / "main_performance.tex", main_table)
            descriptor_stats = load_descriptor_feature_stats()
            # Pretraining-vs-scratch reporting was removed from the manuscript;
            # keep main-text macros limited to scratch-model results.
            pretraining_stats = None
            write_main_text_macros(
                tables_root,
                fixed_top1_for_performance,
                fixed_mean_for_performance,
                mean_rank=mean_rank_df,
                crossval_top1_stats=ordered_cv_top1,
                crossval_mean_cosine=crossval_mean_cosine,
                mcnemar_stats=cross_mcnemar,
                descriptor_stats=descriptor_stats,
                pretraining_stats=pretraining_stats,
                consensus_stats=consensus_stats,
            )
    write_supporting_tables(
        tables_root,
        metric=metric,
        suffix=suffix,
        model_lookup=model_lookup,
    )
    return True


def main(stats_root: Path, tables_root: Path, metrics: Sequence[str] | None = None) -> None:
    metrics_to_use = list(metrics) if metrics else ["masked_cosine"]
    success = False
    fixed_mean_table_written = False
    for raw_metric in metrics_to_use:
        normalized = normalize_metric_name(raw_metric)
        if not normalized:
            continue
        generated = _generate_tables_for_metric(stats_root, tables_root, normalized)
        success = success or generated

    if (tables_root / "main_performance.tex").exists():
        fixed_mean_table_written = True

    if not success:
        raise RuntimeError("Failed to generate manuscript tables for any metric.")
    if "masked_cosine" in metrics_to_use and not fixed_mean_table_written:
        raise RuntimeError("Failed to generate fixed-set performance table (mean cosine data missing?).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh manuscript tables using precomputed stats.")
    parser.add_argument(
        "--stats-root",
        type=Path,
        default=Path("analysis/pipeline/results/stats"),
        help="Directory containing stats CSV outputs (default: analysis/pipeline/results/stats).",
    )
    parser.add_argument(
        "--tables-root",
        type=Path,
        default=Path("manuscript/tables"),
        help="Directory where LaTeX table files will be written (default: manuscript/tables).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["cosine"],
        help="One or more similarity metrics to refresh (e.g., cosine, sis).",
    )
    args = parser.parse_args()
    main(args.stats_root, args.tables_root, args.metrics)
