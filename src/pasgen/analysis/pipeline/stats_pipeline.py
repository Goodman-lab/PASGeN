#!/usr/bin/env python3
"""Reusable utilities for computing retrieval statistics for PASGeN analyses."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrueRanksFilter:
    """Filtering options applied to true_ranks.csv style files."""

    pred_range: str = "500_3500"
    wavenumber_range: str | None = "500_3500"
    metric: str = "masked_cosine"
    window: str | None = "500-3500"
    phase: str | None = None

    def build_mask(self, frame: pd.DataFrame) -> pd.Series:
        mask = frame["pred_range"] == self.pred_range
        if self.wavenumber_range is not None and "wavenumber_range" in frame.columns:
            mask &= frame["wavenumber_range"] == self.wavenumber_range
        if self.metric is not None and "metric" in frame.columns:
            mask &= frame["metric"] == self.metric
        if self.window is not None and "window" in frame.columns:
            mask &= frame["window"] == self.window
        if self.phase is not None and "phase" in frame.columns:
            mask &= frame["phase"] == self.phase
        return mask


@dataclass(frozen=True)
class ModelSpec:
    """Model configuration including display label."""

    key: str
    label: str


def load_true_ranks(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame


def load_raw_mean_metrics(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame


def subset_true_ranks(
    frame: pd.DataFrame,
    spec: ModelSpec,
    cfg: TrueRanksFilter,
) -> pd.DataFrame:
    mask = cfg.build_mask(frame)
    mask &= frame["model"] == spec.key
    return frame.loc[mask].copy()


def bootstrap_mean_stats(
    values: Sequence[float],
    *,
    iters: int = 5000,
    seed: int = 0,
    ci: float = 95.0,
) -> tuple[float, float, tuple[float, float]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return float("nan"), float("nan"), (float("nan"), float("nan"))
    if n == 1:
        point = float(arr[0])
        return point, 0.0, (point, point)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    samples = arr[idx]
    means = samples.mean(axis=1)
    point = float(arr.mean())
    std_err = float(means.std(ddof=1))
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(means, [alpha, 100.0 - alpha])
    return point, std_err, (float(lo), float(hi))


def compute_top1_summary(
    frame: pd.DataFrame,
    models: Sequence[ModelSpec],
    cfg: TrueRanksFilter,
    *,
    bootstrap_iters: int = 5000,
    bootstrap_seed: int = 0,
    bootstrap_ci: float = 95.0,
) -> pd.DataFrame:
    records: list[dict] = []
    for index, spec in enumerate(models):
        df = subset_true_ranks(frame, spec, cfg)
        true_rank = pd.to_numeric(df.get("true_rank"), errors="coerce")
        true_rank = true_rank.dropna()
        successes = (true_rank <= 1).astype(float)
        if successes.empty:
            records.append(
                {
                    "Model": spec.label,
                    "model_key": spec.key,
                    "top1_accuracy": float("nan"),
                    "bootstrap_se": float("nan"),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "correct_at_1": 0,
                    "total": 0,
                }
            )
            continue
        point, std_err, (ci_lo, ci_hi) = bootstrap_mean_stats(
            successes.values,
            iters=bootstrap_iters,
            seed=bootstrap_seed + index,
            ci=bootstrap_ci,
        )
        records.append(
            {
                "Model": spec.label,
                "model_key": spec.key,
                "top1_accuracy": point,
                "bootstrap_se": std_err,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "correct_at_1": int(successes.sum()),
                "total": int(successes.size),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_top1_by_fold(
    frame: pd.DataFrame,
    models: Sequence[ModelSpec],
    cfg: TrueRanksFilter,
) -> pd.DataFrame:
    mask = cfg.build_mask(frame)
    filtered = frame.loc[mask].copy()
    if "fold" not in filtered.columns:
        return pd.DataFrame()

    filtered["fold"] = pd.to_numeric(filtered["fold"], errors="coerce").astype(pd.Int64Dtype())
    filtered = filtered.dropna(subset=["fold"])
    if filtered.empty:
        return pd.DataFrame()

    model_lookup = {spec.key: spec for spec in models}
    filtered = filtered[filtered["model"].isin(model_lookup.keys())].copy()
    if filtered.empty:
        return pd.DataFrame()

    filtered["success"] = pd.to_numeric(filtered["true_rank"], errors="coerce") <= 1

    grouped = filtered.groupby(["model", "fold"], sort=True)
    records: list[dict] = []
    for (model_key, fold), group in grouped:
        group = group.dropna(subset=["success"])
        if group.empty:
            continue
        spec = model_lookup[model_key]
        successes = group["success"].astype(bool)
        total = int(successes.size)
        correct = int(successes.sum())
        accuracy = float(correct / total) if total else float("nan")
        records.append(
            {
                "Model": spec.label,
                "model_key": spec.key,
                "fold": int(fold),
                "top1_accuracy": accuracy,
                "correct_at_1": correct,
                "total": total,
            }
        )

    df = pd.DataFrame.from_records(records)
    if not df.empty:
        df = df.sort_values(["Model", "fold"]).reset_index(drop=True)
    return df


def compute_top1_pivot(
    frame: pd.DataFrame,
    model_keys: Iterable[str],
    cfg: TrueRanksFilter,
) -> pd.DataFrame:
    mask = cfg.build_mask(frame)
    filtered = frame.loc[mask].copy()
    filtered = filtered[filtered["model"].isin(set(model_keys))]
    if filtered.empty:
        return pd.DataFrame()
    pivot = (
        filtered
        .pivot_table(index="true_id", columns="model", values="true_rank", aggfunc="first")
        .dropna(how="all")
    )
    return pivot


def compute_mean_rank_summary(
    frame: pd.DataFrame,
    models: Sequence[ModelSpec],
    cfg: TrueRanksFilter,
) -> pd.DataFrame:
    records: list[dict] = []
    for spec in models:
        df = subset_true_ranks(frame, spec, cfg)
        ranks = pd.to_numeric(df.get("true_rank"), errors="coerce")
        ranks = ranks.dropna()
        if ranks.empty:
            records.append(
                {
                    "Model": spec.label,
                    "model_key": spec.key,
                    "mean_rank": float("nan"),
                    "median_rank": float("nan"),
                    "count": 0,
                }
            )
            continue
        records.append(
            {
                "Model": spec.label,
                "model_key": spec.key,
                "mean_rank": float(ranks.mean()),
                "median_rank": float(ranks.median()),
                "count": int(ranks.size),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_mcnemar_summary(
    frame: pd.DataFrame,
    pairs: Sequence[tuple[ModelSpec, ModelSpec]],
    cfg: TrueRanksFilter,
    *,
    bootstrap_iters: int = 5000,
    bootstrap_seed: int = 0,
    bootstrap_ci: float = 95.0,
) -> pd.DataFrame:
    from scipy.stats import binomtest

    pivot = compute_top1_pivot(frame, [spec.key for pair in pairs for spec in pair], cfg)
    if pivot.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for offset, (spec_a, spec_b) in enumerate(pairs):
        columns = [spec_a.key, spec_b.key]
        if not set(columns).issubset(pivot.columns):
            continue
        sub = pivot[columns].dropna()
        if sub.empty:
            continue
        a = (sub[spec_a.key] <= 1).astype(int)
        b = (sub[spec_b.key] <= 1).astype(int)
        n01 = int(((a == 0) & (b == 1)).sum())
        n10 = int(((a == 1) & (b == 0)).sum())
        discordant = n01 + n10
        diff = a.mean() - b.mean()
        if discordant > 0:
            p_value = float(binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
        else:
            p_value = float("nan")
        boot_diff, boot_se, (ci_lo, ci_hi) = bootstrap_mean_stats(
            (a - b).to_numpy(),
            iters=bootstrap_iters,
            seed=bootstrap_seed + offset,
            ci=bootstrap_ci,
        )
        rows.append(
            {
                "Model A": spec_a.label,
                "Model B": spec_b.label,
                "model_key_a": spec_a.key,
                "model_key_b": spec_b.key,
                "delta_top1": float(diff),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "n01": n01,
                "n10": n10,
                "discordant": discordant,
                "mcnemar_p": p_value,
                "bootstrap_delta": boot_diff,
                "bootstrap_se": boot_se,
            }
        )
    return pd.DataFrame.from_records(rows)


def _ensure_plots_fast():
    import importlib
    import types
    import sys

    if "plots_fast" in sys.modules:
        return sys.modules["plots_fast"]
    if "dotenv" not in sys.modules:
        dotenv_stub = types.ModuleType("dotenv")
        dotenv_stub.load_dotenv = lambda *args, **kwargs: None  # type: ignore[assignment]
        sys.modules["dotenv"] = dotenv_stub
    module = importlib.import_module("plots_fast")
    return module


def _parse_window_ranges(range_str: str) -> list[tuple[int, int]]:
    parts = [int(x) for x in str(range_str).split("_") if x]
    if len(parts) % 2:
        raise ValueError(f"Invalid window string: {range_str!r}")
    return [(parts[i], parts[i + 1]) for i in range(0, len(parts), 2)]


def compute_mean_self_metrics(
    models: Sequence[ModelSpec],
    *,
    pred_range: str,
    wavenumber_range: str,
    metric: str,
    loss_function: str,
    pasgen_root: Path,
    sigma: float,
    bootstrap_iters: int = 5000,
    bootstrap_seed: int = 0,
    bootstrap_ci: float = 95.0,
) -> pd.DataFrame:
    plots_fast = _ensure_plots_fast()
    ranges = _parse_window_ranges(wavenumber_range)

    records: list[dict] = []
    for offset, spec in enumerate(models):
        try:
            batch = plots_fast.load_model_arrays(str(pasgen_root), spec.key, pred_range, loss_function, ranges)
        except FileNotFoundError:
            values = np.array([], dtype=float)
        else:
            if metric == "masked_cosine":
                scores, _, _ = plots_fast.cosine_scores_block(batch.y_pred, batch.y_true, batch.mask)
                diag = np.diag(scores)
            elif metric == "masked_cauchy":
                scores, _, _ = plots_fast.cosine_scores_block(batch.y_pred, batch.y_true, batch.mask)
                diag = np.diag(scores)
                diag = diag * diag
            elif metric == "masked_sis":
                dx = float(batch.x[1] - batch.x[0])
                kernel = plots_fast.gaussian_kernel(dx, sigma)
                y_pred_s = plots_fast.fft_convolve_same_batch(batch.y_pred, kernel)
                y_true_s = plots_fast.fft_convolve_same_batch(batch.y_true, kernel)
                scores = plots_fast.sis_scores_block(y_pred_s, y_true_s, batch.mask)
                diag = np.diag(scores)
            else:
                raise ValueError(f"Unsupported metric {metric!r}")
            values = np.asarray(diag, dtype=float)
            values = values[np.isfinite(values)]

        if values.size == 0:
            point = float("nan")
            std_err = float("nan")
            ci_low = float("nan")
            ci_high = float("nan")
        else:
            point, std_err, (ci_low, ci_high) = bootstrap_mean_stats(
                values,
                iters=bootstrap_iters,
                seed=bootstrap_seed + offset,
                ci=bootstrap_ci,
            )

        records.append(
            {
                "Model": spec.label,
                "model_key": spec.key,
                "mean_self_metric": point,
                "bootstrap_se": std_err,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "count": values.size,
            }
        )
    return pd.DataFrame.from_records(records)


def compute_mean_self_pairs(
    pairs: Sequence[tuple[ModelSpec, ModelSpec]],
    *,
    pred_range: str,
    wavenumber_range: str,
    metric: str,
    loss_function: str,
    pasgen_root: Path,
    sigma: float,
    bootstrap_iters: int = 5000,
    bootstrap_seed: int = 0,
    bootstrap_ci: float = 95.0,
) -> pd.DataFrame:
    plots_fast = _ensure_plots_fast()
    ranges = _parse_window_ranges(wavenumber_range)

    def series_for_model(model_key: str) -> pd.Series:
        batch = plots_fast.load_model_arrays(str(pasgen_root), model_key, pred_range, loss_function, ranges)
        if metric == "masked_cosine":
            scores, _, _ = plots_fast.cosine_scores_block(batch.y_pred, batch.y_true, batch.mask)
            diag = np.diag(scores)
        elif metric == "masked_cauchy":
            scores, _, _ = plots_fast.cosine_scores_block(batch.y_pred, batch.y_true, batch.mask)
            diag = np.diag(scores) ** 2
        elif metric == "masked_sis":
            dx = float(batch.x[1] - batch.x[0])
            kernel = plots_fast.gaussian_kernel(dx, sigma)
            y_pred_s = plots_fast.fft_convolve_same_batch(batch.y_pred, kernel)
            y_true_s = plots_fast.fft_convolve_same_batch(batch.y_true, kernel)
            scores = plots_fast.sis_scores_block(y_pred_s, y_true_s, batch.mask)
            diag = np.diag(scores)
        else:
            raise ValueError(f"Unsupported metric {metric!r}")
        diag = np.asarray(diag, dtype=float)
        mask = np.isfinite(diag)
        return pd.Series(diag[mask], index=pd.Index(batch.ids[mask], name="true_id"), name=model_key)

    rows: list[dict] = []
    for offset, (spec_a, spec_b) in enumerate(pairs):
        try:
            series_a = series_for_model(spec_a.key)
            series_b = series_for_model(spec_b.key)
        except FileNotFoundError:
            continue
        combined = pd.concat([series_a, series_b], axis=1, join="inner").dropna()
        if combined.empty:
            continue
        diff = combined.iloc[:, 0] - combined.iloc[:, 1]
        from scipy.stats import ttest_rel

        t_stat, p_value = ttest_rel(combined.iloc[:, 0], combined.iloc[:, 1])
        boot_diff, boot_se, (ci_low, ci_high) = bootstrap_mean_stats(
            diff.to_numpy(),
            iters=bootstrap_iters,
            seed=bootstrap_seed + offset,
            ci=bootstrap_ci,
        )
        rows.append(
            {
                "Model A": spec_a.label,
                "Model B": spec_b.label,
                "model_key_a": spec_a.key,
                "model_key_b": spec_b.key,
                "mean_a": float(combined.iloc[:, 0].mean()),
                "mean_b": float(combined.iloc[:, 1].mean()),
                "delta_mean": float(diff.mean()),
                "t_stat": float(t_stat),
                "t_p_value": float(p_value),
                "bootstrap_delta": boot_diff,
                "bootstrap_se": boot_se,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "paired_n": int(len(diff)),
            }
        )
    return pd.DataFrame.from_records(rows)


def compute_complementarity_counts(
    frame: pd.DataFrame,
    specs: Sequence[ModelSpec],
    cfg: TrueRanksFilter,
) -> pd.DataFrame:
    filtered = frame.loc[cfg.build_mask(frame)].copy()
    top_sets: dict[str, set[int]] = {}
    for spec in specs:
        subset = subset_true_ranks(filtered, spec, cfg)
        if subset.empty:
            continue
        hits = subset.loc[subset["true_rank"] == 1, "true_id"]
        top_sets[spec.label] = set(int(x) for x in hits.dropna().astype(int))

    if not top_sets:
        return pd.DataFrame()

    labels = list(top_sets.keys())
    base_ids = set.union(*top_sets.values()) if top_sets else set()
    universe_ids = set(int(x) for x in filtered["true_id"].dropna().astype(int))
    if len(labels) != 3:
        rows = [{"Model": label, "count_top1": len(ids)} for label, ids in top_sets.items()]
        return pd.DataFrame(rows)

    a, b, c = (top_sets.get(label, set()) for label in labels)

    categories = {
        f"{labels[0]} only": a - (b | c),
        f"{labels[1]} only": b - (a | c),
        f"{labels[2]} only": c - (a | b),
        f"{labels[0]} & {labels[1]}": (a & b) - c,
        f"{labels[0]} & {labels[2]}": (a & c) - b,
        f"{labels[1]} & {labels[2]}": (b & c) - a,
        "All three": a & b & c,
    }
    counts = [{"category": name, "count": len(ids)} for name, ids in categories.items()]
    none_count = len(universe_ids - base_ids)
    counts.append({"category": "None of them", "count": none_count})
    complement_df = pd.DataFrame(counts)
    return complement_df


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_json(data: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


__all__ = [
    "TrueRanksFilter",
    "ModelSpec",
    "bootstrap_mean_stats",
    "load_true_ranks",
    "subset_true_ranks",
    "compute_top1_summary",
    "compute_top1_by_fold",
    "compute_mcnemar_summary",
    "compute_mean_self_metrics",
    "compute_mean_self_pairs",
    "compute_complementarity_counts",
    "write_dataframe",
    "write_json",
]
