#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import shutil
import pandas as pd

from pasgen.paths import repo_root

from pasgen.analysis.pipeline.stats_pipeline import (
    ModelSpec,
    TrueRanksFilter,
    compute_mean_rank_summary,
    compute_mean_self_metrics,
    compute_mcnemar_summary,
    compute_top1_by_fold,
    compute_top1_summary,
    load_true_ranks,
    write_dataframe,
)
from pasgen.analysis.pipeline.update_manuscript_tables import main as update_tables


LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(repo_root()).resolve()
DEFAULT_SIS_SIGMA = 10.0

METRIC_ALIASES = {
    "cos": "masked_cosine",
    "cosine": "masked_cosine",
    "masked_cosine": "masked_cosine",
    "sis": "masked_sis",
    "masked_sis": "masked_sis",
    "cauchy": "masked_cauchy",
    "masked_cauchy": "masked_cauchy",
}


def normalize_metric_name(name: str) -> str:
    key = name.strip().lower()
    return METRIC_ALIASES.get(key, name.strip())


def metric_suffix(metric: str) -> str:
    short = metric.lower()
    if short.startswith("masked_"):
        short = short[len("masked_") :]
    short = short.replace(" ", "_")
    return "" if short in ("cosine", "") else f"_{short}"


@dataclass(frozen=True)
class ScenarioConfig:
    """Configuration needed to compute statistics for a single scenario."""

    name: str
    results_dir: Path
    models: Sequence[ModelSpec]
    mcnemar_pairs: Sequence[tuple[ModelSpec, ModelSpec]]
    filter: TrueRanksFilter = TrueRanksFilter(
        pred_range="500_3500",
        wavenumber_range="500_3500",
        metric="masked_cosine",
        window="500-3500",
    )
    top1_filename: str = "top1_summary.csv"
    mcnemar_filename: str = "top1_mcnemar.csv"
    fold_summary_filename: str | None = None
    mean_metric_filename: str | None = None
    mean_metric_models: Sequence[ModelSpec] | None = None
    mean_metric_loss_function: str | None = None
    mean_metric_sigma: float = DEFAULT_SIS_SIGMA
    mean_rank_filename: str | None = None
    mean_rank_models: Sequence[ModelSpec] | None = None

    @property
    def true_ranks_path(self) -> Path:
        return self.results_dir / "true_ranks.csv"


def _require_models(frame: pd.DataFrame, models: Sequence[ModelSpec], scenario: ScenarioConfig) -> None:
    present = set(frame.get("model", pd.Series(dtype=str)).astype(str).unique())
    missing = [spec.key for spec in models if spec.key not in present]
    if missing:
        raise RuntimeError(
            "Scenario '%s' is missing required models: %s" % (scenario.name, ", ".join(missing))
        )


def _filter_pairs(
    pairs: Sequence[tuple[ModelSpec, ModelSpec]],
    available_keys: Iterable[str],
    scenario: ScenarioConfig,
) -> list[tuple[ModelSpec, ModelSpec]]:
    available = set(available_keys)
    usable: list[tuple[ModelSpec, ModelSpec]] = []
    skipped: list[tuple[str, str]] = []
    for spec_a, spec_b in pairs:
        if spec_a.key in available and spec_b.key in available:
            usable.append((spec_a, spec_b))
        else:
            skipped.append((spec_a.key, spec_b.key))
    if skipped:
        LOGGER.warning(
            "Skipping %d McNemar pair(s) for scenario '%s' because the necessary models are missing: %s",
            len(skipped),
            scenario.name,
            "; ".join(f"{a} vs {b}" for a, b in skipped),
        )
    return usable


def _run_scenario(
    scenario: ScenarioConfig,
    *,
    output_root: Path,
    bootstrap_iters: int,
    bootstrap_seed: int,
    bootstrap_ci: float,
) -> None:
    LOGGER.info("Running stats for scenario '%s'", scenario.name)
    if not scenario.true_ranks_path.exists():
        raise FileNotFoundError(
            f"{scenario.true_ranks_path} does not exist. Did you run analysis/pipeline/plots_fast.py for this scenario?"
        )
    frame = load_true_ranks(scenario.true_ranks_path)
    if frame.empty:
        raise RuntimeError(f"true_ranks.csv for scenario '{scenario.name}' is empty")

    _require_models(frame, scenario.models, scenario)
    output_dir = output_root / scenario.name
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("  computing Top-1 bootstrap summary (%d models)", len(scenario.models))
    top1 = compute_top1_summary(
        frame,
        scenario.models,
        scenario.filter,
        bootstrap_iters=bootstrap_iters,
        bootstrap_seed=bootstrap_seed,
        bootstrap_ci=bootstrap_ci,
    )
    write_dataframe(top1, output_dir / scenario.top1_filename)

    if scenario.fold_summary_filename:
        LOGGER.info("  computing per-fold Top-1 accuracy table")
        top1_folds = compute_top1_by_fold(frame, scenario.models, scenario.filter)
        if top1_folds.empty:
            LOGGER.warning(
                "  Skipping per-fold Top-1 table for scenario '%s'; no fold information available",
                scenario.name,
            )
        else:
            write_dataframe(top1_folds, output_dir / scenario.fold_summary_filename)

    LOGGER.info("  computing McNemar comparisons (%d pairs)", len(scenario.mcnemar_pairs))
    pairs = _filter_pairs(scenario.mcnemar_pairs, frame["model"].unique(), scenario)
    if pairs:
        mcnemar = compute_mcnemar_summary(
            frame,
            pairs,
            scenario.filter,
            bootstrap_iters=bootstrap_iters,
            bootstrap_seed=bootstrap_seed,
            bootstrap_ci=bootstrap_ci,
        )
        if not mcnemar.empty:
            write_dataframe(mcnemar, output_dir / scenario.mcnemar_filename)
        else:
            LOGGER.warning("  McNemar computation yielded no rows for scenario '%s'", scenario.name)
    else:
        LOGGER.warning("  No valid McNemar pairs remain for scenario '%s'", scenario.name)

    if scenario.mean_metric_filename and scenario.mean_metric_models:
        loss_function = scenario.mean_metric_loss_function or "mse_pearson"
        wavenumber_range = scenario.filter.wavenumber_range
        if not wavenumber_range:
            LOGGER.warning(
                "  Skipping mean-metric summary for scenario '%s'; missing wavenumber_range",
                scenario.name,
            )
        else:
            try:
                mean_metrics = compute_mean_self_metrics(
                    scenario.mean_metric_models,
                    pred_range=scenario.filter.pred_range,
                    wavenumber_range=wavenumber_range,
                    metric=scenario.filter.metric,
                    loss_function=loss_function,
                    pasgen_root=REPO_ROOT,
                    sigma=scenario.mean_metric_sigma,
                    bootstrap_iters=bootstrap_iters,
                    bootstrap_seed=bootstrap_seed,
                    bootstrap_ci=bootstrap_ci,
                )
            except FileNotFoundError as exc:
                LOGGER.warning(
                    "  Skipping mean-metric summary for scenario '%s'; missing prediction arrays (%s)",
                    scenario.name,
                    exc,
                )
            except Exception as exc:
                LOGGER.warning(
                    "  Failed to compute mean-metric summary for scenario '%s': %s",
                    scenario.name,
                    exc,
                )
            else:
                LOGGER.info("  writing mean-metric summary for %s", scenario.name)
                write_dataframe(mean_metrics, output_dir / scenario.mean_metric_filename)

    if scenario.mean_rank_filename and scenario.mean_rank_models:
        rank_summary = compute_mean_rank_summary(
            frame,
            scenario.mean_rank_models,
            scenario.filter,
        )
        LOGGER.info("  writing mean-rank summary for %s", scenario.name)
        write_dataframe(rank_summary, output_dir / scenario.mean_rank_filename)

    raw_mean_src = scenario.results_dir / "raw_mean_metrics.csv"
    if raw_mean_src.exists():
        shutil.copy2(raw_mean_src, output_dir / "raw_mean_metrics.csv")


def _build_crossval_config(results_dir: Path, metric: str, suffix: str = "") -> ScenarioConfig:
    models = [
        ModelSpec("mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds", "MPNN"),
        ModelSpec("dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff_10_folds", "DimeNet"),
        ModelSpec("consensus_dimenet_mmff_mpnn_10_folds", "Consensus"),
        ModelSpec("dimenet_pretrained_dimenet_e128_h256_s32_b6_10_folds", "DimeNet (xTB)"),
        ModelSpec("consensus_dimenet_mpnn_10_folds", "Consensus (xTB)"),
    ]
    pairs = [
        (models[0], models[1]),
        (models[0], models[2]),
        (models[1], models[2]),
        (models[1], models[3]),
        (models[2], models[4]),
        (models[0], models[3]),
        (models[0], models[4]),
        (models[3], models[4]),
    ]
    return ScenarioConfig(
        name=f"crossval{suffix}",
        results_dir=results_dir,
        models=models,
        mcnemar_pairs=pairs,
        fold_summary_filename="top1_by_fold.csv",
        filter=TrueRanksFilter(
            pred_range="500_3500",
            wavenumber_range="500_3500",
            metric=metric,
            window="500-3500",
        ),
    )


def _build_fixed_config(results_dir: Path, metric: str, suffix: str = "") -> ScenarioConfig:
    models = [
        ModelSpec("mpnn_pretrained_mpnn_e128_h256_s32_m4", "MPNN"),
        ModelSpec("dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff", "DimeNet"),
        ModelSpec("consensus_dimenet_mpnn_mmff", "Consensus"),
        ModelSpec("dimenet_pretrained_dimenet_e128_h256_s32_b6", "DimeNet (xTB)"),
        ModelSpec("consensus_dimenet_mpnn", "Consensus (xTB)"),
        ModelSpec("dft_calc", "DFT (B3LYP/6-31G(d))"),
        ModelSpec("xtb_calc", "GFN2-xTB"),
    ]
    pairs: list[tuple[ModelSpec, ModelSpec]] = []
    mean_models: Sequence[ModelSpec] | None = None
    mean_filename: str | None = None
    mean_loss: str | None = None
    mean_rank_filename: str | None = None
    mean_rank_models: Sequence[ModelSpec] | None = None
    if not suffix:
        mean_models = models[:3]
        mean_filename = "mean_cosine_summary.csv"
        mean_loss = "mse_pearson"
        mean_rank_filename = "mean_rank_summary.csv"
        mean_rank_models = models
    return ScenarioConfig(
        name=f"fixed{suffix}",
        results_dir=results_dir,
        models=models,
        mcnemar_pairs=pairs,
        filter=TrueRanksFilter(
            pred_range="500_3500",
            wavenumber_range="500_3500",
            metric=metric,
            window="500-3500",
        ),
        mean_metric_filename=mean_filename,
        mean_metric_models=mean_models,
        mean_metric_loss_function=mean_loss,
        mean_rank_filename=mean_rank_filename,
        mean_rank_models=mean_rank_models,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PASGeN retrieval statistics and refresh manuscript tables.")
    parser.add_argument(
        "--crossval-results",
        type=Path,
        default=Path("analysis/pipeline/data"),
        help="Directory containing cross-validation CSV outputs from plots_fast.py (default: analysis/pipeline/data).",
    )
    parser.add_argument(
        "--fixed-results",
        type=Path,
        default=Path("analysis/pipeline/fixed_test_data"),
        help="Directory containing fixed test set CSV outputs from plots_fast.py (default: analysis/pipeline/fixed_test_data).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("analysis/pipeline/results/stats"),
        help="Destination directory for derived statistics (default: analysis/pipeline/results/stats).",
    )
    parser.add_argument(
        "--tables-root",
        type=Path,
        default=Path("manuscript/tables"),
        help="Destination directory for manuscript tables (default: manuscript/tables).",
    )
    parser.add_argument("--bootstrap-iters", type=int, default=5000, help="Bootstrap iterations (default: 5000).")
    parser.add_argument("--bootstrap-seed", type=int, default=0, help="Bootstrap RNG seed (default: 0).")
    parser.add_argument("--bootstrap-ci", type=float, default=95.0, help="Bootstrap confidence interval in percent (default: 95.0).")
    parser.add_argument(
        "--skip-update",
        action="store_true",
        help="If set, skip the manuscript table refresh step after computing statistics.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["cosine"],
        help="One or more similarity metrics to summarise (e.g., cosine, sis).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    metrics: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in args.metrics:
        normalized = normalize_metric_name(raw)
        if not normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        metrics.append((normalized, metric_suffix(normalized)))

    if not metrics:
        raise SystemExit("No valid metrics provided.")

    scenarios: list[ScenarioConfig] = []
    for metric_name, suffix in metrics:
        if args.crossval_results:
            scenarios.append(_build_crossval_config(args.crossval_results, metric_name, suffix))
        if args.fixed_results:
            scenarios.append(_build_fixed_config(args.fixed_results, metric_name, suffix))
    if not scenarios:
        raise SystemExit("No scenarios requested")

    for scenario in scenarios:
        _run_scenario(
            scenario,
            output_root=args.output_root,
            bootstrap_iters=args.bootstrap_iters,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_ci=args.bootstrap_ci,
        )

    if not args.skip_update:
        LOGGER.info("Updating manuscript tables in %s", args.tables_root)
        update_tables(args.output_root, args.tables_root, [metric for metric, _ in metrics])
    else:
        LOGGER.info("Skipping manuscript table update (per --skip-update)")


if __name__ == "__main__":
    main()
