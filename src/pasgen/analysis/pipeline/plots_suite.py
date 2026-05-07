#!/usr/bin/env python3
"""Generate composite plot figures from a configuration file."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from pasgen.analysis.pipeline import plots_config as cfg
from pasgen.analysis.pipeline import plots_render
from pasgen.analysis.pipeline.plots_common import build_suffix, savefig
from pasgen.analysis.pipeline.plots_curves import plot_topk_curves
from pasgen.paths import repo_root


DEFAULTS: dict[str, Any] = {
    'results_dir': 'analysis/pipeline/data',
    'plots_dir': 'analysis/pipeline/plots',
    'metric': 'cosine',
    'window': '500_3500',
    'pred_range': '500_3500',
    'setup': 'any',
    'aggregate': 'mean',
    'bootstrap_iters': 1000,
    'bootstrap_ci': 95.0,
    'bootstrap_seed': 0,
    'error_mode': 'fold',
    'error_bars': 'sd',
}

METRIC_MAP = {
    'cosine': 'masked_cosine',
    'sis': 'masked_sis',
    'cauchy': 'masked_cauchy',
}

PLOTS_RENDER_OPTION_KEYS = set(vars(plots_render.parse_args([])))
MODEL_COMPARISON_PATH_KEYS = {
    'output_dir',
    'combined_output',
    'pasgen_dir',
    'true_ranks_csv',
    'mols_dir',
}

TOP1_PCA_PLS_PATH_KEYS = {
    'ranks_csv',
    'desc_csv',
    'output_dir',
}

EXPORT_FIGURES_MAP: dict[str, str] = {
    "heat_map_masked_sis_pr500_3500.pdf": "heat_map_wavenums_sis.pdf",
    "heat_map_masked_sis_pr500_3500.png": "heat_map_wavenums_sis.png",
    "heat_map_masked_sis_by_phase_pr500_3500.pdf": "heat_map_phase_sis.pdf",
    "heat_map_masked_sis_by_phase_pr500_3500.png": "heat_map_phase_sis.png",
    "heat_map_masked_cosine_by_phase_pr500_3500.pdf": "heat_map_phase.pdf",
    "heat_map_masked_cosine_by_phase_pr500_3500.png": "heat_map_phase.png",
    "heat_map_masked_cosine_pr500_3500.pdf": "heat_map_wavenums.pdf",
    "heat_map_masked_cosine_pr500_3500.png": "heat_map_wavenums.png",
    "topk_two_panel.pdf": "topk.pdf",
    "topk_two_panel.png": "topk.png",
    "topk_two_panel_sis.pdf": "topk_sis.pdf",
    "topk_two_panel_sis.png": "topk_sis.png",
    "pls_bootstrap_reciprocal_rank_painn_painn_e128_h256_s32_i6_10_folds_fix20260403.pdf": "pls_bootstrap_painn.pdf",
    "pls_bootstrap_reciprocal_rank_painn_painn_e128_h256_s32_i6_10_folds_fix20260403.png": "pls_bootstrap_painn.png",
    "pls_bootstrap_reciprocal_rank_diff_painn_painn_e128_h256_s32_i6_10_folds_fix20260403_minus_mpnn_mpnn_e128_h256_s32_m4_10_folds.pdf": "pls_bootstrap_diff.pdf",
    "pls_bootstrap_reciprocal_rank_diff_painn_painn_e128_h256_s32_i6_10_folds_fix20260403_minus_mpnn_mpnn_e128_h256_s32_m4_10_folds.png": "pls_bootstrap_diff.png",
    "pls_bootstrap_reciprocal_rank_mpnn_mpnn_e128_h256_s32_m4_10_folds.pdf": "pls_bootstrap_mpnn.pdf",
    "pls_bootstrap_reciprocal_rank_mpnn_mpnn_e128_h256_s32_m4_10_folds.png": "pls_bootstrap_mpnn.png",
    "comparison_plots/case_study.pdf": "case_studies.pdf",
    "comparison_plots/case_study.png": "case_studies.png",
    "computational_costs.pdf": "computational_costs.pdf",
}

EXPORT_TABLES_MAP: dict[str, str] = {
    "top1_crossval_summary.tex": "top1_crossval_summary.tex",
}


def refresh_manuscript_tables(argv: Sequence[str] | None = None) -> None:
    """Run get_stats.py to regenerate stats and refresh manuscript tables."""
    try:
        from pasgen.analysis.pipeline.get_stats import main as run_get_stats  # type: ignore
    except ImportError as exc:  # pragma: no cover - safeguard if module missing
        print(f"[warn] get_stats.py unavailable; skipped manuscript table refresh ({exc}).")
        return

    from pasgen.paths import repo_root

    root = Path(repo_root()).resolve()
    default_args = [
        "--crossval-results",
        str(root / "analysis" / "pipeline" / "data"),
        "--fixed-results",
        str(root / "analysis" / "pipeline" / "fixed_test_data"),
        "--output-root",
        str(root / "analysis" / "pipeline" / "results" / "stats"),
        "--tables-root",
        str(root / "manuscript" / "tables"),
        "--metrics",
        "cosine",
        "sis",
    ]

    cli_args = default_args + (list(argv) if argv else [])
    try:
        run_get_stats(cli_args)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
        if code not in (0, None):
            raise
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"[warn] Failed to refresh manuscript tables via get_stats.py: {exc}")


def _summary_has_reciprocal_diff(csv_path: Path) -> bool:
    """Return True if the PLS summary CSV contains reciprocal_rank_diff rows."""
    try:
        import pandas as pd
    except ImportError:
        return False

    try:
        df = pd.read_csv(csv_path, usecols=["target"])
    except Exception:
        return False
    return df["target"].astype(str).str.contains("reciprocal_rank_diff", na=False).any()


def _stage_pls_bootstrap_summary(
    output_root: Path,
    src_override: Path | None = None,
    dest_override: Path | None = None,
    *,
    require_diff: bool = True,
) -> None:
    """
    Ensure the PLS bootstrap summary is in the location expected by
    update_manuscript_tables.py.

    top1_pca_pls writes to output_root/pca_pls/pls_bootstrap_summary.csv, while
    the table updater reads output_root/pls_bootstrap_summary.csv. Copy if needed,
    optionally only when the source contains reciprocal_rank_diff targets.
    """
    src = (src_override or (output_root / "pca_pls" / "pls_bootstrap_summary.csv")).resolve()
    if dest_override is not None:
        dst_base = dest_override
    elif src.parent.name == "pca_pls":
        dst_base = src.parent.parent
    else:
        dst_base = output_root
    dst = (dst_base / "pls_bootstrap_summary.csv").resolve()
    if not src.exists():
        return
    if require_diff and not _summary_has_reciprocal_diff(src):
        return
    if dst.exists() and (not require_diff or _summary_has_reciprocal_diff(dst)):
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        root = Path(repo_root()).resolve()
        print(f"[info] Staged PLS bootstrap summary for tables: {dst.relative_to(root)}")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[warn] Could not stage PLS bootstrap summary ({exc}); macros may be missing from main_text_numbers.tex")


def export_figures_to_manuscript() -> None:
    """Copy key plot outputs into manuscript/figures with stable names."""
    root = Path(repo_root()).resolve()
    source_root = root / "analysis" / "pipeline" / "plots"
    destination_root = root / "manuscript" / "figures"
    destination_root.mkdir(parents=True, exist_ok=True)

    for source_rel, dest_name in EXPORT_FIGURES_MAP.items():
        source_path = source_root / source_rel
        candidate = None
        if source_path.exists():
            candidate = source_path
        elif "/" not in source_rel:
            matches = sorted(
                p
                for p in source_root.rglob(source_rel)
                if p.is_file()
            )
            if matches:
                matches.sort(key=lambda p: (0 if "pca_pls" in p.parts else 1, len(p.parts)))
                candidate = matches[0]

        if candidate is None:
            print(f"[warn] Skipping figure export; missing source {source_rel!r} under {source_root}")
            continue

        destination_path = destination_root / dest_name
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, destination_path)
        print(f"[info] Manuscript figure updated: {destination_path.relative_to(root)}")


def export_tables_to_plots() -> None:
    """Copy manuscript tables needed for plot outputs into analysis/pipeline/plots/tables."""
    if not EXPORT_TABLES_MAP:
        return

    root = Path(repo_root()).resolve()
    source_root = root / "manuscript" / "tables"
    destination_root = root / "analysis" / "pipeline" / "plots" / "tables"

    for source_rel, dest_rel in EXPORT_TABLES_MAP.items():
        source_path = source_root / source_rel
        if not source_path.exists():
            print(f"[warn] Skipping table export; missing source {source_rel!r} under {source_root}")
            continue
        destination_path = destination_root / dest_rel
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
        print(f"[info] Plot table updated: {destination_path.relative_to(root)}")


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


UNDERSCORE_ONLY_FLAGS = {
    'output_dir',
    'pasgen_dir',
    'true_ranks_csv',
    'mols_dir',
    'pred_range',
    'loss_function',
    'sis_sigma',
    'ranks_csv',
    'desc_csv',
    'fold_column',
    'target_type',
    'target_k',
    'top_loading_features',
    'n_bootstrap',
    'bootstrap_seed',
    'bootstrap_quantiles',
    'drop_corr_threshold',
}


def _build_cli_args(options: Mapping[str, Any]) -> list[str]:
    args: list[str] = []
    for key, value in options.items():
        if value is None:
            continue
        if key.startswith('--'):
            flag = key
        else:
            if '-' in key:
                cli_key = key
            elif key in UNDERSCORE_ONLY_FLAGS:
                cli_key = key
            else:
                cli_key = key.replace('_', '-')
            flag = f"--{cli_key}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            args.append(flag)
            args.extend(str(item) for item in value)
            continue
        args.extend([flag, str(value)])
    return args


def filter_plot_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    if not options:
        return {}
    return {k: options[k] for k in PLOTS_RENDER_OPTION_KEYS & options.keys()}


def load_config(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text()
    if suffix in {'.yaml', '.yml'}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("PyYAML is required to parse YAML configuration files.") from exc
        return yaml.safe_load(text)
    if suffix == '.toml':
        try:
            import tomllib
        except ImportError:  # pragma: no cover
            import tomli as tomllib  # type: ignore
        return tomllib.loads(text)
    return json.loads(text)


def normalize_metric(metric: str | None) -> str | None:
    if metric is None:
        return None
    return METRIC_MAP.get(metric.lower(), metric)


def parse_models(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        models = [m.strip() for m in value.split(',') if m.strip()]
    elif isinstance(value, (list, tuple)):
        models = [str(m).strip() for m in value if str(m).strip()]
    else:
        raise ValueError(f'Unsupported models specification: {value!r}')
    dedup: list[str] = []
    for m in models:
        if m in cfg.SKIP_MODELS:
            continue
        if m not in dedup:
            dedup.append(m)
    return dedup


def parse_sig_pair(value: Any) -> tuple[str, str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(',') if p.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(p).strip() for p in value if str(p).strip()]
    else:
        return None
    if len(parts) >= 2:
        return parts[0], parts[1]
    return None


@contextmanager
def temporary_fold_filter(fold: int | None, column: str | None):
    prev_fold, prev_column = cfg.FOLD_FILTER, cfg.FOLD_COLUMN
    if fold is not None:
        cfg.FOLD_FILTER = fold
    if column is not None:
        cfg.FOLD_COLUMN = column
    try:
        yield
    finally:
        cfg.FOLD_FILTER = prev_fold
        cfg.FOLD_COLUMN = prev_column


def ensure_list_axes(axes, nrows: int, ncols: int) -> tuple[list[plt.Axes], np.ndarray]:
    arr = np.array(axes, dtype=object)
    if arr.ndim == 0:
        arr = arr.reshape((1, 1))
    elif arr.ndim == 1:
        if nrows == 1:
            arr = arr.reshape((1, -1))
        elif ncols == 1:
            arr = arr.reshape((-1, 1))
        else:
            arr = arr.reshape((nrows, ncols))
    axes_list = [ax for ax in arr.ravel()]
    return axes_list, arr


def run_plots_runs(
    runs: list[Mapping[str, Any]],
    base_defaults: dict[str, Any],
    output_root: Path,
    global_config: Mapping[str, Any],
) -> None:
    if not runs:
        return

    base_options = filter_plot_options(base_defaults)
    global_defaults = filter_plot_options(global_config.get('plots_defaults'))

    for index, run_cfg in enumerate(runs):
        run_name = run_cfg.get('name', f'plots_run_{index}')
        if not run_cfg.get('options') and not any(k in PLOTS_RENDER_OPTION_KEYS for k in run_cfg):
            print(f"[warn] Plot run '{run_name}' has no options; skipping.")
            continue

        run_defaults = base_options.copy()
        run_defaults.update(global_defaults)
        run_defaults.update(filter_plot_options(run_cfg.get('defaults')))

        options = run_defaults.copy()
        options.update(filter_plot_options(run_cfg))
        options.update(filter_plot_options(run_cfg.get('options')))

        fold_override = run_cfg.get('fold', options.get('fold', global_config.get('fold')))
        fold_column_override = run_cfg.get('fold_column', options.get('fold_column', global_config.get('fold_column')))
        if fold_override is not None:
            options['fold'] = fold_override
        if fold_column_override is not None:
            options['fold_column'] = fold_column_override

        plots_dir_value = options.get('plots_dir')
        if plots_dir_value is None:
            plots_dir_value = run_defaults.get('plots_dir', base_defaults.get('plots_dir', 'plots'))
        plots_dir_path = Path(plots_dir_value)
        if not plots_dir_path.is_absolute():
            plots_dir_path = (output_root / plots_dir_path).resolve()
        options['plots_dir'] = str(plots_dir_path)

        print(f"[info] Running plot job '{run_name}' with plots {options.get('plots')}")
        with temporary_fold_filter(options.get('fold'), options.get('fold_column')):
            plots_render.run_with_options(options)


def run_command_runs(
    runs: list[Mapping[str, Any]],
    base_defaults: Mapping[str, Any] | None,
    output_root: Path,
) -> None:
    if not runs:
        return

    defaults = dict(base_defaults or {})

    for index, run_cfg in enumerate(runs):
        run_name = run_cfg.get('name', f'command_{index}')

        run_defaults = defaults.copy()
        run_defaults.update(run_cfg.get('defaults', {}))

        spec: dict[str, Any] = run_defaults.copy()
        spec.update({k: v for k, v in run_cfg.items() if k not in {'name', 'defaults'}})

        command_value = spec.get('command') or spec.get('cmd') or spec.get('argv')
        if not command_value:
            print(f"[warn] Command run '{run_name}' has no command; skipping.")
            continue

        if isinstance(command_value, str):
            argv = shlex.split(command_value)
        elif isinstance(command_value, (list, tuple)):
            argv = [str(part) for part in command_value if str(part)]
            if not argv:
                print(f"[warn] Command run '{run_name}' produced empty argv; skipping.")
                continue
        else:
            print(
                f"[warn] Command run '{run_name}' has unsupported command type {type(command_value)!r}; skipping."
            )
            continue

        cwd_value = spec.get('cwd') or spec.get('workdir')
        if cwd_value:
            cwd_path = Path(str(cwd_value))
            if not cwd_path.is_absolute():
                cwd_path = (output_root / cwd_path).resolve()
        else:
            cwd_path = output_root

        if _should_skip_missing_costs(argv, cwd_path, run_name):
            continue

        env = os.environ.copy()
        env_overrides = spec.get('env') or {}
        for key, value in env_overrides.items():
            env[str(key)] = str(value)

        quoted = " ".join(shlex.quote(arg) for arg in argv)
        print(f"[info] Running command job '{run_name}': {quoted}")
        try:
            subprocess.run(argv, check=True, cwd=str(cwd_path), env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Command run '{run_name}' failed with exit code {exc.returncode}") from exc


def _should_skip_missing_costs(argv: Sequence[str], cwd_path: Path, run_name: str) -> bool:
    if not any("computational_costs.py" in part for part in argv):
        return False
    if "--data" not in argv:
        return False
    idx = argv.index("--data")
    if idx + 1 >= len(argv):
        return True
    data_path = _resolve_path(cwd_path, argv[idx + 1])
    if not data_path.exists():
        return True
    return False


def ensure_descriptor_table(desc_path: Path, output_root: Path) -> None:
    if desc_path.exists():
        return
    script_path: Path | None = None
    candidates = [
        (output_root / "analysis" / "find_top_molecules.py").resolve(),
        (output_root / "src" / "pasgen" / "analysis" / "find_top_molecules.py").resolve(),
        (Path(__file__).resolve().parents[1] / "find_top_molecules.py").resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            script_path = candidate
            break

    if script_path is None:
        try:
            from pasgen.analysis import find_top_molecules as _find_top_molecules

            module_path = Path(_find_top_molecules.__file__).resolve()
            if module_path.exists():
                script_path = module_path
        except Exception:
            script_path = None

    if script_path is None or not script_path.exists():
        attempted = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            "Missing descriptor generator script. Tried: "
            f"{attempted}"
        )
    output_dir = desc_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(script_path), "--output-dir", str(output_dir)]
    quoted = " ".join(shlex.quote(arg) for arg in argv)
    print(f"[info] Generating descriptor table: {quoted}")
    subprocess.run(argv, check=True, cwd=str(output_root))


def run_top1_pca_pls_runs(
    runs: list[Mapping[str, Any]],
    base_defaults: Mapping[str, Any] | None,
    output_root: Path,
) -> None:
    if not runs:
        return

    try:
        from pasgen.analysis.pipeline import top1_pca_pls as top1_pca_pls
    except ImportError as exc:
        raise RuntimeError("top1_pca_pls.py is not available for top1_pca_pls runs.") from exc

    defaults = dict(base_defaults or {})

    for index, run_cfg in enumerate(runs):
        run_name = run_cfg.get('name', f'top1_pca_pls_{index}')
        run_defaults = defaults.copy()
        run_defaults.update(run_cfg.get('defaults', {}))

        options: dict[str, Any] = run_defaults.copy()
        options.update({k: v for k, v in run_cfg.items() if k not in {'name', 'defaults', 'options'}})
        options.update(run_cfg.get('options', {}))

        if not options:
            print(f"[warn] top1_pca_pls job '{run_name}' has no options; skipping.")
            continue

        resolved: dict[str, Any] = {}
        for key, value in options.items():
            if key in TOP1_PCA_PLS_PATH_KEYS and value is not None:
                if isinstance(value, (list, tuple)):
                    resolved[key] = [str(_resolve_path(output_root, str(v))) for v in value]
                else:
                    resolved[key] = str(_resolve_path(output_root, str(value)))
            else:
                resolved[key] = value

        desc_csv_value = resolved.get("desc_csv")
        if desc_csv_value:
            if isinstance(desc_csv_value, (list, tuple)):
                for item in desc_csv_value:
                    ensure_descriptor_table(Path(item), output_root)
            else:
                ensure_descriptor_table(Path(desc_csv_value), output_root)

        argv = _build_cli_args(resolved)
        message_args = ' '.join(argv) if argv else '(defaults)'
        print(f"[info] Running top1_pca_pls job '{run_name}' with args: {message_args}")
        try:
            top1_pca_pls.main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 0
            if code not in (0, None):
                raise

        summary_path = Path(resolved.get('output_dir', output_root)) / "pls_bootstrap_summary.csv"
        is_reciprocal = str(resolved.get("target_type", "")).lower() == "reciprocal_rank"
        if is_reciprocal:
            summary_copy = summary_path.with_name("pls_bootstrap_summary_reciprocal_rank.csv")
            try:
                summary_copy.write_bytes(summary_path.read_bytes())
                print(f"[info] Saved reciprocal-rank PLS summary: {summary_copy}")
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[warn] Could not save reciprocal-rank PLS summary copy ({exc})")

        _stage_pls_bootstrap_summary(
            output_root,
            summary_path,
            dest_override=summary_path.parent.parent,
            require_diff=True,
        )


def run_model_comparison_runs(
    runs: list[Mapping[str, Any]],
    base_defaults: Mapping[str, Any] | None,
    output_root: Path,
) -> None:
    if not runs:
        return

    try:
        from pasgen.analysis.pipeline import plot_model_comparison as model_comparison
    except ImportError as exc:
        raise RuntimeError("plot_model_comparison.py is not available for model comparison runs.") from exc
    except SystemExit as exc:
        raise RuntimeError(
            "Failed to import plot_model_comparison due to missing dependencies (e.g., RDKit)."
        ) from exc

    model_comparison_main = model_comparison.main
    default_output_dir = model_comparison.DEFAULT_OUTPUT_DIR
    default_true_ranks = model_comparison.DEFAULT_TRUE_RANKS
    default_mols_dir = model_comparison.DEFAULT_MOLS_DIR
    defaults = dict(base_defaults or {})

    for index, run_cfg in enumerate(runs):
        run_name = run_cfg.get('name', f'model_comparison_{index}')
        run_defaults = defaults.copy()
        run_defaults.update(run_cfg.get('defaults', {}))

        options: dict[str, Any] = run_defaults.copy()
        options.update({k: v for k, v in run_cfg.items() if k not in {'name', 'defaults', 'options'}})
        options.update(run_cfg.get('options', {}))

        if not options:
            print(f"[warn] Model comparison job '{run_name}' has no options; skipping.")
            continue

        resolved: dict[str, Any] = {}
        for key, value in options.items():
            if key in MODEL_COMPARISON_PATH_KEYS and value is not None:
                if isinstance(value, (list, tuple)):
                    resolved[key] = [str(_resolve_path(output_root, str(v))) for v in value]
                else:
                    resolved[key] = str(_resolve_path(output_root, str(value)))
            else:
                resolved[key] = value

        pasgen_env = os.getenv("PASGEN_DIR")
        if pasgen_env:
            resolved.setdefault('pasgen_dir', pasgen_env)
        else:
            resolved.setdefault('pasgen_dir', str(output_root))
        if 'output_dir' not in resolved and default_output_dir is not None:
            resolved['output_dir'] = str(_resolve_path(output_root, str(default_output_dir)))
        if 'true_ranks_csv' not in resolved and default_true_ranks is not None:
            resolved['true_ranks_csv'] = str(_resolve_path(output_root, str(default_true_ranks)))
        if 'mols_dir' not in resolved and default_mols_dir is not None:
            resolved['mols_dir'] = str(_resolve_path(output_root, str(default_mols_dir)))

        argv = _build_cli_args(resolved)
        if not argv:
            print(f"[warn] Model comparison job '{run_name}' produced no arguments; skipping.")
            continue

        print(f"[info] Running model comparison job '{run_name}' with args: {' '.join(argv)}")
        try:
            model_comparison_main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 0
            if code not in (0, None):
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate composite plot figures from a configuration file.')
    parser.add_argument('config', type=Path, help='Path to JSON/TOML/YAML configuration file.')
    parser.add_argument(
        '--output-root',
        type=Path,
        default=None,
        help='Base directory for relative outputs (defaults to repository root).',
    )
    parser.add_argument(
        '--skip-table-refresh',
        action='store_true',
        help='Skip the post-run manuscript table refresh step.',
    )
    parser.add_argument(
        '--stats-refresh-args',
        type=str,
        default='',
        help='Additional CLI arguments forwarded to get_stats.py when refreshing tables.',
    )
    args = parser.parse_args()

    cfg_path: Path = args.config.resolve()
    config = load_config(cfg_path)
    figures = config.get('figures', [])
    plots_runs_cfg = config.get('plots_runs')
    if not plots_runs_cfg:
        plots_runs = []
    elif isinstance(plots_runs_cfg, Mapping):
        plots_runs = [plots_runs_cfg]
    elif isinstance(plots_runs_cfg, (list, tuple)):
        plots_runs = list(plots_runs_cfg)
    else:
        plots_runs = [plots_runs_cfg]
    command_runs_cfg = config.get('command_runs')
    if command_runs_cfg is None:
        command_runs_cfg = config.get('commands', [])
    if not command_runs_cfg:
        command_runs: list[Mapping[str, Any]] = []
    elif isinstance(command_runs_cfg, Mapping):
        command_runs = [command_runs_cfg]
    elif isinstance(command_runs_cfg, (list, tuple)):
        command_runs = list(command_runs_cfg)
    else:
        raise ValueError("command_runs must be a mapping or list of mappings.")

    top1_runs_cfg = config.get('top1_pca_pls_runs')
    if top1_runs_cfg is None:
        top1_runs_cfg = config.get('top1_pca_runs', [])
    if not top1_runs_cfg:
        top1_runs: list[Mapping[str, Any]] = []
    elif isinstance(top1_runs_cfg, Mapping):
        top1_runs = [top1_runs_cfg]
    elif isinstance(top1_runs_cfg, (list, tuple)):
        top1_runs = list(top1_runs_cfg)
    else:
        raise ValueError("top1_pca_pls_runs must be a mapping or list of mappings.")

    if not figures and not plots_runs and not command_runs and not top1_runs:
        print('No figures, plot runs, command runs, or top1_pca_pls runs defined in configuration; nothing to do.')
        return

    base_defaults = DEFAULTS.copy()
    base_defaults.update(config.get('defaults', {}))

    if args.output_root is None:
        output_root = Path(repo_root()).resolve()
    else:
        output_root = args.output_root.resolve()

    initial_fold, initial_column = cfg.FOLD_FILTER, cfg.FOLD_COLUMN
    if 'fold' in config:
        cfg.FOLD_FILTER = config.get('fold')
    if 'fold_column' in config:
        cfg.FOLD_COLUMN = config.get('fold_column')

    comparison_runs_cfg = config.get('model_comparison_runs') or []
    if not comparison_runs_cfg:
        comparison_runs: list[Mapping[str, Any]] = []
    elif isinstance(comparison_runs_cfg, Mapping):
        comparison_runs = [comparison_runs_cfg]
    elif isinstance(comparison_runs_cfg, (list, tuple)):
        comparison_runs = list(comparison_runs_cfg)
    else:
        raise ValueError("model_comparison_runs must be a mapping or list of mappings.")

    try:
        run_plots_runs(plots_runs, base_defaults, output_root, config)
        run_model_comparison_runs(comparison_runs, config.get('model_comparison_defaults'), output_root)
        run_top1_pca_pls_runs(top1_runs, config.get('top1_pca_pls_defaults'), output_root)
        run_command_runs(command_runs, config.get('command_defaults'), output_root)

        for fig_index, figure_cfg in enumerate(figures):
            figure_defaults = base_defaults.copy()
            figure_defaults.update(figure_cfg.get('defaults', {}))

            layout_cfg = figure_cfg.get('figure', {})
            panels_cfg = figure_cfg.get('panels', [])
            if not panels_cfg:
                print(f"[warn] Figure '{figure_cfg.get('name', fig_index)}' has no panels; skipping.")
                continue

            nrows = int(layout_cfg.get('nrows', 1))
            ncols = int(layout_cfg.get('ncols', len(panels_cfg)))
            sharex = bool(layout_cfg.get('sharex', False))
            sharey = bool(layout_cfg.get('sharey', False))
            constrained = bool(layout_cfg.get('constrained_layout', False))
            gridspec = layout_cfg.get('gridspec') or None
            figsize = layout_cfg.get('figsize')
            if figsize:
                figsize = tuple(figsize)
            else:
                figsize = (5.5 * ncols, 3.3 * nrows)

            fig, axes = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                sharex=sharex,
                sharey=sharey,
                figsize=figsize,
                constrained_layout=constrained,
                gridspec_kw=gridspec,
            )

            axes_list, axes_matrix = ensure_list_axes(axes, nrows, ncols)
            panel_lines: list[list[Line2D]] = []

            figure_fold = figure_cfg.get('fold', config.get('fold'))
            figure_fold_column = figure_cfg.get('fold_column', config.get('fold_column'))

            for panel_idx, panel_cfg in enumerate(panels_cfg):
                plot_type = str(panel_cfg.get('plot', 'topk')).lower()
                if plot_type != 'topk':
                    print(f"[warn] Unsupported plot type '{plot_type}' in figure '{figure_cfg.get('name', fig_index)}'; skipping panel.")
                    panel_lines.append([])
                    continue

                if 'row' in panel_cfg or 'col' in panel_cfg:
                    row = int(panel_cfg.get('row', 0))
                    col = int(panel_cfg.get('col', 0))
                    ax = axes_matrix.reshape(nrows, ncols)[row, col]
                else:
                    if panel_idx >= len(axes_list):
                        print(f"[warn] Figure '{figure_cfg.get('name', fig_index)}' lacks axes for panel {panel_idx}; skipping.")
                        panel_lines.append([])
                        continue
                    ax = axes_list[panel_idx]

                panel_defaults = figure_defaults.copy()
                panel_defaults.update(panel_cfg.get('defaults', {}))
                options = panel_defaults.copy()
                options.update(panel_cfg.get('options', {}))

                fold_override = options.pop('fold', figure_fold)
                fold_column_override = options.pop('fold_column', figure_fold_column)

                metric_value = options.get('metric')
                if metric_value is None:
                    metric_value = panel_defaults.get('metric')
                options['metric'] = normalize_metric(metric_value)

                models_value = options.pop('models', None)
                models_requested = parse_models(models_value) if models_value is not None else parse_models(panel_defaults.get('models'))

                suffix_value = options.get('suffix')
                if not suffix_value:
                    suffix_value = build_suffix(
                        options.get('subset'),
                        options.get('empirical_basis'),
                        options.get('empirical_min'),
                        options.get('empirical_max'),
                    )
                options['suffix'] = suffix_value or ''

                for extra_key in ('subset', 'empirical_basis', 'empirical_min', 'empirical_max'):
                    options.pop(extra_key, None)

                legend_cfg = panel_cfg.get('legend', {})
                legend_show = legend_cfg.get('show', True)
                legend_kwargs = legend_cfg.get('kwargs') or {}

                axis_cfg = panel_cfg.get('axis', {})
                panel_title = panel_cfg.get('title')
                plot_kwargs = {
                    'results_dir': options.get('results_dir', panel_defaults.get('results_dir', base_defaults['results_dir'])),
                    'plots_dir': options.get('plots_dir', panel_defaults.get('plots_dir', base_defaults['plots_dir'])),
                    'metric': options.get('metric', panel_defaults.get('metric')),
                    'window': options.get('window', panel_defaults.get('window', base_defaults['window'])),
                    'pred_range': options.get('pred_range', panel_defaults.get('pred_range', base_defaults['pred_range'])),
                    'setup': options.get('setup', panel_defaults.get('setup', base_defaults['setup'])),
                    'aggregate': options.get('aggregate', panel_defaults.get('aggregate', base_defaults['aggregate'])),
                    'models_requested': models_requested,
                    'suffix': options.get('suffix', ''),
                    'bootstrap_iters': options.get('bootstrap_iters', panel_defaults.get('bootstrap_iters', base_defaults['bootstrap_iters'])),
                    'bootstrap_ci': options.get('bootstrap_ci', panel_defaults.get('bootstrap_ci', base_defaults['bootstrap_ci'])),
                    'bootstrap_seed': options.get('bootstrap_seed', panel_defaults.get('bootstrap_seed', base_defaults['bootstrap_seed'])),
                    'sig_pair': parse_sig_pair(options.get('sig_pair') or options.get('topk_sig_pair')), 
                    'sig_ci': options.get('sig_ci', options.get('topk_sig_ci')),
                    'phase': options.get('phase', panel_defaults.get('phase')),
                    'error_mode': options.get('error_mode', panel_defaults.get('error_mode', base_defaults['error_mode'])),
                    'error_bars': options.get('error_bars', panel_defaults.get('error_bars', base_defaults['error_bars'])),
                    'single_fold': options.get('single_fold', panel_defaults.get('single_fold')),
                    'ax': ax,
                    'save': False,
                }

                if 'xlabel' in axis_cfg:
                    plot_kwargs['xlabel'] = axis_cfg.get('xlabel')
                if 'ylabel' in axis_cfg:
                    plot_kwargs['ylabel'] = axis_cfg.get('ylabel')
                if 'title' in axis_cfg:
                    plot_kwargs['title'] = axis_cfg.get('title')
                elif panel_title:
                    plot_kwargs['title'] = panel_title
                if 'ylim' in axis_cfg and axis_cfg['ylim'] is not None:
                    plot_kwargs['ylim'] = tuple(axis_cfg['ylim'])

                with temporary_fold_filter(fold_override, fold_column_override):
                    result = plot_topk_curves(
                        **plot_kwargs,
                        legend=legend_show,
                        legend_kwargs=legend_kwargs,
                    )

                if not result:
                    panel_lines.append([])
                    continue

                _, _, legend_artist, lines = result
                panel_lines.append(list(lines))

                if 'xlim' in axis_cfg and axis_cfg['xlim'] is not None:
                    ax.set_xlim(*axis_cfg['xlim'])
                if 'yticks' in axis_cfg and axis_cfg['yticks'] is not None:
                    ax.set_yticks(axis_cfg['yticks'])
                if 'xticks' in axis_cfg and axis_cfg['xticks'] is not None:
                    ax.set_xticks(axis_cfg['xticks'])
                if 'yscale' in axis_cfg and axis_cfg['yscale']:
                    ax.set_yscale(axis_cfg['yscale'])

                panel_label = panel_cfg.get('panel_label')
                if panel_label:
                    label_kwargs = panel_cfg.get('panel_label_kwargs', {})
                    default_kwargs = {
                        'x': -0.10,
                        'y': 1.05,
                        'ha': 'right',
                        'va': 'top',
                        'transform': ax.transAxes,
                        'fontsize': 16,
                        'fontweight': 'bold',
                        'clip_on': False,
                        'zorder': 10,
                    }
                    default_kwargs.update(label_kwargs)
                    x = default_kwargs.pop('x')
                    y = default_kwargs.pop('y')
                    ax.text(x, y, panel_label, **default_kwargs)


            adjust_cfg = layout_cfg.get('adjust', {})
            if adjust_cfg:
                fig.subplots_adjust(**adjust_cfg)
            if layout_cfg.get('tight_layout'):
                fig.tight_layout()
            if layout_cfg.get('align_ylabels'):
                fig.align_ylabels(axes_list)

            figure_legend_cfg = figure_cfg.get('legend', {})
            if figure_legend_cfg:
                handles_by_label: dict[str, Line2D] = {}
                for lines in panel_lines:
                    for line in lines:
                        label = line.get_label()
                        if not label or label in handles_by_label:
                            continue
                        handles_by_label[label] = line
                if handles_by_label:
                    legend_kwargs = figure_legend_cfg.get('kwargs') or {}
                    fig.legend(handles_by_label.values(), handles_by_label.keys(), **legend_kwargs)

            output_value = figure_cfg.get('output') or figure_cfg.get('name') or f'figure_{fig_index}'
            output_path = Path(output_value)
            if output_path.suffix:
                output_dir = output_path.parent
                stem = output_path.stem
            else:
                output_dir = output_path.parent
                stem = output_path.name
            plots_dir = (output_root / output_dir).resolve()
            savefig(fig, str(plots_dir), stem)

    finally:
        cfg.FOLD_FILTER = initial_fold
        cfg.FOLD_COLUMN = initial_column

    if not args.skip_table_refresh:
        default_src = (output_root / "analysis" / "pipeline" / "plots" / "pca_pls" / "pls_bootstrap_summary.csv")
        _stage_pls_bootstrap_summary(
            output_root,
            src_override=default_src,
            dest_override=default_src.parent.parent if default_src.parent.name == "pca_pls" else None,
            require_diff=True,
        )
        refresh_args = shlex.split(args.stats_refresh_args) if args.stats_refresh_args else None
        refresh_manuscript_tables(refresh_args)

    export_figures_to_manuscript()
    export_tables_to_plots()


if __name__ == '__main__':
    main()
