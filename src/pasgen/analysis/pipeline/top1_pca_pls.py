#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (side-effect import)
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pasgen.analysis.pipeline import plots_config as cfg

DEFAULT_BOOTSTRAP_QUANTILES = (0.025, 0.975)
DEFAULT_OUTPUT_DIR = Path("analysis/pipeline/plots")


def latex_escape_identifier(text: str) -> str:
    """Escape LaTeX special characters in identifier strings."""
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "^": r"\^{}",
        "~": r"\textasciitilde{}",
    }
    escaped = []
    for char in text:
        escaped.append(replacements.get(char, char))
    return "".join(escaped)


def descriptor_display_name(feature: str) -> str:
    """Return manuscript-facing descriptor names without internal abbreviations."""
    key = feature.lower()
    if key in cfg.DESC_DISPLAY:
        return cfg.DESC_DISPLAY[key]
    return feature.replace("_", " ").title()


def descriptor_display_latex(feature: str) -> str:
    return descriptor_display_name(feature)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PCA/PLS analysis of retrieval performance vs molecular descriptors (aggregated across folds).",
    )
    parser.add_argument("--ranks_csv", type=Path, default=Path("data/true_ranks.csv"))
    parser.add_argument(
        "--desc_csv",
        type=Path,
        default=Path("top_bottom_mols/descriptor_table.csv"),
    )
    parser.add_argument("--metric", default="masked_cosine")
    parser.add_argument("--window", default="500-3500")
    parser.add_argument("--pred_range", default="500_3500")
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Restrict analysis to a specific fold ID (requires the fold column to be present). If omitted, results are aggregated across folds (Option A).",
    )
    parser.add_argument(
        "--fold_column",
        default="fold",
        help="Column in the ranks CSV that stores the fold identifier.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "mpnn_mpnn_e128_h256_s32_m4_10_folds",
            "painn_painn_e128_h256_s32_i6_10_folds_fix20260403",
        ],
        help="Models to include; must appear in ranks CSV",
    )
    parser.add_argument(
        "--drop_corr_threshold",
        type=float,
        default=0.9,
        help="Drop descriptor columns whose absolute pairwise correlation exceeds this threshold (0-1).",
    )
    parser.add_argument(
        "--target_type",
        choices=["top1", "topk", "reciprocal_rank", "rank"],
        default="top1",
        help="Which performance target to regress: top1 indicator, top-k indicator, reciprocal rank, or raw rank.",
    )
    parser.add_argument(
        "--target_k",
        type=int,
        default=5,
        help="Top-k threshold when --target_type=topk (ignored otherwise).",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=3,
        help="Number of PCA/PLS components",
    )
    parser.add_argument(
        "--top_loading_features",
        type=int,
        default=15,
        help="Number of highest-loading descriptors to annotate",
    )
    parser.add_argument(
        "--disagreements-only",
        action="store_true",
        help="Restrict analysis to molecules where model top-1 predictions differ (requires exactly two models)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--tables_root",
        type=Path,
        default=Path("manuscript/tables"),
        help="Directory where manuscript LaTeX tables should be written.",
    )
    parser.add_argument(
        "--latex_top_k",
        type=int,
        default=None,
        help="Number of descriptors to include in the manuscript LaTeX table (defaults to --top_loading_features).",
    )
    parser.add_argument(
        "--skip_table_export",
        action="store_true",
        help="Skip exporting the manuscript LaTeX table for bootstrap coefficients.",
    )
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=5000,
        help="Number of bootstrap resamples for PLS coefficient confidence intervals (0 disables).",
    )
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=0,
        help="Seed for the bootstrap resampling RNG.",
    )
    parser.add_argument(
        "--bootstrap_quantiles",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        default=DEFAULT_BOOTSTRAP_QUANTILES,
        help="Quantile bounds for bootstrap confidence intervals (e.g. 0.025 0.975).",
    )
    return parser.parse_args(argv)


def auto_transform_descriptors(numeric: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply simple, distribution-driven transforms to descriptor columns.

    Zero-inflated columns are rank-transformed; heavily skewed or long-tailed
    columns receive a log1p transform. Returns the transformed frame along with
    lists of columns that were log- or rank-transformed.
    """

    if numeric.empty:
        return numeric, [], []

    skew = numeric.skew()
    kurt = numeric.kurt()
    zero_frac = (numeric == 0).mean()
    ratio = numeric.quantile(0.99) / (numeric.median() + 1e-9)

    log_candidates: list[str] = []
    rank_candidates: list[str] = []

    for col in numeric.columns:
        if zero_frac[col] > 0.6:
            rank_candidates.append(col)
            continue
        if skew[col] > 2 or kurt[col] > 10 or ratio[col] > 50:
            log_candidates.append(col)

    transformed = numeric.copy()

    for col in log_candidates:
        series = transformed[col]
        if (series < 0).any():
            shift = -series.min() + 1e-9
            series = series + shift
        transformed[col] = np.log1p(series.clip(lower=0))

    for col in rank_candidates:
        values = transformed[col].to_numpy()
        transformed[col] = rankdata(values) / (len(values) + 1)

    return transformed, log_candidates, rank_candidates


def _target_prefix(args: argparse.Namespace) -> str:
    if args.target_type == "top1":
        return "top1"
    if args.target_type == "topk":
        return f"top{args.target_k}"
    if args.target_type == "reciprocal_rank":
        return "reciprocal_rank"
    return "rank"


def _per_fold_target(values: pd.Series, args: argparse.Namespace) -> pd.Series:
    """Compute the target per row (i.e., per-fold) before aggregation."""
    v = values.astype(float)
    if args.target_type == "top1":
        return (v <= 1).astype(float)
    if args.target_type == "topk":
        if args.target_k < 1:
            raise SystemExit("--target_k must be >= 1 for top-k targets")
        return (v <= args.target_k).astype(float)
    if args.target_type == "reciprocal_rank":
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = 1.0 / v
        rr[~np.isfinite(rr)] = 0.0
        return rr
    return v


def drop_correlated_features(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return df, []
    corr = df.corr().abs()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    upper = corr.where(mask)
    to_drop = [column for column in upper.columns if (upper[column] > threshold).any()]
    return df.drop(columns=to_drop), to_drop


def load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    ranks = pd.read_csv(args.ranks_csv)
    mask = (
        (ranks["metric"] == args.metric)
        & (ranks["window"] == args.window)
        & (ranks["pred_range"] == args.pred_range)
    )
    ranks = ranks[mask].copy()
    if ranks.empty:
        raise SystemExit("No ranks rows after filtering; check metric/window/pred_range")

    if args.fold is not None:
        col = args.fold_column
        if col not in ranks.columns:
            raise SystemExit(f"Requested --fold={args.fold} but column '{col}' is not present in {args.ranks_csv}.")
        ranks = ranks[ranks[col] == args.fold].copy()
        if ranks.empty:
            raise SystemExit(f"No ranks remain after filtering to fold {args.fold}.")
        print(f"Filtered ranks to fold {args.fold}; {len(ranks)} rows remain.")

    subset = ranks[ranks["model"].isin(args.models)].copy()
    if subset.empty:
        raise SystemExit("No rows for the selected models after filtering.")

    subset["target_value"] = _per_fold_target(subset["true_rank"], args)

    agg = (
        subset
        .groupby(["true_id", "model"], as_index=False)
        .agg(target_mean=("target_value", "mean"))
    )

    pivot = agg.pivot(index="true_id", columns="model", values="target_mean")
    pivot = pivot.dropna()
    if pivot.empty:
        raise SystemExit("No overlapping molecules across the selected models after aggregation.")

    desc = pd.read_csv(args.desc_csv)
    id_col = "ID" if "ID" in desc.columns else desc.columns[0]
    desc = desc.rename(columns={id_col: "true_id"}).set_index("true_id")
    desc = desc.loc[~desc.index.duplicated(keep="first")]
    numeric = (
        desc.select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
        .dropna(axis=1, how="any")
    )
    numeric = numeric.loc[:, numeric.nunique() > 1]

    common = pivot.index.intersection(numeric.index)
    pivot = pivot.loc[common].sort_index()
    numeric = numeric.loc[common].sort_index()

    if numeric.empty or pivot.empty:
        raise SystemExit("No data remains after aligning descriptors and targets.")


    if args.drop_corr_threshold is not None:
        thresh = args.drop_corr_threshold
        if not (0.0 < thresh < 1.0):
            raise SystemExit("--drop_corr_threshold must be between 0 and 1 (exclusive)")
        numeric, dropped = drop_correlated_features(numeric, thresh)
        if dropped:
            print(f"Dropped {len(dropped)} correlated descriptors (threshold={thresh}): {', '.join(dropped)}")
        else:
            print(f"No descriptors exceeded correlation threshold {thresh}")
        if numeric.shape[1] == 0:
            raise SystemExit("All descriptors were dropped after applying the correlation threshold")

    prefix = _target_prefix(args)
    df = numeric.copy()
    target_cols: list[str] = []

    for model in args.models:
        col_name = f"{prefix}_{model}"
        df[col_name] = pivot[model]
        target_cols.append(col_name)

    diff_col = None
    if len(args.models) == 2:
        model_a, model_b = args.models
        diff_col = f"{prefix}_diff_{model_b}_minus_{model_a}"
        df[diff_col] = df[f"{prefix}_{model_b}"] - df[f"{prefix}_{model_a}"]
        target_cols = [diff_col] + target_cols

    if args.disagreements_only:
        if diff_col is None:
            raise SystemExit("--disagreements-only requires exactly two models.")
        before = len(df)
        df = df[df[diff_col] != 0]
        if df.empty:
            raise SystemExit("No disagreements between models after filtering.")
        print(f"Filtered to disagreements: {before} -> {len(df)} molecules")
        df = df.copy()

    return df, target_cols


def run_pca(data: pd.DataFrame, target_cols: list[str], args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    pca = PCA(n_components=min(args.components, scaled.shape[1]))
    scores = pca.fit_transform(scaled)
    explained = pca.explained_variance_ratio_

    pc1, pc2 = scores[:, 0], scores[:, 1]
    color_col = None
    for col in target_cols:
        if "_diff_" in col:
            color_col = data[col]
            break
    if color_col is None and target_cols:
        color_col = data[target_cols[0]]
    if color_col is None:
        color_col = pd.Series(np.zeros(len(data)), index=data.index)

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(pc1, pc2, c=color_col, cmap="coolwarm", s=25, alpha=0.8)
    plt.xlabel(f"PC1 ({explained[0]*100:.1f}% var)")
    plt.ylabel(f"PC2 ({explained[1]*100:.1f}% var)")
    plt.title("PCA scores: descriptors + aggregated targets")
    cbar = plt.colorbar(scatter)
    cbar.set_label("Target difference" if "_diff_" in (target_cols[0] if target_cols else "") else "Target")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_scores.pdf", dpi=300)
    plt.close()

    if scores.shape[1] >= 3:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        scatter3d = ax.scatter(
            scores[:, 0], scores[:, 1], scores[:, 2],
            c=color_col, cmap="coolwarm", s=20, alpha=0.8,
        )
        ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
        ax.set_zlabel(f"PC3 ({explained[2]*100:.1f}%)")
        fig.colorbar(scatter3d, ax=ax, label="Target difference" if "_diff_" in (target_cols[0] if target_cols else "") else "Target")
        ax.set_title("PCA scores (3D view)")
        plt.tight_layout()
        plt.savefig(output_dir / "pca_scores_3d.pdf", dpi=300)
        plt.close(fig)

    loadings = pd.DataFrame(
        pca.components_.T,
        index=data.columns,
        columns=[f"PC{i+1}" for i in range(pca.components_.shape[0])],
    )
    pc1_loadings = loadings["PC1"].abs().sort_values(ascending=False)
    top_features = pc1_loadings.head(args.top_loading_features).index

    plt.figure(figsize=(8, 5))
    loadings.loc[top_features, "PC1"].sort_values().plot(kind="barh", color="#1f77b4")
    plt.xlabel("PC1 loading")
    plt.title("Top PC1 loadings")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_pc1_loadings_top_features.pdf", dpi=300)
    plt.close()

    loadings.to_csv(output_dir / "pca_loadings.csv")


def prepare_pls_data(data: pd.DataFrame, target_cols: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    descriptor_cols = [c for c in data.columns if c not in target_cols]
    if not descriptor_cols or not target_cols:
        raise SystemExit("Need descriptor and target columns for PLS analysis")
    X = data[descriptor_cols].to_numpy(dtype=float)
    Y = data[target_cols].to_numpy(dtype=float)
    return descriptor_cols, X, Y


def fit_pls(
    X: np.ndarray,
    Y: np.ndarray,
    n_components: int,
) -> tuple[PLSRegression, np.ndarray, np.ndarray]:
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_x.fit_transform(X)
    Y_scaled = scaler_y.fit_transform(Y)

    pls = PLSRegression(n_components=n_components)
    pls.fit(X_scaled, Y_scaled)
    scores = pls.x_scores_
    total_var = np.sum(np.var(scores, axis=0))
    if not np.isfinite(total_var) or total_var <= 0.0:
        explained = np.zeros_like(np.var(scores, axis=0))
    else:
        explained = np.var(scores, axis=0) / total_var

    coef_array = pls.coef_
    expected_shape = (X.shape[1], Y.shape[1])
    if coef_array.shape != expected_shape:
        if coef_array.shape == expected_shape[::-1]:
            coef_array = coef_array.T
        else:
            raise ValueError(
                f"Unexpected coefficient shape {coef_array.shape}; expected {expected_shape} or its transpose."
            )
    return pls, coef_array, explained


def run_pls(
    descriptor_cols: list[str],
    target_cols: list[str],
    X: np.ndarray,
    Y: np.ndarray,
    args: argparse.Namespace,
) -> pd.DataFrame:
    output_dir = args.output_dir
    n_components = min(args.components, X.shape[1], Y.shape[1])
    pls, coef_array, explained = fit_pls(X, Y, n_components)

    plt.figure(figsize=(7, 6))
    plt.scatter(pls.x_scores_[:, 0], pls.x_scores_[:, 1], alpha=0.8, c=Y[:, 0], cmap="coolwarm", s=25)
    plt.xlabel(f"PLS1 ({explained[0]*100:.1f}% X-var)")
    plt.ylabel(f"PLS2 ({explained[1]*100:.1f}% X-var)")
    plt.title("PLS scores coloured by first target")
    plt.tight_layout()
    plt.savefig(output_dir / "pls_scores.pdf", dpi=300)
    plt.close()

    if pls.x_scores_.shape[1] >= 3:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        scatter3d = ax.scatter(
            pls.x_scores_[:, 0], pls.x_scores_[:, 1], pls.x_scores_[:, 2],
            c=Y[:, 0], cmap="coolwarm", s=25, alpha=0.8,
        )
        ax.set_xlabel(f"PLS1 ({explained[0]*100:.1f}% X-var)")
        ax.set_ylabel(f"PLS2 ({explained[1]*100:.1f}% X-var)")
        ax.set_zlabel(f"PLS3 ({explained[2]*100:.1f}% X-var)")
        fig.colorbar(scatter3d, ax=ax, label=target_cols[0])
        ax.set_title("PLS scores coloured by first target (3D)")
        plt.tight_layout()
        plt.savefig(output_dir / "pls_scores_3d.pdf", dpi=300)
        plt.close(fig)

    coef_df = pd.DataFrame(coef_array, index=descriptor_cols, columns=target_cols)
    coef_df.to_csv(output_dir / "pls_coefficients.csv")

    first_target = target_cols[0]
    coef = coef_df[first_target]
    top_coef = coef.abs().sort_values(ascending=False).head(args.top_loading_features)

    plt.figure(figsize=(8, 5))
    coef.loc[top_coef.index].sort_values().plot(kind="barh", color="#ff7f0e")
    plt.xlabel(f"PLS coefficient ({first_target})")
    plt.title("Top PLS coefficients")
    plt.tight_layout()
    plt.savefig(output_dir / "pls_top_coefficients.pdf", dpi=300)
    plt.close()

    return coef_df


def summarise_bootstrap(
    samples: np.ndarray,
    descriptor_cols: list[str],
    target_cols: list[str],
    quantiles: tuple[float, float],
    baseline: pd.DataFrame | None = None,
) -> pd.DataFrame:
    low_q, high_q = quantiles
    summary_records: list[dict[str, Any]] = []

    quantile_array = np.quantile(samples, [low_q, 0.5, high_q], axis=0)
    mean_array = samples.mean(axis=0)
    std_array = samples.std(axis=0, ddof=1)
    prob_positive = (samples > 0).mean(axis=0)
    prob_negative = (samples < 0).mean(axis=0)
    two_sided_p = 2.0 * np.minimum(prob_positive, prob_negative)
    two_sided_p = np.clip(two_sided_p, 0.0, 1.0)
    ci_low = quantile_array[0]
    medians = quantile_array[1]
    ci_high = quantile_array[2]
    ci_excludes_zero = (ci_low > 0) | (ci_high < 0)

    for feat_idx, feature in enumerate(descriptor_cols):
        for target_idx, target in enumerate(target_cols):
            record = {
                "feature": feature,
                "target": target,
                "coef_mean": mean_array[feat_idx, target_idx],
                "coef_std": std_array[feat_idx, target_idx],
                "coef_median": medians[feat_idx, target_idx],
                "ci_low": ci_low[feat_idx, target_idx],
                "ci_high": ci_high[feat_idx, target_idx],
                "prob_positive": prob_positive[feat_idx, target_idx],
                "prob_negative": prob_negative[feat_idx, target_idx],
                "two_sided_p": two_sided_p[feat_idx, target_idx],
                "ci_excludes_zero": bool(ci_excludes_zero[feat_idx, target_idx]),
            }
            if baseline is not None:
                record["coef_point_estimate"] = baseline.loc[feature, target]
            summary_records.append(record)

    return pd.DataFrame(summary_records)


def export_latex_table(
    summary_df: pd.DataFrame,
    target_cols: list[str],
    args: argparse.Namespace,
) -> None:
    if args.skip_table_export:
        return

    tables_root_opt: Path | None = args.tables_root
    if tables_root_opt is None:
        return

    from pasgen.paths import repo_root

    root = Path(repo_root()).resolve()
    if tables_root_opt.is_absolute():
        tables_root = tables_root_opt
    else:
        tables_root = (root / tables_root_opt).resolve()

    if summary_df.empty or not target_cols:
        print("[warn] No bootstrap summary available for LaTeX export.")
        return

    key_col = "coef_point_estimate" if "coef_point_estimate" in summary_df.columns else "coef_mean"
    diff_targets = [t for t in target_cols if "diff" in t]
    target = diff_targets[0] if diff_targets else target_cols[0]

    subset = summary_df[summary_df["target"] == target].copy()
    if subset.empty:
        print(f"[warn] No bootstrap rows found for target '{target}' during LaTeX export.")
        return

    latex_top_k = args.latex_top_k
    if latex_top_k is None:
        latex_top_k = args.top_loading_features

    subset["abs_effect"] = subset[key_col].abs()
    subset = subset.sort_values("abs_effect", ascending=False)

    subset = subset.head(max(1, latex_top_k)).copy()
    subset = subset.sort_values(key_col, ascending=False)

    if subset.empty:
        print("[warn] Manuscript LaTeX export produced no rows; skipping.")
        return

    tables_root.mkdir(parents=True, exist_ok=True)
    table_path = tables_root / "pls_bootstrap_diff.tex"

    lines = [
        "\\begin{tabular}{p{0.48\\textwidth}rrr}",
        "\\toprule",
        "Feature & Coefficient & 95\\% CI & $p$ \\\\ \\midrule",
    ]
    for _, row in subset.iterrows():
        feature = str(row["feature"])
        feature_tex = descriptor_display_latex(feature)
        coef = f"{row[key_col]:+0.3f}"
        ci = f"[{row['ci_low']:+0.3f}, {row['ci_high']:+0.3f}]"
        p_val = float(row.get("two_sided_p", float("nan")))
        if np.isnan(p_val):
            p_str = "--"
        elif p_val < 0.001:
            p_str = f"{p_val:.1e}"
        else:
            p_str = f"{p_val:.3f}"
        lines.append(f"{feature_tex} & {coef} & {ci} & {p_str} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])

    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    display_path = table_path
    try:
        display_path = table_path.relative_to(root)
    except ValueError:
        pass
    print(f"Updated manuscript table: {display_path}")


def plot_bootstrap_summary(summary_df: pd.DataFrame, args: argparse.Namespace) -> None:
    FORMATTED_TARGETS = {
        "top1_mpnn_mpnn_e128_h256_s32_m4_10_folds": "Top-1 MPNN",
        "top1_painn_painn_e128_h256_s32_i6_10_folds_fix20260403": "Top-1 PaiNN",
        "reciprocal_rank_mpnn_mpnn_e128_h256_s32_m4_10_folds": "Reciprocal Rank MPNN",
        "reciprocal_rank_painn_painn_e128_h256_s32_i6_10_folds_fix20260403": "Reciprocal Rank PaiNN",
        "top1_diff_painn_painn_e128_h256_s32_i6_10_folds_fix20260403_minus_mpnn_mpnn_e128_h256_s32_m4_10_folds": "Top-1 Difference (PaiNN - MPNN)",
        "reciprocal_rank_diff_painn_painn_e128_h256_s32_i6_10_folds_fix20260403_minus_mpnn_mpnn_e128_h256_s32_m4_10_folds": "(PaiNN - MPNN)",

    }
    if summary_df.empty:
        return

    key_col = "coef_point_estimate" if "coef_point_estimate" in summary_df.columns else "coef_mean"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    top_k = args.top_loading_features

    for target in summary_df["target"].unique():
        subset = summary_df[summary_df["target"] == target].copy()
        subset["rank_abs"] = subset[key_col].abs()
        subset = subset.sort_values("rank_abs", ascending=False).head(top_k)
        subset = subset.sort_values(key_col)

        if subset.empty:
            continue

        y_pos = np.arange(len(subset))
        point = subset[key_col].to_numpy()
        err_low = point - subset["ci_low"].to_numpy()
        err_high = subset["ci_high"].to_numpy() - point

        colors = np.where(subset["ci_excludes_zero"], "#d62728", "#1f77b4")

        fig_height = max(5, 0.34 * len(subset))
        fig, ax = plt.subplots(figsize=(8, fig_height))
        ax.axvline(0.0, color="#444444", linewidth=1, linestyle="--", alpha=0.7)

        for y, x, lo, hi, color in zip(y_pos, point, err_low, err_high, colors):
            ax.errorbar(
                x,
                y,
                xerr=[[lo], [hi]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.5,
                capsize=4,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([descriptor_display_name(str(feature)) for feature in subset["feature"]])
        ax.set_xlabel("PLS coefficient")
        formatted_name = FORMATTED_TARGETS.get(target, target)
        ax.set_title(f"PLS coefficients for {formatted_name} (95% CI)")

        ax.set_ylim(-0.5, len(subset) - 0.5)
        ax.grid(axis="x", linestyle=":", alpha=0.4)
        plt.tight_layout()

        safe_target = (
            target.replace("/", "_")
            .replace(" ", "_")
            .replace("-", "_")
            .replace("__", "_")
        )
        plot_path_pdf = output_dir / f"pls_bootstrap_{safe_target}.pdf"
        plot_path_png = output_dir / f"pls_bootstrap_{safe_target}.png"
        plt.savefig(plot_path_pdf, dpi=300)
        plt.savefig(plot_path_png, dpi=300)
        plt.close(fig)


def run_pls_bootstrap(
    descriptor_cols: list[str],
    target_cols: list[str],
    X: np.ndarray,
    Y: np.ndarray,
    args: argparse.Namespace,
    baseline: pd.DataFrame | None = None,
) -> None:
    if args.n_bootstrap <= 0:
        return

    low_q, high_q = sorted(args.bootstrap_quantiles)
    if not (0.0 <= low_q < high_q <= 1.0):
        raise SystemExit("Bootstrap quantiles must satisfy 0 <= low < high <= 1")

    n_components = min(args.components, X.shape[1], Y.shape[1])
    n_samples = X.shape[0]
    rng = np.random.default_rng(args.bootstrap_seed)
    boot_shape = (args.n_bootstrap, len(descriptor_cols), len(target_cols))
    boot_coefs = np.full(boot_shape, np.nan, dtype=float)
    failures = 0

    for idx in range(args.n_bootstrap):
        sample_idx = rng.integers(0, n_samples, size=n_samples)
        X_sample = X[sample_idx]
        Y_sample = Y[sample_idx]
        try:
            _, coef_array, _ = fit_pls(X_sample, Y_sample, n_components)
        except Exception:
            failures += 1
            continue
        boot_coefs[idx] = coef_array
        if args.n_bootstrap >= 10 and (idx + 1) % max(1, args.n_bootstrap // 10) == 0:
            print(f"Bootstrap progress: {idx + 1}/{args.n_bootstrap}")

    valid_mask = ~np.isnan(boot_coefs).any(axis=(1, 2))
    valid_samples = boot_coefs[valid_mask]
    if valid_samples.size == 0:
        raise SystemExit("All bootstrap resamples failed; no statistics to report.")
    if failures:
        print(f"[WARN] {failures} bootstrap resamples failed to converge and were skipped.")

    summary_df = summarise_bootstrap(
        valid_samples,
        descriptor_cols,
        target_cols,
        (low_q, high_q),
        baseline=baseline,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "pls_bootstrap_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved bootstrap summary to {summary_path}")

    export_latex_table(summary_df, target_cols, args)
    plot_bootstrap_summary(summary_df, args)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    data, target_cols = load_data(args)
    print(
        f"Prepared dataset with {data.shape[0]} molecules and {data.shape[1]} variables "
        f"(targets are across-fold means: {', '.join(target_cols)})"
    )
    run_pca(data, target_cols, args)
    descriptor_cols, X, Y = prepare_pls_data(data, target_cols)
    coef_df = run_pls(descriptor_cols, target_cols, X, Y, args)
    if args.n_bootstrap > 0:
        run_pls_bootstrap(descriptor_cols, target_cols, X, Y, args, baseline=coef_df)
    print(f"Saved PCA/PLS outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
