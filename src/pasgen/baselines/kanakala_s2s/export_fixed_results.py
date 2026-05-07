"""Export and integrate fixed-test retrieval ranks for the Kanakala clip-only baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .core import build_model, encode_split, load_checkpoint_into_model
from .data_utils import (
    ensure_device,
    load_manifest,
    load_split_pickle,
    load_yaml,
    make_dataloader,
    resolve_path,
    split_paths_from_config,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export fixed-test true ranks and integrate with PASGeN CSVs.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path (default: <checkpoint_dir>/best_retrieval.pt).")
    parser.add_argument("--model-key", default=None, help="Optional override for benchmark.model_key label.")
    parser.add_argument(
        "--fixed-results-dir",
        default="analysis/pipeline/fixed_test_data",
        help="Directory containing fixed-test CSVs to integrate into.",
    )
    parser.add_argument(
        "--no-integrate",
        action="store_true",
        help="Only write standalone baseline CSVs, do not merge into fixed-test CSVs.",
    )
    return parser.parse_args()


def _require_dict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"Missing mapping section '{key}' in config.")
    return value


def _phase_for_id(mol_id: int, phase_map: dict[int, str]) -> str | None:
    return phase_map.get(mol_id)


def _compute_true_ranks(ids: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Similarity matrix must be square for fixed-test protocol, got {sim.shape}")
    idx_map = {int(mol_id): i for i, mol_id in enumerate(ids.tolist())}
    if len(idx_map) != len(ids):
        raise ValueError("Duplicate IDs found in fixed-test embeddings.")

    ranks = np.zeros((len(ids),), dtype=np.int64)
    self_scores = np.zeros((len(ids),), dtype=np.float32)
    idxs = np.arange(len(ids), dtype=np.int64)

    for q_idx, qid in enumerate(ids.tolist()):
        self_idx = idx_map[int(qid)]
        scores = sim[q_idx].astype(np.float32)
        s_self = scores[self_idx]
        self_scores[q_idx] = s_self
        greater = scores > s_self
        equal = scores == s_self
        equal_lower = equal & (idxs < self_idx)
        ranks[q_idx] = int(greater.sum() + equal_lower.sum() + 1)

    return ranks, self_scores


def _baseline_rows(
    *,
    ids: np.ndarray,
    ranks: np.ndarray,
    self_scores: np.ndarray,
    phase_map: dict[int, str],
    model_key: str,
    pred_range: str,
    wavenumber_range: str,
    window: str,
    metric: str,
    k_list: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cand_count = int(len(ids))

    rank_rows = []
    for mol_id, rank in zip(ids.tolist(), ranks.tolist()):
        rank_rows.append(
            {
                "model": model_key,
                "pred_range": pred_range,
                "wavenumber_range": wavenumber_range,
                "window": window,
                "metric": metric,
                "true_id": int(mol_id),
                "cand_count": cand_count,
                "true_rank": int(rank),
                "phase": _phase_for_id(int(mol_id), phase_map),
                "fold": np.nan,
                "score_space": "embedding_cosine",
            }
        )
    true_ranks_df = pd.DataFrame(rank_rows)

    summary_k_rows = []
    summary_rows = []
    raw_rows = []

    rank_values = true_ranks_df["true_rank"].to_numpy(dtype=float)
    phase_values = true_ranks_df["phase"].astype(object).to_numpy()

    for k in k_list:
        acc = float(np.mean(rank_values <= k))
        summary_k_rows.append(
            {
                "model": model_key,
                "pred_range": pred_range,
                "wavenumber_range": wavenumber_range,
                "window": window,
                "metric": metric,
                "k": int(k),
                "accuracy": acc,
                "fold": np.nan,
                "phase": np.nan,
                "score_space": "embedding_cosine",
            }
        )

    summary_rows.append(
        {
            "model": model_key,
            "model_base": model_key,
            "setup": "embedding-contrastive",
            "pred_range": pred_range,
            "wavenumber_range": wavenumber_range,
            "window": window,
            "metric": metric,
            "accuracy": float(np.mean(rank_values <= k_list[0])),
            "fold": np.nan,
            "phase": np.nan,
            "score_space": "embedding_cosine",
        }
    )

    raw_rows.append(
        {
            "model": model_key,
            "pred_range": pred_range,
            "wavenumber_range": wavenumber_range,
            "window": window,
            "metric": metric,
            "mean_metric": float(np.mean(self_scores)),
            "fold": np.nan,
            "phase": np.nan,
            "score_space": "embedding_cosine",
        }
    )

    phases = sorted({p for p in phase_values.tolist() if isinstance(p, str) and p})
    for phase in phases:
        mask = phase_values == phase
        phase_ranks = rank_values[mask]
        phase_scores = self_scores[mask]
        for k in k_list:
            summary_k_rows.append(
                {
                    "model": model_key,
                    "pred_range": pred_range,
                    "wavenumber_range": wavenumber_range,
                    "window": window,
                    "metric": metric,
                    "k": int(k),
                    "accuracy": float(np.mean(phase_ranks <= k)),
                    "fold": np.nan,
                    "phase": phase,
                    "score_space": "embedding_cosine",
                }
            )
        summary_rows.append(
            {
                "model": model_key,
                "model_base": model_key,
                "setup": "embedding-contrastive",
                "pred_range": pred_range,
                "wavenumber_range": wavenumber_range,
                "window": window,
                "metric": metric,
                "accuracy": float(np.mean(phase_ranks <= k_list[0])),
                "fold": np.nan,
                "phase": phase,
                "score_space": "embedding_cosine",
            }
        )
        raw_rows.append(
            {
                "model": model_key,
                "pred_range": pred_range,
                "wavenumber_range": wavenumber_range,
                "window": window,
                "metric": metric,
                "mean_metric": float(np.mean(phase_scores)),
                "fold": np.nan,
                "phase": phase,
                "score_space": "embedding_cosine",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_k_df = pd.DataFrame(summary_k_rows)
    raw_df = pd.DataFrame(raw_rows)

    benchmark_df = pd.DataFrame(
        {
            "model": [model_key],
            "pred_range": [pred_range],
            "wavenumber_range": [wavenumber_range],
            "metric": [metric],
            "top1": [float(np.mean(rank_values <= 1))],
            "top5": [float(np.mean(rank_values <= 5))],
            "top10": [float(np.mean(rank_values <= 10))],
            "mean_rank": [float(np.mean(rank_values))],
            "median_rank": [float(np.median(rank_values))],
            "cand_count": [cand_count],
            "n_queries": [int(len(rank_values))],
            "score_space": ["embedding_cosine"],
        }
    )

    return true_ranks_df, summary_df, summary_k_df, raw_df, benchmark_df


def _merge_model_rows(existing_path: Path, model_key: str, new_rows: pd.DataFrame) -> None:
    if not existing_path.exists():
        raise FileNotFoundError(f"Expected existing CSV for integration: {existing_path}")

    existing = pd.read_csv(existing_path)
    if "model" not in existing.columns:
        raise KeyError(f"Expected 'model' column in {existing_path}")

    remaining = existing[existing["model"] != model_key].copy()

    for col in existing.columns:
        if col not in new_rows.columns:
            new_rows[col] = np.nan
    ordered_new = new_rows[existing.columns]

    merged = pd.concat([remaining, ordered_new], ignore_index=True)
    merged.to_csv(existing_path, index=False)


def _resolve_manifest_sidecar_path(*, manifest_path: Path, path_value: str, field_name: str) -> Path:
    candidate = resolve_path(path_value)
    if candidate.exists():
        return candidate

    sibling_candidate = manifest_path.parent / Path(path_value).name
    if sibling_candidate.exists():
        print(
            f"[info] {field_name} path from manifest not found ({candidate}); "
            f"using sibling file {sibling_candidate}"
        )
        return sibling_candidate

    raise FileNotFoundError(
        f"{field_name} not found. Manifest path: {candidate}; sibling fallback also missing: {sibling_candidate}"
    )


def main() -> None:
    args = _parse_args()
    cfg = load_yaml(args.config)
    split_paths = split_paths_from_config(cfg)
    manifest = load_manifest(split_paths.manifest_json)

    train_cfg = _require_dict(cfg, "train")
    benchmark_cfg = _require_dict(cfg, "benchmark")
    data_cfg = _require_dict(cfg, "data")

    species = manifest.get("species")
    if not isinstance(species, list) or not species:
        raise ValueError("Manifest missing non-empty species list.")

    checkpoint_path = (
        resolve_path(args.checkpoint)
        if args.checkpoint
        else resolve_path(Path(train_cfg["checkpoint_dir"]) / "best_retrieval.pt")
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    test_payload = load_split_pickle(split_paths.test_pickle)

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    test_loader = make_dataloader(
        test_payload,
        species=species,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        sample_random_conformer=False,
    )

    device = ensure_device(str(train_cfg["device"]))
    model = build_model(cfg, manifest, device=device)
    load_checkpoint_into_model(model=model, checkpoint_path=str(checkpoint_path), map_location=device)

    ids_t, mol_emb_t, spec_emb_t = encode_split(model=model, dataloader=test_loader, device=device)
    ids = ids_t.numpy().astype(np.int64)
    mol_emb = mol_emb_t.numpy().astype(np.float32)
    spec_emb = spec_emb_t.numpy().astype(np.float32)

    sort_idx = np.argsort(ids)
    ids = ids[sort_idx]
    mol_emb = mol_emb[sort_idx]
    spec_emb = spec_emb[sort_idx]

    sim = spec_emb @ mol_emb.T
    ranks, self_scores = _compute_true_ranks(ids=ids, sim=sim)

    phase_map_json = manifest.get("fixed_test_phase_map_json")
    if not isinstance(phase_map_json, str):
        raise KeyError("Manifest missing fixed_test_phase_map_json path.")
    phase_map_path = _resolve_manifest_sidecar_path(
        manifest_path=split_paths.manifest_json,
        path_value=phase_map_json,
        field_name="fixed_test_phase_map_json",
    )
    with phase_map_path.open() as handle:
        phase_map_raw = json.load(handle)
    if not isinstance(phase_map_raw, dict):
        raise ValueError("Phase map JSON must be an object.")
    phase_map = {int(k): str(v).strip().lower() for k, v in phase_map_raw.items()}

    model_key = str(args.model_key) if args.model_key is not None else str(benchmark_cfg["model_key"])
    pred_range = str(benchmark_cfg["pred_range"])
    wavenumber_range = str(benchmark_cfg["wavenumber_range"])
    window = str(benchmark_cfg["window"])
    metric = str(benchmark_cfg["metric"])
    k_list = [int(v) for v in benchmark_cfg.get("k_list", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]
    if not k_list:
        raise ValueError("benchmark.k_list must be non-empty")

    true_ranks_df, summary_df, summary_k_df, raw_df, benchmark_df = _baseline_rows(
        ids=ids,
        ranks=ranks,
        self_scores=self_scores,
        phase_map=phase_map,
        model_key=model_key,
        pred_range=pred_range,
        wavenumber_range=wavenumber_range,
        window=window,
        metric=metric,
        k_list=k_list,
    )

    fixed_results_dir = resolve_path(args.fixed_results_dir)
    fixed_results_dir.mkdir(parents=True, exist_ok=True)

    standalone_true = fixed_results_dir / f"{model_key}_true_ranks.csv"
    standalone_summary = fixed_results_dir / f"{model_key}_summary_accuracy.csv"
    standalone_summary_k = fixed_results_dir / f"{model_key}_summary_accuracy_k.csv"
    standalone_raw = fixed_results_dir / f"{model_key}_raw_mean_metrics.csv"
    standalone_benchmark = fixed_results_dir / f"{model_key}_benchmark_summary.csv"

    true_ranks_df.to_csv(standalone_true, index=False)
    summary_df.to_csv(standalone_summary, index=False)
    summary_k_df.to_csv(standalone_summary_k, index=False)
    raw_df.to_csv(standalone_raw, index=False)
    benchmark_df.to_csv(standalone_benchmark, index=False)

    if not args.no_integrate:
        _merge_model_rows(fixed_results_dir / "true_ranks.csv", model_key, true_ranks_df)
        _merge_model_rows(fixed_results_dir / "summary_accuracy.csv", model_key, summary_df)
        _merge_model_rows(fixed_results_dir / "summary_accuracy_k.csv", model_key, summary_k_df)
        _merge_model_rows(fixed_results_dir / "raw_mean_metrics.csv", model_key, raw_df)
        print(f"Integrated model '{model_key}' into fixed-test CSV artifacts at {fixed_results_dir}")
    else:
        print("Skipped integration (--no-integrate).")

    print("Export complete")
    print(f"  true_ranks rows: {len(true_ranks_df)}")
    print(f"  cand_count: {int(true_ranks_df['cand_count'].iloc[0])}")
    print(f"  benchmark summary: {standalone_benchmark}")


if __name__ == "__main__":
    main()
