#!/usr/bin/env python3
"""
Augment PASGeN prediction JSONs with y_true + mask derived from refined spectra.

This is required because the prediction artifacts in pasgen_upload.zip only
contain nist_id, x, and y_pred. The analysis pipeline expects y_true + mask to
compute retrieval accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_first_json(pred_dirs: Iterable[Path]) -> Path:
    for pred_dir in pred_dirs:
        for id_dir in pred_dir.iterdir():
            if not id_dir.is_dir() or not id_dir.name.isdigit():
                continue
            for jf in id_dir.iterdir():
                if jf.suffix == ".json":
                    return jf
    raise FileNotFoundError("Could not find any prediction JSONs under pred-root.")


def _iter_pred_dirs(pred_root: Path) -> list[Path]:
    pred_dirs: list[Path] = []
    for model_dir in pred_root.iterdir():
        if not model_dir.is_dir():
            continue
        for child in model_dir.iterdir():
            if child.is_dir() and child.name.endswith("preds_ir_spectrum_normalized_pracht"):
                pred_dirs.append(child)
    return pred_dirs


def _prep_method_from_ref(ref: dict, get_preparation_method):
    prep = ref.get("preparation_method")
    if isinstance(prep, dict):
        return {k: [tuple(rng) for rng in ranges] for k, ranges in prep.items()}
    if prep is None:
        return get_preparation_method(ref.get("state", ""))
    return prep


def _compute_true_and_mask(
    ref: dict,
    x_grid: np.ndarray,
    build_mask,
    get_preparation_method,
    normalize_pracht,
) -> Tuple[np.ndarray, np.ndarray]:
    x_raw = np.asarray(ref["wavenumber"], dtype=float)
    y_raw = np.asarray(ref["transmittance"], dtype=float)
    if x_raw.size == 0:
        raise ValueError("Empty refined spectrum.")
    if x_raw[0] > x_raw[-1]:
        x_raw = x_raw[::-1]
        y_raw = y_raw[::-1]

    y_interp = np.interp(x_grid, x_raw, y_raw, left=np.nan, right=np.nan)
    y_interp = np.clip(y_interp, 1e-10, 1.0)
    max_val = np.nanmax(y_interp)
    if np.isfinite(max_val) and max_val > 0.0:
        y_interp = y_interp / max_val
    else:
        y_interp = np.nan_to_num(y_interp, nan=0.0, posinf=0.0, neginf=0.0)

    prep = _prep_method_from_ref(ref, get_preparation_method)
    mask = build_mask(x_grid, prep).astype(float)
    valid = np.isfinite(y_interp)
    mask = mask * valid.astype(float)
    y_interp = np.nan_to_num(y_interp, nan=0.0, posinf=0.0, neginf=0.0)
    y_interp[mask == 0] = 0.0

    y_true = normalize_pracht(x_grid, y_interp, mask.astype(bool))
    return y_true.astype(float), mask.astype(float)


def main() -> None:
    ap = argparse.ArgumentParser(description="Augment prediction JSONs with y_true and mask.")
    ap.add_argument(
        "--pred-root",
        default="save/real/500_3500/mse_pearson",
        help="Root containing model prediction folders.",
    )
    ap.add_argument(
        "--refined-dir",
        default="data/ir/nist/refined",
        help="Directory containing refined spectrum JSONs.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report, but do not write any files.",
    )
    args = ap.parse_args()

    root = repo_root()
    pred_root = (root / args.pred_root).resolve()
    refined_dir = (root / args.refined_dir).resolve()

    sys.path.insert(0, str(root / "src"))
    from pasgen.util.ir_mask_utils import build_mask, get_preparation_method
    from pasgen.util.spectra import normalize_pracht

    if not pred_root.is_dir():
        raise FileNotFoundError(f"Prediction root not found: {pred_root}")
    if not refined_dir.is_dir():
        raise FileNotFoundError(f"Refined dir not found: {refined_dir}")

    pred_dirs = _iter_pred_dirs(pred_root)
    if not pred_dirs:
        raise FileNotFoundError(f"No preds_ir_spectrum_normalized_pracht dirs under: {pred_root}")

    sample_json = _load_first_json(pred_dirs)
    with sample_json.open() as fh:
        sample_payload = json.load(fh)
    x_grid = np.asarray(sample_payload["x"], dtype=float)

    # Precompute y_true + mask for each refined ID on the canonical grid.
    true_map: Dict[int, np.ndarray] = {}
    mask_map: Dict[int, np.ndarray] = {}

    refined_files = [p for p in refined_dir.iterdir() if p.suffix == ".json" and p.stem.isdigit()]
    for ref_path in refined_files:
        mol_id = int(ref_path.stem)
        with ref_path.open() as fh:
            ref = json.load(fh)
        y_true, mask = _compute_true_and_mask(
            ref, x_grid, build_mask, get_preparation_method, normalize_pracht
        )
        true_map[mol_id] = y_true
        mask_map[mol_id] = mask

    updated = 0
    missing = 0
    mismatched_grid = 0

    for pred_dir in pred_dirs:
        for id_dir in pred_dir.iterdir():
            if not id_dir.is_dir() or not id_dir.name.isdigit():
                continue
            mol_id = int(id_dir.name)
            y_true = true_map.get(mol_id)
            mask = mask_map.get(mol_id)
            if y_true is None or mask is None:
                missing += 1
                continue
            for jf in id_dir.iterdir():
                if jf.suffix != ".json":
                    continue
                with jf.open() as fh:
                    payload = json.load(fh)
                xj = np.asarray(payload.get("x", x_grid), dtype=float)
                if xj.shape != x_grid.shape or np.max(np.abs(xj - x_grid)) > 1e-6:
                    mismatched_grid += 1
                    ref_path = refined_dir / f"{mol_id}.json"
                    with ref_path.open() as fh:
                        ref = json.load(fh)
                    y_true_local, mask_local = _compute_true_and_mask(
                        ref, xj, build_mask, get_preparation_method, normalize_pracht
                    )
                    payload["y_true"] = y_true_local.tolist()
                    payload["mask"] = mask_local.tolist()
                else:
                    payload["y_true"] = y_true.tolist()
                    payload["mask"] = mask.tolist()
                if not args.dry_run:
                    with jf.open("w") as fh:
                        json.dump(payload, fh)
                updated += 1

    print(f"Updated JSON files: {updated}")
    print(f"Missing refined IDs: {missing}")
    print(f"Grid mismatches recomputed: {mismatched_grid}")


if __name__ == "__main__":
    main()
