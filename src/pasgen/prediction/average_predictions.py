#!/usr/bin/env python3
"""Average two sets of prediction JSONs into a consensus model directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _find_prediction_dirs(model_dir: Path) -> list[Path]:
    candidates = [
        child
        for child in model_dir.iterdir()
        if child.is_dir() and "preds_ir_spectrum_" in child.name
    ]
    if not candidates:
        raise FileNotFoundError(f"No prediction subdirectories found in {model_dir}")
    return sorted(candidates, key=lambda p: p.name)


def _iter_id_dirs(pred_dir: Path) -> list[Path]:
    return sorted(
        (child for child in pred_dir.iterdir() if child.is_dir() and child.name.isdigit()),
        key=lambda p: int(p.name),
    )


def _load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _ensure_close(label: str, a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{label} shape mismatch: {a.shape} vs {b.shape}")
    if not np.allclose(a, b, rtol=1e-6, atol=tol):
        raise ValueError(f"{label} values differ beyond tolerance.")


def _average_predictions(pred_dir_a: Path, pred_dir_b: Path, out_dir: Path, overwrite: bool) -> None:
    id_dirs = _iter_id_dirs(pred_dir_a)
    if not id_dirs:
        raise ValueError(f"No numeric ID subdirectories found in {pred_dir_a}")

    pred_dir_b = pred_dir_b.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for id_dir in id_dirs:
        peer_dir = pred_dir_b / id_dir.name
        if not peer_dir.is_dir():
            raise FileNotFoundError(f"Missing predictions for ID {id_dir.name} in {pred_dir_b}")

        out_id_dir = out_dir / id_dir.name
        out_id_dir.mkdir(parents=True, exist_ok=True)

        for json_path in sorted(id_dir.glob("*.json")):
            peer_path = peer_dir / json_path.name
            if not peer_path.exists():
                raise FileNotFoundError(f"Missing peer prediction file {peer_path}")

            out_path = out_id_dir / json_path.name
            if out_path.exists() and not overwrite:
                continue

            payload_a = _load_json(json_path)
            payload_b = _load_json(peer_path)

            x_a = np.asarray(payload_a.get("x", []), dtype=np.float32)
            x_b = np.asarray(payload_b.get("x", []), dtype=np.float32)
            _ensure_close("x", x_a, x_b)

            y_true_a = np.asarray(payload_a.get("y_true", []), dtype=np.float32)
            y_true_b = np.asarray(payload_b.get("y_true", []), dtype=np.float32)
            _ensure_close("y_true", y_true_a, y_true_b)

            y_pred_a = np.asarray(payload_a.get("y_pred", []), dtype=np.float32)
            y_pred_b = np.asarray(payload_b.get("y_pred", []), dtype=np.float32)
            if y_pred_a.shape != y_pred_b.shape:
                raise ValueError(f"y_pred shape mismatch: {y_pred_a.shape} vs {y_pred_b.shape}")

            avg_pred = (y_pred_a + y_pred_b) / 2.0

            payload_out = dict(payload_a)
            if "mask" in payload_a and "mask" in payload_b:
                mask_a = np.asarray(payload_a.get("mask", []))
                mask_b = np.asarray(payload_b.get("mask", []))
                _ensure_close("mask", mask_a, mask_b)
            payload_out["y_pred"] = avg_pred.tolist()

            with out_path.open("w") as handle:
                json.dump(payload_out, handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Average predictions from two model directories.")
    parser.add_argument("--model-dir-a", type=Path, required=True, help="Model directory A containing predictions.")
    parser.add_argument("--model-dir-b", type=Path, required=True, help="Model directory B containing predictions.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output model directory for averaged predictions.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSONs.")
    args = parser.parse_args()

    model_dir_a = args.model_dir_a.resolve()
    model_dir_b = args.model_dir_b.resolve()
    output_dir = args.output_dir.resolve()

    if output_dir == model_dir_a or output_dir == model_dir_b:
        raise SystemExit("Output directory must be distinct from input model directories.")

    pred_dirs_a = _find_prediction_dirs(model_dir_a)
    pred_dirs_b = _find_prediction_dirs(model_dir_b)
    pred_names_b = {p.name for p in pred_dirs_b}

    for pred_dir in pred_dirs_a:
        if pred_dir.name not in pred_names_b:
            raise FileNotFoundError(f"Missing prediction directory '{pred_dir.name}' in {model_dir_b}")
        peer_dir = model_dir_b / pred_dir.name
        out_pred_dir = output_dir / pred_dir.name
        _average_predictions(pred_dir, peer_dir, out_pred_dir, args.overwrite)


if __name__ == "__main__":
    main()
