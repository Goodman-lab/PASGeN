from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Sequence

import numpy as np

from pasgen.baselines.common import (
    build_grouped_folds,
    load_folds_from_dir,
    load_pasgen_records,
    load_split_smiles_by_id,
    resolve_default_paths,
    save_folds_to_dir,
    state_label,
)
from pasgen.paths import repo_root
from pasgen.util.spectra import normalize_pracht


RECIPE_PASGEN_DEFAULT = "pasgen_default"
RECIPE_PUBLISHED_EXPERIMENTAL = "published_experimental"


def _repo_root() -> Path:
    return Path(repo_root()).resolve()


def _chemprop_root() -> Path:
    root = _repo_root() / "third_party" / "chemprop_ir"
    if not root.is_dir():
        raise FileNotFoundError(
            f"Vendored Chemprop-IR directory not found: {root}. "
            "Expected third_party/chemprop_ir to exist."
        )
    return root


def _ensure_same_grid(records: Sequence) -> int:
    x0 = records[0].wavenumbers
    for rec in records[1:]:
        if rec.wavenumbers.shape != x0.shape:
            raise ValueError("Detected inconsistent spectrum lengths across records.")
        if not np.allclose(rec.wavenumbers, x0, rtol=0.0, atol=1e-6):
            raise ValueError("Detected inconsistent wavenumber grids across records.")
    return int(x0.shape[0])


def _write_targets_csv(path: Path, records: Sequence) -> None:
    n_bins = _ensure_same_grid(records)
    header = ["id_num", "smiles"] + [f"bin_{i:04d}" for i in range(n_bins)]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for rec in records:
            if rec.mask.shape != rec.spectrum.shape:
                raise ValueError(
                    f"Mask/spectrum shape mismatch for id {rec.id_num}: "
                    f"mask {rec.mask.shape}, spectrum {rec.spectrum.shape}"
                )
            row = [rec.id_num, rec.smiles]
            mask_bool = rec.mask.astype(bool)
            y_for_training = rec.spectrum.astype(np.float32, copy=True)
            y_for_training[~mask_bool] = np.nan
            row.extend([float(x) for x in y_for_training.tolist()])
            writer.writerow(row)


def _write_features_csv(path: Path, records: Sequence) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state_solid", "state_liquid", "state_gas"])
        for rec in records:
            one_hot = [0.0, 0.0, 0.0]
            idx = int(rec.state_index)
            if idx < 0 or idx > 2:
                raise ValueError(f"Unsupported state index for features export: {idx}")
            one_hot[idx] = 1.0
            writer.writerow(one_hot)


def _write_phase_spectral_mask_csv(path: Path, train_records: Sequence, n_bins: int) -> None:
    phase_labels = ["state_solid", "state_liquid", "state_gas"]
    phase_rows: list[np.ndarray] = []

    for phase_idx in range(3):
        phase_records = [r for r in train_records if int(r.state_index) == phase_idx]
        if not phase_records:
            raise ValueError(
                f"Could not derive phase spectral mask for phase index {phase_idx}: "
                "no training records in this fold."
            )

        row_mask = np.ones(n_bins, dtype=np.float32)
        for rec in phase_records:
            if rec.mask.shape[0] != n_bins:
                raise ValueError(
                    f"Mask length mismatch for id {rec.id_num}: "
                    f"{rec.mask.shape[0]} != expected {n_bins}"
                )
            row_mask *= rec.mask.astype(np.float32)
        phase_rows.append((row_mask > 0.5).astype(np.float32))

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase"] + [f"bin_{i:04d}" for i in range(n_bins)])
        for label, row in zip(phase_labels, phase_rows):
            writer.writerow([label] + [int(v) for v in row.tolist()])


def _write_fold_assets(
    *,
    fold_dir: Path,
    all_records: Sequence,
    fold: dict[str, list[int]],
) -> tuple[Path, Path, Path, Path, list[int]]:
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_idx = fold["train"]
    val_idx = fold["validation"]
    test_idx = fold["test"]

    all_data_csv = fold_dir / "all_data.csv"
    all_features_csv = fold_dir / "all_features.csv"
    predict_data_csv = fold_dir / "predict_test.csv"
    predict_features_csv = fold_dir / "predict_test_features.csv"
    folds_pkl = fold_dir / "folds.pkl"

    _write_targets_csv(all_data_csv, all_records)
    _write_features_csv(all_features_csv, all_records)

    test_records = [all_records[i] for i in test_idx]
    _write_targets_csv(predict_data_csv, test_records)
    _write_features_csv(predict_features_csv, test_records)

    # Chemprop predetermined split expects a pickle of fold index lists over the data_path rows.
    with folds_pkl.open("wb") as f:
        pickle.dump([train_idx, val_idx, test_idx], f)

    return all_data_csv, all_features_csv, folds_pkl, predict_data_csv, test_idx


def _run_subprocess(cmd: list[str], *, cwd: Path) -> None:
    result = subprocess.run(cmd, cwd=str(cwd), check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def _train_fold(
    *,
    chemprop_root: Path,
    fold_dir: Path,
    all_data_csv: Path,
    all_features_csv: Path,
    folds_pkl: Path,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    depth: int,
    dropout: float,
    ffn_hidden_size: int,
    ffn_layers: int,
    ensemble_size: int,
    init_lr: float | None,
    max_lr: float | None,
    final_lr: float | None,
    normalization_start: int | None,
    normalization_end: int | None,
    output_activation: str | None,
    no_features_scaling: bool,
    spectral_mask_path: Path | None,
    frzn_mpn_checkpoint: Path | None,
    use_cuda: bool,
    gpu: int | None,
    seed: int,
) -> Path:
    train_dir = fold_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(chemprop_root / "train.py"),
        "--data_path",
        str(all_data_csv),
        "--use_compound_names",
        "--dataset_type",
        "spectra",
        "--split_type",
        "predetermined",
        "--folds_file",
        str(folds_pkl),
        "--val_fold_index",
        "1",
        "--test_fold_index",
        "2",
        "--num_folds",
        "1",
        "--save_dir",
        str(train_dir),
        "--features_path",
        str(all_features_csv),
        "--metric",
        "sid",
        "--spectral_loss_function",
        "sid",
        "--epochs",
        str(epochs),
        "--batch_size",
        str(batch_size),
        "--hidden_size",
        str(hidden_size),
        "--depth",
        str(depth),
        "--dropout",
        str(dropout),
        "--ffn_hidden_size",
        str(ffn_hidden_size),
        "--ffn_num_layers",
        str(ffn_layers),
        "--ensemble_size",
        str(ensemble_size),
        "--seed",
        str(seed),
    ]
    if init_lr is not None:
        cmd.extend(["--init_lr", str(init_lr)])
    if max_lr is not None:
        cmd.extend(["--max_lr", str(max_lr)])
    if final_lr is not None:
        cmd.extend(["--final_lr", str(final_lr)])
    if normalization_start is not None:
        cmd.extend(["--normalization_start", str(normalization_start)])
    if normalization_end is not None:
        cmd.extend(["--normalization_end", str(normalization_end)])
    if output_activation is not None:
        cmd.extend(["--output_activation", output_activation])
    if no_features_scaling:
        cmd.append("--no_features_scaling")
    if spectral_mask_path is not None:
        cmd.extend(["--spectral_mask_path", str(spectral_mask_path)])
    if frzn_mpn_checkpoint is not None:
        cmd.extend(["--frzn_mpn_checkpoint", str(frzn_mpn_checkpoint)])
    if use_cuda and gpu is not None:
        cmd.extend(["--gpu", str(gpu)])
    if not use_cuda:
        cmd.append("--no_cuda")

    _run_subprocess(cmd, cwd=_repo_root())

    checkpoint = train_dir / "fold_0" / "model_0" / "model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected Chemprop checkpoint not found: {checkpoint}")
    return checkpoint


def _predict_fold(
    *,
    chemprop_root: Path,
    fold_dir: Path,
    checkpoint: Path,
    predict_data_csv: Path,
    predict_features_csv: Path,
    use_cuda: bool,
    gpu: int | None,
) -> Path:
    preds_csv = fold_dir / "predictions.csv"
    cmd = [
        sys.executable,
        str(chemprop_root / "predict.py"),
        "--test_path",
        str(predict_data_csv),
        "--use_compound_names",
        "--preds_path",
        str(preds_csv),
        "--checkpoint_path",
        str(checkpoint),
        "--features_path",
        str(predict_features_csv),
    ]
    if use_cuda and gpu is not None:
        cmd.extend(["--gpu", str(gpu)])
    if not use_cuda:
        cmd.append("--no_cuda")

    _run_subprocess(cmd, cwd=_repo_root())

    if not preds_csv.is_file():
        raise FileNotFoundError(f"Chemprop prediction output was not created: {preds_csv}")
    return preds_csv


def _load_prediction_rows(preds_csv: Path, expected_bins: int) -> list[tuple[int, np.ndarray]]:
    rows: list[tuple[int, np.ndarray]] = []
    with preds_csv.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) < 2 + expected_bins:
            raise ValueError(
                f"Prediction CSV has too few columns ({len(header)}), expected at least {2 + expected_bins}."
            )
        for row in reader:
            if len(row) < 2 + expected_bins:
                raise ValueError("Prediction CSV row has insufficient columns.")
            rec_id = int(row[0])
            values = np.asarray([float(x) for x in row[2 : 2 + expected_bins]], dtype=np.float32)
            rows.append((rec_id, values))
    return rows


def _write_pasgen_prediction_jsons(
    *,
    model_dir: Path,
    fold_index_1based: int,
    records_by_id: dict[int, object],
    prediction_rows: list[tuple[int, np.ndarray]],
) -> None:
    fold_pred_dir = model_dir / f"fold_{fold_index_1based}_preds_ir_spectrum_normalized_pracht"
    fold_pred_dir.mkdir(parents=True, exist_ok=True)
    records_with_nonfinite_preds = 0
    bins_dropped_due_to_nonfinite_preds = 0

    for rec_id, pred in prediction_rows:
        rec = records_by_id.get(rec_id)
        if rec is None:
            raise ValueError(f"Prediction row references unknown id_num: {rec_id}")

        mask_bool = rec.mask.astype(bool)
        y_pred = pred.copy()
        y_true = rec.spectrum.copy()
        if y_pred.shape != rec.spectrum.shape:
            raise ValueError(
                f"Prediction shape mismatch for id {rec_id}: got {y_pred.shape}, expected {rec.spectrum.shape}"
            )

        # Chemprop emits NaN on bins suppressed by its phase spectral mask.
        # Export/evaluate only on bins that are valid both in PASGeN masks and in predictions.
        finite_pred = np.isfinite(y_pred)
        finite_true = np.isfinite(y_true)
        effective_mask = mask_bool & finite_pred & finite_true
        dropped_this_record = int(np.count_nonzero(mask_bool & ~effective_mask))
        if dropped_this_record > 0:
            records_with_nonfinite_preds += 1
            bins_dropped_due_to_nonfinite_preds += dropped_this_record
        if not np.any(effective_mask):
            raise ValueError(
                f"No valid bins remain for id {rec_id} after combining PASGeN mask with finite predictions."
            )

        y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)
        y_pred[~effective_mask] = 0.0
        y_true = np.nan_to_num(y_true, nan=0.0, posinf=0.0, neginf=0.0)
        # Keep target/prediction support identical; otherwise plots show
        # apparent collapse where predictions are masked-out by design.
        y_true[~effective_mask] = 0.0

        y_pred = normalize_pracht(rec.wavenumbers, y_pred, effective_mask)
        y_true = normalize_pracht(rec.wavenumbers, y_true, effective_mask)

        sample_dir = fold_pred_dir / str(rec_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        out_path = sample_dir / f"{rec_id}_{state_label(rec.state_index)}.json"
        payload = {
            "x": [float(v) for v in rec.wavenumbers.tolist()],
            "y_true": [float(v) for v in np.asarray(y_true, dtype=np.float32).tolist()],
            "y_pred": [float(v) for v in np.asarray(y_pred, dtype=np.float32).tolist()],
            "mask": [float(v) for v in effective_mask.astype(np.float32).tolist()],
        }
        with out_path.open("w") as f:
            json.dump(payload, f)

    if records_with_nonfinite_preds > 0:
        print(
            "Chemprop export note: finite-mask alignment removed "
            f"{bins_dropped_due_to_nonfinite_preds} masked bins across "
            f"{records_with_nonfinite_preds}/{len(prediction_rows)} records "
            f"(fold {fold_index_1based})."
        )


def parse_args() -> argparse.Namespace:
    repo = _repo_root()
    _, default_metadata, default_spectra = resolve_default_paths()

    parser = argparse.ArgumentParser(description="Run Chemprop-IR baseline on PASGeN splits.")
    parser.add_argument(
        "--recipe",
        type=str,
        choices=[RECIPE_PASGEN_DEFAULT, RECIPE_PUBLISHED_EXPERIMENTAL],
        default=RECIPE_PASGEN_DEFAULT,
        help=(
            "Training recipe. "
            "'published_experimental' applies the published Chemprop-IR experimental-model settings "
            "while retaining leak-safe PASGeN fold splits. "
            "Per-spectrum preparation-method masking is always applied; "
            "phase-level spectral masking is optional via --phase-spectral-mask."
        ),
    )
    parser.add_argument("--metadata", type=Path, default=default_metadata)
    parser.add_argument("--spectra-dir", type=Path, default=default_spectra)
    parser.add_argument("--wavenum-min", type=int, default=500)
    parser.add_argument("--wavenum-max", type=int, default=3500)
    parser.add_argument("--geometry-tag", type=str, default="xtb")
    parser.add_argument("--total-limit", type=int, default=None)

    parser.add_argument("--num-folds", type=int, default=10)
    parser.add_argument(
        "--start-fold",
        type=int,
        default=1,
        help="1-based fold index to start from (inclusive).",
    )
    parser.add_argument(
        "--end-fold",
        type=int,
        default=None,
        help="1-based fold index to stop at (inclusive). Defaults to num-folds.",
    )
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--fold-split-dir", type=Path, default=None)
    parser.add_argument(
        "--save-generated-splits-dir",
        type=Path,
        default=repo / "data" / "baselines" / "chemprop_ir" / "generated_splits",
    )

    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=300)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ffn-hidden-size", type=int, default=300)
    parser.add_argument("--ffn-layers", type=int, default=3)
    parser.add_argument("--ensemble-size", type=int, default=None)
    parser.add_argument("--init-lr", type=float, default=None)
    parser.add_argument("--max-lr", type=float, default=None)
    parser.add_argument("--final-lr", type=float, default=None)
    parser.add_argument("--normalization-start", type=int, default=None)
    parser.add_argument("--normalization-end", type=int, default=None)
    parser.add_argument("--output-activation", type=str, default=None)
    parser.add_argument("--no-features-scaling", action="store_true")
    parser.add_argument(
        "--phase-spectral-mask",
        action="store_true",
        help=(
            "Apply a phase-level spectral mask learned from the training split "
            "(mask rows are per-phase intersections over training records). "
            "Leave this off to match PASGeN MPNN/DimeNet masking behavior."
        ),
    )
    parser.add_argument(
        "--frzn-mpn-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional Chemprop checkpoint path used for frozen-MPN transfer. "
            "Only use checkpoints trained without data leakage."
        ),
    )

    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--gpu", type=int, default=None)

    parser.add_argument("--pred-range", type=str, default="500_3500")
    parser.add_argument("--loss-function", type=str, default="mse_pearson")
    parser.add_argument("--model-key", type=str, default="chemprop_ir_10_folds")

    parser.add_argument(
        "--work-dir",
        type=Path,
        default=repo / "data" / "baselines" / "chemprop_ir" / "work",
        help="Directory for Chemprop intermediate fold assets.",
    )

    return parser.parse_args()


def _apply_recipe_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if args.recipe == RECIPE_PASGEN_DEFAULT:
        if args.batch_size is None:
            args.batch_size = 32
        if args.ensemble_size is None:
            args.ensemble_size = 1
        return args

    if args.recipe == RECIPE_PUBLISHED_EXPERIMENTAL:
        args.epochs = 250
        if args.batch_size is None:
            args.batch_size = 50
        args.hidden_size = 2200
        args.depth = 6
        args.dropout = 0.05
        args.ffn_hidden_size = 2200
        args.ffn_layers = 3
        if args.ensemble_size is None:
            args.ensemble_size = 10
        args.max_lr = 7e-5
        args.final_lr = 7e-5
        args.normalization_start = 50
        args.normalization_end = 550
        args.output_activation = "exp"
        args.no_features_scaling = True
        return args

    raise ValueError(f"Unsupported recipe: {args.recipe}")


def main() -> None:
    args = _apply_recipe_overrides(parse_args())

    records = load_pasgen_records(
        metadata_path=args.metadata,
        spectra_dir=args.spectra_dir,
        wavenum_min=args.wavenum_min,
        wavenum_max=args.wavenum_max,
        geometry_tag=args.geometry_tag,
        total_limit=args.total_limit,
    )
    records_by_id = {r.id_num: r for r in records}
    if len(records_by_id) != len(records):
        raise ValueError("Duplicate id_num values detected in loaded PASGeN records.")

    if args.fold_split_dir is not None:
        split_smiles = load_split_smiles_by_id(
            split_dir=args.fold_split_dir,
            expected_folds=args.num_folds,
        )
        records = [r for r in records if r.id_num in split_smiles]
        record_ids = {r.id_num for r in records}
        missing_records = sorted(set(split_smiles.keys()) - record_ids)
        if missing_records:
            raise ValueError(
                f"Split IDs missing from loaded records: {len(missing_records)} "
                f"(first: {missing_records[:10]})."
            )
        records = [replace(r, smiles=split_smiles[r.id_num]) for r in records]
        folds = load_folds_from_dir(records, split_dir=args.fold_split_dir, expected_folds=args.num_folds)
    else:
        folds = build_grouped_folds(records, num_folds=args.num_folds, seed=args.random_seed)
        save_folds_to_dir(records, folds, output_dir=args.save_generated_splits_dir)

    if args.start_fold < 1 or args.start_fold > len(folds):
        raise ValueError(
            f"--start-fold must be in [1, {len(folds)}], got {args.start_fold}."
        )
    if args.end_fold is None:
        args.end_fold = len(folds)
    if args.end_fold < args.start_fold or args.end_fold > len(folds):
        raise ValueError(
            f"--end-fold must be in [{args.start_fold}, {len(folds)}], got {args.end_fold}."
        )

    n_bins = _ensure_same_grid(records)

    model_dir = (
        _repo_root()
        / "save"
        / "real"
        / args.pred_range
        / args.loss_function
        / args.model_key
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "baseline": "chemprop_ir",
        "model_key": args.model_key,
        "pred_range": args.pred_range,
        "loss_function": args.loss_function,
        "num_folds": len(folds),
        "start_fold": args.start_fold,
        "end_fold": args.end_fold,
        "num_records": len(records),
        "num_bins": n_bins,
        "metadata": str(args.metadata),
        "spectra_dir": str(args.spectra_dir),
        "wavenum_min": args.wavenum_min,
        "wavenum_max": args.wavenum_max,
        "recipe": args.recipe,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "depth": args.depth,
        "dropout": args.dropout,
        "ffn_hidden_size": args.ffn_hidden_size,
        "ffn_layers": args.ffn_layers,
        "ensemble_size": args.ensemble_size,
        "init_lr": args.init_lr,
        "max_lr": args.max_lr,
        "final_lr": args.final_lr,
        "normalization_start": args.normalization_start,
        "normalization_end": args.normalization_end,
        "output_activation": args.output_activation,
        "no_features_scaling": args.no_features_scaling,
        "phase_spectral_mask": args.phase_spectral_mask,
        "frzn_mpn_checkpoint": str(args.frzn_mpn_checkpoint) if args.frzn_mpn_checkpoint else None,
    }
    with (model_dir / "baseline_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    chemprop_root = _chemprop_root()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    for fold_idx, fold in enumerate(folds, start=1):
        if fold_idx < args.start_fold or fold_idx > args.end_fold:
            continue
        fold_dir = args.work_dir / f"fold_{fold_idx}"
        all_data_csv, all_features_csv, folds_pkl, predict_data_csv, _ = _write_fold_assets(
            fold_dir=fold_dir,
            all_records=records,
            fold=fold,
        )
        spectral_mask_path: Path | None = None
        if args.phase_spectral_mask:
            spectral_mask_path = fold_dir / "train_phase_spectral_mask.csv"
            train_records = [records[i] for i in fold["train"]]
            _write_phase_spectral_mask_csv(spectral_mask_path, train_records, n_bins)

        checkpoint = _train_fold(
            chemprop_root=chemprop_root,
            fold_dir=fold_dir,
            all_data_csv=all_data_csv,
            all_features_csv=all_features_csv,
            folds_pkl=folds_pkl,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            dropout=args.dropout,
            ffn_hidden_size=args.ffn_hidden_size,
            ffn_layers=args.ffn_layers,
            ensemble_size=args.ensemble_size,
            init_lr=args.init_lr,
            max_lr=args.max_lr,
            final_lr=args.final_lr,
            normalization_start=args.normalization_start,
            normalization_end=args.normalization_end,
            output_activation=args.output_activation,
            no_features_scaling=args.no_features_scaling,
            spectral_mask_path=spectral_mask_path,
            frzn_mpn_checkpoint=args.frzn_mpn_checkpoint,
            use_cuda=args.use_cuda,
            gpu=args.gpu,
            seed=args.random_seed + fold_idx - 1,
        )

        preds_csv = _predict_fold(
            chemprop_root=chemprop_root,
            fold_dir=fold_dir,
            checkpoint=checkpoint,
            predict_data_csv=predict_data_csv,
            predict_features_csv=fold_dir / "predict_test_features.csv",
            use_cuda=args.use_cuda,
            gpu=args.gpu,
        )
        prediction_rows = _load_prediction_rows(preds_csv, expected_bins=n_bins)
        _write_pasgen_prediction_jsons(
            model_dir=model_dir,
            fold_index_1based=fold_idx,
            records_by_id=records_by_id,
            prediction_rows=prediction_rows,
        )

    print(f"Chemprop-IR baseline complete. Model output directory: {model_dir}")


if __name__ == "__main__":
    main()
