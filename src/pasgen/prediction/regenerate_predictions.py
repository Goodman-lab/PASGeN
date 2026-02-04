#!/usr/bin/env python3
"""Regenerate test-set prediction JSONs from saved PASGeN checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pasgen.paths import repo_root
from pasgen.method.pasgen import PASGeN
from pasgen.util.chem import load_elem_attrs
from pasgen.util.data import IRDataset, collate, load_dataset
from pasgen.util.spectra import normalize_pracht
from pasgen.util.train import (
    find_latest_checkpoint,
    get_train_val_test_splits_inchikey,
    load_checkpoint,
    load_encoder,
)

IDX_TO_STATE = {0: "SOLID", 1: "LIQUID", 2: "GAS"}


def _configure_state_encoder(model: PASGeN, phase_agnostic: bool) -> None:
    if phase_agnostic:
        with torch.no_grad():
            model.state_encoder.weight.zero_()
        model.state_encoder.weight.requires_grad_(False)
    else:
        model.state_encoder.weight.requires_grad_(True)


def _load_fixed_test_ids(path: str) -> set[int]:
    ids: set[int] = set()
    with open(path, newline="") as handle:
        header = handle.readline().strip().split(",")
        if not header:
            raise ValueError(f"No header row found in fixed test ID file: {path}")
        if "id_num" not in header:
            raise ValueError(f"Expected column 'id_num' in fixed test ID file: {path}")
        id_index = header.index("id_num")
        for line in handle:
            cols = line.strip().split(",")
            if id_index >= len(cols):
                continue
            value = cols[id_index].strip()
            if not value:
                continue
            try:
                ids.add(int(value))
            except ValueError:
                continue
    if not ids:
        raise ValueError(f"No valid integer IDs found in fixed test ID file: {path}")
    return ids


def _build_fixed_test_split(
    dataset: IRDataset,
    test_ids: set[int],
    random_seed: int | None,
    augment: bool,
    *,
    consistency_train: bool,
    first_conf_only: bool,
) -> list[tuple[IRDataset, IRDataset, IRDataset]]:
    data_id_to_index: dict[int, int] = {}
    for idx, mol in enumerate(dataset.data):
        try:
            data_id_to_index[int(mol.data_id)] = idx
        except Exception:
            continue

    missing = sorted(tid for tid in test_ids if tid not in data_id_to_index)
    if missing:
        preview = ", ".join(map(str, missing[:10]))
        if len(missing) > 10:
            preview += ", ..."
        raise ValueError(f"Fixed test IDs missing from dataset: {preview}")

    test_indices = sorted(data_id_to_index[tid] for tid in test_ids)
    test_index_set = set(test_indices)
    remaining_indices = [idx for idx in range(len(dataset.data)) if idx not in test_index_set]
    if not remaining_indices:
        raise ValueError("No remaining samples after reserving fixed test IDs.")

    prefix_map: dict[str, list[int]] = {}
    for idx in remaining_indices:
        prefix = dataset.data[idx].inchikey[:14]
        prefix_map.setdefault(prefix, []).append(idx)

    prefixes = list(prefix_map.keys())
    if random_seed is not None:
        np.random.seed(random_seed)
    np.random.shuffle(prefixes)

    total_remaining = sum(len(v) for v in prefix_map.values())
    val_target = max(1, int(0.1 * total_remaining)) if total_remaining > 1 else 1
    train_target = max(total_remaining - val_target, 1 if total_remaining > 1 else 0)

    train_indices: list[int] = []
    val_indices: list[int] = []
    cumulative = 0
    for prefix in prefixes:
        idxs = prefix_map[prefix]
        if cumulative < train_target:
            train_indices.extend(idxs)
            cumulative += len(idxs)
        else:
            val_indices.extend(idxs)

    if not val_indices:
        last_prefix = prefixes[-1]
        moved = set(prefix_map[last_prefix])
        train_indices = [idx for idx in train_indices if idx not in moved]
        val_indices = list(moved)
        if not train_indices:
            split_point = max(1, len(val_indices) // 2)
            train_indices = val_indices[split_point:]
            val_indices = val_indices[:split_point]

    train_indices.sort()
    val_indices.sort()
    test_indices.sort()

    train_dataset = IRDataset(
        [dataset.data[i] for i in train_indices],
        train=True,
        consistency=consistency_train,
        augment=augment,
        first_conf_only=first_conf_only,
    )
    val_dataset = IRDataset(
        [dataset.data[i] for i in val_indices],
        train=False,
        consistency=False,
        augment=False,
        first_conf_only=first_conf_only,
    )
    test_dataset = IRDataset(
        [dataset.data[i] for i in test_indices],
        train=False,
        consistency=False,
        augment=False,
        first_conf_only=first_conf_only,
    )
    return [(train_dataset, val_dataset, test_dataset)]


def _normalize_data_id(value) -> str:
    if value is None:
        raise ValueError("Encountered entry without an id_number in the precomputed splits")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError("Encountered blank id_number in the precomputed splits")
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _build_splits_from_dir(
    dataset: IRDataset,
    split_dir: Path,
    expected_folds: int,
    *,
    augment: bool,
    consistency_train: bool,
    first_conf_only: bool,
) -> list[tuple[IRDataset, IRDataset, IRDataset]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Provided fold split directory does not exist: {split_dir}")
    split_files = sorted(split_dir.glob("fold_*_smiles.json"))
    if not split_files:
        raise ValueError(f"No fold_*_smiles.json files found in {split_dir}")
    if expected_folds > len(split_files):
        raise ValueError(
            f"Requested {expected_folds} folds but only found {len(split_files)} precomputed splits in {split_dir}"
        )

    id_to_index: dict[str, int] = {}
    for idx, mol in enumerate(dataset.data):
        id_to_index[_normalize_data_id(mol.data_id)] = idx

    splits: list[tuple[IRDataset, IRDataset, IRDataset]] = []
    for fold_idx in range(expected_folds):
        fold_file = split_dir / f"fold_{fold_idx + 1}_smiles.json"
        if not fold_file.exists():
            raise FileNotFoundError(f"Expected split file missing: {fold_file}")
        with fold_file.open() as handle:
            fold_payload = json.load(handle)

        def _indices_for(section: str) -> list[int]:
            entries = fold_payload.get(section, [])
            indices: list[int] = []
            missing: list[str] = []
            for entry in entries:
                data_id = entry.get("id_number")
                norm_id = _normalize_data_id(data_id)
                idx = id_to_index.get(norm_id)
                if idx is None:
                    missing.append(norm_id)
                else:
                    indices.append(idx)
            if missing:
                preview = ", ".join(missing[:10])
                if len(missing) > 10:
                    preview += ", ..."
                raise ValueError(
                    f"Fold {fold_idx + 1} section '{section}' references {len(missing)} IDs not in the dataset: {preview}"
                )
            return indices

        train_indices = _indices_for("train")
        val_indices = _indices_for("validation")
        test_indices = _indices_for("test")

        train_dataset = IRDataset(
            [dataset.data[i] for i in train_indices],
            train=True,
            consistency=consistency_train,
            augment=augment,
            first_conf_only=first_conf_only,
        )
        val_dataset = IRDataset(
            [dataset.data[i] for i in val_indices],
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )
        test_dataset = IRDataset(
            [dataset.data[i] for i in test_indices],
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )
        splits.append((train_dataset, val_dataset, test_dataset))
    return splits


def _load_config(save_dir: Path) -> dict:
    config_path = save_dir / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open() as handle:
        return json.load(handle)


def _resolve_arg(value, config: dict, key: str, default=None):
    if value is not None:
        return value
    if key in config:
        return config[key]
    return default


def _iter_models(model_dir: Path, model_name: str, num_folds: int) -> Iterable[tuple[int, Path | None]]:
    for fold_idx in range(num_folds):
        best_model = model_dir / f"model_{model_name}_{fold_idx + 1}_best.pt"
        yield fold_idx, best_model if best_model.exists() else None


def _prediction_root(save_dir: Path, model_name: str, fold_idx: int, mode: str) -> Path:
    if mode == "flat":
        return save_dir / f"preds_ir_spectrum_{model_name}"
    return save_dir / f"fold_{fold_idx + 1}_preds_ir_spectrum_{model_name}"


def _save_predictions(
    dataset_test: IRDataset,
    preds: np.ndarray,
    *,
    preds_dir: Path,
    overwrite: bool,
) -> int:
    preds_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in tqdm(range(preds.shape[0]), desc=f"Saving predictions -> {preds_dir.name}"):
        data = dataset_test.data[i]
        sample_dir = preds_dir / str(data.data_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        state_label = IDX_TO_STATE[int(torch.argmax(data.state_encoding).item())]
        json_path = sample_dir / f"{data.data_id}_{state_label}.json"
        if json_path.exists() and not overwrite:
            continue

        test_y = np.asarray(preds[i].numpy() if hasattr(preds[i], "numpy") else preds[i])
        mask_bool = data.mask.cpu().numpy().astype(bool)
        test_y[~mask_bool] = 0.0

        true_y = data.transmittances_masked.cpu().numpy()
        test_y = normalize_pracht(data.wavenumbers, test_y, mask_bool)
        true_y = normalize_pracht(data.wavenumbers, true_y, mask_bool)

        payload = {
            "x": data.wavenumbers.tolist(),
            "y_true": true_y.tolist(),
            "y_pred": test_y.tolist(),
        }
        if hasattr(data, "mask"):
            payload["mask"] = data.mask.tolist()
        if hasattr(data, "prep_method"):
            payload["prep_method"] = data.prep_method

        with json_path.open("w") as handle:
            json.dump(payload, handle)
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate PASGeN test-set predictions from saved checkpoints.")
    parser.add_argument("--save-dir", type=Path, required=True, help="Directory containing saved checkpoints/config.json.")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--spectra-dir", type=Path, default=None)
    parser.add_argument("--geom-dir", type=Path, default=None)
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--loss", default=None)
    parser.add_argument("--num-folds", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--fixed-test-ids", type=Path, default=None)
    parser.add_argument("--fold-split-dir", type=Path, default=None)
    parser.add_argument("--elem-attr", type=Path, default=None)
    parser.add_argument("--all-conformers", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--chemprop", action="store_true")
    parser.add_argument("--total-limit", type=int, default=None)
    parser.add_argument("--geometry-tag", default=None)
    parser.add_argument("--wavenum-min", type=int, default=None)
    parser.add_argument("--wavenum-max", type=int, default=None)
    parser.add_argument("--phase-agnostic", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-mode", choices=["fold", "flat"], default="fold")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output model directory. Defaults to --save-dir if omitted.",
    )
    args = parser.parse_args()

    save_dir = args.save_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else save_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _load_config(save_dir)

    metadata = _resolve_arg(args.metadata, config, "metadata")
    spectra_dir = _resolve_arg(args.spectra_dir, config, "spectra_dir")
    geom_dir = _resolve_arg(args.geom_dir, config, "geom_dir")
    encoder = _resolve_arg(args.encoder, config, "encoder", "mpnn")
    model_name = _resolve_arg(args.model_name, config, "model_name", "normalized_pracht")
    loss = _resolve_arg(args.loss, config, "loss", "mse_pearson")
    num_folds = int(_resolve_arg(args.num_folds, config, "num_folds", 1))
    random_seed = _resolve_arg(args.random_seed, config, "random_seed", 0)
    phase_agnostic = bool(_resolve_arg(args.phase_agnostic, config, "phase_agnostic", False))
    batch_size = int(_resolve_arg(args.batch_size, config, "batch_size", 32))
    mpnn_hidden = int(_resolve_arg(None, config, "mpnn_hidden", 128))
    mpnn_steps = int(_resolve_arg(None, config, "mpnn_steps", 2))
    dimenet_hidden = int(_resolve_arg(None, config, "dimenet_hidden", 128))
    dimenet_blocks = int(_resolve_arg(None, config, "dimenet_blocks", 3))
    painn_hidden = int(_resolve_arg(None, config, "painn_hidden", 128))
    painn_interactions = int(_resolve_arg(None, config, "painn_interactions", 3))
    painn_num_rbf = int(_resolve_arg(None, config, "painn_rbf", 64))
    painn_cutoff = float(_resolve_arg(None, config, "painn_cutoff", 5.0))
    painn_max_neighbors = _resolve_arg(None, config, "painn_max_neighbors", None)

    if metadata is None or spectra_dir is None:
        raise SystemExit("metadata and spectra-dir must be provided (via args or config.json).")

    metadata = Path(metadata)
    spectra_dir = Path(spectra_dir)
    geom_dir = Path(geom_dir) if geom_dir is not None else None

    elem_attr = args.elem_attr or config.get("elem_attr") or Path(
        repo_root() / "assets" / "embeddings" / "matscholar-embedding.json"
    )
    elem_attrs = load_elem_attrs(str(elem_attr))

    all_conformers = bool(_resolve_arg(args.all_conformers, config, "all_conformers", False))
    augment = bool(_resolve_arg(args.augment, config, "augment", False))
    chemprop = bool(_resolve_arg(args.chemprop, config, "chemprop", False))
    total_limit = _resolve_arg(args.total_limit, config, "total_limit", None)
    geometry_tag = _resolve_arg(args.geometry_tag, config, "geometry_tag", None)
    wavenum_min = int(_resolve_arg(args.wavenum_min, config, "wavenum_min", 500))
    wavenum_max = int(_resolve_arg(args.wavenum_max, config, "wavenum_max", 3500))

    if encoder == "mpnn":
        first_conf_only = True
        train_consistency = False
    else:
        first_conf_only = False
        train_consistency = True

    dataset = load_dataset(
        path_metadata=str(metadata),
        path_ir_spect=str(spectra_dir),
        idx_inchi=3,
        idx_ir_id=0,
        idx_cas=1,
        idx_inchikey=4,
        idx_smiles=5,
        elem_attrs=elem_attrs,
        dimension="fused",
        geom_dir=str(geom_dir) if geom_dir is not None else None,
        all_conformers=all_conformers,
        consensus=(encoder == "consensus"),
        augment=augment,
        wavenum_min=wavenum_min,
        wavenum_max=wavenum_max,
        chemprop=chemprop,
        total_limit=total_limit,
        bohr=False,
        first_conf_only=first_conf_only,
        consistency=train_consistency,
        geometry_tag=geometry_tag,
    )

    if len(dataset) == 0:
        raise SystemExit("Dataset is empty; check metadata/spectra paths.")

    if args.fold_split_dir or config.get("fold_split_dir"):
        split_dir = Path(_resolve_arg(args.fold_split_dir, config, "fold_split_dir")).resolve()
        splits = _build_splits_from_dir(
            dataset,
            split_dir,
            num_folds,
            augment=augment,
            consistency_train=train_consistency,
            first_conf_only=first_conf_only,
        )
    elif args.fixed_test_ids or config.get("fixed_test_ids"):
        fixed_path = Path(_resolve_arg(args.fixed_test_ids, config, "fixed_test_ids")).resolve()
        fixed_ids = _load_fixed_test_ids(str(fixed_path))
        splits = _build_fixed_test_split(
            dataset,
            fixed_ids,
            random_seed=random_seed,
            augment=augment,
            consistency_train=train_consistency,
            first_conf_only=first_conf_only,
        )
    else:
        splits = get_train_val_test_splits_inchikey(
            dataset,
            str(save_dir),
            num_folds=num_folds,
            random_seed=random_seed,
            augment=augment,
            IDX_TO_STATE=IDX_TO_STATE,
            consistency_train=train_consistency,
            first_conf_only=first_conf_only,
        )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[info] Regenerating predictions for {model_name} on {device} ({len(splits)} fold(s)).")

    for fold_idx, (dataset_train, _dataset_val, dataset_test) in enumerate(splits):
        loader_test = DataLoader(
            dataset_test,
            batch_size=batch_size,
            collate_fn=collate,
            num_workers=args.num_workers,
            shuffle=False,
        )

        mol_encoder = load_encoder(
            encoder,
            dataset_train,
            int(_resolve_arg(None, config, "dim_emb", 128)),
            int(_resolve_arg(None, config, "dim_state_emb", 16)),
            mpnn_hidden=mpnn_hidden,
            mpnn_steps=mpnn_steps,
            dimenet_hidden=dimenet_hidden,
            dimenet_blocks=dimenet_blocks,
            painn_hidden=painn_hidden,
            painn_interactions=painn_interactions,
            painn_num_rbf=painn_num_rbf,
            painn_cutoff=painn_cutoff,
            painn_max_neighbors=painn_max_neighbors,
        )
        model = PASGeN(
            mol_encoder,
            dataset_train.dim_state_encoding,
            int(_resolve_arg(None, config, "dim_emb", 128)),
            int(_resolve_arg(None, config, "dim_state_emb", 16)),
            dataset_train.len_spect,
            loss=loss,
        ).to(device)
        _configure_state_encoder(model, phase_agnostic)

        best_model = save_dir / f"model_{model_name}_{fold_idx + 1}_best.pt"
        loaded = False
        if best_model.exists():
            state = torch.load(best_model, map_location=device)
            model.load_state_dict(state)
            _configure_state_encoder(model, phase_agnostic)
            loaded = True
        else:
            latest_ckpt = find_latest_checkpoint(model_name, fold_idx, str(save_dir))
            if latest_ckpt:
                dummy_optim = torch.optim.Adam(model.parameters(), lr=1e-3)
                _, _, _, best_state = load_checkpoint(latest_ckpt, model, dummy_optim, device)
                if best_state is not None:
                    model.load_state_dict(best_state)
                    _configure_state_encoder(model, phase_agnostic)
                    loaded = True

        if not loaded:
            print(f"[warn] Fold {fold_idx + 1}: no checkpoint found; skipping.")
            continue

        model.eval()
        with torch.no_grad():
            preds = model.predict(loader_test)
            avg_loss = model.validate(loader_test)
        print(f"[info] Fold {fold_idx + 1}: regenerated loss={avg_loss:.4f}")

        preds_root = _prediction_root(output_dir, model_name, fold_idx, args.output_mode)
        written = _save_predictions(dataset_test, preds, preds_dir=preds_root, overwrite=args.overwrite)
        print(f"[info] Fold {fold_idx + 1}: wrote {written} prediction files to {preds_root}")


if __name__ == "__main__":
    main()
