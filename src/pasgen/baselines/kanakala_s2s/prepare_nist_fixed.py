"""Prepare NIST fixed-test raw pickle splits for the Kanakala clip-only baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import interpolate
import torch

from pasgen.util.ir_mask_utils import build_mask, get_preparation_method

from .data_utils import resolve_path


@dataclass(frozen=True)
class PreparedSample:
    conformer_z: list[np.ndarray]
    conformer_positions: list[np.ndarray]
    ir: np.ndarray


def _parse_args() -> argparse.Namespace:
    default_source = Path(os.getenv("PASGEN_SOURCE_DIR", "/scratch/jbr46/PASGeN"))
    parser = argparse.ArgumentParser(description="Prepare fixed-test NIST raw pickles for Kanakala clip-only baseline.")
    parser.add_argument("--graph-dir", type=Path, default=default_source / "processed/3d/nist")
    parser.add_argument("--refined-dir", type=Path, default=default_source / "data/ir/nist/refined")
    parser.add_argument("--metadata-csv", type=Path, default=default_source / "data/ir/nist/refined/metadata.csv")
    parser.add_argument("--test-set-csv", type=Path, default=default_source / "test_set.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("data/baselines/kanakala_clip_fixed"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--wavenum-min", type=int, default=500)
    parser.add_argument("--wavenum-max", type=int, default=3500)
    parser.add_argument("--wavenum-step", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _first_conformer(graph_obj: Any) -> Any:
    if isinstance(graph_obj, list):
        if not graph_obj:
            raise ValueError("Graph list is empty.")
        return graph_obj[0]
    return graph_obj


def _load_graph_conformers(graph_path: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    graph_obj = torch.load(graph_path, weights_only=False)
    graphs = graph_obj if isinstance(graph_obj, list) else [graph_obj]
    if not graphs:
        raise ValueError(f"Graph list is empty: {graph_path}")

    conformer_z: list[np.ndarray] = []
    positions: list[np.ndarray] = []

    for graph in graphs:
        z = getattr(graph, "z", None)
        pos = getattr(graph, "pos", None)
        if z is None or pos is None:
            raise ValueError(f"Graph {graph_path} missing 'z' or 'pos'.")
        z_np = np.asarray(z, dtype=np.int64)
        pos_np = np.asarray(pos, dtype=np.float32)
        if z_np.ndim != 1:
            raise ValueError(f"Graph {graph_path} has invalid z shape {z_np.shape}.")
        if pos_np.shape != (z_np.shape[0], 3):
            raise ValueError(f"Graph {graph_path} has invalid pos shape {pos_np.shape} for n={z_np.shape[0]}.")
        conformer_z.append(z_np)
        positions.append(pos_np)

    if not conformer_z:
        raise ValueError(f"No valid conformers found in {graph_path}")
    return conformer_z, positions


def _normalize_ir_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("IR vector has non-finite or zero norm.")
    return (vec / norm).astype(np.float32)


def _load_ir(refined_path: Path, desired_grid: np.ndarray) -> np.ndarray:
    with refined_path.open() as handle:
        payload = json.load(handle)

    x = np.asarray(payload["wavenumber"], dtype=float)
    y = np.asarray(payload["transmittance"], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Invalid spectrum arrays in {refined_path}")
    if x.shape[0] == 0:
        raise ValueError(f"Empty spectrum in {refined_path}")

    if x[0] > x[-1]:
        x = x[::-1]
        y = y[::-1]

    y_interp = np.interp(desired_grid, x, y, left=np.nan, right=np.nan)
    y_interp = np.clip(y_interp, 1e-10, 1.0)
    max_val = float(np.nanmax(y_interp))
    if not np.isfinite(max_val) or max_val <= 0.0:
        raise ValueError(f"Invalid interpolated max in {refined_path}")
    y_interp = y_interp / max_val

    mask_json = payload.get("mask")
    if mask_json is not None:
        mask_arr = np.asarray(mask_json, dtype=float)
        if mask_arr.shape != x.shape:
            raise ValueError(
                f"Mask shape mismatch in {refined_path}: mask={mask_arr.shape}, x={x.shape}."
            )
        mask_interp_fn = interpolate.interp1d(
            x,
            mask_arr,
            kind="nearest",
            bounds_error=False,
            fill_value=0.0,
        )
        mask = (mask_interp_fn(desired_grid) > 0.5).astype(float)
    else:
        prep_method = payload.get("preparation_method")
        if prep_method is None:
            prep_method = get_preparation_method(payload.get("state", ""))
        mask = build_mask(desired_grid, prep_method).astype(float)

    valid = np.isfinite(y_interp)
    mask = np.clip(mask * valid.astype(float), 0.0, 1.0)
    y_interp = np.nan_to_num(y_interp, nan=0.0, posinf=0.0, neginf=0.0)
    y_interp[mask == 0] = 0.0

    return _normalize_ir_vector(y_interp)


def _load_test_ids(path: Path) -> tuple[list[int], dict[int, str]]:
    df = pd.read_csv(path)
    if "id_num" not in df.columns:
        raise KeyError(f"Expected column 'id_num' in fixed-test CSV: {path}")
    ids = pd.to_numeric(df["id_num"], errors="coerce").dropna().astype(int).tolist()
    if not ids:
        raise ValueError(f"No valid ids in fixed-test CSV: {path}")

    phase_map: dict[int, str] = {}
    if "phase" in df.columns:
        for _, row in df.iterrows():
            mol_id = int(row["id_num"])
            phase_raw = str(row["phase"]).strip().lower()
            if phase_raw and phase_raw != "nan":
                phase_map[mol_id] = phase_raw
    return ids, phase_map


def _parse_metadata_columns(fieldnames: list[str]) -> tuple[str, str]:
    lowered = {name.strip().lower(): name for name in fieldnames}
    id_col = None
    for candidate in ("id_num", "id_number", "ir_id", "id"):
        if candidate in lowered:
            id_col = lowered[candidate]
            break
    inchikey_col = None
    for low_name, original in lowered.items():
        if "inchikey" in low_name:
            inchikey_col = original
            break
    if id_col is None or inchikey_col is None:
        raise KeyError(
            f"Could not determine id/inchikey columns from metadata header: {fieldnames}"
        )
    return id_col, inchikey_col


def _load_metadata_order_and_prefixes(
    metadata_csv: Path,
    available_ids: set[int],
) -> tuple[list[int], dict[int, str]]:
    with metadata_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Metadata CSV has no header: {metadata_csv}")
        id_col, inchikey_col = _parse_metadata_columns(list(reader.fieldnames))

        ordered_ids: list[int] = []
        prefixes: dict[int, str] = {}
        seen: set[int] = set()

        for row in reader:
            raw_id = str(row.get(id_col, "")).strip()
            if not raw_id:
                continue
            try:
                mol_id = int(float(raw_id))
            except ValueError:
                continue
            if mol_id not in available_ids:
                continue

            inchikey = str(row.get(inchikey_col, "")).strip()
            if not inchikey:
                raise ValueError(f"Missing InChIKey for ID {mol_id} in metadata {metadata_csv}")
            prefix = inchikey[:14]
            if len(prefix) < 14:
                raise ValueError(
                    f"InChIKey prefix for ID {mol_id} is too short ({len(prefix)}): '{inchikey}'"
                )

            if mol_id in prefixes and prefixes[mol_id] != prefix:
                raise ValueError(
                    f"Conflicting InChIKey prefixes for ID {mol_id}: "
                    f"'{prefixes[mol_id]}' vs '{prefix}'"
                )
            prefixes[mol_id] = prefix

            if mol_id in seen:
                raise ValueError(f"Duplicate metadata ID encountered: {mol_id}")
            ordered_ids.append(mol_id)
            seen.add(mol_id)

    missing = sorted(available_ids.difference(set(ordered_ids)))
    if missing:
        preview = ", ".join(str(x) for x in missing[:10])
        raise ValueError(
            f"Metadata did not provide ordered rows for all available IDs; missing {len(missing)} IDs. "
            f"First few: {preview}"
        )
    return ordered_ids, prefixes


def _split_train_val(
    train_pool_ordered: list[int],
    id_to_prefix: dict[int, str],
    seed: int,
    val_fraction: float,
) -> tuple[list[int], list[int]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0,1), got {val_fraction}")
    if len(train_pool_ordered) < 2:
        raise ValueError("Need at least 2 training-pool samples to split train/val.")

    prefix_map: dict[str, list[int]] = {}
    for mol_id in train_pool_ordered:
        prefix = id_to_prefix.get(mol_id)
        if prefix is None:
            raise KeyError(f"Missing InChIKey prefix for training ID {mol_id}")
        prefix_map.setdefault(prefix, []).append(mol_id)

    prefixes = list(prefix_map.keys())
    np.random.seed(seed)
    np.random.shuffle(prefixes)

    total_remaining = sum(len(v) for v in prefix_map.values())
    val_target = max(1, int(val_fraction * total_remaining)) if total_remaining > 1 else 1
    train_target = max(total_remaining - val_target, 1 if total_remaining > 1 else 0)

    train_ids: list[int] = []
    val_ids: list[int] = []
    cumulative = 0

    for prefix in prefixes:
        idxs = prefix_map[prefix]
        if cumulative < train_target:
            train_ids.extend(idxs)
            cumulative += len(idxs)
        else:
            val_ids.extend(idxs)

    if not val_ids:
        last_prefix = prefixes[-1]
        moved = set(prefix_map[last_prefix])
        train_ids = [idx for idx in train_ids if idx not in moved]
        val_ids = list(moved)
        if not train_ids:
            split_point = max(1, len(val_ids) // 2)
            train_ids = val_ids[split_point:]
            val_ids = val_ids[:split_point]

    if not train_ids or not val_ids:
        raise ValueError("Train/validation split produced an empty partition.")

    train_ids = sorted(train_ids)
    val_ids = sorted(val_ids)
    return train_ids, val_ids


def _build_split_payload(
    ids: list[int],
    samples: dict[int, PreparedSample],
    max_nodes: int,
    ir_len: int,
    include_all_conformers: bool,
) -> dict[str, Any]:
    n = len(ids)
    charges = torch.zeros((n, max_nodes), dtype=torch.long)
    positions = torch.zeros((n, max_nodes, 3), dtype=torch.float32)
    ir = torch.zeros((n, ir_len), dtype=torch.float32)
    num_atoms = torch.zeros((n,), dtype=torch.long)
    index = torch.zeros((n,), dtype=torch.long)
    charges_conformers: list[torch.Tensor] = []
    positions_conformers: list[torch.Tensor] = []

    for row, mol_id in enumerate(ids):
        sample = samples[mol_id]
        first_z = sample.conformer_z[0]
        first_pos = sample.conformer_positions[0]
        atom_n = int(first_z.shape[0])
        if atom_n > max_nodes:
            raise ValueError(f"Sample {mol_id} has {atom_n} atoms > max_nodes={max_nodes}")
        charges[row, :atom_n] = torch.from_numpy(first_z)
        positions[row, :atom_n, :] = torch.from_numpy(first_pos)
        ir[row, :] = torch.from_numpy(sample.ir)
        num_atoms[row] = atom_n
        index[row] = mol_id

        if include_all_conformers:
            conf_n = len(sample.conformer_positions)
            conf_pos_t = torch.zeros((conf_n, max_nodes, 3), dtype=torch.float32)
            conf_z_t = torch.zeros((conf_n, max_nodes), dtype=torch.long)
            for conf_idx, (conf_z, conf_pos) in enumerate(zip(sample.conformer_z, sample.conformer_positions)):
                conf_atoms = int(conf_z.shape[0])
                if conf_atoms > max_nodes:
                    raise ValueError(f"Sample {mol_id} conformer has {conf_atoms} atoms > max_nodes={max_nodes}")
                conf_z_t[conf_idx, :conf_atoms] = torch.from_numpy(conf_z)
                conf_pos_t[conf_idx, :conf_atoms, :] = torch.from_numpy(conf_pos)
            charges_conformers.append(conf_z_t)
            positions_conformers.append(conf_pos_t)

    payload: dict[str, Any] = {
        "index": index,
        "num_atoms": num_atoms,
        "charges": charges,
        "positions": positions,
        "IR": ir,
    }
    if include_all_conformers:
        payload["charges_conformers"] = charges_conformers
        payload["positions_conformers"] = positions_conformers
    return payload


def _species_of(ids: list[int], samples: dict[int, PreparedSample]) -> list[int]:
    species: set[int] = set()
    for mol_id in ids:
        for conf_z in samples[mol_id].conformer_z:
            species.update(int(v) for v in conf_z.tolist())
    return sorted(species)


def _write_pickle(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {path}")
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    args = _parse_args()
    graph_dir = resolve_path(args.graph_dir)
    refined_dir = resolve_path(args.refined_dir)
    metadata_csv = resolve_path(args.metadata_csv)
    test_set_csv = resolve_path(args.test_set_csv)
    out_dir = resolve_path(args.out_dir)

    if not graph_dir.is_dir():
        raise FileNotFoundError(f"Graph directory not found: {graph_dir}")
    if not refined_dir.is_dir():
        raise FileNotFoundError(f"Refined directory not found: {refined_dir}")
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    if not test_set_csv.exists():
        raise FileNotFoundError(f"Fixed-test CSV not found: {test_set_csv}")

    out_dir.mkdir(parents=True, exist_ok=True)

    desired_grid = np.arange(args.wavenum_min, args.wavenum_max + 1e-9, args.wavenum_step, dtype=float)
    if desired_grid.size == 0:
        raise ValueError("Desired grid is empty.")

    test_ids_raw, phase_map = _load_test_ids(test_set_csv)
    test_ids_set = set(test_ids_raw)

    graph_ids = {int(p.stem) for p in graph_dir.glob("*.pt") if p.stem.isdigit()}
    refined_ids = {int(p.stem) for p in refined_dir.glob("*.json") if p.stem.isdigit()}
    available_ids = sorted(graph_ids.intersection(refined_ids))
    if not available_ids:
        raise RuntimeError("No IDs have both 3D graph and refined spectrum.")

    missing_fixed = sorted(test_ids_set.difference(available_ids))
    if missing_fixed:
        preview = ", ".join(str(x) for x in missing_fixed[:10])
        raise ValueError(f"Fixed-test IDs missing from available pool: {preview}")

    available_ids_set = set(available_ids)
    ordered_ids, id_to_prefix = _load_metadata_order_and_prefixes(
        metadata_csv=metadata_csv,
        available_ids=available_ids_set,
    )

    samples: dict[int, PreparedSample] = {}
    max_nodes = 0
    for mol_id in available_ids:
        conformer_z, conformer_positions = _load_graph_conformers(graph_dir / f"{mol_id}.pt")
        ir = _load_ir(refined_dir / f"{mol_id}.json", desired_grid=desired_grid)
        samples[mol_id] = PreparedSample(conformer_z=conformer_z, conformer_positions=conformer_positions, ir=ir)
        for z in conformer_z:
            if z.shape[0] > max_nodes:
                max_nodes = int(z.shape[0])

    train_pool_ordered = [mol_id for mol_id in ordered_ids if mol_id not in test_ids_set]
    train_ids, val_ids = _split_train_val(
        train_pool_ordered,
        id_to_prefix=id_to_prefix,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    test_ids = sorted(test_ids_set)

    all_species = _species_of(available_ids, samples)
    train_species = _species_of(train_ids, samples)
    val_species = _species_of(val_ids, samples)
    test_species = _species_of(test_ids, samples)

    if train_species != all_species:
        raise ValueError("Train split species set does not match global species set.")
    if val_species != all_species:
        raise ValueError("Validation split species set does not match global species set.")
    if test_species != all_species:
        raise ValueError("Test split species set does not match global species set.")

    ir_len = int(desired_grid.shape[0])
    train_payload = _build_split_payload(
        train_ids,
        samples,
        max_nodes=max_nodes,
        ir_len=ir_len,
        include_all_conformers=True,
    )
    val_payload = _build_split_payload(
        val_ids,
        samples,
        max_nodes=max_nodes,
        ir_len=ir_len,
        include_all_conformers=False,
    )
    test_payload = _build_split_payload(
        test_ids,
        samples,
        max_nodes=max_nodes,
        ir_len=ir_len,
        include_all_conformers=False,
    )

    train_path = out_dir / "raw_train.pickle"
    val_path = out_dir / "raw_val.pickle"
    test_path = out_dir / "raw_test.pickle"

    _write_pickle(train_path, train_payload, overwrite=args.overwrite)
    _write_pickle(val_path, val_payload, overwrite=args.overwrite)
    _write_pickle(test_path, test_payload, overwrite=args.overwrite)

    train_ids_path = out_dir / "train_ids.json"
    val_ids_path = out_dir / "val_ids.json"
    test_ids_path = out_dir / "test_ids.json"
    phase_map_path = out_dir / "fixed_test_phase_map.json"

    for path, payload in (
        (train_ids_path, train_ids),
        (val_ids_path, val_ids),
        (test_ids_path, test_ids),
        (phase_map_path, {str(k): v for k, v in phase_map.items()}),
    ):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {path}")
        with path.open("w") as handle:
            json.dump(payload, handle, indent=2)

    manifest = {
        "graph_dir": str(graph_dir),
        "refined_dir": str(refined_dir),
        "metadata_csv": str(metadata_csv),
        "metadata_mtime": float(metadata_csv.stat().st_mtime),
        "test_set_csv": str(test_set_csv),
        "seed": int(args.seed),
        "val_fraction": float(args.val_fraction),
        "split_strategy": "fixed_test_inchikey_prefix_grouped",
        "wavenumber_min": int(args.wavenum_min),
        "wavenumber_max": int(args.wavenum_max),
        "wavenumber_step": int(args.wavenum_step),
        "ir_length": ir_len,
        "max_nodes": max_nodes,
        "species": all_species,
        "available_ids": len(available_ids),
        "split_sizes": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "train_ids_json": str(train_ids_path),
        "val_ids_json": str(val_ids_path),
        "test_ids_json": str(test_ids_path),
        "fixed_test_phase_map_json": str(phase_map_path),
        "raw_train_pickle": str(train_path),
        "raw_val_pickle": str(val_path),
        "raw_test_pickle": str(test_path),
    }

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {manifest_path}")
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)

    print("Prepared Kanakala fixed-test splits")
    print(f"  out_dir: {out_dir}")
    print(f"  available_ids: {len(available_ids)}")
    print(f"  split sizes: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")
    print(f"  max_nodes: {max_nodes}")
    print(f"  species ({len(all_species)}): {all_species}")


if __name__ == "__main__":
    main()
