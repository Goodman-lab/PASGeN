from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from rdkit import Chem

from pasgen.paths import repo_root
from pasgen.util.chem import load_elem_attrs
from pasgen.util.data import load_dataset


_STATE_LABELS = {0: "SOLID", 1: "LIQUID", 2: "GAS"}


@dataclass(frozen=True)
class PasgenRecord:
    dataset_index: int
    id_num: int
    smiles: str
    inchikey_prefix: str
    state_index: int
    wavenumbers: np.ndarray
    spectrum: np.ndarray
    mask: np.ndarray


def resolve_default_paths() -> tuple[Path, Path, Path]:
    root = Path(os.getenv("PASGEN_DIR", repo_root())).resolve()
    metadata = root / "data" / "ir" / "nist" / "refined" / "metadata.csv"
    spectra = root / "data" / "ir" / "nist" / "refined"
    return root, metadata, spectra


def state_label(state_index: int) -> str:
    label = _STATE_LABELS.get(int(state_index))
    if label is None:
        raise ValueError(f"Unsupported state index: {state_index}")
    return label


def _inchi_to_smiles(inchi: str) -> str:
    # Some NIST InChI strings in the retained PASGeN rows violate strict RDKit
    # valence sanitization but are still usable for deterministic string
    # conversion and split bookkeeping.
    mol = Chem.MolFromInchi(inchi, sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"Could not parse InChI: {inchi}")
    smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    if not smiles:
        raise ValueError(f"InChI produced an empty SMILES: {inchi}")
    return smiles


def load_pasgen_records(
    *,
    metadata_path: Path,
    spectra_dir: Path,
    wavenum_min: int,
    wavenum_max: int,
    geometry_tag: str,
    total_limit: int | None,
) -> list[PasgenRecord]:
    elem_attrs = load_elem_attrs("assets/embeddings/matscholar-embedding.json")
    dataset = load_dataset(
        path_metadata=str(metadata_path),
        path_ir_spect=str(spectra_dir),
        idx_inchi=3,
        idx_ir_id=0,
        idx_cas=1,
        idx_inchikey=4,
        idx_smiles=5,
        elem_attrs=elem_attrs,
        # Baseline runners only need spectrum/metadata rows, but load_dataset
        # validates graph artifact presence; use the standard fused cache layout.
        dimension="fused",
        geom_dir=None,
        all_conformers=False,
        consensus=False,
        augment=False,
        wavenum_min=wavenum_min,
        wavenum_max=wavenum_max,
        chemprop=False,
        total_limit=total_limit,
        bohr=False,
        first_conf_only=True,
        consistency=False,
        geometry_tag=geometry_tag,
    )

    if len(dataset.data) == 0:
        raise ValueError("PASGeN dataset is empty after loading.")

    records: list[PasgenRecord] = []
    for idx, item in enumerate(dataset.data):
        smiles = _inchi_to_smiles(item.inchi)
        state_idx = int(torch.argmax(item.state_encoding).item())
        record = PasgenRecord(
            dataset_index=idx,
            id_num=int(item.data_id),
            smiles=smiles,
            inchikey_prefix=str(item.inchikey)[:14],
            state_index=state_idx,
            wavenumbers=np.asarray(item.wavenumbers, dtype=np.float32),
            spectrum=np.asarray(item.transmittances_masked.cpu().numpy(), dtype=np.float32),
            mask=np.asarray(item.mask.cpu().numpy(), dtype=np.float32),
        )
        records.append(record)

    return records


def _validate_fold_indices(records: list[PasgenRecord], fold: dict[str, list[int]], *, fold_idx: int) -> None:
    n = len(records)
    train = np.asarray(fold["train"], dtype=int)
    val = np.asarray(fold["validation"], dtype=int)
    test = np.asarray(fold["test"], dtype=int)

    if np.any(train < 0) or np.any(train >= n):
        raise ValueError(f"Fold {fold_idx}: train index out of bounds.")
    if np.any(val < 0) or np.any(val >= n):
        raise ValueError(f"Fold {fold_idx}: validation index out of bounds.")
    if np.any(test < 0) or np.any(test >= n):
        raise ValueError(f"Fold {fold_idx}: test index out of bounds.")

    train_set = set(train.tolist())
    val_set = set(val.tolist())
    test_set = set(test.tolist())

    if train_set & val_set:
        raise ValueError(f"Fold {fold_idx}: train/validation overlap detected.")
    if train_set & test_set:
        raise ValueError(f"Fold {fold_idx}: train/test overlap detected.")
    if val_set & test_set:
        raise ValueError(f"Fold {fold_idx}: validation/test overlap detected.")

    # leakage check: InChIKey prefix must not cross split boundaries
    prefix_to_partition: dict[str, str] = {}
    for name, idxs in (("train", train), ("validation", val), ("test", test)):
        for i in idxs.tolist():
            prefix = records[i].inchikey_prefix
            existing = prefix_to_partition.get(prefix)
            if existing is None:
                prefix_to_partition[prefix] = name
            elif existing != name:
                raise ValueError(
                    f"Fold {fold_idx}: InChIKey prefix leakage detected for prefix '{prefix}' "
                    f"across {existing} and {name}."
                )


def build_grouped_folds(
    records: list[PasgenRecord],
    *,
    num_folds: int,
    seed: int,
) -> list[dict[str, list[int]]]:
    if num_folds < 1:
        raise ValueError("num_folds must be >= 1")

    prefix_to_indices: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        prefix_to_indices.setdefault(rec.inchikey_prefix, []).append(idx)

    prefixes = np.array(list(prefix_to_indices.keys()), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(prefixes)

    folds: list[dict[str, list[int]]] = []
    if num_folds == 1:
        total = len(records)
        train_cut = int(0.8 * total)
        val_cut = int(0.9 * total)

        train_idxs: list[int] = []
        val_idxs: list[int] = []
        test_idxs: list[int] = []
        cumulative = 0
        for prefix in prefixes.tolist():
            idxs = prefix_to_indices[str(prefix)]
            if cumulative < train_cut:
                train_idxs.extend(idxs)
            elif cumulative < val_cut:
                val_idxs.extend(idxs)
            else:
                test_idxs.extend(idxs)
            cumulative += len(idxs)

        fold = {
            "train": sorted(train_idxs),
            "validation": sorted(val_idxs),
            "test": sorted(test_idxs),
        }
        _validate_fold_indices(records, fold, fold_idx=1)
        return [fold]

    fold_prefixes: list[list[str]] = [[] for _ in range(num_folds)]
    for i, prefix in enumerate(prefixes.tolist()):
        fold_prefixes[i % num_folds].append(str(prefix))

    fold_indices: list[np.ndarray] = []
    for fp in fold_prefixes:
        idxs: list[int] = []
        for prefix in fp:
            idxs.extend(prefix_to_indices[prefix])
        fold_indices.append(np.asarray(sorted(idxs), dtype=int))

    for k in range(num_folds):
        test_idx = fold_indices[k]
        rem = [fold_indices[i] for i in range(num_folds) if i != k]
        remaining = np.concatenate(rem) if rem else np.asarray([], dtype=int)

        n_val = len(remaining) // 10
        val_idx = remaining[:n_val]
        train_idx = remaining[n_val:]

        fold = {
            "train": sorted(train_idx.tolist()),
            "validation": sorted(val_idx.tolist()),
            "test": sorted(test_idx.tolist()),
        }
        _validate_fold_indices(records, fold, fold_idx=k + 1)
        folds.append(fold)

    return folds


def save_folds_to_dir(
    records: list[PasgenRecord],
    folds: Iterable[dict[str, list[int]]],
    *,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def _entry(i: int) -> dict[str, object]:
        rec = records[i]
        return {
            "id_number": rec.id_num,
            "smiles": rec.smiles,
            "inchikey_prefix": rec.inchikey_prefix,
            "state": state_label(rec.state_index),
        }

    for fold_idx, fold in enumerate(folds, start=1):
        payload = {
            "train": [_entry(i) for i in fold["train"]],
            "validation": [_entry(i) for i in fold["validation"]],
            "test": [_entry(i) for i in fold["test"]],
        }
        out_path = output_dir / f"fold_{fold_idx}_smiles.json"
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)


def load_folds_from_dir(
    records: list[PasgenRecord],
    *,
    split_dir: Path,
    expected_folds: int,
) -> list[dict[str, list[int]]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Fold split directory does not exist: {split_dir}")

    id_to_index: dict[int, int] = {}
    for idx, rec in enumerate(records):
        if rec.id_num in id_to_index:
            raise ValueError(f"Duplicate data ID in records: {rec.id_num}")
        id_to_index[rec.id_num] = idx

    folds: list[dict[str, list[int]]] = []
    for fold_idx in range(1, expected_folds + 1):
        path = split_dir / f"fold_{fold_idx}_smiles.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
        with path.open() as f:
            payload = json.load(f)

        fold: dict[str, list[int]] = {}
        for section in ("train", "validation", "test"):
            entries = payload.get(section)
            if not isinstance(entries, list):
                raise ValueError(f"{path}: section '{section}' is missing or not a list")
            indices: list[int] = []
            for entry in entries:
                if not isinstance(entry, dict) or "id_number" not in entry:
                    raise ValueError(f"{path}: malformed entry in section '{section}'")
                try:
                    rec_id = int(entry["id_number"])
                except Exception as exc:
                    raise ValueError(f"{path}: invalid id_number value '{entry.get('id_number')}'") from exc
                idx = id_to_index.get(rec_id)
                if idx is None:
                    raise ValueError(f"{path}: id_number {rec_id} not found in loaded dataset")
                indices.append(idx)
            fold[section] = sorted(indices)

        _validate_fold_indices(records, fold, fold_idx=fold_idx)
        folds.append(fold)

    return folds


def load_split_smiles_by_id(
    *,
    split_dir: Path,
    expected_folds: int,
) -> dict[int, str]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Fold split directory does not exist: {split_dir}")

    id_to_smiles: dict[int, str] = {}
    for fold_idx in range(1, expected_folds + 1):
        path = split_dir / f"fold_{fold_idx}_smiles.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
        with path.open() as f:
            payload = json.load(f)

        for section in ("train", "validation", "test"):
            entries = payload.get(section)
            if entries is None:
                raise KeyError(f"Split file {path} missing '{section}' section.")
            for entry in entries:
                if "id_number" not in entry or "smiles" not in entry:
                    raise KeyError(f"Split entry in {path} missing id_number/smiles fields.")
                rec_id = int(entry["id_number"])
                smiles = str(entry["smiles"])
                if Chem.MolFromSmiles(smiles) is None:
                    raise ValueError(f"Invalid SMILES in split file {path} for id {rec_id}: {smiles}")
                prev = id_to_smiles.get(rec_id)
                if prev is None:
                    id_to_smiles[rec_id] = smiles
                elif prev != smiles:
                    raise ValueError(
                        f"Conflicting SMILES for id {rec_id} across split files: {prev!r} vs {smiles!r}"
                    )

    return id_to_smiles
