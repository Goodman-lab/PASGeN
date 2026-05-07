"""Shared data/config utilities for the Kanakala clip-only baseline."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from pasgen.paths import repo_root


REPO_ROOT = Path(repo_root()).resolve()


@dataclass(frozen=True)
class SplitPaths:
    train_pickle: Path
    val_pickle: Path
    test_pickle: Path
    manifest_json: Path


class RawSplitDataset(Dataset):
    """Tensor-backed dataset for raw_*.pickle files."""

    def __init__(self, payload: dict[str, Any], *, sample_random_conformer: bool) -> None:
        required = ("index", "charges", "positions", "IR", "num_atoms")
        for key in required:
            if key not in payload:
                raise KeyError(f"Missing required key '{key}' in split payload.")
        n = int(payload["index"].shape[0])
        for key in required:
            if int(payload[key].shape[0]) != n:
                raise ValueError(f"Key '{key}' has inconsistent first dimension.")

        positions_conformers = payload.get("positions_conformers")
        charges_conformers = payload.get("charges_conformers")
        if (positions_conformers is None) != (charges_conformers is None):
            raise ValueError("charges_conformers and positions_conformers must both be present or both be absent.")
        if positions_conformers is not None:
            if not isinstance(positions_conformers, list):
                raise TypeError("positions_conformers must be a list when present.")
            if not isinstance(charges_conformers, list):
                raise TypeError("charges_conformers must be a list when present.")
            if len(positions_conformers) != n or len(charges_conformers) != n:
                raise ValueError("Conformer list lengths must match split length.")
            for idx, (conf_pos, conf_z) in enumerate(zip(positions_conformers, charges_conformers)):
                if not torch.is_tensor(conf_pos):
                    raise TypeError(f"positions_conformers[{idx}] must be a torch.Tensor.")
                if not torch.is_tensor(conf_z):
                    raise TypeError(f"charges_conformers[{idx}] must be a torch.Tensor.")
                if conf_pos.ndim != 3:
                    raise ValueError(f"positions_conformers[{idx}] must have shape [n_conf, n_nodes, 3].")
                if conf_pos.shape[2] != 3:
                    raise ValueError(f"positions_conformers[{idx}] last dimension must be 3.")
                if conf_z.ndim != 2:
                    raise ValueError(f"charges_conformers[{idx}] must have shape [n_conf, n_nodes].")
                if conf_pos.shape[0] != conf_z.shape[0]:
                    raise ValueError(f"Conformer count mismatch at index {idx}.")
                if conf_pos.shape[1] != conf_z.shape[1]:
                    raise ValueError(f"Node-count mismatch at index {idx}.")
                if conf_pos.shape[0] < 1:
                    raise ValueError(f"Conformer bank at index {idx} must contain at least one conformer.")
        self.positions_conformers = positions_conformers
        self.charges_conformers = charges_conformers

        self.payload = {
            k: v
            for k, v in payload.items()
            if k not in ("positions_conformers", "charges_conformers")
        }
        self.n = n
        self.sample_random_conformer = sample_random_conformer

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        out = {k: v[idx] for k, v in self.payload.items()}
        if self.positions_conformers is not None:
            conformers = self.positions_conformers[idx]
            conformer_charges = self.charges_conformers[idx]
            if self.sample_random_conformer and int(conformers.shape[0]) > 1:
                conf_idx = int(torch.randint(low=0, high=int(conformers.shape[0]), size=(1,)).item())
            else:
                conf_idx = 0
            out["positions"] = conformers[conf_idx]
            out["charges"] = conformer_charges[conf_idx]
        return out


def _batch_stack(props: list[torch.Tensor]) -> torch.Tensor:
    if not torch.is_tensor(props[0]):
        return torch.tensor(props)
    if props[0].dim() == 0:
        return torch.stack(props)
    return torch.nn.utils.rnn.pad_sequence(props, batch_first=True, padding_value=0)


def collate_with_species(batch: list[dict[str, torch.Tensor]], species_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {prop: _batch_stack([row[prop] for row in batch]) for prop in batch[0].keys()}

    charges = out["charges"].to(torch.long)
    one_hot = charges.unsqueeze(-1) == species_tensor.to(charges.device).view(1, 1, -1)
    atom_mask = charges > 0

    batch_size, n_nodes = atom_mask.size()
    edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
    diag_mask = ~torch.eye(n_nodes, dtype=torch.bool).unsqueeze(0)
    edge_mask = edge_mask * diag_mask

    out["charges"] = charges
    out["one_hot"] = one_hot.to(torch.float32)
    out["atom_mask"] = atom_mask.to(torch.float32)
    out["edge_mask"] = edge_mask.reshape(batch_size * n_nodes * n_nodes, 1).to(torch.float32)

    return out


def resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = resolve_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Config must parse to a mapping.")
    return cfg


def split_paths_from_config(cfg: dict[str, Any]) -> SplitPaths:
    data = cfg.get("data")
    if not isinstance(data, dict):
        raise KeyError("Missing 'data' section in config.")
    try:
        train_p = resolve_path(data["train_pickle"])
        val_p = resolve_path(data["val_pickle"])
        test_p = resolve_path(data["test_pickle"])
        manifest_p = resolve_path(data["manifest_json"])
    except KeyError as exc:
        raise KeyError(f"Missing data path in config: {exc}") from exc

    for p in (train_p, val_p, test_p, manifest_p):
        if not p.exists():
            raise FileNotFoundError(f"Required file does not exist: {p}")
    return SplitPaths(train_p, val_p, test_p, manifest_p)


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object.")
    return manifest


def load_split_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Split pickle must contain dict, got {type(payload)}")
    casted: dict[str, Any] = {}
    for k, v in payload.items():
        if k in ("positions_conformers", "charges_conformers"):
            if not isinstance(v, list):
                raise TypeError(f"{k} must be a list in split payload.")
            converted = []
            for conf in v:
                if torch.is_tensor(conf):
                    converted.append(conf)
                else:
                    converted.append(torch.as_tensor(conf))
            casted[k] = converted
            continue
        if torch.is_tensor(v):
            casted[k] = v
        else:
            casted[k] = torch.as_tensor(v)
    return casted


def make_dataloader(
    split_payload: dict[str, Any],
    *,
    species: list[int],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    sample_random_conformer: bool,
) -> DataLoader:
    species_tensor = torch.tensor(species, dtype=torch.long)
    dataset = RawSplitDataset(split_payload, sample_random_conformer=sample_random_conformer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_with_species(batch, species_tensor),
        pin_memory=True,
    )


def ensure_device(config_device: str) -> torch.device:
    device = torch.device(config_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requested CUDA but torch.cuda.is_available() is False.")
    return device


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
