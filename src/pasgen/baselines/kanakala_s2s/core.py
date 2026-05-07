"""Core model/runtime helpers for the Kanakala clip-only baseline."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
from torch import nn

from .model import ClipDualEncoder, ModelConfig


def _require_dict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"Missing mapping section '{key}' in config.")
    return value


def build_model_config(cfg: dict[str, Any], manifest: dict[str, Any]) -> ModelConfig:
    data_cfg = _require_dict(cfg, "data")
    model_cfg = _require_dict(cfg, "model")
    mol_cfg = _require_dict(model_cfg, "molecule_encoder")
    spec_cfg = _require_dict(model_cfg, "spectra_encoder")
    train_cfg = _require_dict(cfg, "train")

    species = manifest.get("species")
    if not isinstance(species, list) or not species:
        raise ValueError("Manifest missing non-empty 'species' list.")

    charge_power = int(data_cfg["charge_power"])
    expected_in_node_nf = len(species) * (charge_power + 1)
    configured_in_node_nf = int(mol_cfg["in_node_nf"])
    if configured_in_node_nf != expected_in_node_nf:
        raise ValueError(
            f"Configured in_node_nf={configured_in_node_nf} does not match expected {expected_in_node_nf} "
            f"(species={len(species)}, charge_power={charge_power})."
        )

    return ModelConfig(
        charge_power=charge_power,
        charge_scale=float(data_cfg["charge_scale"]),
        in_node_nf=configured_in_node_nf,
        in_edge_nf=int(mol_cfg.get("in_edge_nf", 0)),
        latent_dim=int(model_cfg["latent_dim"]),
        mol_hidden_nf=int(mol_cfg["hidden_nf"]),
        mol_n_layers=int(mol_cfg["n_layers"]),
        mol_coords_weight=float(mol_cfg["coords_weight"]),
        mol_attention=bool(mol_cfg["attention"]),
        mol_node_attr=bool(mol_cfg["node_attr"]),
        spec_patch_size=int(spec_cfg["patch_size"]),
        spec_num_layers=int(spec_cfg["num_layers"]),
        spec_h_dim=int(spec_cfg["h_dim"]),
        spec_num_heads=int(spec_cfg["num_heads"]),
        spec_d_ff=int(spec_cfg["d_ff"]),
        spec_max_time_steps=int(spec_cfg["max_time_steps"]),
        spec_use_clf_token=bool(spec_cfg["use_clf_token"]),
        spec_dropout=float(spec_cfg["dropout"]),
        spec_dropout_emb=float(spec_cfg["dropout_emb"]),
        temperature_init=float(train_cfg["temperature_init"]),
    )


def build_model(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    model_cfg = build_model_config(cfg, manifest)

    ir_length = int(manifest["ir_length"])
    n_patches = ir_length // model_cfg.spec_patch_size
    if model_cfg.spec_use_clf_token:
        n_patches += 1
    if model_cfg.spec_max_time_steps < n_patches:
        raise ValueError(
            f"spectra_encoder.max_time_steps ({model_cfg.spec_max_time_steps}) is too small for "
            f"IR length {ir_length} with patch size {model_cfg.spec_patch_size} (need >= {n_patches})."
        )

    model = ClipDualEncoder(model_cfg)
    model.to(device)

    train_cfg = _require_dict(cfg, "train")
    use_dp = bool(train_cfg.get("use_data_parallel", True))
    if use_dp and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    return model


def unwrap_model(model: nn.Module) -> ClipDualEncoder:
    if isinstance(model, nn.DataParallel):
        return model.module
    return model  # type: ignore[return-value]


def checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    cfg: dict[str, Any],
    manifest_path: str,
) -> dict[str, Any]:
    return {
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "config": cfg,
        "manifest_path": manifest_path,
    }


def load_checkpoint_into_model(
    *,
    model: nn.Module,
    checkpoint_path: str,
    map_location: torch.device,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint payload at {checkpoint_path} is not a dict.")
    state = payload.get("model_state")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint payload at {checkpoint_path} missing 'model_state'.")
    unwrap_model(model).load_state_dict(state, strict=True)
    return payload


def encode_split(
    *,
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    ids = []
    mol_embeds = []
    spec_embeds = []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            mol_latents, spec_latents, _ = model(batch)
            ids.append(batch["index"].detach().cpu().to(torch.long))
            mol_embeds.append(mol_latents.detach().cpu())
            spec_embeds.append(spec_latents.detach().cpu())
    if not ids:
        raise RuntimeError("No batches were produced by the dataloader.")
    return torch.cat(ids, dim=0), torch.cat(mol_embeds, dim=0), torch.cat(spec_embeds, dim=0)
