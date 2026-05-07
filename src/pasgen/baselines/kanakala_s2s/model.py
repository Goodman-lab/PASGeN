"""Clip-only dual encoder baseline using vendorized Spectra2Structure components."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vendor.egnn import EGNN
from .vendor.qm9_utils import get_adj_matrix, preprocess_input
from .vendor.vit import ViT


@dataclass(frozen=True)
class ModelConfig:
    charge_power: int
    charge_scale: float
    in_node_nf: int
    in_edge_nf: int
    latent_dim: int
    mol_hidden_nf: int
    mol_n_layers: int
    mol_coords_weight: float
    mol_attention: bool
    mol_node_attr: bool
    spec_patch_size: int
    spec_num_layers: int
    spec_h_dim: int
    spec_num_heads: int
    spec_d_ff: int
    spec_max_time_steps: int
    spec_use_clf_token: bool
    spec_dropout: float
    spec_dropout_emb: float
    temperature_init: float


class ClipDualEncoder(nn.Module):
    """Molecule (EGNN) + spectrum (ViT) contrastive model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.molecule_encoder = EGNN(
            in_node_nf=config.in_node_nf,
            in_edge_nf=config.in_edge_nf,
            hidden_nf=config.mol_hidden_nf,
            n_layers=config.mol_n_layers,
            coords_weight=config.mol_coords_weight,
            attention=config.mol_attention,
            node_attr=config.mol_node_attr,
            output_size=config.latent_dim,
        )

        self.spectra_encoder = ViT(
            patch_size=config.spec_patch_size,
            num_layers=config.spec_num_layers,
            h_dim=config.spec_h_dim,
            num_heads=config.spec_num_heads,
            output_size=config.latent_dim,
            d_ff=config.spec_d_ff,
            max_time_steps=config.spec_max_time_steps,
            use_clf_token=config.spec_use_clf_token,
            dropout=config.spec_dropout,
            dropout_emb=config.spec_dropout_emb,
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * config.temperature_init)

    def forward_mol(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        device = batch["positions"].device
        batch_size, n_nodes, _ = batch["positions"].size()
        atom_positions = batch["positions"].reshape(batch_size * n_nodes, -1).to(dtype=torch.float32)
        atom_mask = batch["atom_mask"].reshape(batch_size * n_nodes, -1).to(dtype=torch.float32)
        edge_mask = batch["edge_mask"].to(dtype=torch.float32)
        one_hot = batch["one_hot"].to(dtype=torch.float32)
        charges = batch["charges"].to(dtype=torch.float32)

        nodes = preprocess_input(
            one_hot=one_hot,
            charges=charges,
            charge_power=self.config.charge_power,
            charge_scale=self.config.charge_scale,
            device=device,
        )
        nodes = nodes.reshape(batch_size * n_nodes, -1)

        edges = get_adj_matrix(n_nodes=n_nodes, batch_size=batch_size, device=device)

        mol_features = self.molecule_encoder(
            h0=nodes,
            x=atom_positions,
            edges=edges,
            edge_attr=None,
            node_mask=atom_mask,
            edge_mask=edge_mask,
            n_nodes=n_nodes,
        )
        mol_features = F.normalize(mol_features, p=2, dim=1)
        return mol_features

    def forward_spec(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        spectra = batch["IR"].to(dtype=torch.float32)
        spectra = spectra.unsqueeze(1).unsqueeze(1)
        spectra_features = self.spectra_encoder(spectra)
        spectra_features = F.normalize(spectra_features, p=2, dim=1)
        return spectra_features

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mol_latents = self.forward_mol(batch)
        spec_latents = self.forward_spec(batch)
        logit_scale = self.logit_scale.exp()
        return mol_latents, spec_latents, logit_scale


def symmetric_clip_loss(
    mol_latents: torch.Tensor,
    spec_latents: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric CLIP-style contrastive loss."""
    logits = logit_scale * (mol_latents @ spec_latents.t())
    targets = torch.arange(logits.size(0), device=logits.device, dtype=torch.long)
    loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2.0
    return loss
