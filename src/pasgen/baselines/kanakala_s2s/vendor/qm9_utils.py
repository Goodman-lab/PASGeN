"""Vendorized from devalab/Spectra2Structure qm9/utils.py (minimal subset)."""

from __future__ import annotations

import torch


_edges_cache: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}


def get_adj_matrix(n_nodes: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dense complete-graph edge indices for batched molecules."""
    if n_nodes in _edges_cache and batch_size in _edges_cache[n_nodes]:
        rows, cols = _edges_cache[n_nodes][batch_size]
        return rows.to(device), cols.to(device)

    rows = []
    cols = []
    for batch_idx in range(batch_size):
        base = batch_idx * n_nodes
        for i in range(n_nodes):
            for j in range(n_nodes):
                rows.append(i + base)
                cols.append(j + base)
    row_t = torch.LongTensor(rows)
    col_t = torch.LongTensor(cols)
    _edges_cache.setdefault(n_nodes, {})[batch_size] = (row_t, col_t)
    return row_t.to(device), col_t.to(device)


def preprocess_input(
    one_hot: torch.Tensor,
    charges: torch.Tensor,
    charge_power: int,
    charge_scale: float,
    device: torch.device,
) -> torch.Tensor:
    """Build scalar node features exactly as in the original code."""
    charge_tensor = (charges.unsqueeze(-1) / charge_scale).pow(
        torch.arange(charge_power + 1.0, device=device, dtype=torch.float32)
    )
    charge_tensor = charge_tensor.view(charges.shape + (1, charge_power + 1))
    atom_scalars = (one_hot.unsqueeze(-1) * charge_tensor).view(charges.shape[:2] + (-1,))
    return atom_scalars
