"""Vendorized from devalab/Spectra2Structure qm9/models.py (minimal subset)."""

from __future__ import annotations

import torch
from torch import nn

from .gcl import E_GCL, unsorted_segment_sum


class E_GCL_mask(E_GCL):
    """Masked EGNN layer variant used by the original Spectra2Structure model."""

    def __init__(
        self,
        input_nf: int,
        output_nf: int,
        hidden_nf: int,
        edges_in_d: int = 0,
        nodes_attr_dim: int = 0,
        act_fn: nn.Module = nn.ReLU(),
        recurrent: bool = True,
        coords_weight: float = 1.0,
        attention: bool = False,
    ) -> None:
        super().__init__(
            input_nf,
            output_nf,
            hidden_nf,
            edges_in_d=edges_in_d,
            nodes_att_dim=nodes_attr_dim,
            act_fn=act_fn,
            recurrent=recurrent,
            coords_weight=coords_weight,
            attention=attention,
        )

    def coord_model(
        self,
        coord: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        coord_diff: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        row, _ = edge_index
        trans = coord_diff * self.coord_mlp(edge_feat) * edge_mask
        agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0))
        coord = coord + agg * self.coords_weight
        return coord

    def forward(
        self,
        h: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        coord: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        node_attr: torch.Tensor | None = None,
        n_nodes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)

        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)
        edge_feat = edge_feat * edge_mask

        h, _ = self.node_model(h, edge_index, edge_feat, node_attr)

        return h, coord, edge_attr


class EGNN(nn.Module):
    """Spectra2Structure EGNN molecule encoder."""

    def __init__(
        self,
        in_node_nf: int,
        in_edge_nf: int,
        hidden_nf: int,
        act_fn: nn.Module = nn.SiLU(),
        n_layers: int = 4,
        coords_weight: float = 1.0,
        attention: bool = False,
        node_attr: bool = True,
        output_size: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers
        self.output_size = output_size

        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        self.embedding_out = nn.Linear(hidden_nf, in_node_nf)

        self.node_attr = node_attr
        n_node_attr = in_node_nf if node_attr else 0
        for i in range(n_layers):
            self.add_module(
                f"gcl_{i}",
                E_GCL_mask(
                    self.hidden_nf,
                    self.hidden_nf,
                    self.hidden_nf,
                    edges_in_d=in_edge_nf,
                    nodes_attr_dim=n_node_attr,
                    act_fn=act_fn,
                    recurrent=True,
                    coords_weight=coords_weight,
                    attention=attention,
                ),
            )

        self.node_dec = nn.Sequential(
            nn.Linear(self.hidden_nf, self.hidden_nf),
            act_fn,
            nn.Linear(self.hidden_nf, self.hidden_nf),
        )

        self.graph_dec = nn.Sequential(
            nn.Linear(self.hidden_nf, self.hidden_nf),
            act_fn,
            nn.Linear(self.hidden_nf, self.output_size),
        )

    def forward(
        self,
        h0: torch.Tensor,
        x: torch.Tensor,
        edges: tuple[torch.Tensor, torch.Tensor],
        edge_attr: torch.Tensor | None,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        n_nodes: int,
    ) -> torch.Tensor:
        h = self.embedding(h0)
        for i in range(self.n_layers):
            layer = self._modules[f"gcl_{i}"]
            if self.node_attr:
                h, _, _ = layer(h, edges, x, node_mask, edge_mask, edge_attr=edge_attr, node_attr=h0, n_nodes=n_nodes)
            else:
                h, _, _ = layer(h, edges, x, node_mask, edge_mask, edge_attr=edge_attr, node_attr=None, n_nodes=n_nodes)

        h = self.node_dec(h)
        h = h * node_mask
        h = h.view(-1, n_nodes, self.hidden_nf)
        h = torch.sum(h, dim=1)
        pred = self.graph_dec(h)
        return pred
