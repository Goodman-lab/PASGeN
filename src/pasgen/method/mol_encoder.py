from __future__ import annotations

import math
import torch
from torch_scatter import scatter_add
from torch_geometric.utils import scatter
from torch.nn.functional import leaky_relu, normalize
from torch_geometric.nn.conv import NNConv, GATv2Conv, TransformerConv, CGConv
from torch_geometric.nn.glob import global_add_pool
from torch_geometric.nn.models import DimeNetPlusPlus
from copy import deepcopy
from torch_geometric.nn import radius_graph 
from torch_geometric.nn.models.schnet import SchNet as _TGSchnet
from torch.nn import Linear

class MPNN(torch.nn.Module):
    def __init__(self, dim_node_feat, dim_edge_feat, dim_hidden, dim_out, rank=32, message_passing_steps: int = 2):
        super(MPNN, self).__init__()
        self.dim_hidden = dim_hidden
        self.nfc = torch.nn.Linear(dim_node_feat, self.dim_hidden)

        self.efc = torch.nn.Sequential(
            torch.nn.Linear(dim_edge_feat, rank, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(rank, dim_hidden * dim_hidden, bias=False)
        )

        self.conv = NNConv(self.dim_hidden, self.dim_hidden, self.efc, aggr='add')

        self.fc = torch.nn.Linear(self.dim_hidden, dim_out)
        self.fc_atom = torch.nn.Linear(self.dim_hidden, dim_out)
        self.dropout = torch.nn.Dropout(p=0.1)
        if message_passing_steps < 1:
            raise ValueError("message_passing_steps must be >= 1")
        self.message_passing_steps = message_passing_steps

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.dropout(leaky_relu(self.nfc(x)))

        for _ in range(self.message_passing_steps):
            h = self.dropout(leaky_relu(self.conv(h, edge_index, edge_attr)))
        atom_embs = h

        if batch.numel() != atom_embs.size(0):
            
            if not hasattr(self, "_warned_batch_mismatch"):
                self._warned_batch_mismatch = False
            if not self._warned_batch_mismatch:
                try:
                    import warnings
                    warnings.warn(
                        f"MPNN: batch/node size mismatch: batch={batch.numel()} vs nodes={atom_embs.size(0)}. "
                        f"Adjusting locally to proceed.")
                except Exception:
                    pass
                self._warned_batch_mismatch = True

            n_nodes = atom_embs.size(0)
            n_batch = batch.numel()
            if n_batch < n_nodes:
                pad_val = batch[-1].item() if n_batch > 0 else 0
                pad = atom_embs.new_full((n_nodes - n_batch,), pad_val, dtype=batch.dtype).to(batch.device)
                batch = torch.cat([batch, pad], dim=0)
            elif n_batch > n_nodes:
                batch = batch[:n_nodes]

        h = normalize(global_add_pool(atom_embs, batch), p=2, dim=1)

        out = self.fc(h)
        atom_embs = self.fc_atom(atom_embs)

        return out, atom_embs


class GAT(torch.nn.Module):
    def __init__(self, dim_node_feat, dim_edge_feat, dim_hidden, dim_out):
        super(GAT, self).__init__()
        self.dim_hidden = dim_hidden
        self.gc1 = GATv2Conv(in_channels=dim_node_feat, edge_dim=dim_edge_feat, heads=4,
                             concat=False, out_channels=self.dim_hidden)
        self.gc2 = GATv2Conv(in_channels=self.dim_hidden, edge_dim=dim_edge_feat, heads=4,
                             concat=False, out_channels=self.dim_hidden)
        self.fc1 = torch.nn.Linear(self.dim_hidden, self.dim_hidden)
        self.fc2 = torch.nn.Linear(self.dim_hidden, dim_out)
        self.dropout = torch.nn.Dropout(p=0.1)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.dropout(leaky_relu(self.gc1(x, edge_index, edge_attr)))
        atom_embs = self.dropout(leaky_relu(self.gc2(h, edge_index, edge_attr)))
        h = normalize(global_add_pool(atom_embs, batch), p=2, dim=1)
        h = leaky_relu(self.fc1(h))
        out = self.fc2(h)

        return out, atom_embs


class UniMP(torch.nn.Module):
    def __init__(self, dim_node_feat, dim_edge_feat, dim_hidden, dim_out):
        super(UniMP, self).__init__()
        self.dim_hidden = dim_hidden
        self.gc1 = TransformerConv(dim_node_feat, self.dim_hidden, edge_dim=dim_edge_feat)
        self.gc2 = TransformerConv(self.dim_hidden, self.dim_hidden, edge_dim=dim_edge_feat)
        self.fc1 = torch.nn.Linear(self.dim_hidden, self.dim_hidden)
        self.fc2 = torch.nn.Linear(self.dim_hidden, dim_out)

    def forward(self, x, edge_index, edge_attr, batch):
        h = leaky_relu(self.gc1(x, edge_index, edge_attr))
        atom_embs = leaky_relu(self.gc2(h, edge_index, edge_attr))
        h = normalize(global_add_pool(atom_embs, batch), p=2, dim=1)
        h = leaky_relu(self.fc1(h))
        out = self.fc2(h)

        return out, atom_embs


class CGCNN(torch.nn.Module):
    def __init__(self, dim_node_feat, dim_edge_feat, dim_hidden, dim_out):
        super(CGCNN, self).__init__()
        self.dim_hidden = dim_hidden
        self.fc_node = torch.nn.Linear(dim_node_feat, self.dim_hidden)
        self.gc1 = CGConv(self.dim_hidden, dim=dim_edge_feat)
        self.gc2 = CGConv(self.dim_hidden, dim=dim_edge_feat)
        self.fc1 = torch.nn.Linear(self.dim_hidden, self.dim_hidden)
        self.fc2 = torch.nn.Linear(self.dim_hidden, dim_out)

    def forward(self, x, edge_index, edge_attr, batch):
        h = leaky_relu(self.fc_node(x))
        h = leaky_relu(self.gc1(h, edge_index, edge_attr))
        atom_embs = leaky_relu(self.gc2(h, edge_index, edge_attr))
        h = normalize(global_add_pool(atom_embs, batch), p=2, dim=1)
        h = leaky_relu(self.fc1(h))
        out = self.fc2(h)

        return out, atom_embs


class DirectedMPNN(torch.nn.Module):
    def __init__(self, dim_node_feat, dim_edge_feat, dim_hidden, dim_out):
        super(DirectedMPNN, self).__init__()
        self.dim_hidden = dim_hidden
        self.fc_init = torch.nn.Linear(dim_edge_feat, dim_hidden)

        self.fc_hidden1 = torch.nn.Linear(dim_hidden, dim_hidden)
        self.fc_hidden2 = torch.nn.Linear(dim_hidden, dim_hidden)
        self.fc_hidden3 = torch.nn.Linear(dim_hidden, dim_hidden)

        self.fc_mol = torch.nn.Linear(dim_hidden, dim_hidden)
        self.fc_out = torch.nn.Linear(dim_hidden, dim_out)

    def forward(self, x, concat_feats, srt_concat_batch, end_concat_batch, num_concat_feats, batch):
        concat_feats = concat_feats
        _srt_concat_batch = deepcopy(srt_concat_batch)
        _end_concat_batch = deepcopy(end_concat_batch)

        h_0 = leaky_relu(self.fc_init(concat_feats))

        m_1 = scatter_add(h_0, _end_concat_batch, dim=0)[_srt_concat_batch] - h_0[_end_concat_batch]
        h_1 = leaky_relu(h_0 + self.fc_hidden1(m_1))

        m_2 = scatter_add(h_1, _end_concat_batch, dim=0)[_srt_concat_batch] - h_1[_end_concat_batch]
        h_2 = leaky_relu(h_1 + self.fc_hidden1(m_2))

        m_3 = scatter_add(h_2, _end_concat_batch, dim=0)[_srt_concat_batch] - h_2[_end_concat_batch]
        h_3 = leaky_relu(h_2 + self.fc_hidden1(m_3))

        h_node = scatter_add(h_3, _srt_concat_batch, dim=0)
        atom_embs = leaky_relu(self.fc_mol(h_node))

        hg = global_add_pool(normalize(atom_embs, p=2, dim=1), batch)
        out = self.fc_out(hg)

        return out, atom_embs

class RBF(torch.nn.Module):
    def __init__(self, n_rbf=64, cutoff=5.0, beta=0.04):
        super().__init__()
        self.register_buffer('centers', torch.linspace(0.0, cutoff, n_rbf))
        self.beta = beta

    def forward(self, d):
        return torch.exp(-self.beta * (d.unsqueeze(-1) - self.centers)**2)

class MPNNStateEncoder(torch.nn.Module):
    def __init__(self, mpnn):
        super().__init__()
        self.mpnn = mpnn

    def forward(self, mol_graph, z_state):
        edge_attr = torch.cat([
            mol_graph.edge_attr,
            z_state[mol_graph.batch[mol_graph.edge_index[0]]]
        ], dim=1)
        return self.mpnn(
            mol_graph.x,
            mol_graph.edge_index,
            edge_attr,
            mol_graph.batch
        )

class DimeNetPlusPlusEncoder(torch.nn.Module):
    """
    DimeNet++ wrapper that returns (mol_emb, atom_emb) with
    atom_emb aligned to `data.batch` (one row per atom).
    """

    def __init__(self,
                 hidden_channels: int = 128,
                 out_emb_channels: int = 128,
                 num_blocks: int = 3,
                 int_emb_size: int = 64,
                 basis_emb_size: int = 8,
                 out_emb_channels_internal: int = 256,
                 num_spherical: int = 7,
                 num_radial: int = 6,
                 cutoff: float = 5.0,
                 max_num_neighbors: int = 32,
                 dim_state: int | None = None):
        super().__init__()
        import numpy as np, math
        if not hasattr(np, "math"):
            np.math = math

        # ---------- core DimeNet++ -----------------------------------------
        self.dimenet = DimeNetPlusPlus(
            hidden_channels=hidden_channels,
            out_channels=1,                        # unused, but must be ≥1
            num_blocks=num_blocks,
            int_emb_size=int_emb_size,
            basis_emb_size=basis_emb_size,
            out_emb_channels=out_emb_channels_internal,
            num_spherical=num_spherical,
            num_radial=num_radial,
            cutoff=cutoff,
            max_num_neighbors=max_num_neighbors,
        )
        self.hidden_channels = hidden_channels
        if dim_state is not None:
            self.proj_state = torch.nn.Linear(dim_state, hidden_channels, bias=False)
        else:
            self.proj_state = None
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

        # ---------- linear projections to common embedding space ----------
        self.proj_mol  = torch.nn.Linear(hidden_channels, out_emb_channels)
        self.proj_atom = torch.nn.Linear(hidden_channels, out_emb_channels)

        # ---------- grab edge embeddings via a forward-hook ---------------
        self._edge_emb = None  # cache
        def _cache_edges(_, __, output):
            # interaction block returns (edge_x, _, _); we want edge_x
            self._edge_emb = output[0] if isinstance(output, (tuple, list)) else output
        self.dimenet.interaction_blocks[-1].register_forward_hook(_cache_edges)

    # ---------------------------------------------------------------------
    def forward(self, data, z_state):
        """
        Returns
        -------
        mol_emb : Tensor [num_graphs,  out_emb_channels]
        atom_emb: Tensor [num_atoms,   out_emb_channels]
        """
        self._edge_emb = None                          # clear old cache

        # ensure `batch` exists so we can rebuild the same radius graph
        if data.batch is None:
            data.batch = torch.zeros(
                data.z.size(0), dtype=torch.long, device=data.z.device)

        if self.proj_state is not None and z_state is not None:
            state_shift = self.proj_state(z_state[data.batch])
        else:
            state_shift = None

        # 1)  Run DimeNet++; edge embeddings are cached by the hook
        _ = self.dimenet(data.z, data.pos, data.batch)  # predictions ignored
        edge_emb = self._edge_emb                       # [E, hidden]

        # 2)  Build the same edge index DimeNet++ used
        edge_index = radius_graph(
            data.pos, r=self.cutoff, batch=data.batch,
            max_num_neighbors=self.max_num_neighbors, loop=False)
        dst = edge_index[1]                             # [E]

        # 3)  Aggregate edge embeddings → atom embeddings (incoming edges)
        num_nodes = data.z.size(0)
        atom_emb = scatter(edge_emb, dst, dim=0,
                           dim_size=num_nodes, reduce='add')  # [N, hidden]

        if state_shift is not None:
            atom_emb = atom_emb + state_shift

        # 4)  Molecule embedding: add-pool + L2-norm + projection
        mol_emb = global_add_pool(atom_emb, data.batch)      # [G, hidden]
        mol_emb = normalize(mol_emb, p=2, dim=1)
        mol_emb = self.proj_mol(mol_emb)                     # [G, D]

        # 5)  Atom projection
        atom_emb = self.proj_atom(atom_emb)                  # [N, D]

        return mol_emb, atom_emb


class CosineCutoff(torch.nn.Module):
    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = float(cutoff)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        x = distances / self.cutoff
        out = 0.5 * (torch.cos(math.pi * x).clamp(min=-1.0, max=1.0) + 1.0)
        mask = (distances <= self.cutoff).float()
        return out * mask


class GaussianRadialBasis(torch.nn.Module):
    def __init__(self, n_rbf: int, cutoff: float, gamma: float | None = None):
        super().__init__()
        self.n_rbf = int(n_rbf)
        self.cutoff = float(cutoff)
        centers = torch.linspace(0.0, self.cutoff, self.n_rbf)
        if self.n_rbf > 1:
            step = centers[1] - centers[0]
        else:
            step = self.cutoff + 1.0
        default_gamma = 1.0 / (step ** 2 + 1e-8)
        self.gamma = gamma if gamma is not None else default_gamma
        self.register_buffer("centers", centers)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        # distances expected shape [..., 1]
        diff = distances - self.centers.view(1, -1)
        return torch.exp(-self.gamma * diff.pow(2))


class DenseLayer(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, activation: torch.nn.Module | None = None, bias: bool = True):
        super().__init__()
        self.lin = torch.nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.lin(x)
        if self.activation is not None:
            out = self.activation(out)
        return out
