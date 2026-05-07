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


class PaiNNInteraction(torch.nn.Module):
    """
    Interaction block for the PAINN encoder.
    Adapted from SchNetPack's PAiNN implementation (MIT License).
    """

    def __init__(self, hidden_channels: int, activation: torch.nn.Module | None = torch.nn.SiLU()):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.inter_context = torch.nn.Sequential(
            DenseLayer(hidden_channels, hidden_channels, activation),
            DenseLayer(hidden_channels, 3 * hidden_channels, activation=None),
        )

    def forward(
        self,
        q: torch.Tensor,
        mu: torch.Tensor,
        filters: torch.Tensor,
        directions: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        num_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inter_context(q)  # [N, 1, 3H]
        xj = x[idx_j]  # [E, 1, 3H]
        muj = mu[idx_j]  # [E, 3, H]
        x = filters.unsqueeze(1) * xj  # [E, 1, 3H]

        dq, dmu_rad, dmu_mu = torch.split(x.squeeze(1), self.hidden_channels, dim=-1)
        dq = scatter_add(dq, idx_i, dim=0, dim_size=num_nodes).unsqueeze(1)

        dir_ij = directions.unsqueeze(-1)  # [E, 3, 1]
        dmu = dmu_rad.unsqueeze(1) * dir_ij + dmu_mu.unsqueeze(1) * muj
        dmu = scatter_add(dmu, idx_i, dim=0, dim_size=num_nodes)
        return q + dq, mu + dmu


class PaiNNMixing(torch.nn.Module):
    """
    Intra-atomic mixing block for PAINN.
    Adapted from SchNetPack's PAiNN implementation (MIT License).
    """

    def __init__(self, hidden_channels: int, activation: torch.nn.Module | None = torch.nn.SiLU(), eps: float = 1e-8):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.eps = eps
        self.intra_context = torch.nn.Sequential(
            DenseLayer(2 * hidden_channels, hidden_channels, activation),
            DenseLayer(hidden_channels, 3 * hidden_channels, activation=None),
        )
        self.mu_channel = DenseLayer(hidden_channels, 2 * hidden_channels, activation=None, bias=False)

    def forward(self, q: torch.Tensor, mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_nodes, _, hidden_channels = q.shape
        mu_flat = mu.reshape(n_nodes * 3, hidden_channels)
        mu_mix = self.mu_channel(mu_flat).reshape(n_nodes, 3, 2 * hidden_channels)
        mu_v, mu_w = torch.split(mu_mix, hidden_channels, dim=-1)
        mu_v_norm = torch.sqrt((mu_v**2).sum(dim=1, keepdim=True) + self.eps)  # [N, 1, H]

        ctx = torch.cat([q, mu_v_norm], dim=-1)
        x = self.intra_context(ctx).squeeze(1)  # [N, 3H]
        dq_intra, dmu_intra, dq_mu = torch.split(x, hidden_channels, dim=-1)

        dmu_intra = dmu_intra.unsqueeze(1) * mu_w
        inner = (mu_v * mu_w).sum(dim=1, keepdim=True)
        dq_mu = dq_mu.unsqueeze(1) * inner

        q = q + dq_intra.unsqueeze(1) + dq_mu
        mu = mu + dmu_intra
        return q, mu


class PaiNNModel(torch.nn.Module):
    """
    Minimal PAINN implementation in PyTorch with cosine cutoff and Gaussian RBFs.
    """

    def __init__(
        self,
        hidden_channels: int,
        num_interactions: int,
        num_rbf: int,
        cutoff: float,
        max_z: int = 100,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_interactions = num_interactions
        self.cutoff = cutoff
        self.embedding = torch.nn.Embedding(max_z, hidden_channels, padding_idx=0)
        self.radial_basis = GaussianRadialBasis(num_rbf, cutoff)
        self.cutoff_fn = CosineCutoff(cutoff)
        self.filter_net = DenseLayer(
            self.radial_basis.n_rbf,
            num_interactions * 3 * hidden_channels,
            activation=None,
        )
        self.interactions = torch.nn.ModuleList(
            [PaiNNInteraction(hidden_channels) for _ in range(num_interactions)]
        )
        self.mixings = torch.nn.ModuleList(
            [PaiNNMixing(hidden_channels) for _ in range(num_interactions)]
        )

    def _build_graph(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor | None,
        max_num_neighbors: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if batch is None:
            batch = pos.new_zeros(z.size(0), dtype=torch.long)

        if max_num_neighbors is not None and max_num_neighbors <= 0:
            raise ValueError(f"max_num_neighbors must be > 0 when provided, got {max_num_neighbors}.")

        if max_num_neighbors is None:
            edge_index = radius_graph(
                pos,
                r=self.cutoff,
                batch=batch,
                loop=False,
            )
        else:
            edge_index = radius_graph(
                pos,
                r=self.cutoff,
                batch=batch,
                loop=False,
                max_num_neighbors=max_num_neighbors,
            )

        idx_i, idx_j = edge_index
        rij = pos[idx_j] - pos[idx_i]
        dij = rij.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        directions = rij / dij
        return edge_index, dij, directions, batch

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor | None,
        max_num_neighbors: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_index, dij, directions, batch = self._build_graph(z, pos, batch, max_num_neighbors)
        num_nodes = z.size(0)
        idx_i, idx_j = edge_index

        phi = self.radial_basis(dij)  # [E, n_rbf]
        cutoff = self.cutoff_fn(dij)  # [E, 1]
        filters = self.filter_net(phi).view(-1, self.num_interactions, 3 * self.hidden_channels)
        filters = filters * cutoff.unsqueeze(-1)

        q = self.embedding(z).unsqueeze(1)  # [N, 1, H]
        mu = q.new_zeros((num_nodes, 3, self.hidden_channels))

        for layer in range(self.num_interactions):
            fl = filters[:, layer, :]
            q, mu = self.interactions[layer](q, mu, fl, directions, idx_i, idx_j, num_nodes)
            q, mu = self.mixings[layer](q, mu)

        return q.squeeze(1), mu, batch


class PaiNNEncoder(torch.nn.Module):
    """
    Wrapper exposing PAINN scalar embeddings as PASGeN-compatible outputs.
    """

    def __init__(
        self,
        hidden_channels: int = 128,
        out_emb_channels: int = 128,
        num_interactions: int = 3,
        num_rbf: int = 64,
        cutoff: float = 5.0,
        max_num_neighbors: int | None = None,
        dim_state: int | None = None,
    ):
        super().__init__()
        self.painn = PaiNNModel(
            hidden_channels=hidden_channels,
            num_interactions=num_interactions,
            num_rbf=num_rbf,
            cutoff=cutoff,
        )
        self.hidden_channels = hidden_channels
        self.out_emb_channels = out_emb_channels
        self.max_num_neighbors = max_num_neighbors
        self.proj_mol = torch.nn.Linear(hidden_channels, out_emb_channels)
        self.proj_atom = torch.nn.Linear(hidden_channels, out_emb_channels)
        self.proj_state = (
            torch.nn.Linear(dim_state, hidden_channels, bias=False)
            if dim_state is not None
            else None
        )

    def forward(self, data, z_state):
        if data.batch is None:
            batch = data.z.new_zeros(data.z.size(0), dtype=torch.long)
        else:
            batch = data.batch

        q, _, batch = self.painn(data.z, data.pos, batch, self.max_num_neighbors)
        if self.proj_state is not None and z_state is not None:
            q = q + self.proj_state(z_state[batch])

        atom_repr = q
        mol_emb = global_add_pool(atom_repr, batch)
        mol_emb = normalize(mol_emb, p=2, dim=1)
        mol_emb = self.proj_mol(mol_emb)

        atom_emb = self.proj_atom(atom_repr)
        return mol_emb, atom_emb
