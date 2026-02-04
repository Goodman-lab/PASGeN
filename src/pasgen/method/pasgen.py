import torch.nn
import torch
import os
import time
from torch.nn.functional import leaky_relu, normalize
from torch_geometric.utils import softmax
from torch_geometric.nn.glob import global_add_pool
from pasgen.method.transformer import TransformerBlock
import logging, math
from torch_geometric.data import Batch

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

WINDOW_SIZE = 24

def pearson_corr(pred, target, mask=None, eps: float = 1e-8):
    """
    Row-wise Pearson r with masking and full NaN-safety.
    pred, target: [batch, L]
    mask:         [batch, L] or None
    Returns      : [batch]  (one r per spectrum)
    """
    if mask is None:
        mask = torch.ones_like(pred, dtype=pred.dtype)
    mask = mask.bool()

    n_valid = mask.sum(dim=1, keepdim=True)
    n_valid = torch.clamp(n_valid, min=1)

    p = pred   * mask
    t = target * mask

    mean_p = p.sum(dim=1, keepdim=True) / n_valid
    mean_t = t.sum(dim=1, keepdim=True) / n_valid

    dp = (p - mean_p) * mask
    dt = (t - mean_t) * mask

    cov  = (dp * dt).sum(dim=1)
    varp = (dp * dp).sum(dim=1)    
    vart = (dt * dt).sum(dim=1)    

    prod  = (varp * vart).clamp_min(eps)  # no negatives
    denom = torch.sqrt(prod)              # always >= sqrt(eps)

    r = cov / denom
    return torch.nan_to_num(r, nan=0.0)




class SpectrumDecoder(torch.nn.Module):
    def __init__(self, dim_emb, len_spect):
        super(SpectrumDecoder, self).__init__()
        self.dim_emb = dim_emb
        self.len_spect = len_spect

        self.transformer = TransformerBlock(WINDOW_SIZE, dim_head=32, num_heads=4, len_spect=362)
        self.pred_layer = torch.nn.Sequential(
            torch.nn.Linear(WINDOW_SIZE + dim_emb, 256),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(256, len_spect),
        )
        self.emb_eng = torch.nn.Embedding(self.len_spect, dim_emb)
        self.fc1 = torch.nn.Linear(31, 32)
        self.fc2 = torch.nn.Linear(dim_emb + 32, 1)

        self.emb_dropout = torch.nn.Dropout(p=0.2)

    def forward(self, x):
        device = x.device
        token_eng = torch.arange(0, self.len_spect, dtype=torch.long, device=device)
        z_eng = self.emb_dropout(self.emb_eng(token_eng).unsqueeze(0).repeat(x.shape[0], 1, 1))
        _x = x.unsqueeze(1).repeat(1, self.len_spect, 1)
        # Energy-conditioned dot-product with scale control
        z = leaky_relu(torch.sum(_x * z_eng, dim=2) / math.sqrt(self.dim_emb + 1e-8))

        z = torch.cat([torch.zeros(z.shape[0], 6, device=device), z, torch.zeros(z.shape[0], 6, device=device)], dim=1)
        z = z.unfold(dimension=1, size=WINDOW_SIZE, step=1)[:, ::WINDOW_SIZE, :]

        # Local embedding (original behavior)
        z = self.transformer(z)

        # Local-global embedding.
        z = torch.cat([z, x.unsqueeze(1).repeat(1, z.shape[1], 1)], dim=2)
        h = leaky_relu(self.fc1(leaky_relu(self.pred_layer(z)).swapaxes(1, 2)))
        h = torch.cat([h, z_eng], dim=2)
        out = self.fc2(h).squeeze(2)

        return out, z


class PASGeN(torch.nn.Module):
    def __init__(self, mol_encoder, dim_state_encoding, dim_emb, dim_state, len_spect, loss='mse_pearson'):
        super(PASGeN, self).__init__()
        self.mol_encoder = mol_encoder
        self.state_encoder = torch.nn.Embedding(dim_state_encoding, dim_state)
        # Support both single-encoder and multi-encoder late fusion
        self._is_parallel_multi = bool(getattr(self.mol_encoder, '_is_parallel_multi', False))
        if self._is_parallel_multi:
            # One decoder per expert; gating happens on spectra
            self.num_experts = len(getattr(self.mol_encoder, 'encoders', []))
            assert self.num_experts >= 2, "Parallel multi-encoder expects >=2 encoders"
            self.spect_decoders = torch.nn.ModuleList(
                [SpectrumDecoder(2 * dim_emb, len_spect) for _ in range(self.num_experts)]
            )
            self.fusion_gate = torch.nn.Sequential(
                torch.nn.Linear(self.num_experts * dim_emb, 2 * dim_emb),
                torch.nn.ReLU(),
                torch.nn.Dropout(p=0.1),
                torch.nn.Linear(2 * dim_emb, self.num_experts)
            )
            # optional temperature for gate softmax (can be tuned via env)
            try:
                self.fusion_gate_temp = float(os.environ.get('PASGEN_LATE_GATE_TEMP', '1.0'))
            except Exception:
                self.fusion_gate_temp = 1.0
            # Per-bin gating (enabled by default via env)
            import torch.nn as nn
            try:
                self.late_fusion_bin = bool(int(os.environ.get('PASGEN_LATE_BIN_GATE', '1')))
            except Exception:
                self.late_fusion_bin = True
            self.bin_gate = nn.Sequential(
                nn.Conv1d(self.num_experts, self.num_experts, kernel_size=1),
                nn.ReLU(),
                nn.Dropout(p=0.05),
                nn.Conv1d(self.num_experts, self.num_experts, kernel_size=7, padding=3),
            )
            try:
                self.bin_gate_temp = float(os.environ.get('PASGEN_LATE_BIN_GATE_TEMP', '1.0'))
            except Exception:
                self.bin_gate_temp = 1.0
        else:
            self.spect_decoder = SpectrumDecoder(2 * dim_emb, len_spect)
        self.fc_attn = torch.nn.Sequential(
            torch.nn.Linear(dim_emb + dim_state, 32),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(32, 1)
        )
        # Detect if the encoder is 3D-based to enable targeted stabilizations
        self._is_3d_encoder = self._detect_3d_encoder()

        # Retrieval-aware loss config (off by default)
        self._retrieval_mode = None  # one of: None, 'imp', 'kl'
        self._lambda_retrieval = 0.0
        # impostor-aware margin params
        self._ret_k = 5
        self._ret_alpha = 0.4
        self._ret_eps = 0.005
        # listwise KL params
        self._ret_tau = 0.2
        self._ret_tau_gt = 0.2

        if loss == 'sid':
            self.loss_fn = self._sid_loss
        elif loss == 'mse_pearson':
            self.loss_fn = self._mse_pearson_loss
        elif loss == 'cosine':
            self.loss_fn = self._masked_cosine_loss
        elif loss == 'cosine_mse':
            self.loss_fn = self._cosine_mse_loss
        else:
            raise ValueError(f"Invalid loss function: {loss}")

    # Public hook to enable retrieval-aware loss
    def set_retrieval_config(self, mode: str = None, lambda_retrieval: float = 0.0,
                              k: int = 5, alpha: float = 0.4, eps: float = 0.005,
                              tau: float = 0.2, tau_gt: float = 0.2):
        if mode is not None:
            mode = mode.lower()
            if mode not in (None, 'imp', 'kl', 'none'):
                raise ValueError("retrieval mode must be one of: None, 'imp', 'kl'")
        if mode == 'none':
            mode = None
        self._retrieval_mode = mode
        self._lambda_retrieval = float(lambda_retrieval or 0.0)
        self._ret_k = int(k)
        self._ret_alpha = float(alpha)
        self._ret_eps = float(eps)
        self._ret_tau = float(tau)
        self._ret_tau_gt = float(tau_gt)

    def _detect_3d_encoder(self) -> bool:
        name = self.mol_encoder.__class__.__name__.lower()
        if any(k in name for k in ("dimenet", "schnet", "painn", "cascade")):
            return True
        # mixture case: peek into sub-encoders if present
        encs = getattr(self.mol_encoder, 'encoders', None)
        if encs is not None:
            try:
                for e in encs:
                    n = e.__class__.__name__.lower()
                    if any(k in n for k in ("dimenet", "schnet", "painn", "cascade")):
                        return True
            except Exception:
                pass
        return False

    def forward(self, mol_graph, state):
        z_state = self.state_encoder(state)
        if not self._is_parallel_multi:
            z_mol, z_atom = self.mol_encoder(mol_graph, z_state)
            # Guard against NaNs/Infs propagating from encoders
            z_mol  = torch.nan_to_num(z_mol)
            z_atom = torch.nan_to_num(z_atom)

            attn = self.fc_attn(torch.cat([z_atom, z_state[mol_graph.batch]], dim=1))
            attn = torch.nan_to_num(attn)
            attn = softmax(attn, mol_graph.batch)
            z_mol_state = global_add_pool(attn * z_atom, mol_graph.batch)
            x = torch.cat([z_mol, z_mol_state], dim=1)
            # # Targeted stabilization for 3D encoders to prevent decoder blow-ups
            # if self._is_3d_encoder:
            #     x = normalize(x, p=2, dim=1)
            out, z = self.spect_decoder(x)
            out = torch.nan_to_num(out)
            return out, z

        # Parallel multi-encoder late fusion path
        z_mol_list, z_atom_list = self.mol_encoder(mol_graph, z_state)  # lists length E
        z_mol_list = [torch.nan_to_num(t) for t in z_mol_list]
        z_atom_list = [torch.nan_to_num(t) for t in z_atom_list]

        # Per-expert attention pooling to get state-aware mol embeddings
        x_list = []
        dec_outputs = []
        dec_latents = []
        for i, (z_mol_i, z_atom_i) in enumerate(zip(z_mol_list, z_atom_list)):
            attn_i = self.fc_attn(torch.cat([z_atom_i, z_state[mol_graph.batch]], dim=1))
            attn_i = torch.nan_to_num(attn_i)
            attn_i = softmax(attn_i, mol_graph.batch)
            z_mol_state_i = global_add_pool(attn_i * z_atom_i, mol_graph.batch)
            x_i = torch.cat([z_mol_i, z_mol_state_i], dim=1)
            # Do not normalize here; keep expert-specific scale for the decoder
            y_i, z_i = self.spect_decoders[i](x_i)
            dec_outputs.append(torch.nan_to_num(y_i))
            dec_latents.append(z_i)
            x_list.append(z_mol_i)

        if getattr(self, 'late_fusion_bin', False):
            # Stack predictions across experts: [B, E, L]
            Y = torch.stack(dec_outputs, dim=1)
            logits_bl = self.bin_gate(Y)  # [B, E, L]
            if self.bin_gate_temp and self.bin_gate_temp > 0.0:
                logits_bl = logits_bl / self.bin_gate_temp
            w_bl = torch.softmax(logits_bl, dim=1)
            out = torch.sum(w_bl * Y, dim=1)
            # Mean weights over bins to blend latents
            w = w_bl.mean(dim=2)  # [B, E]
            z = dec_latents[0] * w[:, 0].view(-1, 1, 1)
            for i in range(1, len(dec_latents)):
                z = z + dec_latents[i] * w[:, i].view(-1, 1, 1)
        else:
            # Compute per-sample gate weights from concatenated z_mol across experts
            # Detach gate features to avoid reshaping experts via gate gradients
            gate_in = torch.cat([t.detach() for t in x_list], dim=-1)
            logits = self.fusion_gate(gate_in)
            if self.fusion_gate_temp and self.fusion_gate_temp > 0.0:
                logits = logits / self.fusion_gate_temp
            w = torch.softmax(logits, dim=-1)  # [B, E]

            # Fuse spectra and latent features with the same weights
            out = torch.zeros_like(dec_outputs[0])
            for i in range(len(dec_outputs)):
                out = out + w[:, i].unsqueeze(-1) * dec_outputs[i]

            # Fuse latents for compatibility with get_embs (weighted average)
            # dec_latents[i]: [B, n_windows, dim] → weight per sample
            z = dec_latents[0] * w[:, 0].view(-1, 1, 1)
            for i in range(1, len(dec_latents)):
                z = z + dec_latents[i] * w[:, i].view(-1, 1, 1)

        out = torch.nan_to_num(out)
        return out, z

    def fit(self, data_loader, optimizer, scheduler=None, lambda_consistency: float = 0.1, profile: bool = False, use_amp: bool = False):
        self.train()
        device = next(self.parameters()).device
        total_loss = 0.0

        # Enable profiling via arg or env var
        profile = profile or (os.environ.get("PASGEN_PROFILE", "0") == "1")
        # AMP config with dtype selection and auto-fallback on non-finite loss
        device_mode = 'cuda' if device.type == 'cuda' else 'cpu'
        amp_dtype_env = os.environ.get('PASGEN_AMP_DTYPE', 'fp16').lower()
        if amp_dtype_env == 'bf16' and device.type == 'cuda' and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
        def amp_enabled():
            return (device.type == 'cuda' and use_amp and not getattr(self, '_amp_force_off', False))
        scaler = torch.amp.GradScaler(device_mode, enabled=amp_enabled())
        if profile:
            is_cuda = device.type == 'cuda'
            if is_cuda:
                torch.cuda.synchronize()
            timings = {
                'wait_next': [], 'h2d': [], 'fwd1': [], 'fwd2': [], 'loss': [], 'bwd': [], 'opt': []
            }
            # Reset dataset I/O stats if available
            try:
                reset = getattr(data_loader.dataset, 'reset_profile', None)
                if callable(reset):
                    reset()
            except Exception:
                pass

            it = iter(data_loader)
            for _ in range(len(data_loader)):
                t0 = time.perf_counter()
                batch = next(it)
                t1 = time.perf_counter()
                timings['wait_next'].append(t1 - t0)

                g1, g2, s, y, mask, _ = batch
                t2 = time.perf_counter()
                g1 = g1.to(device); g2 = g2.to(device); s = s.to(device); y = y.to(device); mask = mask.to(device)
                if is_cuda:
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                timings['h2d'].append(t3 - t2)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=amp_enabled()):
                    preds, _ = self(g1, s)
                if is_cuda:
                    torch.cuda.synchronize()
                t4 = time.perf_counter()
                timings['fwd1'].append(t4 - t3)

                with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=amp_enabled()):
                    preds2, _ = self(g2, s)
                if is_cuda:
                    torch.cuda.synchronize()
                t5 = time.perf_counter()
                timings['fwd2'].append(t5 - t4)

                # Losses
                with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=amp_enabled()):
                    loss_task = self._compute_batch_loss(preds, y, mask)
                    diff2 = (preds2 - preds) ** 2
                    loss_consistency = torch.sum(diff2 * mask) / torch.sum(mask).clamp_min(1)
                    loss = loss_task + lambda_consistency * loss_consistency
                # Fallback: if loss is non-finite under AMP, redo step in FP32 and disable AMP
                if not torch.isfinite(loss):
                    with torch.amp.autocast(device_mode, enabled=False):
                        preds, _  = self(g1, s)
                        preds2, _ = self(g2, s)
                        loss_task = self._compute_batch_loss(preds, y, mask)
                        diff2 = (preds2 - preds) ** 2
                        loss_consistency = torch.sum(diff2 * mask) / torch.sum(mask).clamp_min(1)
                        loss = loss_task + lambda_consistency * loss_consistency
                    self._amp_force_off = True
                    if not getattr(self, '_amp_warned', False):
                        print('AMP produced non-finite loss; disabling AMP for the rest of training.')
                        self._amp_warned = True
                if is_cuda:
                    torch.cuda.synchronize()
                t6 = time.perf_counter()
                timings['loss'].append(t6 - t5)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if is_cuda:
                    torch.cuda.synchronize()
                t7 = time.perf_counter()
                timings['bwd'].append(t7 - t6)

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if is_cuda:
                    torch.cuda.synchronize()
                t8 = time.perf_counter()
                timings['opt'].append(t8 - t7)

                total_loss += loss.item()

            # Aggregate
            def _agg(seq):
                if not seq:
                    return {'avg': 0.0, 'p50': 0.0, 'p95': 0.0}
                t = torch.tensor(seq)
                p95_idx = max(0, int(round(0.95 * (len(t) - 1))))
                return {
                    'avg': float(t.mean().item()),
                    'p50': float(t.median().item()),
                    'p95': float(t.sort().values[p95_idx].item()),
                }

            io_stats = None
            try:
                stats_fn = getattr(data_loader.dataset, 'get_profile_stats', None)
                if callable(stats_fn):
                    io_stats = stats_fn()
            except Exception:
                pass
            self._last_profile = {
                'num_batches': len(data_loader),
                'wait_next': _agg(timings['wait_next']),
                'h2d': _agg(timings['h2d']),
                'fwd1': _agg(timings['fwd1']),
                'fwd2': _agg(timings['fwd2']),
                'loss': _agg(timings['loss']),
                'bwd': _agg(timings['bwd']),
                'opt': _agg(timings['opt']),
                'dataset_io': io_stats,
                'max_cuda_mem_bytes': int(torch.cuda.max_memory_allocated()) if device.type == 'cuda' else None,
            }
            return total_loss / len(data_loader)

        # Fast path (no profiling)
        for g1, g2, s, y, mask, _ in data_loader:
            g1 = g1.to(device)
            g2 = g2.to(device)
            s = s.to(device)
            y = y.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=amp_enabled()):
                preds, _ = self(g1, s)
                preds2, _ = self(g2, s)
                loss_task = self._compute_batch_loss(preds, y, mask)
                diff2 = (preds2 - preds) ** 2
                loss_consistency = torch.sum(diff2 * mask) / torch.sum(mask).clamp_min(1)
                loss = loss_task + lambda_consistency * loss_consistency
            if not torch.isfinite(loss):
                with torch.amp.autocast(device_mode, enabled=False):
                    preds, _  = self(g1, s)
                    preds2, _ = self(g2, s)
                    loss_task = self._compute_batch_loss(preds, y, mask)
                    diff2 = (preds2 - preds) ** 2
                    loss_consistency = torch.sum(diff2 * mask) / torch.sum(mask).clamp_min(1)
                    loss = loss_task + lambda_consistency * loss_consistency
                self._amp_force_off = True
                if not getattr(self, '_amp_warned', False):
                    print('AMP produced non-finite loss; disabling AMP for the rest of training.')
                    self._amp_warned = True

            # Backward + optional gradient clipping
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                # Unscale before clipping
                try:
                    scaler.unscale_(optimizer)
                except Exception:
                    pass
            else:
                loss.backward()
            # Clip global norm (configurable via env, default 1.0)
            try:
                clip_val = float(os.environ.get('PASGEN_CLIP_NORM', '1.0'))
            except Exception:
                clip_val = 1.0
            if clip_val and clip_val > 0:
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_val)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()

        return total_loss / len(data_loader)


    def predict(self, data_loader):
        self.eval()
        list_preds = []
        
        with torch.no_grad():
            for batch in data_loader:
                if len(batch) == 6:
                    g, _, s, _, _, _ = batch
                else:
                    g, s, _ = batch
                
                preds = self._forward_batch(g, s)
                list_preds.append(preds)

        return torch.cat(list_preds, dim=0).cpu()
    
    def _forward_batch(self, g, s):
        g = g.to(next(self.parameters()).device)
        s = s.to(next(self.parameters()).device)
        preds, _ = self(g, s)
        return preds

    def validate(self, data_loader, profile: bool = False, use_amp: bool = False):
        profile = profile or (os.environ.get("PASGEN_PROFILE", "0") == "1")
        if not profile:
            return self._compute_metrics(data_loader, use_amp=use_amp)["loss"]

        device = next(self.parameters()).device
        is_cuda = device.type == 'cuda'
        wait_times, fwd_times = [], []
        it = iter(data_loader)
        with torch.no_grad():
            for _ in range(len(data_loader)):
                t0 = time.perf_counter()
                g1, _, s, y, mask, _ = next(it)
                t1 = time.perf_counter()
                wait_times.append(t1 - t0)
                g1 = g1.to(device); s = s.to(device); y = y.to(device); mask = mask.to(device)
                if is_cuda:
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                _ = self(g1, s)
                if is_cuda:
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                fwd_times.append(t3 - t2)

        loss = self._compute_metrics(data_loader, use_amp=use_amp)["loss"]
        self._last_profile_validate = {
            'num_batches': len(data_loader),
            'wait_next_avg': float(torch.tensor(wait_times).mean().item()) if wait_times else 0.0,
            'fwd_avg': float(torch.tensor(fwd_times).mean().item()) if fwd_times else 0.0,
        }
        return loss

    def evaluate(self, data_loader):
        metrics = self._compute_metrics(data_loader)
        return {
            "mse": metrics["mse"],
            "pearson": metrics["pearson"]
        }
    
    def _compute_metrics(self, data_loader, use_amp: bool = False, conformer_avg: int = 1):
        self.eval()
        device = next(self.parameters()).device

        total_loss = 0.0
        total_mse = 0.0
        total_pearson = 0.0
        total_samples = 0

        device_mode = 'cuda' if device.type == 'cuda' else 'cpu'
        amp_dtype_env = os.environ.get('PASGEN_AMP_DTYPE', 'fp16').lower()
        if amp_dtype_env == 'bf16' and device.type == 'cuda' and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16

        with torch.no_grad():
            if conformer_avg <= 1:
                # Existing batched path
                for g1, _, s, y, mask, _ in data_loader:
                    g1 = g1.to(device)
                    batch_size = getattr(g1, 'num_graphs', None)
                    if batch_size is None:
                        try:
                            batch_size = int(g1.batch.max().item()) + 1
                        except Exception:
                            batch_size = 1
                    s = s.to(device)
                    y = y.to(device)
                    mask = mask.to(device)

                    with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=(device.type=='cuda' and use_amp and not getattr(self, '_amp_force_off', False))):
                        preds, _ = self(g1, s)

                    loss = self._compute_batch_loss(preds, y, mask)
                    total_loss += loss.item() * batch_size

                    n_valid = torch.sum(mask)
                    if n_valid > 0:
                        squared_error = (preds - y) ** 2
                        masked_mse = torch.sum(squared_error * mask) / n_valid
                        masked_pearson = pearson_corr(preds, y, mask)
                        total_mse += masked_mse.item() * batch_size
                        total_pearson += torch.mean(masked_pearson).item() * batch_size
                    total_samples += batch_size
            else:
                # Conformer-averaged validation: iterate over dataset items deterministically
                ds = data_loader.dataset
                B2A = 0.529177210903
                for i in range(len(ds.data)):
                    d = ds.data[i]
                    # Load all conformers and randomly choose up to N
                    graphs = ds._load_graphs(d.graph_path)
                    if not isinstance(graphs, list):
                        graphs = [graphs]
                    # Apply Bohr→Å if needed
                    if getattr(ds, 'bohr', False):
                        for g in graphs:
                            if hasattr(g, 'pos') and not getattr(g, '_bohr_scaled', False):
                                g.pos = g.pos * B2A
                                try:
                                    setattr(g, '_bohr_scaled', True)
                                except Exception:
                                    pass
                    # sample without replacement if more than needed
                    if len(graphs) > conformer_avg:
                        import random as _rand
                        graphs = _rand.sample(graphs, conformer_avg)
                    # Build a batch of conformers for this molecule
                    g_batch = Batch.from_data_list(graphs).to(device)
                    s_idx = int(torch.argmax(d.state_encoding).item())
                    s_batch = torch.full((g_batch.num_graphs,), s_idx, dtype=torch.long, device=device)
                    y = d.transmittances_masked.unsqueeze(0).to(device)
                    mask = d.mask.unsqueeze(0).to(device)

                    with torch.amp.autocast(device_mode, dtype=amp_dtype, enabled=(device.type=='cuda' and use_amp and not getattr(self, '_amp_force_off', False))):
                        preds_all, _ = self(g_batch, s_batch)
                    # Average predictions over conformers
                    preds = preds_all.mean(dim=0, keepdim=True)

                    loss = self._compute_batch_loss(preds, y, mask)
                    total_loss += loss.item() * 1

                    n_valid = torch.sum(mask)
                    if n_valid > 0:
                        squared_error = (preds - y) ** 2
                        masked_mse = torch.sum(squared_error * mask) / n_valid
                        masked_pearson = pearson_corr(preds, y, mask)
                        total_mse += float(masked_mse.item())
                        total_pearson += float(torch.mean(masked_pearson).item())
                    total_samples += 1

        return {
            "loss": total_loss / total_samples,
            "mse": total_mse / total_samples,
            "pearson": total_pearson / total_samples
        }
    
    def _compute_batch_loss(self, preds, targets, mask):
        preds = torch.nan_to_num(preds)
        base = self.loss_fn(preds, targets, mask)
        # Optionally add retrieval-aware term using batch-only stats
        l_ret = None
        if self._retrieval_mode and self._lambda_retrieval > 0.0:
            try:
                if self._retrieval_mode == 'imp':
                    l_ret = self._retrieval_imp_loss(preds, targets, mask,
                                                     k=self._ret_k,
                                                     alpha=self._ret_alpha,
                                                     eps=self._ret_eps)
                elif self._retrieval_mode == 'kl':
                    l_ret = self._retrieval_listwise_kl(preds, targets, mask,
                                                        tau=self._ret_tau,
                                                        tau_gt=self._ret_tau_gt)
            except Exception as e:
                # Be robust to numerical issues; just skip retrieval term for this batch
                print(f"[warn] retrieval loss failed: {e}")
                l_ret = None
        if l_ret is None:
            return base
        return base + self._lambda_retrieval * l_ret
    
    def _masked_cosine_loss(self, preds, targets, mask, eps=1e-8):
        """
        Computes 1 - cosine_similarity(preds, targets) over the 'bins' dim,
        but only counting entries where mask == 1.
        """
        # ensure float
        mask = mask.float()

        # zero out masked positions
        p = preds * mask
        t = targets * mask

        # dot-product and norms (per sample)
        dot = (p * t).sum(dim=1)                                     # shape [batch]
        p_norm = torch.sqrt((p * p).sum(dim=1).clamp(min=eps))       # shape [batch]
        t_norm = torch.sqrt((t * t).sum(dim=1).clamp(min=eps))       # shape [batch]

        # per-sample cosine
        cos = dot / (p_norm * t_norm + eps)                          # shape [batch]

        # loss = 1 - mean_cosine
        return 1.0 - cos.mean()

    
    def _cosine_mse_loss(self, preds, targets, mask, eps=1e-8, alpha=0.5):
        squared_error = (preds - targets) ** 2
        n_valid = torch.sum(mask)
        if n_valid > 0:
            masked_mse = torch.sum(squared_error * mask) / n_valid
        
        cosine_loss = self._masked_cosine_loss(preds, targets, mask, eps)
        
        return alpha * masked_mse + (1 - alpha) * cosine_loss

    
    def _sid_loss(self, preds, targets, mask, eps=1e-8):
        """
        Compute the spectral information divergence (SID) between preds and targets,
        averaged over all valid (mask==1) entries.
        """
        # ensure positivity
        p = preds.clamp(min=eps)
        t = targets.clamp(min=eps)

        # elementwise SID
        sid_terms = p * torch.log(p / t) + t * torch.log(t / p)

        # sum & normalize
        n_valid = mask.sum()
        if n_valid > 0:
            return sid_terms.mul(mask).sum() / n_valid
        else:
            # no valid bins → zero loss
            return torch.tensor(0., device=preds.device)
    
    def _mse_pearson_loss(self, preds, targets, mask):
        squared_error = (preds - targets) ** 2
        n_valid = torch.sum(mask)

        if n_valid > 0:
            masked_mse = torch.sum(squared_error * mask) / n_valid
            masked_pearson = pearson_corr(preds, targets, mask)
            loss = masked_mse + torch.mean(-masked_pearson)

        else:
            loss = torch.tensor(0.0, device=preds.device)
        
        return loss

    # ------- Retrieval-aware losses (batch-local) ---------------------
    @staticmethod
    def _masked_cosine_matrix(A: torch.Tensor, B: torch.Tensor, maskA: torch.Tensor, maskB: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Compute cosine similarities between rows of A and rows of B with per-row masking.
        Each row i of A is masked by maskA[i], row j of B by maskB[j].
        Result S[i,j] = <A_i*maskA_i, B_j*maskB_j> / (||A_i*maskA_i|| * ||B_j*maskB_j||).
        Shapes: A,B,maskA,maskB: [B, D]
        Returns S: [B, B]
        """
        A = A * maskA
        B = B * maskB
        # L2-normalize rows
        An = A / (A.norm(dim=1, keepdim=True).clamp_min(eps))
        Bn = B / (B.norm(dim=1, keepdim=True).clamp_min(eps))
        return An @ Bn.T

    def _retrieval_imp_loss(self, preds, targets, mask, k=5, alpha=0.4, eps: float = 0.005) -> torch.Tensor:
        """
        Impostor-aware margin loss using batch-local GT similarities to set per-sample margins.
        """
        B = preds.size(0)
        # Pred-vs-true similarities
        S = self._masked_cosine_matrix(preds, targets, mask, mask)  # [B,B]
        diag = torch.diag(S).unsqueeze(1)  # [B,1]
        # GT similarities among targets (to identify impostors)
        Gsub = self._masked_cosine_matrix(targets, targets, mask, mask)
        Gsub.fill_diagonal_(-1.0)
        g_i, _ = torch.max(Gsub, dim=1)  # [B]
        Delta = (alpha * (1.0 - g_i) + eps).unsqueeze(1)  # [B,1]
        # Select hardest negatives within the batch
        neg = S - torch.eye(B, device=S.device, dtype=S.dtype) * 1e9
        k_eff = max(1, min(int(k), B - 1))
        vals, _ = torch.topk(neg, k=k_eff, dim=1)
        loss = (Delta + vals - diag).clamp_min(0).mean()
        return loss

    def _retrieval_listwise_kl(self, preds, targets, mask, tau: float = 0.2, tau_gt: float = 0.2) -> torch.Tensor:
        """
        Listwise KL between softmax over predicted sims and softmax over GT sims (batch-local).
        """
        # Model-induced distribution over candidates
        S = self._masked_cosine_matrix(preds, targets, mask, mask)  # [B,B]
        P = (S / max(tau, 1e-6)).log_softmax(dim=1)  # log-probs
        # GT-induced soft labels among targets
        Gsub = self._masked_cosine_matrix(targets, targets, mask, mask)
        Q_log = (Gsub / max(tau_gt, 1e-6)).log_softmax(dim=1)
        Q = torch.exp(Q_log)
        # KL(Q || P) per row
        kl = (Q * (Q_log - P)).sum(dim=1).mean()
        return kl
    

    def get_embs(self, data_loader):
        list_embs = list()
        device = next(self.parameters()).device

        with torch.no_grad():
            for batch in data_loader:
                # Handle both the new 5-element batch and old 3-element batch formats
                if len(batch) == 6:
                    g, _, s, _, _, _ = batch
                else:
                    g, s, _ = batch
                
                g = g.to(device)
                s = s.to(device)
                
                _, z = self(g, s)
                list_embs.append(torch.mean(z, dim=2))

        return torch.cat(list_embs, dim=0).cpu()
    
        # ---- transfer-learning helpers ---------------------------------
    def freeze_encoders(self):
        for p in self.mol_encoder.parameters():  p.requires_grad_(False)
        self.state_encoder.weight.requires_grad_(False)

    def unfreeze_encoders(self, lr_scale=0.1):
        for p in self.mol_encoder.parameters():  p.requires_grad_(True)
        self.state_encoder.weight.requires_grad_(True)


def get_pasgen_embs(pasgen, g, s):
    device = next(pasgen.parameters()).device
    g = g.to(device)
    s = s.to(device)
    
    with torch.no_grad():
        _, z = pasgen(g, s)

    return normalize(torch.mean(z, dim=2), p=2, dim=1)
