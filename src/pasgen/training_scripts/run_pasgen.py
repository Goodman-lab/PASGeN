from __future__ import annotations

import dotenv
import os
import sys
import copy
from pathlib import Path

dotenv.load_dotenv()

from pasgen.paths import repo_root

REPO_ROOT = repo_root()
PASGEN_DIR = Path(os.getenv('PASGEN_DIR', REPO_ROOT)).resolve()

import torch
import time
import pickle
import argparse
import json
import datetime
import numpy as np
import csv
from collections import defaultdict
from torch.utils.data import DataLoader
from tqdm import tqdm
from pasgen.util.chem import load_elem_attrs
from pasgen.util.data import load_dataset, collate, IRDataset
from pasgen.method.pasgen import PASGeN
from torch.utils.tensorboard import SummaryWriter
from pasgen.util.train import (
    TeeLogger,
    load_encoder,
    build_optimizer,
    count_parameters,
    find_latest_checkpoint,
    save_checkpoint,
    get_train_val_test_splits_inchikey,
    load_checkpoint,
    snapshot_run
)
from pasgen.util.spectra import normalize_pracht

torch.multiprocessing.set_sharing_strategy("file_system")


def _configure_state_encoder(model, phase_agnostic: bool) -> None:
    if phase_agnostic:
        with torch.no_grad():
            model.state_encoder.weight.zero_()
        model.state_encoder.weight.requires_grad_(False)
        if not getattr(model, "_phase_agnostic_logged", False):
            print("Phase-agnostic mode enabled: state embedding zeroed and frozen.")
            model._phase_agnostic_logged = True
    else:
        model.state_encoder.weight.requires_grad_(True)


def _clone_state_dict(state_dict):
    cloned = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            cloned[key] = value.detach().cpu().clone()
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def _assert_finite_state_dict(state_dict, *, label: str) -> None:
    bad_keys = []
    total_bad = 0
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        bad = (~torch.isfinite(value)).sum().item()
        if bad:
            bad_keys.append(key)
            total_bad += int(bad)
    if bad_keys:
        preview = ", ".join(bad_keys[:5])
        if len(bad_keys) > 5:
            preview += ", ..."
        raise FloatingPointError(
            f"{label} contains non-finite values ({total_bad} total) across "
            f"{len(bad_keys)} tensors: {preview}"
        )


def _load_fixed_test_ids(path: str) -> set[int]:
    ids: set[int] = set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            key = "id_num"
            for row in reader:
                value = row.get(key, "").strip()
                if not value:
                    continue
                try:
                    ids.add(int(value))
                except ValueError:
                    continue
    if not ids:
        raise ValueError(f"No valid integer IDs found in fixed test ID file: {path}")
    return ids


def _build_fixed_test_split(
    dataset: IRDataset,
    test_ids: set[int],
    random_seed: int | None,
    augment: bool,
    *,
    consistency_train: bool,
    first_conf_only: bool,
):
    print(f"Using fixed test set with {len(test_ids)} IDs from external list")

    data_id_to_index: dict[int, int] = {}
    for idx, mol in enumerate(dataset.data):
        try:
            data_id_to_index[int(mol.data_id)] = idx
        except Exception:
            continue

    missing = sorted(tid for tid in test_ids if tid not in data_id_to_index)
    if missing:
        preview = ', '.join(map(str, missing[:10]))
        if len(missing) > 10:
            preview += ', ...'
        raise ValueError(f"The following fixed test IDs were not found in the dataset: {preview}")

    test_indices = sorted(data_id_to_index[tid] for tid in test_ids)
    test_index_set = set(test_indices)
    remaining_indices = [idx for idx in range(len(dataset.data)) if idx not in test_index_set]

    if not remaining_indices:
        raise ValueError("No remaining molecules left for train/val after reserving the fixed test set.")

    prefix_map: defaultdict[str, list[int]] = defaultdict(list)
    for idx in remaining_indices:
        prefix = dataset.data[idx].inchikey[:14]
        prefix_map[prefix].append(idx)

    prefixes = list(prefix_map.keys())
    if random_seed is not None:
        np.random.seed(random_seed)
    np.random.shuffle(prefixes)

    total_remaining = sum(len(v) for v in prefix_map.values())
    val_target = max(1, int(0.1 * total_remaining)) if total_remaining > 1 else 1
    train_target = max(total_remaining - val_target, 1 if total_remaining > 1 else 0)

    train_indices: list[int] = []
    val_indices: list[int] = []
    cumulative = 0
    for prefix in prefixes:
        idxs = prefix_map[prefix]
        if cumulative < train_target:
            train_indices.extend(idxs)
            cumulative += len(idxs)
        else:
            val_indices.extend(idxs)

    if not val_indices:
        # Move the last prefix from train to validation to avoid empty validation set.
        last_prefix = prefixes[-1]
        moved = set(prefix_map[last_prefix])
        train_indices = [idx for idx in train_indices if idx not in moved]
        val_indices = list(moved)
        if not train_indices:
            # If everything moved, split the moved chunk.
            split_point = max(1, len(val_indices) // 2)
            train_indices = val_indices[split_point:]
            val_indices = val_indices[:split_point]

    # Sort indices for deterministic order when storing
    train_indices.sort()
    val_indices.sort()
    test_indices.sort()

    train_dataset = IRDataset(
        [dataset.data[i] for i in train_indices],
        train=True,
        consistency=consistency_train,
        augment=augment,
        first_conf_only=first_conf_only,
    )
    val_dataset = IRDataset(
        [dataset.data[i] for i in val_indices],
        train=False,
        consistency=False,
        augment=False,
        first_conf_only=first_conf_only,
    )
    test_dataset = IRDataset(
        [dataset.data[i] for i in test_indices],
        train=False,
        consistency=False,
        augment=False,
        first_conf_only=first_conf_only,
    )

    print(f"Fixed split sizes: train={len(train_dataset)}, validation={len(val_dataset)}, test={len(test_dataset)}")
    return [(train_dataset, val_dataset, test_dataset)]

def train_fold(
    k,
    splits,
    model_name,
    batch_size,
    dim_emb,
    dim_state_emb,
    num_epochs,
    save_dir='save',
    resume=False,
    patience=20,
    min_delta=0.001,
    checkpoint_interval=5,
    loss='mse_pearson',
    finetune_from_checkpoint=None,
    profile: bool = False,
    amp: bool = False,
    lambda_consistency: float = 0.1,
    mpnn_hidden: int = 128,
    mpnn_steps: int = 2,
    dimenet_hidden: int = 128,
    dimenet_blocks: int = 3
):
    print(f"\nRunning fold {k+1}/{len(splits)}")

    writer = SummaryWriter(log_dir=f'{save_dir}/runs/fold_{k+1}')

    dataset_train, dataset_val, dataset_test = splits[k]
    
    print(f"Training set: {len(dataset_train)} samples")
    print(f"Validation set: {len(dataset_val)} samples")
    print(f"Test set: {len(dataset_test)} samples")

    num_workers_train = int(args.num_workers_train)
    num_workers_eval = int(args.num_workers_eval)
    if num_workers_train < 0:
        raise ValueError(f"--num-workers-train must be >= 0, got {num_workers_train}")
    if num_workers_eval < 0:
        raise ValueError(f"--num-workers-eval must be >= 0, got {num_workers_eval}")

    def _loader_kwargs(num_workers: int, prefetch_factor: int) -> dict:
        kwargs = {
            'num_workers': num_workers,
            'pin_memory': False,
            'persistent_workers': False,
        }
        if num_workers > 0:
            kwargs['prefetch_factor'] = prefetch_factor
        return kwargs

    train_loader_kwargs = _loader_kwargs(num_workers_train, prefetch_factor=4)
    eval_loader_kwargs = _loader_kwargs(num_workers_eval, prefetch_factor=2)
    
    # Optional GT-kNN batching to include impostors per batch
    if args.use_gt_knn_batches:
        print(f"Precomputing GT kNN graph for batching (k={args.gt_knn_k})...")
        # Build y_true and masks for train set
        ys = torch.stack([d.transmittances_masked for d in dataset_train.data])  # [N,L]
        ms = torch.stack([d.mask for d in dataset_train.data])                   # [N,L]
        ys = ys.float(); ms = ms.float()
        # Normalize rows under mask
        ysn = ys * ms
        ysn = ysn / (ysn.norm(dim=1, keepdim=True).clamp_min(1e-8))
        # Cosine among GT under their own masks
        G = ysn @ ysn.T
        G.fill_diagonal_(-1.0)
        # Precompute top-k neighbors per index
        k_eff = max(1, min(int(args.gt_knn_k), ys.size(0) - 1))
        nn_vals, nn_idx = torch.topk(G, k=k_eff, dim=1)

        import math
        class GTKnnBatchSampler(torch.utils.data.Sampler):
            """
            Emits ~ceil(N/batch_size) batches per epoch.
            Each batch: an anchor not yet used + its top GT neighbors not yet used,
            then backfilled with random unused samples to reach batch_size (no duplicates).
            """
            def __init__(self, N: int, batch_size: int, nn_idx: torch.Tensor):
                self.N = int(N)
                self.batch_size = int(batch_size)
                self.nn_idx = nn_idx.cpu()
            def __iter__(self):
                import random
                order = list(range(self.N))
                random.shuffle(order)
                used = set()
                ptr = 0
                while len(used) < self.N:
                    # pick next unused anchor
                    while ptr < self.N and order[ptr] in used:
                        ptr += 1
                    if ptr >= self.N:
                        break
                    anchor = order[ptr]
                    ptr += 1
                    batch = [anchor]
                    used.add(anchor)
                    # add GT neighbors not yet used
                    for j in self.nn_idx[anchor].tolist():
                        if len(batch) >= self.batch_size:
                            break
                        if j not in used:
                            batch.append(j)
                            used.add(j)
                    # backfill with random unused indices
                    bi = ptr
                    while len(batch) < self.batch_size and len(used) < self.N:
                        while bi < self.N and order[bi] in used:
                            bi += 1
                        if bi >= self.N:
                            # wrap once over all indices to try to fill
                            for j in range(self.N):
                                if len(batch) >= self.batch_size:
                                    break
                                if j not in used:
                                    batch.append(j)
                                    used.add(j)
                            break
                        cand = order[bi]
                        bi += 1
                        batch.append(cand)
                        used.add(cand)
                    yield batch
            def __len__(self):
                return math.ceil(self.N / max(1, self.batch_size))

        sampler = GTKnnBatchSampler(len(dataset_train), batch_size, nn_idx)
        loader_train = DataLoader(dataset_train,
                                  batch_sampler=sampler,
                                  collate_fn=collate,
                                  **train_loader_kwargs)
    else:
        loader_train = DataLoader(dataset_train,
                                  batch_size=batch_size,
                                  shuffle=True,
                                  collate_fn=collate,
                                  **train_loader_kwargs)
    loader_val = DataLoader(dataset_val, 
                        batch_size=batch_size, 
                        collate_fn=collate,
                        **eval_loader_kwargs
                    )
    loader_test = DataLoader(dataset_test, 
                        batch_size=batch_size, 
                        collate_fn=collate,
                        **eval_loader_kwargs
                    )

    mol_encoder = load_encoder(
        encoder,
        dataset_train,
        dim_emb,
        dim_state_emb,
        mpnn_hidden=mpnn_hidden,
        mpnn_steps=mpnn_steps,
        dimenet_hidden=dimenet_hidden,
        dimenet_blocks=dimenet_blocks,
        painn_hidden=args.painn_hidden,
        painn_interactions=args.painn_interactions,
        painn_num_rbf=args.painn_rbf,
        painn_cutoff=args.painn_cutoff,
        painn_max_neighbors=args.painn_max_neighbors
    )
    
    # Check for CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = PASGeN(mol_encoder, dataset_train.dim_state_encoding, dim_emb, dim_state_emb,
                dataset_train.len_spect, loss=loss).to(device)
    _configure_state_encoder(model, args.phase_agnostic)
    # Configure retrieval-aware term if requested
    try:
        model.set_retrieval_config(
            mode=args.retrieval_loss,
            lambda_retrieval=args.lambda_retrieval,
            k=args.ret_k,
            alpha=args.ret_alpha,
            eps=args.ret_eps,
            tau=args.ret_tau,
            tau_gt=args.ret_tau_gt,
        )
        if args.retrieval_loss and args.retrieval_loss.lower() != 'none' and args.lambda_retrieval > 0:
            print(f"Enabled retrieval loss: {args.retrieval_loss} (lambda={args.lambda_retrieval})")
    except Exception as e:
        print(f"Failed to set retrieval config: {e}")
    
    resolved_checkpoint = None
    if finetune_from_checkpoint:
        candidate = finetune_from_checkpoint
        if os.path.isdir(candidate):
            candidate = os.path.join(candidate, f"model_{args.model_name}_{k+1}_best.pt")
        elif "{" in candidate:
            try:
                candidate = candidate.format(
                    fold=k + 1,
                    fold0=k,
                    model=args.model_name,
                    model_name=args.model_name,
                )
            except Exception as e:
                print(f"Warning: could not format checkpoint template '{finetune_from_checkpoint}': {e}")
                candidate = finetune_from_checkpoint
        resolved_checkpoint = candidate

    print(f"Finetune from checkpoint (resolved): {resolved_checkpoint}")
    print(f"Finetune from checkpoint provided: {resolved_checkpoint is not None}")
    if resolved_checkpoint:
        if not os.path.exists(resolved_checkpoint):
            print(f"Error: resolved checkpoint does not exist: {resolved_checkpoint}")
            sys.exit(1)
        try:
            model.load_state_dict(torch.load(resolved_checkpoint))
            _configure_state_encoder(model, args.phase_agnostic)
            print(f"Loaded checkpoint: {resolved_checkpoint}")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            sys.exit(1)

    total, trainable = count_parameters(model)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}\n")

    # Early stopping parameters
    best_loss = float('inf')
    counter = 0
    best_model_state = None
    early_stop = False
    start_epoch = 0

    optimizer = build_optimizer(model, lr=args.lr)
    scheduler = None

    # Resume from checkpoint if requested
    if resume:
        latest_checkpoint = find_latest_checkpoint(model_name, k, save_dir)
        if latest_checkpoint:
            start_epoch, best_loss, counter, best_model_state = load_checkpoint(
                latest_checkpoint, model, optimizer, device)
            _configure_state_encoder(model, args.phase_agnostic)
            _assert_finite_state_dict(model.state_dict(), label="Loaded model state from checkpoint")
            if best_model_state is not None:
                _assert_finite_state_dict(best_model_state, label="Loaded best_model_state from checkpoint")
            print(f"Resuming from epoch {start_epoch+1} with best validation loss: {best_loss:.4f}")
        else:
            print("No checkpoint found, starting from scratch.")

    # Add a flag to track completion status
    status_file = os.path.join(save_dir, f'fold_{k+1}_status.json')
    with open(status_file, 'w') as f:
        json.dump({'status': 'running', 'fold': k+1}, f)
    
    # Training loop

    # print the loss before training
    loss_train = model.validate(loader_train)
    print(f'Initial train loss: {loss_train:.4f}')

    for epoch in range(start_epoch, num_epochs):
        # Train
        model.train()
        t_epoch0 = time.perf_counter()
        loss_train = model.fit(loader_train, optimizer, scheduler, lambda_consistency=lambda_consistency, profile=profile, use_amp=amp)
        _assert_finite_state_dict(model.state_dict(), label=f"Model state after epoch {epoch + 1}")

        current_lrs = [g['lr'] for g in optimizer.param_groups]
        writer.add_text("LRs", str(current_lrs), epoch)


        avg_val_loss = model.validate(loader_val, profile=profile, use_amp=amp)

        t_epoch1 = time.perf_counter()
        epoch_secs = t_epoch1 - t_epoch0

        print(f'Epoch [{epoch + 1}/{num_epochs}] Train loss: {loss_train:.4f}, Val loss: {avg_val_loss:.4f}')
        print(f'Epoch timing: total {epoch_secs:.2f}s')

        # If profiling is enabled, emit a concise breakdown
        prof = getattr(model, '_last_profile', None) if profile else None
        if prof:
            def fmt(d):
                return f"avg={d['avg']*1000:.1f}ms p95={d['p95']*1000:.1f}ms"
            parts = [
                f"wait_next({fmt(prof['wait_next'])})",
                f"h2d({fmt(prof['h2d'])})",
                f"fwd1({fmt(prof['fwd1'])})",
                f"fwd2({fmt(prof['fwd2'])})",
                f"loss({fmt(prof['loss'])})",
                f"bwd({fmt(prof['bwd'])})",
                f"opt({fmt(prof['opt'])})",
            ]
            io = prof.get('dataset_io')
            if io:
                parts.append(
                    f"io(loads={io['loads']}, time={io['time_s']:.2f}s, hit={io['cache_hit_rate']*100:.1f}% , thr={io['throughput_mb_s']:.1f}MB/s)"
                )
            print(' | '.join(parts))

        writer.add_scalar('Train loss', loss_train, epoch)
        writer.add_scalar('Val loss', avg_val_loss, epoch)

        if epoch % 20 == 0:
            # Safe histogram logging to avoid TensorBoard crashes on empty/NaN tensors
            def _safe_hist(tag: str, tensor: torch.Tensor):
                try:
                    if tensor is None:
                        return
                    t = tensor.detach()
                    # Skip empty tensors
                    if t.numel() == 0:
                        return
                    # Flatten and move to CPU as float32
                    t = t.to(dtype=torch.float32, device='cpu').view(-1)
                    # Skip if all values are non-finite (NaN/Inf)
                    if not torch.isfinite(t).any():
                        return
                    # Convert to numpy for TensorBoard histogram
                    writer.add_histogram(tag, t.numpy(), epoch)
                except Exception as e:
                    print(f"Skip histogram {tag}: {e}")

            for name, param in model.named_parameters():
                _safe_hist(f'Weights/{name}', param)
                if getattr(param, 'grad', None) is not None:
                    _safe_hist(f'Gradients/{name}', param.grad)

        # Check if validation loss improved
        if avg_val_loss < best_loss - min_delta:
            best_loss = avg_val_loss
            counter = 0
            best_model_state = _clone_state_dict(model.state_dict())
            _assert_finite_state_dict(best_model_state, label=f"Best model state at epoch {epoch + 1}")
            print(f"New best validation loss: {best_loss:.4f}")
        else:
            counter += 1
            print(f"No improvement for {counter} epochs. Best validation loss: {best_loss:.4f}")
            
            if counter >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs")
                early_stop = True
                
        # Save checkpoints every checkpoint_interval epochs
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = save_checkpoint(
                model, 
                optimizer, 
                epoch, 
                k, 
                model_name, 
                best_loss, 
                counter, 
                best_model_state, 
                scheduler,
                checkpoint_dir=save_dir
            )
            print(f"Checkpoint saved at {checkpoint_path}")
        
        
        # Break if early stopping triggered
        if early_stop:
            break
    
    # Save final checkpoint if not already saved
    if (epoch + 1) % checkpoint_interval != 0:
        checkpoint_path = save_checkpoint(
            model, optimizer, epoch, k, model_name, 
            best_loss, counter, best_model_state,
            scheduler,
            checkpoint_dir=save_dir
        )
        print(f"Final checkpoint saved at {checkpoint_path}")
    
    # Load best model for evaluation
    if best_model_state is not None:
        _assert_finite_state_dict(best_model_state, label="Final best model state before save")
        model.load_state_dict(best_model_state)
        _configure_state_encoder(model, args.phase_agnostic)
        best_model_path = os.path.join(save_dir, f'model_{model_name}_{k+1}_best.pt')
        torch.save(best_model_state, best_model_path)
        print(f"Best model saved with validation loss: {best_loss:.4f}")
        
    # Evaluate and save predictions
    print("Generating predictions...")
    model.eval()
    
    preds_test = model.predict(loader_test)
    avg_preds_loss = model.validate(loader_test)

    print(f"Test loss: {avg_preds_loss:.4f}")
    
    for i in tqdm(range(preds_test.shape[0]), desc="Saving predictions"):
        data = dataset_test.data[i]
        preds_dir = os.path.join(save_dir, f'fold_{k+1}_preds_ir_spectrum_{model_name}/{data.data_id}')
        os.makedirs(preds_dir, exist_ok=True)
        
        state_label = IDX_TO_STATE[torch.argmax(data.state_encoding).item()]

        test_y_i = np.asarray(preds_test[i].numpy())
        mask_bool = data.mask.cpu().numpy().astype(bool)
        test_y_i = np.asarray(test_y_i)
        test_y_i[~mask_bool] = 0.0

        true_y_i = data.transmittances_masked.cpu().numpy()

        # normalize both test and true using pracht procedure
        test_y_i = normalize_pracht(data.wavenumbers, test_y_i, mask_bool)

        true_y_i = normalize_pracht(data.wavenumbers, true_y_i, mask_bool)

        if i % 10 == 0:
            fname = f'{data.data_id}_{state_label}.png'
            data.draw_prediction(preds_dir, fname, test_y_i, true_y_i)

        ir_pred = {
            'x': data.wavenumbers.tolist(),
            'y_true': true_y_i.tolist(),
            'y_pred': test_y_i.tolist()
        }
        
        if hasattr(data, 'mask'):
            ir_pred['mask'] = data.mask.tolist()
            
        if hasattr(data, 'prep_method'):
            ir_pred['prep_method'] = data.prep_method
        
        json_filename = f'{preds_dir}/{data.data_id}_{state_label}.json'
        with open(json_filename, 'w') as file:
            json.dump(ir_pred, file)
    
    with open(status_file, 'w') as f:
        json.dump({'status': 'completed', 'fold': k+1}, f)
        
    print(f"Fold {k+1} complete. Predictions saved.")

    writer.close()

    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--load_dataset_from_pickle', type=str, default=None, help='Path to pickle file from which to load dataset')
    parser.add_argument('--num-folds', type=int, default=5, help='Number of folds')
    parser.add_argument('--resume', action='store_true', help='Resume training from the latest checkpoint')
    parser.add_argument('--save-dir', type=str, default='save', help='Directory where model checkpoints and output will be saved')
    parser.add_argument('--encoder', choices=['mpnn', 'dimenet', 'painn'], default='mpnn', help='Encoder to use')
    parser.add_argument('--geom-dir', type=str, help='Directory where geometry files are stored')
    parser.add_argument('--geometry-tag', type=str, default='xtb', help='Select processed geometry variant (e.g. xtb, mmff)')
    parser.add_argument('--metadata', type=str, help='Path to metadata file')
    parser.add_argument('--spectra-dir', type=str, help='Path to IR spectrum file')
    parser.add_argument('--all-conformers', action='store_true', help='Use all conformers')
    parser.add_argument('--augment', action='store_true', help='Apply spectral data augmentation during training')
    parser.add_argument('--random-seed', type=int, default=0, help='Random seed')
    parser.add_argument('--fixed-test-ids', type=str, default=None, help='CSV file listing IR IDs reserved for the test set (column name e.g. id_num)')
    parser.add_argument('--fold-split-dir', type=str, default=None, help='Reuse existing fold_{k}_smiles.json splits from the provided directory')
    parser.add_argument('--model-name', type=str, default='normalized_pracht', help='Model name')
    parser.add_argument('--loss', choices=['sid', 'mse_pearson', 'cosine', 'cosine_mse'], default='mse_pearson', help='Loss function to use')
    # Retrieval-aware loss options (in addition to --loss)
    parser.add_argument('--retrieval-loss', choices=['none', 'imp', 'kl'], default='none', help='Add retrieval-aware term: impostor-aware margin (imp) or listwise KL (kl)')
    parser.add_argument('--lambda-retrieval', type=float, default=0.3, help='Weight for retrieval-aware loss term')
    parser.add_argument('--ret-k', type=int, default=5, help='Top-k negatives for impostor-aware margin')
    parser.add_argument('--ret-alpha', type=float, default=0.4, help='Alpha for adaptive margin')
    parser.add_argument('--ret-eps', type=float, default=0.005, help='Epsilon for adaptive margin floor')
    parser.add_argument('--ret-tau', type=float, default=0.2, help='Temperature for predicted similarity softmax')
    parser.add_argument('--ret-tau-gt', type=float, default=0.2, help='Temperature for GT similarity soft labels')
    # Batch construction using GT kNN to surface impostors
    parser.add_argument('--use-gt-knn-batches', action='store_true', help='Construct training batches from GT nearest neighbors')
    parser.add_argument('--gt-knn-k', type=int, default=10, help='Number of GT neighbors to include when building batches')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--num-workers-train', type=int, default=4, help='DataLoader workers for training batches')
    parser.add_argument('--num-workers-eval', type=int, default=2, help='DataLoader workers for validation/test batches')
    parser.add_argument('--dim-emb', type=int, default=128, help='Dimensionality of embedding')
    parser.add_argument('--dim-state-emb', type=int, default=16, help='Dimensionality of state embedding')
    parser.add_argument('--mpnn-hidden', type=int, default=128, help='Hidden dimensionality for the MPNN encoder')
    parser.add_argument('--mpnn-steps', type=int, default=2, help='Message passing steps for the MPNN encoder')
    parser.add_argument('--dimenet-hidden', type=int, default=128, help='Hidden dimensionality for the DimeNet++ encoder')
    parser.add_argument('--dimenet-blocks', type=int, default=3, help='Number of interaction blocks for the DimeNet++ encoder')
    parser.add_argument('--painn-hidden', type=int, default=128, help='Hidden dimensionality for the PAINN encoder')
    parser.add_argument('--painn-interactions', type=int, default=3, help='Number of PAINN interaction layers')
    parser.add_argument('--painn-rbf', type=int, default=64, help='Number of radial basis functions for PAINN')
    parser.add_argument('--painn-cutoff', type=float, default=5.0, help='Cutoff distance (Å) for PAINN radius graph')
    parser.add_argument('--painn-max-neighbors', type=int, default=None, help='Optional cap on PAINN neighbors per node')
    parser.add_argument('--num-epochs', type=int, default=1500, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-4, help='Optimizer learning rate')
    parser.add_argument('--checkpoint-interval', type=int, default=5, help='Checkpoint interval')
    parser.add_argument('--profile', action='store_true', help='Enable per-epoch timing and I/O profiling')
    parser.add_argument('--lambda-consistency', type=float, default=0.1, help='Weight for consistency loss between two augmented predictions')
    parser.add_argument('--amp', action='store_true', help='Enable automatic mixed precision (AMP) for training/validation')
    parser.add_argument('--tf32', dest='tf32', action='store_true', help='Enable TF32 on Ampere GPUs for matmul/cudnn')
    parser.add_argument('--no-tf32', dest='tf32', action='store_false', help='Disable TF32 on Ampere GPUs for matmul/cudnn')
    parser.set_defaults(tf32=True)
    parser.add_argument('--cudnn-benchmark', dest='cudnn_benchmark', action='store_true', help='Enable cuDNN benchmark for faster kernels')
    parser.add_argument('--no-cudnn-benchmark', dest='cudnn_benchmark', action='store_false', help='Disable cuDNN benchmark for deterministic kernel selection')
    parser.set_defaults(cudnn_benchmark=True)
    parser.add_argument('--patience', type=int, default=40, help='Early stopping patience')
    parser.add_argument('--min-delta', type=float, default=0.0001, help='Early stopping min delta')
    parser.add_argument('--finetune-from-checkpoint', type=str, default=None, help='Finetune from checkpoint')
    parser.add_argument('--save-spectra', action='store_true', default=True, help='When resuming, regenerate and save test spectra images for completed folds')
    parser.add_argument('--wavenum-min', type=int, default=500, help='Minimum wavenumber')
    parser.add_argument('--wavenum-max', type=int, default=3500, help='Maximum wavenumber')
    parser.add_argument('--chemprop', action='store_true', help='Use chemprop calculated dataset')
    parser.add_argument('--total-limit', type=int, default=None, help='Total limit')
    parser.add_argument('--phase-agnostic', action='store_true', help='Zero and freeze the state embedding to disable phase information')
    args = parser.parse_args()

    # Setup logging before any other operations
    log_file = os.path.join(args.save_dir, 'run_pasgen.log')
    # Ensure unbuffered output
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
    # Save the original stdout to restore later
    original_stdout = sys.stdout
    # Redirect stdout through our logger
    sys.stdout = TeeLogger(log_file)

    try:
        print(f"Starting execution - output logged to {os.path.abspath(log_file)}")
        print("-" * 50)
        # Backend speed knobs
        if torch.cuda.is_available():
            if args.tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                try:
                    torch.set_float32_matmul_precision('high')
                except Exception:
                    pass
            else:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            if args.cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
            else:
                torch.backends.cudnn.benchmark = False
        print(f"AMP: {args.amp}, TF32: {getattr(torch.backends.cuda.matmul, 'allow_tf32', None)}, cuDNN benchmark: {torch.backends.cudnn.benchmark}")

        # Create directories
        save_dir = args.save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Configuration
        model_name = args.model_name
        random_seed = args.random_seed
        requested_folds = args.num_folds
        num_folds = requested_folds
        if args.fixed_test_ids and num_folds != 1:
            print('Fixed test IDs supplied; overriding number of folds to 1.')
            num_folds = 1
        batch_size = args.batch_size
        num_workers_train = args.num_workers_train
        num_workers_eval = args.num_workers_eval
        dim_emb = args.dim_emb
        dim_state_emb = args.dim_state_emb
        mpnn_hidden = args.mpnn_hidden
        mpnn_steps = args.mpnn_steps
        dimenet_hidden = args.dimenet_hidden
        dimenet_blocks = args.dimenet_blocks
        num_epochs = args.num_epochs
        checkpoint_interval = args.checkpoint_interval
        loss = args.loss

        all_conformers = args.all_conformers
        chemprop = args.chemprop
        geom_dir = args.geom_dir
        metadata = args.metadata
        spectra_dir = args.spectra_dir
        encoder = args.encoder
        augment = args.augment
        wavenum_min = args.wavenum_min
        wavenum_max = args.wavenum_max
        total_limit = args.total_limit
        resume = args.resume
        load_dataset_from_pickle = args.load_dataset_from_pickle
        finetune_from_checkpoint = args.finetune_from_checkpoint
        geometry_tag = (args.geometry_tag or 'xtb')
        # early stopping patience and min delta
        patience = args.patience
        min_delta = args.min_delta

        snapshot_run(save_dir, args, metadata)

        print(f'----------- Settings ------------')
        print(f'Model name: {model_name}')
        print(f'Random seed: {random_seed}')
        print(f'Requested number of folds: {requested_folds}')
        if num_folds != requested_folds:
            print(f'Effective number of folds after overrides: {num_folds}')
        print(f'Batch size: {batch_size}')
        print(f'Train DataLoader workers: {num_workers_train}')
        print(f'Eval DataLoader workers: {num_workers_eval}')
        print(f'Dimensionality of embedding: {dim_emb}')
        print(f'Dimensionality of state embedding: {dim_state_emb}')
        print(f'MPNN hidden size: {mpnn_hidden}')
        print(f'MPNN message steps: {mpnn_steps}')
        print(f'DimeNet++ hidden size: {dimenet_hidden}')
        print(f'DimeNet++ blocks: {dimenet_blocks}')
        print(f'Maximum number of epochs: {num_epochs}')
        print(f'Loss function: {loss}')
        print(f'Learning rate: {args.lr}')
        print(f'Checkpoint interval: {checkpoint_interval}')
        print(f'Early stopping patience: {patience}')
        print(f'Early stopping min delta: {min_delta}')
        print(f'All conformers: {all_conformers}')
        print(f'Encoder: {encoder}')
        print(f'Geometry directory: {geom_dir}')
        print(f'Geometry tag: {geometry_tag}')
        print(f'Augment: {augment}')
        print(f'Minimum wavenumber: {wavenum_min}')
        print(f'Maximum wavenumber: {wavenum_max}')
        print(f'Resume: {resume}')
        print(f'Load dataset from pickle: {load_dataset_from_pickle}')
        print(f'Save directory: {save_dir}')
        print(f'Finetune from checkpoint: {finetune_from_checkpoint}')
        print(f'----------------------------------')
        

        # State mapping
        IDX_TO_STATE = {0: 'SOLID', 1: 'LIQUID', 2: 'GAS'}

        # Configure conformer handling and consistency regularization based on encoder
        first_conf_only = (encoder == 'mpnn')
        train_consistency = False if encoder == 'mpnn' else True

        # Load data
        print("Loading element attributes...")
        elem_attrs = load_elem_attrs('assets/embeddings/matscholar-embedding.json')

        print("Loading dataset...")
        if load_dataset_from_pickle:
            dataset = pickle.load(open(load_dataset_from_pickle, 'rb'))
        else:
            # if encoder in {'schnet3d', 'dimenet', 'cascade'}:
            #     dimension = '3d'
            # elif encoder in {'mpnn'}:
            #     dimension = '2d'
            # elif encoder in {'mixture', 'consensus'}:
            #     dimension = 'fused'
            # else:
            #     raise ValueError(f"Unknown encoder: {encoder}")
            dimension = 'fused'
            dataset = load_dataset(
                path_metadata=metadata,
                path_ir_spect=spectra_dir,
                idx_inchi=3,  # Column index of InChI in the metadata file
                idx_ir_id=0,   
                idx_cas=1,
                idx_inchikey=4,
                idx_smiles=5,
                elem_attrs=elem_attrs,
                dimension=dimension,
                geom_dir=geom_dir,
                all_conformers=all_conformers,
                consensus= (encoder == 'consensus'),
                augment=augment,
                wavenum_min=wavenum_min,
                wavenum_max=wavenum_max,
                chemprop=chemprop,
                total_limit=total_limit,
                bohr=False,
                first_conf_only=first_conf_only,
                consistency=train_consistency,
                geometry_tag=geometry_tag
            )
            # save dataset to pickle
            os.makedirs(f'{encoder}_dataset', exist_ok=True)
            pickle.dump(dataset, open(f'{encoder}_dataset/dataset_{model_name}.pickle', 'wb'))
        

        if len(dataset) == 0:
            print("Dataset is empty. Exiting.")
            sys.exit(1)

        print(f"Dataset loaded with {len(dataset)} samples")

        def _normalize_data_id(value) -> str:
            if value is None:
                raise ValueError("Encountered entry without an id_number in the precomputed splits")
            if isinstance(value, str):
                value = value.strip()
                if not value:
                    raise ValueError("Encountered blank id_number in the precomputed splits")
            try:
                return str(int(value))
            except (TypeError, ValueError):
                return str(value)

        def _build_splits_from_dir(split_dir: Path, expected_folds: int):
            if not split_dir.is_dir():
                raise FileNotFoundError(f"Provided fold split directory does not exist: {split_dir}")
            print(f"Loading precomputed fold splits from {split_dir}")
            split_files = sorted(split_dir.glob("fold_*_smiles.json"))
            if not split_files:
                raise ValueError(f"No fold_{{k}}_smiles.json files found in {split_dir}")
            if expected_folds > len(split_files):
                raise ValueError(
                    f"Requested {expected_folds} folds but only found {len(split_files)} precomputed splits in {split_dir}"
                )

            id_to_index: dict[str, int] = {}
            for idx, mol in enumerate(dataset.data):
                try:
                    norm_id = _normalize_data_id(mol.data_id)
                except Exception as exc:
                    raise ValueError(f"Failed to normalise dataset id for index {idx}: {exc}") from exc
                id_to_index[norm_id] = idx

            splits_local = []
            for fold_idx in range(expected_folds):
                fold_file = split_dir / f"fold_{fold_idx + 1}_smiles.json"
                if not fold_file.exists():
                    raise FileNotFoundError(f"Expected split file missing: {fold_file}")
                with open(fold_file) as f:
                    fold_payload = json.load(f)

                def _indices_for(section: str) -> list[int]:
                    entries = fold_payload.get(section, [])
                    indices: list[int] = []
                    missing: list[str] = []
                    for entry in entries:
                        data_id = entry.get("id_number")
                        norm_id = _normalize_data_id(data_id)
                        idx = id_to_index.get(norm_id)
                        if idx is None:
                            missing.append(norm_id)
                        else:
                            indices.append(idx)
                    if missing:
                        preview = ", ".join(missing[:10])
                        if len(missing) > 10:
                            preview += ", ..."
                        raise ValueError(
                            f"Fold {fold_idx + 1} section '{section}' references {len(missing)} IDs not present "
                            f"in the dataset: {preview}"
                        )
                    return indices

                train_indices = _indices_for("train")
                val_indices = _indices_for("validation")
                test_indices = _indices_for("test")

                train_dataset = IRDataset(
                    [dataset.data[i] for i in train_indices],
                    train=True,
                    consistency=train_consistency,
                    augment=augment,
                    first_conf_only=first_conf_only,
                )
                val_dataset = IRDataset(
                    [dataset.data[i] for i in val_indices],
                    train=False,
                    consistency=False,
                    augment=False,
                    first_conf_only=first_conf_only,
                )
                test_dataset = IRDataset(
                    [dataset.data[i] for i in test_indices],
                    train=False,
                    consistency=False,
                    augment=False,
                    first_conf_only=first_conf_only,
                )

                print(
                    f"Loaded fold {fold_idx + 1} split: "
                    f"train={len(train_dataset)}, validation={len(val_dataset)}, test={len(test_dataset)}"
                )
                splits_local.append((train_dataset, val_dataset, test_dataset))

            return splits_local

        # Create train/val/test splits
        print("Creating train/val/test splits...")
        if args.fold_split_dir and args.fixed_test_ids:
            raise ValueError("Cannot use --fold-split-dir together with --fixed-test-ids")
        if args.fold_split_dir:
            splits = _build_splits_from_dir(Path(args.fold_split_dir), num_folds)
        elif args.fixed_test_ids:
            fixed_ids = _load_fixed_test_ids(args.fixed_test_ids)
            splits = _build_fixed_test_split(
                dataset,
                fixed_ids,
                random_seed=random_seed,
                augment=augment,
                consistency_train=train_consistency,
                first_conf_only=first_conf_only,
            )
        else:
            splits = get_train_val_test_splits_inchikey(
                dataset,
                save_dir,
                num_folds=num_folds,
                random_seed=random_seed,
                augment=augment,
                IDX_TO_STATE=IDX_TO_STATE,
                consistency_train=train_consistency,
                first_conf_only=first_conf_only,
            )

        num_folds = len(splits)
        print(f"Prepared {num_folds} fold(s) for training")
        os.makedirs(f'{encoder}_dataset', exist_ok=True)
        pickle.dump(splits, open(f'{encoder}_dataset/splits_{model_name}.pickle', 'wb'))

        
        # Helper to regenerate spectra for a completed fold
        def _regenerate_fold_spectra(k, *, log_timing: bool = False):
            dataset_train, dataset_val, dataset_test = splits[k]
            regen_eval_loader_kwargs = {
                'num_workers': int(num_workers_eval),
                'pin_memory': False,
                'persistent_workers': False,
            }
            if regen_eval_loader_kwargs['num_workers'] < 0:
                raise ValueError(f"--num-workers-eval must be >= 0, got {regen_eval_loader_kwargs['num_workers']}")
            if regen_eval_loader_kwargs['num_workers'] > 0:
                regen_eval_loader_kwargs['prefetch_factor'] = 2
            # Build DataLoader for test
            loader_test = DataLoader(dataset_test,
                                     batch_size=batch_size,
                                     collate_fn=collate,
                                     **regen_eval_loader_kwargs)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            mol_encoder = load_encoder(
                encoder,
                dataset_train,
                dim_emb,
                dim_state_emb,
                mpnn_hidden=mpnn_hidden,
                mpnn_steps=mpnn_steps,
                dimenet_hidden=dimenet_hidden,
                dimenet_blocks=dimenet_blocks,
                painn_hidden=args.painn_hidden,
                painn_interactions=args.painn_interactions,
                painn_num_rbf=args.painn_rbf,
                painn_cutoff=args.painn_cutoff,
                painn_max_neighbors=args.painn_max_neighbors
            )
            model = PASGeN(mol_encoder, dataset_train.dim_state_encoding, dim_emb, dim_state_emb,
                           dataset_train.len_spect, loss=loss).to(device)
            _configure_state_encoder(model, args.phase_agnostic)
            best_model_path = os.path.join(save_dir, f'model_{model_name}_{k+1}_best.pt')
            latest_ckpt = find_latest_checkpoint(model_name, k, save_dir)
            loaded = False
            if os.path.isfile(best_model_path):
                try:
                    state = torch.load(best_model_path, map_location=device)
                    model.load_state_dict(state)
                    _configure_state_encoder(model, args.phase_agnostic)
                    loaded = True
                    print(f"[Fold {k+1}] Loaded best model: {best_model_path}")
                except Exception as e:
                    print(f"[Fold {k+1}] Failed to load best model: {e}")
            if not loaded and latest_ckpt:
                try:
                    # create dummy optimizer for API, will be overwritten by best_model_state
                    _ = torch.optim.Adam(model.parameters(), lr=1e-3)
                    _, _, _, best_state = load_checkpoint(latest_ckpt, model, _, device)
                    _configure_state_encoder(model, args.phase_agnostic)
                    if best_state is not None:
                        model.load_state_dict(best_state)
                        _configure_state_encoder(model, args.phase_agnostic)
                        loaded = True
                        print(f"[Fold {k+1}] Loaded from checkpoint: {latest_ckpt}")
                except Exception as e:
                    print(f"[Fold {k+1}] Failed to load checkpoint: {e}")
            if not loaded:
                print(f"[Fold {k+1}] No saved model found; skipping spectra regeneration.")
                return
            # Predict and save
            model.eval()
            if log_timing and device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds_test = model.predict(loader_test)
            if log_timing and device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            avg_preds_loss = model.validate(loader_test)
            print(f"[Fold {k+1}] Regenerated test loss: {avg_preds_loss:.4f}")
            if log_timing:
                elapsed = t1 - t0
                num_samples = len(dataset_test)
                per_sample = elapsed / num_samples if num_samples else float('nan')
                print(
                    f"[Fold {k+1}] Inference time: {elapsed:.2f}s for {num_samples} samples "
                    f"(per-sample {per_sample:.4f}s)"
                )
            for i in tqdm(range(preds_test.shape[0]), desc=f"Saving predictions (fold {k+1})"):
                data = dataset_test.data[i]
                preds_dir = os.path.join(save_dir, f'preds_ir_spectrum_{model_name}/{data.data_id}')
                os.makedirs(preds_dir, exist_ok=True)
                state_label = IDX_TO_STATE[torch.argmax(data.state_encoding).item()]
                test_y_i = np.asarray(preds_test[i].numpy())
                mask_bool = data.mask.cpu().numpy().astype(bool)
                test_y_i[~mask_bool] = 0.0

                true_y_i = data.transmittances_masked.cpu().numpy()

                # normalize both test and true using pracht procedure
                test_y_i = normalize_pracht(data.wavenumbers, test_y_i, mask_bool)

                true_y_i = normalize_pracht(data.wavenumbers, true_y_i, mask_bool)
                fname = f'{data.data_id}_{state_label}.png'
                data.draw_prediction(preds_dir, fname, test_y_i, true_y_i)
                ir_pred = {
                    'x': data.wavenumbers.tolist(),
                    'y_true': true_y_i.tolist(),
                    'y_pred': test_y_i.tolist()
                }
                if hasattr(data, 'mask'):
                    ir_pred['mask'] = data.mask.tolist()
                if hasattr(data, 'prep_method'):
                    ir_pred['prep_method'] = data.prep_method
                json_filename = f'{preds_dir}/{data.data_id}_{state_label}.json'
                with open(json_filename, 'w') as file:
                    json.dump(ir_pred, file)

        # Check if we're resuming training
        if resume:
            print("Resuming training from the latest checkpoint...")
            
            # Find the next fold to train
            next_fold = 0
            for k in range(num_folds):
                status_file = os.path.join(save_dir, f'fold_{k+1}_status.json')
                if os.path.exists(status_file):
                    with open(status_file, 'r') as f:
                        status = json.load(f)
                        if status['status'] == 'completed':
                            print(f"Fold {k+1} is already completed, skipping training")
                            if args.save_spectra:
                                print(f"--save-spectra set: regenerating spectra for fold {k+1}")
                                _regenerate_fold_spectra(k, log_timing=True)
                            next_fold = k + 1
                        else:
                            print(f"Fold {k+1} was interrupted, resuming")
                            break
                else:
                    print(f"Starting from fold {k+1}")
                    break
            
            for k in range(next_fold, num_folds):
                train_fold(
                    k,
                    splits,
                    model_name,
                    batch_size,
                    dim_emb,
                    dim_state_emb,
                    num_epochs,
                    save_dir,
                    resume=True,
                    checkpoint_interval=checkpoint_interval,
                    patience=patience,
                    min_delta=min_delta,
                    loss=loss,
                    finetune_from_checkpoint=finetune_from_checkpoint,
                    profile=args.profile,
                    amp=args.amp,
                    lambda_consistency=args.lambda_consistency,
                    mpnn_hidden=mpnn_hidden,
                    mpnn_steps=mpnn_steps,
                    dimenet_hidden=dimenet_hidden,
                    dimenet_blocks=dimenet_blocks
                )
        else:
            # For each fold
            for k in range(num_folds):
                train_fold(
                    k,
                    splits,
                    model_name,
                    batch_size,
                    dim_emb,
                    dim_state_emb,
                    num_epochs,
                    save_dir,
                    resume=False,
                    checkpoint_interval=checkpoint_interval,
                    patience=patience,
                    min_delta=min_delta,
                    loss=loss,
                    finetune_from_checkpoint=finetune_from_checkpoint,
                    profile=args.profile,
                    amp=args.amp,
                    lambda_consistency=args.lambda_consistency,
                    mpnn_hidden=mpnn_hidden,
                    mpnn_steps=mpnn_steps,
                    dimenet_hidden=dimenet_hidden,
                    dimenet_blocks=dimenet_blocks
                )

        print("\nTraining process completed!")
        print(f"Training ended at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    finally:
        # Restore original stdout
        if 'original_stdout' in locals():
            sys.stdout = original_stdout
