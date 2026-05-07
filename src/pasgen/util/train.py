from __future__ import annotations

import torch
import subprocess
from collections import defaultdict
import json
import os
import sys
import numpy as np
import datetime
import glob
from tqdm import tqdm
from rdkit import Chem
from pathlib import Path
from pasgen.paths import repo_root
from pasgen.util.data import IRDataset
from pasgen.method.mol_encoder import (
    MPNN,
    MPNNStateEncoder,
    DimeNetPlusPlusEncoder,
    PaiNNEncoder,
)

import dotenv
dotenv.load_dotenv()

REPO_ROOT = repo_root()
PASGEN_DIR = Path(os.getenv('PASGEN_DIR', REPO_ROOT)).resolve()
CALCULATIONS_DIR = os.getenv('CALCULATIONS_DIR')

GEOM_DIR = f'{CALCULATIONS_DIR}/tb_results' if CALCULATIONS_DIR else ''
METADATA_PATH = str(PASGEN_DIR / 'data' / 'ir' / 'nist' / 'refined' / 'metadata.csv')
IR_SPECT_PATH = str(PASGEN_DIR / 'data' / 'ir' / 'nist' / 'refined')

class TeeLogger:
    """Logger that writes to both stdout and a log file with timestamps"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
        self.log_file = open(filename, "w", buffering=1)  # Line buffering
        self.log_file.write(f"\n{'='*80}\n")
        self.log_file.write(f"=== TRAINING STARTED AT {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self.log_file.write(f"{'='*80}\n\n")
        self.last_line_had_return = True
    
    def write(self, message):
        # Always write to terminal as is
        self.terminal.write(message)
        
        for line in message.splitlines(keepends=True):
            if line.strip():  
                timestamp = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                self.log_file.write(timestamp + line)
            else:
                self.log_file.write(line)  # Keep empty lines as they are

    def flush(self):
        """Ensure compatibility with streams that expect flush()."""
        try:
            self.terminal.flush()
        except Exception:
            pass
        try:
            self.log_file.flush()
        except Exception:
            pass

def save_checkpoint(model, optimizer, epoch, fold, model_name, best_loss, counter, best_model_state, scheduler, checkpoint_dir='save'):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'best_loss': best_loss,
        'counter': counter,
        'best_model_state': best_model_state
    }
    
    checkpoint_path = f'{checkpoint_dir}/checkpoint_{model_name}_{fold+1}_epoch_{epoch+1}.pt'
    
    torch.save(checkpoint, checkpoint_path)
    
    pattern = f'{checkpoint_dir}/checkpoint_{model_name}_{fold+1}_epoch_*.pt'
    checkpoints = sorted(glob.glob(pattern), key=lambda x: int(x.split('_epoch_')[1].split('.pt')[0]))
    
    # keep only the two most recent checkpoints
    if len(checkpoints) > 2:
        for old_checkpoint in checkpoints[:-2]:
            try:
                os.remove(old_checkpoint)
                print(f"Removed old checkpoint: {old_checkpoint}")
            except Exception as e:
                print(f"Error removing old checkpoint {old_checkpoint}: {e}")
    
    return checkpoint_path

def load_checkpoint(checkpoint_path, model, optimizer, device, scheduler=None):
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    
    if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        except Exception as exc:
            print(f"Warning: failed to load scheduler state: {exc}")
    
    epoch = checkpoint['epoch']
    best_loss = checkpoint['best_loss']
    counter = checkpoint['counter']
    best_model_state = checkpoint['best_model_state']
    
    return epoch, best_loss, counter, best_model_state

def find_latest_checkpoint(model_name, fold, checkpoint_dir='save'):
    pattern = f'{checkpoint_dir}/checkpoint_{model_name}_{fold+1}_epoch_*.pt'
    checkpoints = glob.glob(pattern)
    
    if not checkpoints:
        return None
    
    # sort by epoch number
    latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split('_epoch_')[1].split('.pt')[0]))[-1]
    return latest_checkpoint

def build_optimizer(model, lr=5e-4, wd=1e-4):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 and 'bias' not in name else no_decay).append(p)

    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': wd},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=lr
    )

def get_train_val_test_splits_inchikey(
    dataset,
    save_dir,
    num_folds=5,
    random_seed=None,
    augment=False,
    IDX_TO_STATE=None,
    consistency_train=True,
    first_conf_only=False,
):
    print("Starting creation of train/val/test splits with InChIKey prefix grouping...")
    if random_seed is not None:
        np.random.seed(random_seed)
        print(f"Random seed set to {random_seed}")

    # Group indices by inchikey prefix (first 14 characters)
    # this catches all molecules with the same connectivity, ignoring stereochemistry
    print("Grouping dataset by InChIKey prefix...")
    prefix_to_indices = defaultdict(list)
    for i, mol in enumerate(dataset.data):
        prefix = mol.inchikey[:14]
        prefix_to_indices[prefix].append(i)

    # shuffle the list of prefixes
    all_prefixes = list(prefix_to_indices.keys())
    print(f"Total unique prefixes: {len(all_prefixes)}")
    np.random.shuffle(all_prefixes)

    # --- special case: single fold → do 80/10/10 split, still grouped by prefix ---
    if num_folds == 1:
        from torch.utils.data import Subset
        # compute total samples
        total = sum(len(idxs) for idxs in prefix_to_indices.values())
        train_cut = int(0.8 * total)
        val_cut   = int(0.9 * total)

        train_idxs, val_idxs, test_idxs = [], [], []
        cum = 0
        for prefix in all_prefixes:
            idxs = prefix_to_indices[prefix]
            if cum < train_cut:
                train_idxs.extend(idxs)
            elif cum < val_cut:
                val_idxs.extend(idxs)
            else:
                test_idxs.extend(idxs)
            cum += len(idxs)

        print(f"Simple split: {len(train_idxs)} train / {len(val_idxs)} val / {len(test_idxs)} test (grouped by prefix)")

        # build datasets
        train_dataset = IRDataset(
            [dataset.data[i] for i in train_idxs],
            train=True,
            consistency=consistency_train,
            augment=augment,
            first_conf_only=first_conf_only,
        )
        val_dataset = IRDataset(
            [dataset.data[i] for i in val_idxs],
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )
        test_dataset = IRDataset(
            [dataset.data[i] for i in test_idxs],
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )

        return [(train_dataset, val_dataset, test_dataset)]

    # create folds from the shuffled prefix groups
    print(f"Assigning prefix groups to {num_folds} folds...")
    fold_prefixes = [[] for _ in range(num_folds)]
    for i, prefix in enumerate(all_prefixes):
        fold_prefixes[i % num_folds].append(prefix)

    # create index lists from fold prefixes
    fold_indices = [
        np.array([idx for prefix in fold for idx in prefix_to_indices[prefix]])
        for fold in fold_prefixes
    ]

    splits = []
    for k in range(num_folds):
        print(f"Processing fold {k+1}/{num_folds}...")
        test_indices = fold_indices[k]
        print(f"  Test set size: {len(test_indices)}")

        remaining_indices = np.concatenate([fold_indices[i] for i in range(num_folds) if i != k])
        print(f"  Combined remaining set size: {len(remaining_indices)}")

        n_val = len(remaining_indices) // 10
        val_indices = remaining_indices[:n_val]
        train_indices = remaining_indices[n_val:]

        print(f"  Training set size: {len(train_indices)}, Validation set size: {len(val_indices)}")

        # Create datasets
        train_data = [dataset.data[i] for i in train_indices]
        val_data = [dataset.data[i] for i in val_indices]
        test_data = [dataset.data[i] for i in test_indices]

        train_dataset = IRDataset(
            train_data,
            train=True,
            consistency=consistency_train,
            augment=augment,
            first_conf_only=first_conf_only,
        )
        val_dataset = IRDataset(
            val_data,
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )
        test_dataset = IRDataset(
            test_data,
            train=False,
            consistency=False,
            augment=False,
            first_conf_only=first_conf_only,
        )

        train_smiles, val_smiles, test_smiles = convert_set_to_smiles(
            dataset, train_indices, val_indices, test_indices, IDX_TO_STATE, k+1
        )

        fold_smiles = {
            'train': train_smiles,
            'validation': val_smiles,
            'test': test_smiles
        }

        print(f"  Saving fold {k+1} SMILES to JSON...")
        os.makedirs(save_dir, exist_ok=True)
        fold_file = os.path.join(save_dir, f'fold_{k+1}_smiles.json')
        with open(fold_file, 'w') as f:
            json.dump(fold_smiles, f, indent=2)

        splits.append((train_dataset, val_dataset, test_dataset))

        print(f"Fold {k+1} split: train={len(train_dataset)}, "
              f"validation={len(val_dataset)}, test={len(test_dataset)}")

    print("All splits created successfully!")
    return splits

def convert_set_to_smiles(dataset, train_indices, val_indices, test_indices, IDX_TO_STATE, fold_num):
    def process_indices(indices, set_name):
        smiles_list = []
        for idx in tqdm(indices, desc=f"  Fold {fold_num} {set_name} SMILES"):
            try:
                mol = Chem.MolFromInchi(dataset.data[idx].inchi)
                if mol:
                    state_idx = torch.argmax(dataset.data[idx].state_encoding).item()
                    smiles_list.append({
                        'id_number': dataset.data[idx].data_id,
                        'cas': dataset.data[idx].cas,
                        'smiles': Chem.MolToSmiles(mol),
                        'inchikey': dataset.data[idx].inchikey,
                        'state': IDX_TO_STATE[state_idx]
                    })
            except Exception as e:
                print(f"    Error processing {set_name} index {idx}: {e}")
        return smiles_list

    train_smiles = process_indices(train_indices, "train")
    val_smiles = process_indices(val_indices, "validation")
    test_smiles = process_indices(test_indices, "test")
    
    return train_smiles, val_smiles, test_smiles

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def load_encoder(
    encoder,
    dataset_train,
    dim_emb,
    dim_state_emb,
    *,
    mpnn_hidden: int = 128,
    mpnn_steps: int = 2,
    dimenet_hidden: int = 128,
    dimenet_blocks: int = 3,
    painn_hidden: int = 128,
    painn_interactions: int = 3,
    painn_num_rbf: int = 64,
    painn_cutoff: float = 5.0,
    painn_max_neighbors: int | None = None,
):
    if encoder == 'mpnn':
        base_encoder = MPNN(
            dataset_train.dim_node_feat,
            dataset_train.dim_edge_feat + dim_state_emb,
            dim_hidden=mpnn_hidden,
            dim_out=dim_emb,
            message_passing_steps=mpnn_steps,
        )
        mol_encoder = MPNNStateEncoder(base_encoder)
    elif encoder == 'dimenet':
        mol_encoder = DimeNetPlusPlusEncoder(
            hidden_channels=dimenet_hidden,
            out_emb_channels=dim_emb,
            num_blocks=dimenet_blocks,
            num_spherical=5,
            num_radial=4,
            cutoff=5.0,
            dim_state=dim_state_emb
        )
    elif encoder == 'painn':
        mol_encoder = PaiNNEncoder(
            hidden_channels=painn_hidden,
            out_emb_channels=dim_emb,
            num_interactions=painn_interactions,
            num_rbf=painn_num_rbf,
            cutoff=painn_cutoff,
            max_num_neighbors=painn_max_neighbors,
            dim_state=dim_state_emb,
        )
    else:
        raise ValueError(f"Invalid encoder: {encoder}. Supported: mpnn, dimenet, painn.")
    return mol_encoder

def snapshot_run(save_dir: str, args, metadata_path: str):
    os.makedirs(save_dir, exist_ok=True)

    config = vars(args).copy()
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # record git commit hash
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        ).decode("ascii").strip()
    except Exception:
        git_hash = "UNKNOWN"
    with open(os.path.join(save_dir, "git_hash.txt"), "w") as f:
        f.write(git_hash + "\n")

    # record pip requirements
    try:
        reqs = subprocess.check_output(["pip", "freeze"]).decode("ascii")
    except Exception:
        reqs = ""
    with open(os.path.join(save_dir, "requirements.txt"), "w") as f:
        f.write(reqs)

    # record seeds
    seeds = {
        "python_random_seed": config.get("random_seed"),
        "numpy_seed":         config.get("random_seed"),
        "torch_cpu_seed":     torch.initial_seed(),
        "torch_cuda_seed":    torch.cuda.initial_seed() if torch.cuda.is_available() else None
    }
    with open(os.path.join(save_dir, "seeds.json"), "w") as f:
        json.dump(seeds, f, indent=2)

    # record data version
    mtime = None
    try:
        mtime = os.path.getmtime(metadata_path)
        mtime = datetime.fromtimestamp(mtime).isoformat()
    except Exception:
        pass
    data_info = {
        "metadata_path":   metadata_path,
        "metadata_mtime":  mtime
    }
    with open(os.path.join(save_dir, "data_version.txt"), "w") as f:
        json.dump(data_info, f, indent=2)
