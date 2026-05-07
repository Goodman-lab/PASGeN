from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import random
from pathlib import Path

import numpy as np
from rdkit import Chem
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from pasgen.baselines.common import (
    build_grouped_folds,
    load_folds_from_dir,
    load_pasgen_records,
    load_split_smiles_by_id,
    resolve_default_paths,
    save_folds_to_dir,
    state_label,
)
from pasgen.baselines.original_pasgen.vendor import (
    import_vendor_module,
    vendor_commit,
    vendor_root,
)
from pasgen.paths import repo_root
from pasgen.util.chem import load_elem_attrs
from pasgen.util.data import load_dataset
from pasgen.util.spectra import normalize_pracht


RECIPE_PASGEN_DEFAULT = "pasgen_default"
RECIPE_ORIGINAL_PASGEN = "original_pasgen"


@dataclass(frozen=True)
class OriginalPasgenSample:
    dataset_index: int
    id_num: int
    state_index: int
    wavenumbers: np.ndarray
    spectrum: np.ndarray
    mask: np.ndarray
    graph: object


class _OriginalPasgenDataset(Dataset):
    def __init__(self, samples: list[OriginalPasgenSample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[object, int, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        target = torch.tensor(sample.spectrum, dtype=torch.float32)
        mask = torch.tensor(sample.mask, dtype=torch.float32)
        return sample.graph, sample.state_index, target, mask


def _collate(
    batch: list[tuple[object, int, torch.Tensor, torch.Tensor]],
) -> tuple[Batch, torch.Tensor, torch.Tensor, torch.Tensor]:
    graphs = Batch.from_data_list([item[0] for item in batch])
    states = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
    targets = torch.stack([item[2] for item in batch], dim=0)
    masks = torch.stack([item[3] for item in batch], dim=0)
    return graphs, states, targets, masks


def _repo_root() -> Path:
    return Path(repo_root()).resolve()


def _ensure_same_grid(records: list[object]) -> int:
    x0 = records[0].wavenumbers
    for rec in records[1:]:
        if rec.wavenumbers.shape != x0.shape:
            raise ValueError("Detected inconsistent spectrum lengths across records.")
        if not np.allclose(rec.wavenumbers, x0, rtol=0.0, atol=1e-6):
            raise ValueError("Detected inconsistent wavenumber grids across records.")
    return int(x0.shape[0])


def _resolve_device(*, use_cuda: bool, gpu: int | None) -> torch.device:
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        if gpu is None:
            return torch.device("cuda")
        if gpu < 0 or gpu >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU index {gpu} is out of range for this host.")
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_full_dataset(args: argparse.Namespace):
    elem_attrs = load_elem_attrs("assets/embeddings/matscholar-embedding.json")
    dataset = load_dataset(
        path_metadata=str(args.metadata),
        path_ir_spect=str(args.spectra_dir),
        idx_inchi=3,
        idx_ir_id=0,
        idx_cas=1,
        idx_inchikey=4,
        idx_smiles=5,
        elem_attrs=elem_attrs,
        dimension="fused",
        geom_dir=None,
        all_conformers=False,
        consensus=False,
        augment=False,
        wavenum_min=args.wavenum_min,
        wavenum_max=args.wavenum_max,
        chemprop=False,
        total_limit=args.total_limit,
        bohr=False,
        first_conf_only=True,
        consistency=False,
        geometry_tag=args.geometry_tag,
    )
    if len(dataset.data) == 0:
        raise ValueError("PASGeN dataset is empty after loading.")
    return dataset


def _build_samples(records: list[object], raw_dataset) -> list[OriginalPasgenSample]:
    vendor_chem = import_vendor_module("util.chem")
    elem_attrs = vendor_chem.load_elem_attrs(str(vendor_root() / "res" / "matscholar-embedding.json"))

    raw_by_id: dict[int, object] = {}
    for item in raw_dataset.data:
        item_id = int(item.data_id)
        if item_id in raw_by_id:
            raise ValueError(f"Duplicate data_id in raw dataset: {item_id}")
        raw_by_id[item_id] = item

    missing_ids = [rec.id_num for rec in records if rec.id_num not in raw_by_id]
    if missing_ids:
        raise ValueError(
            f"Raw dataset is missing {len(missing_ids)} record IDs required by baseline records "
            f"(first: {missing_ids[:10]})."
        )

    samples: list[OriginalPasgenSample] = []
    for rec in records:
        _ = raw_by_id[rec.id_num]
        mol = Chem.MolFromSmiles(rec.smiles)
        if mol is None:
            raise ValueError(
                f"Could not build RDKit molecule from split SMILES for id {rec.id_num}: {rec.smiles!r}."
            )
        graph = vendor_chem.get_mol_graph(mol, elem_attrs, add_hydrogen=True)
        if graph is None:
            raise ValueError(f"Vendored PASGeN graph construction failed for id {rec.id_num}.")
        samples.append(
            OriginalPasgenSample(
                dataset_index=rec.dataset_index,
                id_num=rec.id_num,
                state_index=rec.state_index,
                wavenumbers=rec.wavenumbers,
                spectrum=rec.spectrum,
                mask=rec.mask,
                graph=graph,
            )
        )

    return samples


def _masked_pearson_corr(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    mask_bool = mask.bool()
    n_valid = mask_bool.sum(dim=1, keepdim=True)
    valid_rows = n_valid.squeeze(1) > 1

    p = preds * mask
    t = targets * mask

    mean_p = p.sum(dim=1, keepdim=True) / n_valid.clamp_min(1)
    mean_t = t.sum(dim=1, keepdim=True) / n_valid.clamp_min(1)

    dp = (p - mean_p) * mask
    dt = (t - mean_t) * mask

    cov = (dp * dt).sum(dim=1)
    var_p = (dp * dp).sum(dim=1).clamp_min(eps)
    var_t = (dt * dt).sum(dim=1).clamp_min(eps)
    r = cov / torch.sqrt(var_p * var_t)
    r[~valid_rows] = 0.0
    return r


def _loss_value(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n_valid = torch.sum(mask)
    if n_valid <= 0:
        raise ValueError("Encountered a batch with zero valid spectral bins.")
    squared_error = (preds - targets) ** 2
    masked_mse = torch.sum(squared_error * mask) / n_valid
    masked_pearson = _masked_pearson_corr(preds, targets, mask)
    return masked_mse + torch.mean(-masked_pearson)


def _run_epoch(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    sum_loss = 0.0
    num_batches = 0

    for graphs, states, targets, masks in loader:
        graphs = graphs.to(device)
        states = states.to(device)
        targets = targets.to(device)
        masks = masks.to(device)

        preds, _ = model(graphs, states)
        loss = _loss_value(preds, targets, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sum_loss += float(loss.item())
        num_batches += 1

    if num_batches == 0:
        raise ValueError("Training loader produced zero batches.")
    return sum_loss / num_batches


def _evaluate(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float | None:
    if len(loader.dataset) == 0:
        return None

    model.eval()
    sum_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for graphs, states, targets, masks in loader:
            graphs = graphs.to(device)
            states = states.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            preds, _ = model(graphs, states)
            loss = _loss_value(preds, targets, masks)
            sum_loss += float(loss.item())
            num_batches += 1

    if num_batches == 0:
        raise ValueError("Evaluation loader produced zero batches.")
    return sum_loss / num_batches


def _predict(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []

    with torch.no_grad():
        for graphs, states, _, _ in loader:
            graphs = graphs.to(device)
            states = states.to(device)
            batch_preds, _ = model(graphs, states)
            preds.append(batch_preds.detach().cpu().numpy().astype(np.float32))

    if not preds:
        raise ValueError("Prediction loader produced no batches.")
    return np.concatenate(preds, axis=0)


def _write_pasgen_prediction_jsons(
    *,
    model_dir: Path,
    fold_index_1based: int,
    fold_test_samples: list[OriginalPasgenSample],
    predictions: np.ndarray,
) -> None:
    if predictions.shape[0] != len(fold_test_samples):
        raise ValueError(
            f"Prediction row count mismatch: got {predictions.shape[0]}, expected {len(fold_test_samples)}."
        )

    fold_pred_dir = model_dir / f"fold_{fold_index_1based}_preds_ir_spectrum_normalized_pracht"
    fold_pred_dir.mkdir(parents=True, exist_ok=True)

    for sample, pred in zip(fold_test_samples, predictions):
        mask_bool = sample.mask.astype(bool)
        if pred.shape != sample.spectrum.shape:
            raise ValueError(
                f"Prediction shape mismatch for id {sample.id_num}: got {pred.shape}, "
                f"expected {sample.spectrum.shape}."
            )

        y_pred = pred.copy()
        y_pred[~mask_bool] = 0.0
        y_true = sample.spectrum.copy()

        y_pred = normalize_pracht(sample.wavenumbers, y_pred, mask_bool)
        y_true = normalize_pracht(sample.wavenumbers, y_true, mask_bool)

        sample_dir = fold_pred_dir / str(sample.id_num)
        sample_dir.mkdir(parents=True, exist_ok=True)
        out_path = sample_dir / f"{sample.id_num}_{state_label(sample.state_index)}.json"
        payload = {
            "x": [float(v) for v in sample.wavenumbers.tolist()],
            "y_true": [float(v) for v in np.asarray(y_true, dtype=np.float32).tolist()],
            "y_pred": [float(v) for v in np.asarray(y_pred, dtype=np.float32).tolist()],
            "mask": [float(v) for v in sample.mask.tolist()],
        }
        with out_path.open("w") as f:
            json.dump(payload, f)


def parse_args() -> argparse.Namespace:
    repo = _repo_root()
    _, default_metadata, default_spectra = resolve_default_paths()

    parser = argparse.ArgumentParser(description="Run the original PASGeN baseline on PASGeN splits.")
    parser.add_argument(
        "--recipe",
        type=str,
        choices=[RECIPE_PASGEN_DEFAULT, RECIPE_ORIGINAL_PASGEN],
        default=RECIPE_PASGEN_DEFAULT,
        help=(
            "Training recipe. 'original_pasgen' applies the canonical PASGeN optimizer/model "
            "hyperparameters from the vendored upstream code while keeping PASGeN split/masking flow."
        ),
    )
    parser.add_argument("--metadata", type=Path, default=default_metadata)
    parser.add_argument("--spectra-dir", type=Path, default=default_spectra)
    parser.add_argument("--wavenum-min", type=int, default=500)
    parser.add_argument("--wavenum-max", type=int, default=3500)
    parser.add_argument("--geometry-tag", type=str, default="xtb")
    parser.add_argument("--total-limit", type=int, default=None)

    parser.add_argument("--num-folds", type=int, default=10)
    parser.add_argument(
        "--start-fold",
        type=int,
        default=1,
        help="1-based fold index to start from (inclusive).",
    )
    parser.add_argument(
        "--end-fold",
        type=int,
        default=None,
        help="1-based fold index to stop at (inclusive). Defaults to num-folds.",
    )
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--fold-split-dir", type=Path, default=None)
    parser.add_argument(
        "--save-generated-splits-dir",
        type=Path,
        default=repo / "data" / "baselines" / "original_pasgen" / "generated_splits",
    )

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dim-emb", type=int, default=128)
    parser.add_argument("--dim-state-emb", type=int, default=32)
    parser.add_argument("--message-hidden-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-6)

    parser.add_argument("--use-cuda", action="store_true")
    parser.add_argument("--gpu", type=int, default=None)

    parser.add_argument("--pred-range", type=str, default="500_3500")
    parser.add_argument("--loss-function", type=str, default="mse_pearson")
    parser.add_argument("--model-key", type=str, default="original_pasgen_10_folds")

    parser.add_argument(
        "--work-dir",
        type=Path,
        default=repo / "data" / "baselines" / "original_pasgen" / "work",
        help="Directory for original PASGeN intermediate fold assets.",
    )

    return parser.parse_args()


def _apply_recipe_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if args.recipe == RECIPE_PASGEN_DEFAULT:
        return args
    if args.recipe == RECIPE_ORIGINAL_PASGEN:
        args.epochs = 500
        args.batch_size = 32
        args.dim_emb = 128
        args.dim_state_emb = 32
        args.message_hidden_size = 128
        args.lr = 5e-4
        args.weight_decay = 5e-6
        return args
    raise ValueError(f"Unsupported recipe: {args.recipe}")


def main() -> None:
    args = _apply_recipe_overrides(parse_args())
    device = _resolve_device(use_cuda=args.use_cuda, gpu=args.gpu)

    records = load_pasgen_records(
        metadata_path=args.metadata,
        spectra_dir=args.spectra_dir,
        wavenum_min=args.wavenum_min,
        wavenum_max=args.wavenum_max,
        geometry_tag=args.geometry_tag,
        total_limit=args.total_limit,
    )
    if len({r.id_num for r in records}) != len(records):
        raise ValueError("Duplicate id_num values detected in loaded PASGeN records.")

    if args.fold_split_dir is not None:
        split_smiles = load_split_smiles_by_id(
            split_dir=args.fold_split_dir,
            expected_folds=args.num_folds,
        )
        records = [r for r in records if r.id_num in split_smiles]
        record_ids = {r.id_num for r in records}
        missing_records = sorted(set(split_smiles.keys()) - record_ids)
        if missing_records:
            raise ValueError(
                f"Split IDs missing from loaded records: {len(missing_records)} "
                f"(first: {missing_records[:10]})."
            )
        records = [replace(r, smiles=split_smiles[r.id_num]) for r in records]
        folds = load_folds_from_dir(records, split_dir=args.fold_split_dir, expected_folds=args.num_folds)
    else:
        folds = build_grouped_folds(records, num_folds=args.num_folds, seed=args.random_seed)
        save_folds_to_dir(records, folds, output_dir=args.save_generated_splits_dir)

    if args.start_fold < 1 or args.start_fold > len(folds):
        raise ValueError(f"--start-fold must be in [1, {len(folds)}], got {args.start_fold}.")
    if args.end_fold is None:
        args.end_fold = len(folds)
    if args.end_fold < args.start_fold or args.end_fold > len(folds):
        raise ValueError(
            f"--end-fold must be in [{args.start_fold}, {len(folds)}], got {args.end_fold}."
        )

    raw_dataset = _load_full_dataset(args)
    samples = _build_samples(records, raw_dataset)
    n_bins = _ensure_same_grid(records)

    vendor_mpnn = import_vendor_module("method.mol_encoder").MPNN
    vendor_pasgen = import_vendor_module("method.pasgen")
    PASGeN = vendor_pasgen.PASGeN

    model_dir = _repo_root() / "save" / "real" / args.pred_range / args.loss_function / args.model_key
    model_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "baseline": "original_pasgen",
        "recipe": args.recipe,
        "model_key": args.model_key,
        "pred_range": args.pred_range,
        "loss_function": args.loss_function,
        "num_folds": len(folds),
        "start_fold": args.start_fold,
        "end_fold": args.end_fold,
        "num_records": len(records),
        "num_bins": n_bins,
        "metadata": str(args.metadata),
        "spectra_dir": str(args.spectra_dir),
        "wavenum_min": args.wavenum_min,
        "wavenum_max": args.wavenum_max,
        "vendor_root": str(vendor_root()),
        "vendor_commit": vendor_commit(),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dim_emb": args.dim_emb,
        "dim_state_emb": args.dim_state_emb,
        "message_hidden_size": args.message_hidden_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "checkpoint_policy": "last_epoch",
        "masked_loss": True,
    }
    with (model_dir / "baseline_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    for fold_idx, fold in enumerate(folds, start=1):
        if fold_idx < args.start_fold or fold_idx > args.end_fold:
            continue
        fold_seed = args.random_seed + fold_idx - 1
        _seed_everything(fold_seed)

        train_samples = [samples[i] for i in fold["train"]]
        val_samples = [samples[i] for i in fold["validation"]]
        test_samples = [samples[i] for i in fold["test"]]

        if not train_samples:
            raise ValueError(f"Fold {fold_idx} has no training samples.")
        if not test_samples:
            raise ValueError(f"Fold {fold_idx} has no test samples.")

        train_loader = DataLoader(
            _OriginalPasgenDataset(train_samples),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=_collate,
        )
        val_loader = DataLoader(
            _OriginalPasgenDataset(val_samples),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=_collate,
        )
        test_loader = DataLoader(
            _OriginalPasgenDataset(test_samples),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=_collate,
        )

        model = PASGeN(
            vendor_mpnn(
                train_samples[0].graph.x.shape[1],
                train_samples[0].graph.edge_attr.shape[1] + args.dim_state_emb,
                dim_hidden=args.message_hidden_size,
                dim_out=args.dim_emb,
            ),
            dim_state_encoding=3,
            dim_emb=args.dim_emb,
            dim_state=args.dim_state_emb,
            len_spect=n_bins,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        fold_dir = args.work_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_history: list[dict[str, float | int | None]] = []

        for epoch in range(1, args.epochs + 1):
            train_loss = _run_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
            )
            val_loss = _evaluate(
                model=model,
                loader=val_loader,
                device=device,
            )
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": None if val_loss is None else float(val_loss),
            }
            train_history.append(epoch_metrics)
            print(
                f"Fold {fold_idx} epoch {epoch}/{args.epochs}: "
                f"train_loss={train_loss:.6f}"
                + ("" if val_loss is None else f", val_loss={val_loss:.6f}")
            )

        checkpoint_path = fold_dir / "model.pt"
        torch.save(model.state_dict(), checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Expected checkpoint was not created: {checkpoint_path}")

        with (fold_dir / "training_metrics.json").open("w") as f:
            json.dump(
                {
                    "fold_index": fold_idx,
                    "seed": fold_seed,
                    "device": str(device),
                    "num_train": len(train_samples),
                    "num_validation": len(val_samples),
                    "num_test": len(test_samples),
                    "epochs": train_history,
                },
                f,
                indent=2,
            )

        predictions = _predict(model=model, loader=test_loader, device=device)
        _write_pasgen_prediction_jsons(
            model_dir=model_dir,
            fold_index_1based=fold_idx,
            fold_test_samples=test_samples,
            predictions=predictions,
        )

    print(f"Original PASGeN baseline complete. Model output directory: {model_dir}")


if __name__ == "__main__":
    main()
