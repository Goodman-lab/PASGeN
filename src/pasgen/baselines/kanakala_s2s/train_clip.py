"""Train the Kanakala clip-only baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW

from .core import build_model, checkpoint_payload
from .data_utils import (
    ensure_device,
    load_manifest,
    load_split_pickle,
    load_yaml,
    make_dataloader,
    set_seed,
    split_paths_from_config,
)
from .model import symmetric_clip_loss


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train clip-only Kanakala baseline on prepared NIST fixed-test splits.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for train.num_epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Optional override for train.seed.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional override for train.checkpoint_dir.",
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        default=None,
        help="Optional override for checkpoint selection metric (e.g. val_top1, val_top5, val_top10, val_clip_loss).",
    )
    return parser.parse_args()


def _require_dict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"Missing mapping section '{key}' in config.")
    return value


def _run_epoch(
    *,
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    running = 0.0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            mol_latents, spec_latents, logit_scale = model(batch)
            loss = symmetric_clip_loss(mol_latents, spec_latents, logit_scale)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            bs = int(batch["index"].shape[0])
            running += float(loss.detach().item()) * bs
            total += bs

    if total == 0:
        raise RuntimeError("Epoch produced zero samples.")
    return running / total


def _compute_true_ranks(ids: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Similarity matrix must be square, got shape {sim.shape}.")
    idx_map = {int(mol_id): i for i, mol_id in enumerate(ids.tolist())}
    if len(idx_map) != len(ids):
        raise ValueError("Duplicate IDs encountered while computing retrieval ranks.")
    idxs = np.arange(len(ids), dtype=np.int64)

    ranks = np.zeros((len(ids),), dtype=np.int64)
    self_scores = np.zeros((len(ids),), dtype=np.float32)
    for q_idx, qid in enumerate(ids.tolist()):
        self_idx = idx_map[int(qid)]
        scores = sim[q_idx].astype(np.float32)
        s_self = float(scores[self_idx])
        self_scores[q_idx] = s_self
        greater = scores > s_self
        equal = scores == s_self
        equal_lower = equal & (idxs < self_idx)
        ranks[q_idx] = int(greater.sum() + equal_lower.sum() + 1)
    return ranks, self_scores


def _evaluate_retrieval(
    *,
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    ids_all = []
    mol_all = []
    spec_all = []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            mol_latents, spec_latents, _ = model(batch)
            ids_all.append(batch["index"].detach().cpu().to(torch.long))
            mol_all.append(mol_latents.detach().cpu())
            spec_all.append(spec_latents.detach().cpu())
    if not ids_all:
        raise RuntimeError("Validation dataloader produced no batches.")

    ids = torch.cat(ids_all, dim=0).numpy().astype(np.int64)
    mol = torch.cat(mol_all, dim=0).numpy().astype(np.float32)
    spec = torch.cat(spec_all, dim=0).numpy().astype(np.float32)

    sort_idx = np.argsort(ids)
    ids = ids[sort_idx]
    mol = mol[sort_idx]
    spec = spec[sort_idx]

    sim = spec @ mol.T
    ranks, _ = _compute_true_ranks(ids=ids, sim=sim)
    ranks_f = ranks.astype(np.float64)

    return {
        "top1": float(np.mean(ranks_f <= 1)),
        "top5": float(np.mean(ranks_f <= 5)),
        "top10": float(np.mean(ranks_f <= 10)),
        "mean_rank": float(np.mean(ranks_f)),
        "median_rank": float(np.median(ranks_f)),
    }


def _selection_tuple(selection_metric: str, val_loss: float, retrieval: dict[str, float]) -> tuple[float, ...]:
    if selection_metric == "val_top1":
        return (
            retrieval["top1"],
            retrieval["top5"],
            retrieval["top10"],
            -retrieval["mean_rank"],
            -val_loss,
        )
    if selection_metric == "val_top5":
        return (
            retrieval["top5"],
            retrieval["top1"],
            retrieval["top10"],
            -retrieval["mean_rank"],
            -val_loss,
        )
    if selection_metric == "val_top10":
        return (
            retrieval["top10"],
            retrieval["top5"],
            retrieval["top1"],
            -retrieval["mean_rank"],
            -val_loss,
        )
    if selection_metric == "val_clip_loss":
        return (-val_loss,)
    raise ValueError(
        f"Unsupported selection metric '{selection_metric}'. "
        "Use one of: val_top1, val_top5, val_top10, val_clip_loss."
    )


def main() -> None:
    args = _parse_args()
    cfg = load_yaml(args.config)

    train_cfg = _require_dict(cfg, "train")
    data_cfg = _require_dict(cfg, "data")

    seed = int(args.seed if args.seed is not None else train_cfg["seed"])
    set_seed(seed)

    split_paths = split_paths_from_config(cfg)
    manifest = load_manifest(split_paths.manifest_json)
    species = manifest.get("species")
    if not isinstance(species, list) or not species:
        raise ValueError("Manifest missing non-empty species list.")

    train_payload = load_split_pickle(split_paths.train_pickle)
    val_payload = load_split_pickle(split_paths.val_pickle)

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])

    train_loader = make_dataloader(
        train_payload,
        species=species,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        sample_random_conformer=True,
    )
    val_loader = make_dataloader(
        val_payload,
        species=species,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        sample_random_conformer=False,
    )

    device = ensure_device(str(train_cfg["device"]))
    model = build_model(cfg, manifest, device=device)

    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    num_epochs = int(args.epochs if args.epochs is not None else train_cfg["num_epochs"])
    if num_epochs <= 0:
        raise ValueError("num_epochs must be > 0")

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir is not None else Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.csv"

    selection_metric = str(args.selection_metric if args.selection_metric is not None else train_cfg.get("selection_metric", "val_top1"))

    best_clip_val = float("inf")
    best_clip_epoch = -1
    best_retrieval_epoch = -1
    best_retrieval_key: tuple[float, ...] | None = None
    best_retrieval_stats: dict[str, float] | None = None

    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_clip_loss",
                "val_clip_loss",
                "val_top1",
                "val_top5",
                "val_top10",
                "val_mean_rank",
                "val_median_rank",
            ],
        )
        writer.writeheader()

        for epoch in range(num_epochs):
            train_loss = _run_epoch(model=model, dataloader=train_loader, optimizer=optimizer, device=device)
            val_loss = _run_epoch(model=model, dataloader=val_loader, optimizer=None, device=device)
            retrieval = _evaluate_retrieval(model=model, dataloader=val_loader, device=device)

            writer.writerow(
                {
                    "epoch": epoch,
                    "train_clip_loss": f"{train_loss:.8f}",
                    "val_clip_loss": f"{val_loss:.8f}",
                    "val_top1": f"{retrieval['top1']:.8f}",
                    "val_top5": f"{retrieval['top5']:.8f}",
                    "val_top10": f"{retrieval['top10']:.8f}",
                    "val_mean_rank": f"{retrieval['mean_rank']:.8f}",
                    "val_median_rank": f"{retrieval['median_rank']:.8f}",
                }
            )
            handle.flush()

            latest_payload = checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=min(best_clip_val, val_loss),
                cfg=cfg,
                manifest_path=str(split_paths.manifest_json),
            )
            latest_payload["selection_metric"] = selection_metric
            latest_payload["val_metrics"] = retrieval
            torch.save(latest_payload, checkpoint_dir / "latest.pt")

            if val_loss < best_clip_val:
                best_clip_val = val_loss
                best_clip_epoch = epoch
                torch.save(latest_payload, checkpoint_dir / "best_clip.pt")

            current_key = _selection_tuple(selection_metric, val_loss, retrieval)
            if best_retrieval_key is None or current_key > best_retrieval_key:
                best_retrieval_key = current_key
                best_retrieval_epoch = epoch
                best_retrieval_stats = dict(retrieval)
                torch.save(latest_payload, checkpoint_dir / "best_retrieval.pt")

            print(
                f"epoch={epoch:03d} train_clip_loss={train_loss:.6f} "
                f"val_clip_loss={val_loss:.6f} val_top1={retrieval['top1']:.6f} "
                f"best_clip={best_clip_val:.6f} best_{selection_metric}_epoch={best_retrieval_epoch}"
            )

    if best_retrieval_epoch < 0:
        raise RuntimeError("Training completed without any checkpoint updates.")

    summary = {
        "selection_metric": selection_metric,
        "best_retrieval_epoch": best_retrieval_epoch,
        "best_retrieval_metrics": best_retrieval_stats,
        "best_clip_epoch": best_clip_epoch,
        "best_val_clip_loss": best_clip_val,
        "num_epochs": num_epochs,
        "seed": seed,
        "device": str(device),
    }
    with (checkpoint_dir / "train_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    print("Training complete")
    print(f"  checkpoint_dir: {checkpoint_dir}")
    print(f"  best_retrieval_epoch: {best_retrieval_epoch}")
    print(f"  best_clip_epoch: {best_clip_epoch}")
    print(f"  best_val_clip_loss: {best_clip_val:.8f}")
    if best_retrieval_stats is not None:
        print(
            "  best_retrieval_metrics: "
            f"top1={best_retrieval_stats['top1']:.8f} "
            f"top5={best_retrieval_stats['top5']:.8f} "
            f"top10={best_retrieval_stats['top10']:.8f} "
            f"mean_rank={best_retrieval_stats['mean_rank']:.4f}"
        )


if __name__ == "__main__":
    main()
