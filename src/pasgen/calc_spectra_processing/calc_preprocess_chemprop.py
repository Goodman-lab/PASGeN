#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import dotenv
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Environment & utilities
# -----------------------------------------------------------------------------

from pasgen.paths import repo_root

dotenv.load_dotenv()
PASGEN_DIR = Path(os.getenv("PASGEN_DIR", repo_root())).resolve()

COMPOUND_CSV_PATH = os.getenv("CHEMPROP_COMPOUND_CSV")
if COMPOUND_CSV_PATH is None:
    calc_root = os.getenv("CHEMPROP_CALC_DIR") or os.getenv("CALCULATIONS_DIR")
    if calc_root:
        COMPOUND_CSV_PATH = str(Path(calc_root) / "total.csv")
    else:
        raise RuntimeError(
            "CHEMPROP_COMPOUND_CSV (or CHEMPROP_CALC_DIR/CALCULATIONS_DIR) is not set"
        )
COMPOUND_CSV_DF = pd.read_csv(COMPOUND_CSV_PATH)
SMILES_DICT = dict(zip(COMPOUND_CSV_DF['CID'], COMPOUND_CSV_DF['SMILES']))

from pasgen.util.nist_util import log_info, log_warning  # type: ignore
from pasgen.util.ir_mask_utils import build_mask, get_preparation_method, prep_method_to_jsonable  # type: ignore
from pasgen.util.spectra import normalize_pracht  # type: ignore
from pasgen.calc_spectra_processing.create_spectrum import (
    boltzmann,
    load_pytorch_model,
    pytorch_model_spectrum,
)  # type: ignore
from pasgen.calc_spectra_processing.calc_preprocess_nist import XtbLog  # type: ignore

logger = logging.getLogger("calc_preprocess_fast")
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def discover_logs(calc_dir: str) -> dict[int, list[Path]]:
    """Efficiently group *_freq.log files under split_* dirs by molecule ID."""
    groups: dict[int, list[Path]] = defaultdict(list)
    split_re = re.compile(r"split_\d+")
    file_re = re.compile(r"^(.+?)_(\d+)_freq\.log$")


    for root, _dirs, files in tqdm(os.walk(calc_dir), desc="Discovering molecules"):
        if len(groups) > 300000:
            break
        if not split_re.search(Path(root).name):
            continue  # skip non‑split dirs early
        for fname in files:
            m = file_re.match(fname)
            if m:
                mol_id = m.group(1)
                groups[mol_id].append(Path(root) / fname)
    return groups


# Globals initialised per worker
MODEL = None  # type: ignore
SCALING_FACTOR = 0.99
PLOT = False
OUTPUT_DIR: Path

WAVENUMBER_MIN = 500.0
WAVENUMBER_MAX = 3500.0
WAVENUMBER_STEP = 4.0
NUM_WAVENUMBER_POINTS = int((WAVENUMBER_MAX - WAVENUMBER_MIN) / WAVENUMBER_STEP) + 1
TARGET_WAVENUMBERS = np.linspace(
    WAVENUMBER_MIN,
    WAVENUMBER_MAX,
    num=NUM_WAVENUMBER_POINTS,
    endpoint=True,
)


def _worker_init(pt_model_path: str, scaling: float, plot: bool, out_dir: str):
    global MODEL, SCALING_FACTOR, PLOT, OUTPUT_DIR
    MODEL = load_pytorch_model(pt_model_path)
    SCALING_FACTOR = scaling
    PLOT = plot
    OUTPUT_DIR = Path(out_dir)


# ---- spectrum utilities -----------------------------------------------------

def _build_spectrum(conformers: List[Tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    x_grid = np.arange(400, 4002, 2)  # 2 cm‑1 spacing for broadening model

    energies = np.array([c[2] for c in conformers], dtype=float)
    weights = boltzmann(energies)

    y_sum = np.zeros_like(x_grid, dtype=float)
    for (freqs, intens, _E), w in zip(conformers, weights):
        broadened = pytorch_model_spectrum(
            freqs * SCALING_FACTOR,
            intens / intens.max(),
            x_grid,
            MODEL,
        )
        y_sum += w * broadened

    if np.max(y_sum) <= 0:
        return x_grid.copy(), np.zeros_like(x_grid)

    return x_grid, y_sum / np.max(y_sum)


# ---- worker -----------------------------------------------------------------

def _process_molecule(args: Tuple[int, List[str]]):
    """Worker function – returns (metadata_row, fail_rows, info)."""
    mol_id, path_list = args
    start_ts = time.time()
    info = {
        "mol_id": mol_id,
        "skipped": False,
        "num_conformers": 0,
        "elapsed": 0.0,
        "status": "ok",
    }
    try:
        smiles = SMILES_DICT[str(mol_id)]
    except KeyError:
        log_warning(f"Molecule {mol_id} not found in SMILES_DICT", logger)
        info.update({"status": "no_smiles", "skipped": True})
        info["elapsed"] = time.time() - start_ts
        return None, [], info
    json_path = OUTPUT_DIR / f"{mol_id}.json"
    if json_path.exists():
        # skip this molecule as it has already been processed
        metadata_row = {"ID": mol_id, "CAS": "", "NAME": "", "InChI": "", "inchikey": "", "SMILES": smiles}
        info.update({"skipped": True, "status": "exists"})
        info["elapsed"] = time.time() - start_ts
        return metadata_row, [], info
    conformers: List[Tuple[np.ndarray, np.ndarray, float]] = []
    fail_rows: list[tuple[str, str]] = []

    for p in path_list:
        try:
            log = XtbLog(p)
            conformers.append((log.wavenum, log.ir_intensities, log.E))
        except Exception as exc:
            fail_rows.append((p, f"parse error: {exc}"))

    if not conformers:
        fail_rows.append((str(mol_id), "no valid conformers"))
        info.update({"status": "no_conformers", "elapsed": time.time() - start_ts})
        return None, fail_rows, info

    info["num_conformers"] = len(conformers)

    try:
        raw_freq, raw_inten = _build_spectrum(conformers)
    except Exception as exc:
        fail_rows.append((str(mol_id), f"spectrum error: {exc}"))
        info.update({"status": "spectrum_error", "elapsed": time.time() - start_ts})
        return None, fail_rows, info

    # Align to experimental preprocessing
    interp = np.interp(TARGET_WAVENUMBERS, raw_freq, raw_inten, left=0.0, right=0.0)
    interp = np.nan_to_num(interp, nan=0.0, posinf=0.0, neginf=0.0)
    interp = np.clip(interp, 0.0, None)

    prep_method = get_preparation_method("calculated_gas")
    mask = build_mask(TARGET_WAVENUMBERS, prep_method)
    mask_bool = mask.astype(bool)

    if np.any(mask_bool):
        interp = normalize_pracht(TARGET_WAVENUMBERS, interp, mask_bool)
    interp[~mask_bool] = 0.0

    # ---- write outputs ------------------------------------------------------
    json_path = OUTPUT_DIR / f"{mol_id}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w") as h:
        json.dump({
            "wavenumber": TARGET_WAVENUMBERS.tolist(),
            "transmittance": interp.tolist(),
            "mask": mask.astype(int).tolist(),
            "state": "calculated_gas",
            "preparation_method": prep_method_to_jsonable(prep_method),
        }, h)

    if PLOT:
        plt.figure(figsize=(6, 3))
        plt.plot(TARGET_WAVENUMBERS, interp, linewidth=1)
        plt.gca().invert_xaxis()
        plt.xlabel(r"Wavenumber / cm$^{-1}$")
        plt.ylabel("Normalised absorbance")
        plt.tight_layout()
        plt.savefig(json_path.with_suffix(".png"), dpi=300)
        plt.close()

    meta_row = {"ID": mol_id, "CAS": "", "NAME": "", "InChI": "", "inchikey": "", "SMILES": smiles}
    info["elapsed"] = time.time() - start_ts
    return meta_row, fail_rows, info


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Fast calculated‑IR preprocessing")
    ap.add_argument("--calc_dir", required=True)
    ap.add_argument("--output_dir", default="data/ir/calculated_chemprop")
    ap.add_argument("--pt_model", default=f"{PASGEN_DIR}/calc_spectra_processing/model19.pt")
    ap.add_argument("--scaling_factor", type=float, default=0.99)
    ap.add_argument("--plot", action="store_true")
    default_workers = os.cpu_count() or 1
    default_workers = max(1, min(default_workers - 1, 8))
    ap.add_argument(
        "--max_workers",
        type=int,
        default=default_workers,
        help="Number of parallel workers (set to 1 to disable multiprocessing)",
    )
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    mol_logs = discover_logs(args.calc_dir)
    print(f'Discovered {len(mol_logs)} molecules')
    if not mol_logs:
        log_warning(f"No *_freq.log files under {args.calc_dir}", logger)
        return

    # -------- parallel pool --------------------------------------------------
    metadata_rows: list[dict] = []
    failed_rows: list[tuple[str, str]] = []

    processing_start = time.time()
    processed_new = 0
    skipped_existing = 0
    cumulative_time = 0.0

    def update_stats(meta_row, fails, info):
        nonlocal processed_new, skipped_existing, cumulative_time
        if meta_row:
            metadata_rows.append(meta_row)
        if fails:
            failed_rows.extend(fails)
        if not info:
            return

        if info.get("skipped"):
            skipped_existing += 1
            return

        status = info.get("status", "ok")
        if status != "ok":
            return

        processed_new += 1
        elapsed = float(info.get("elapsed", 0.0) or 0.0)
        cumulative_time += elapsed

        if elapsed > 10.0:
            log_info(
                f"Slow molecule {info.get('mol_id')} with {info.get('num_conformers')} conformers took {elapsed:.2f}s",
                logger,
            )

        if processed_new % 50 == 0:
            total_elapsed = max(time.time() - processing_start, 1e-6)
            avg_time = cumulative_time / processed_new
            rate = processed_new / total_elapsed
            log_info(
                f"Processed {processed_new} new spectra (avg {avg_time:.2f}s each, {rate:.2f}/s)",
                logger,
            )

    max_workers = max(1, args.max_workers or 1)
    if max_workers > 1:
        log_info(f"Launching pool with {max_workers} workers (chunksize=4)...", logger)
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_worker_init,
            initargs=(args.pt_model, args.scaling_factor, args.plot, args.output_dir),
        ) as pool:
            task_iter = (
                (mol_id, [str(p) for p in paths])
                for mol_id, paths in mol_logs.items()
            )
            for result in tqdm(
                pool.map(_process_molecule, task_iter, chunksize=4),
                total=len(mol_logs),
                desc="Molecules",
            ):
                if result is None:
                    continue
                meta_row, fails, info = result
                update_stats(meta_row, fails, info)
    else:
        global MODEL, SCALING_FACTOR, PLOT, OUTPUT_DIR
        MODEL = load_pytorch_model(args.pt_model)
        SCALING_FACTOR = args.scaling_factor
        PLOT = args.plot
        OUTPUT_DIR = Path(args.output_dir)
        for mol_id, paths in tqdm(mol_logs.items(), desc="Processing molecules"):
            result = _process_molecule((mol_id, [str(p) for p in paths]))
            if result is None:
                continue
            meta_row, fails, info = result
            update_stats(meta_row, fails, info)

    if processed_new:
        total_elapsed = max(time.time() - processing_start, 1e-6)
        avg_time = cumulative_time / processed_new
        rate = processed_new / total_elapsed
        log_info(
            f"Completed {processed_new} new spectra in {total_elapsed/3600:.2f}h (avg {avg_time:.2f}s, {rate:.2f}/s)",
            logger,
        )
    log_info(f"Skipped {skipped_existing} molecules with existing outputs", logger)

    # -------- CSV outputs ----------------------------------------------------
    pd.DataFrame(metadata_rows).to_csv(Path(args.output_dir) / "metadata.csv", index=False)
    pd.DataFrame(failed_rows, columns=["file", "reason"]).to_csv(
        Path(args.output_dir) / "failed_mols.csv", index=False)

    log_info(f"Done → {len(metadata_rows)} spectra", logger)


if __name__ == "__main__":
    main()
