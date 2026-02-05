#!/usr/bin/env python3
"""
Fast plot pipeline (aggregate-only, no pairwise CSVs)
=============================================================

Adds optional --molecule_list / --subset_label:
  - Only queries whose IDs appear in the list are evaluated (gallery is unchanged).
  - Outputs CSVs are suffixed with _<subset_label>.  NPZ writing is skipped on subset runs
    to avoid clobbering aggregate files used by global plots.

"""
from __future__ import annotations
import os, json, math, argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set
import re

import numpy as np
import pandas as pd
from tqdm import tqdm
import dotenv
from pasgen.paths import repo_root

dotenv.load_dotenv()
REPO_ROOT = repo_root()
PASGEN_DIR = Path(os.getenv("PASGEN_DIR", REPO_ROOT)).resolve()
CALCULATIONS_DIR = os.getenv("CALCULATIONS_DIR")
DEFAULT_MOLS_DIR = (
    Path(CALCULATIONS_DIR) / "mols"
    if CALCULATIONS_DIR
    else PASGEN_DIR / "data" / "ir" / "nist" / "mols"
)
REFINED_DIR = PASGEN_DIR / 'data' / 'ir' / 'nist' / 'refined'

PHASE_KEYWORDS = {
    'gas': ('gas', 'vapor', 'calculated_gas'),
    'liquid': ('liquid', 'melt', 'solution'),
    'solid': ('solid', 'film', 'pellet', 'kbr', 'nujol', 'fluorolube'),
}

_phase_cache: dict[int, str | None] = {}

def infer_phase(state: str | None) -> str | None:
    if not state:
        return None
    lowered = state.lower()
    for phase, keywords in PHASE_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return phase
    return None

def phase_for_id(mol_id: int) -> str | None:
    if mol_id in _phase_cache:
        return _phase_cache[mol_id]
    json_path = REFINED_DIR / f"{mol_id}.json"
    try:
        with open(json_path) as fh:
            payload = json.load(fh)
        phase = infer_phase(payload.get('state'))
    except FileNotFoundError:
        phase = None
    except Exception:
        phase = None
    _phase_cache[mol_id] = phase
    return phase


PRETRAIN_PAIRS = [
    ("mpnn", "mpnn_pretrained"),
    ("dimenet", "dimenet_pretrained"),
]

REF_SUBDIR = "preds_ir_spectrum_normalized_pracht"
REF_MODEL_FOR_MASKS = os.getenv('REF_MODEL_FOR_MASKS', 'dimenet_pretrained_dimenet_e128_h256_s32_b6')

XTB_CALC_DIR = os.getenv(
    "XTB_CALC_DIR",
    str(PASGEN_DIR / "data" / "ir" / "nist_xtb" / "calculated_lorentz"),
)
DFT_CALC_DIR = os.getenv(
    "DFT_CALC_DIR",
    str(PASGEN_DIR / "data" / "ir" / "nist_dft" / "calculated_dft"),
)


def set_numpy_threads(n: Optional[int]):
    if n is None:
        return
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))

def _safe_div(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return a / (b + eps)

def gaussian_kernel(dx: float, sigma: float, width_sigmas: float = 4.0) -> np.ndarray:
    import math as _math
    half = int(_math.ceil(width_sigmas * sigma / dx))
    g = np.arange(-half, half + 1, dtype=np.float32) * dx
    k = np.exp(-0.5 * (g / sigma) ** 2, dtype=np.float32)
    k /= k.sum()
    return k.astype(np.float32)

def fft_convolve_same_batch(Y: np.ndarray, k: np.ndarray) -> np.ndarray:
    n, l = Y.shape
    m = k.shape[0]
    out_len = l
    pad_len = l + m - 1
    fft_len = 1 << (pad_len - 1).bit_length()
    Yp = np.zeros((n, fft_len), dtype=np.float32)
    Yp[:, :l] = Y
    Kp = np.zeros(fft_len, dtype=np.float32)
    Kp[:m] = k
    FY = np.fft.rfft(Yp, axis=1)
    FK = np.fft.rfft(Kp)
    Z = np.fft.irfft(FY * FK, n=fft_len, axis=1)
    start = (m - 1) // 2
    return Z[:, start:start + out_len].astype(np.float32)


@dataclass
class SpectraBatch:
    ids: np.ndarray
    x: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    mask: np.ndarray
    fold_ids: Optional[np.ndarray] = None
    cache: dict = field(default_factory=dict, repr=False)


def _prepare_cached_arrays(batch: SpectraBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return sanitized predictions/ground truth (and their squared versions) with caching."""
    cache = batch.cache
    if 'pred_safe' not in cache:
        pred_safe = np.nan_to_num(batch.y_pred.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        cache['pred_safe'] = np.ascontiguousarray(pred_safe, dtype=np.float32)
        cache['pred_sq'] = cache['pred_safe'] * cache['pred_safe']
    if 'true_safe' not in cache:
        true_safe = np.nan_to_num(batch.y_true.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        cache['true_safe'] = np.ascontiguousarray(true_safe, dtype=np.float32)
        cache['true_sq'] = cache['true_safe'] * cache['true_safe']
    return cache['pred_safe'], cache['pred_sq'], cache['true_safe'], cache['true_sq']


def _pick_calc_x_key(calc_json: dict) -> str:
    for k in ("wavenumber", "x"):
        if k in calc_json:
            return k
    raise KeyError("Calculated spectrum JSON missing 'wavenumber'/'x'.")

def _pick_calc_y_key(calc_json: dict) -> str:
    for k in ("y_pred", "y", "y_calc", "transmittance"):
        if k in calc_json:
            return k
    raise KeyError("Calculated spectrum JSON missing 'y_pred'/'y'/'y_calc'/'transmittance'.")

def _filter_by_ranges(x: np.ndarray, *arrays: np.ndarray, ranges: List[Tuple[int,int]]):
    idx = np.zeros_like(x, dtype=bool)
    for lo, hi in ranges:
        idx |= (x >= lo) & (x <= hi)
    out = [x[idx]]
    for arr in arrays:
        out.append(np.asarray(arr)[idx])
    return (idx, *out)

def _load_first_json(folder: str) -> dict:
    js = [f for f in os.listdir(folder) if f.endswith('.json')]
    if not js:
        raise FileNotFoundError(f"No JSON in {folder}")
    with open(os.path.join(folder, js[0]), 'r') as fp:
        return json.load(fp)

def _load_reference_truth_and_mask_filtered(pasgen_dir: str, pred_range: str, loss_function: str, wavenumber_ranges: List[Tuple[int,int]]):
    base_ref = os.path.join(pasgen_dir, 'save', 'real', pred_range, loss_function, REF_MODEL_FOR_MASKS, REF_SUBDIR)
    if not os.path.exists(base_ref):
        raise FileNotFoundError(f"Reference dir not found: {base_ref}")

    ids: List[int] = []
    xs: Optional[np.ndarray] = None
    y_true_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []

    for name in os.listdir(base_ref):
        if not name.isdigit():
            continue
        j = _load_first_json(os.path.join(base_ref, name))
        x = np.asarray(j['x'], dtype=np.float32)
        yt = np.asarray(j['y_true'], dtype=np.float32)
        m  = np.asarray(j['mask'], dtype=bool)
        _, xf, ytf, mf = _filter_by_ranges(x, yt, m, ranges=wavenumber_ranges)
        if xs is None:
            xs = xf.astype(np.float32)
        else:
            if xf.shape != xs.shape or np.max(np.abs(xf - xs)) > 1e-6:
                ytf = np.interp(xs, xf, ytf, left=0.0, right=0.0).astype(np.float32)
                mf  = np.interp(xs, xf, mf.astype(np.float32), left=0.0, right=0.0) >= 0.5
        ids.append(int(name))
        y_true_list.append(ytf.astype(np.float32))
        mask_list.append(mf.astype(bool))

    if not ids:
        raise RuntimeError(f"No numeric IDs in {base_ref}")

    ids = np.array(ids, dtype=int)
    order = np.argsort(ids)
    ids = ids[order]
    y_true_arr = np.stack(y_true_list, axis=0)[order]
    mask_arr   = np.stack(mask_list, axis=0)[order]
    return ids, xs.astype(np.float32), y_true_arr.astype(np.float32), mask_arr

def load_calc_arrays(pasgen_dir: str, model: str, pred_range: str, loss_function: str, wavenumber_ranges: List[Tuple[int,int]]) -> SpectraBatch:
    ids, xs, y_true_arr, mask_arr = _load_reference_truth_and_mask_filtered(pasgen_dir, pred_range, loss_function, wavenumber_ranges)
    calc_dir = XTB_CALC_DIR if model == 'xtb_calc' else DFT_CALC_DIR
    if not os.path.exists(calc_dir):
        raise FileNotFoundError(f"Calc dir not found: {calc_dir}")

    # Support both layouts:
    # - <calc_dir>/<id>.json (current calc_preprocess_nist output)
    # - <calc_dir>/<pred_range>/<id>.json (older layout)
    calc_prefix = os.path.join(calc_dir, pred_range)
    if os.path.isdir(calc_prefix):
        calc_root = calc_prefix
    else:
        calc_root = calc_dir

    y_pred_list: List[np.ndarray] = []
    missing: List[int] = []
    for i in ids.tolist():
        path = os.path.join(calc_root, f"{i}.json")
        if not os.path.exists(path):
            missing.append(i)
            y_pred_list.append(np.full_like(xs, np.nan, dtype=np.float32))
            continue
        with open(path, 'r') as fp:
            cj = json.load(fp)
        xk = _pick_calc_x_key(cj); yk = _pick_calc_y_key(cj)
        x_calc = np.asarray(cj[xk], dtype=np.float32)
        y_calc = np.asarray(cj[yk], dtype=np.float32)
        if x_calc[0] > x_calc[-1]:
            x_calc = x_calc[::-1]; y_calc = y_calc[::-1]
        y_pred = np.interp(xs, x_calc, y_calc, left=0.0, right=0.0).astype(np.float32)
        y_pred_list.append(y_pred)

    if missing:
        print(f"[warn] {model}: {len(missing)} calc files missing (e.g., {missing[:5]}...) — rows kept with NaNs.")

    y_pred_arr = np.stack(y_pred_list, axis=0)

    return SpectraBatch(ids=ids, x=xs.astype(np.float32),
                        y_true=y_true_arr.astype(np.float32),
                        y_pred=y_pred_arr.astype(np.float32),
                        mask=mask_arr)


def _find_prediction_dirs(model_dir: Path) -> List[Tuple[Optional[int], Path]]:
    """
    Locate prediction directories for a trained model. Supports either the legacy
    single-directory layout or the new fold-specific layout:
      - <model_dir>/preds_ir_spectrum_normalized_pracht
      - <model_dir>/fold_<k>_preds_ir_spectrum_normalized_pracht
    Returns a list of (fold_id, Path) pairs sorted by fold.
    """
    model_dir = Path(model_dir)
    direct = model_dir / REF_SUBDIR
    if direct.is_dir():
        return [(None, direct)]

    fold_dirs: List[Tuple[Optional[int], Path]] = []
    fold_pattern = re.compile(r"fold_(\d+)_")
    for child in sorted(model_dir.iterdir()):
        if not child.is_dir():
            continue
        if not child.name.endswith(REF_SUBDIR):
            continue
        if not child.name.startswith("fold_"):
            fold_dirs.append((None, child))
            continue
        match = fold_pattern.match(child.name)
        fold_id: Optional[int] = int(match.group(1)) if match else None
        fold_dirs.append((fold_id, child))

    if not fold_dirs:
        raise FileNotFoundError(f"No prediction directories found in {model_dir}")

    fold_dirs.sort(key=lambda pair: (pair[0] if pair[0] is not None else math.inf, pair[1].name))
    return fold_dirs

def load_model_arrays(pasgen_dir: str, model: str, pred_range: str, loss_function: str, wavenumber_ranges: List[Tuple[int,int]]) -> SpectraBatch:
    if model in {"xtb_calc", "dft_calc"}:
        return load_calc_arrays(pasgen_dir, model, pred_range, loss_function, wavenumber_ranges)

    model_dir = Path(pasgen_dir) / 'save' / 'real' / pred_range / loss_function / model
    prediction_dirs = _find_prediction_dirs(model_dir)

    xs: Optional[np.ndarray] = None
    y_true_map: Dict[int, np.ndarray] = {}
    y_pred_map: Dict[int, np.ndarray] = {}
    mask_map: Dict[int, np.ndarray] = {}
    fold_map: Dict[int, Optional[int]] = {}

    for fold_id, pred_dir in prediction_dirs:
        for name in os.listdir(pred_dir):
            if not name.isdigit():
                continue
            d = os.path.join(pred_dir, name)
            j = _load_first_json(d)
            x = np.asarray(j['x'], dtype=np.float32)
            yt = np.asarray(j['y_true'], dtype=np.float32)
            yp = np.asarray(j['y_pred'], dtype=np.float32)
            m  = np.asarray(j['mask'], dtype=bool)

            _, xf, ytf, ypf, mf = _filter_by_ranges(x, yt, yp, m, ranges=wavenumber_ranges)
            if xs is None:
                xs = xf.astype(np.float32)
            else:
                if xf.shape != xs.shape or np.max(np.abs(xf - xs)) > 1e-6:
                    ytf = np.interp(xs, xf, ytf, left=0.0, right=0.0).astype(np.float32)
                    ypf = np.interp(xs, xf, ypf, left=0.0, right=0.0).astype(np.float32)
                    mf  = (np.interp(xs, xf, mf.astype(np.float32), left=0.0, right=0.0) >= 0.5)

            mol_id = int(name)
            if mol_id in y_true_map:
                raise RuntimeError(
                    f"Duplicate predictions for molecule {mol_id} detected in {model_dir}. "
                    "Ensure folds do not overlap or rerun with a clean output directory."
                )

            y_true_map[mol_id] = ytf.astype(np.float32)
            y_pred_map[mol_id] = ypf.astype(np.float32)
            mask_map[mol_id] = mf.astype(bool)
            fold_map[mol_id] = fold_id

    if not y_true_map:
        raise RuntimeError(f"No numeric IDs found under {model_dir}")

    ids = np.array(sorted(y_true_map.keys()), dtype=int)
    y_true_arr = np.stack([y_true_map[i] for i in ids], axis=0)
    y_pred_arr = np.stack([y_pred_map[i] for i in ids], axis=0)
    mask_arr   = np.stack([mask_map[i] for i in ids], axis=0)

    fold_values = [fold_map.get(int(i)) for i in ids]
    if any(f is not None for f in fold_values):
        fold_arr = np.array([(-1 if f is None else int(f)) for f in fold_values], dtype=int)
    else:
        fold_arr = None

    return SpectraBatch(
        ids=ids,
        x=xs.astype(np.float32),
        y_true=y_true_arr.astype(np.float32),
        y_pred=y_pred_arr.astype(np.float32),
        mask=mask_arr,
        fold_ids=fold_arr,
    )


def cosine_scores_block(
    Yp: np.ndarray,
    Yt: np.ndarray,
    Mj: np.ndarray,
    *,
    Yp_safe: np.ndarray | None = None,
    Yp_sq: np.ndarray | None = None,
):
    M = Mj.astype(np.float32)

    if Yp_safe is None:
        Yp_safe = np.nan_to_num(Yp, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    else:
        Yp_safe = Yp_safe
    Yt_safe = np.nan_to_num(Yt, nan=0.0, posinf=0.0, neginf=0.0)

    Yt_m = np.where(M, Yt_safe, 0.0)

    numer = Yp_safe @ Yt_m.T
    if Yp_sq is None:
        Yp_sq = (Yp_safe * Yp_safe)
    denom_pred_sq = Yp_sq @ M.T
    denom_true_sq = np.sum(Yt_m * Yt_m, axis=1)
    denom = np.sqrt(denom_pred_sq) * np.sqrt(denom_true_sq)[None, :]

    S = _safe_div(numer, denom)
    col_all_nan = ~np.isfinite(S).any(axis=0)
    if col_all_nan.any():
        print(f"[dbg] all-NaN cosine columns in this block: {int(col_all_nan.sum())}/{S.shape[1]}")

    return S.astype(np.float32), np.sqrt(denom_pred_sq).astype(np.float32), np.sqrt(denom_true_sq).astype(np.float32)


def cauchy_from_cosine(S: np.ndarray) -> np.ndarray:
    return (S * S).astype(np.float32)

def sis_scores_block(Yp_s: np.ndarray, Yt_s: np.ndarray, Mj: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    M = Mj.astype(np.float32)
    Yp_s = np.nan_to_num(Yp_s, nan=0.0, posinf=0.0, neginf=0.0)
    Yt_s = np.nan_to_num(Yt_s, nan=0.0, posinf=0.0, neginf=0.0)
    # SIS assumes non-negative intensities. This matters for calc baselines where
    # preprocessing FFT artifacts can introduce negative values.
    Yp_s = np.clip(Yp_s, 0.0, None)
    Yt_s = np.clip(Yt_s, 0.0, None)

    Tm = np.where(M, Yt_s, 0.0)
    t_sum = np.maximum(Tm.sum(axis=1, keepdims=True), eps)
    t     = Tm / t_sum
    logt  = np.log(np.clip(t, eps, None))

    p_sum = (Yp_s @ M.T)
    p_sum = np.maximum(p_sum, eps)

    Yp_safe = np.clip(Yp_s, eps, None)
    logYp = np.log(Yp_safe)
    # Use unclipped Yp_s for the multiplier so 0*log(0) contributes 0 instead of eps*log(eps).
    R = Yp_s * logYp

    term_A_num = R @ M.T
    term_B_num = Yp_s @ (logt * M).T

    A = (term_A_num / p_sum) - np.log(p_sum)
    B = term_B_num / p_sum

    C = (t * logt).sum(axis=1)

    D1 = logYp @ (t * M).T
    D = D1 - np.log(p_sum)

    SID = (A - B) + (C[None, :] - D)
    S = 1.0 / (1.0 + np.maximum(SID, 0.0))
    invalid = (M.sum(axis=1) == 0)
    if np.any(invalid):
        S[:, invalid] = np.nan
    return S.astype(np.float32)

def sis_scores_block_global(Yp_s: np.ndarray, Yt_s: np.ndarray, Mj: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    M = Mj.astype(np.float32)
    Yp_s = np.nan_to_num(Yp_s, nan=0.0, posinf=0.0, neginf=0.0)
    Yt_s = np.nan_to_num(Yt_s, nan=0.0, posinf=0.0, neginf=0.0)
    # SIS assumes non-negative intensities.
    Yp_s = np.clip(Yp_s, 0.0, None)
    Yt_s = np.clip(Yt_s, 0.0, None)

    Pglob = Yp_s.sum(axis=1, keepdims=True) + eps
    Tglob = Yt_s.sum(axis=1, keepdims=True) + eps
    Yp_n = Yp_s / Pglob
    Yt_n = Yt_s / Tglob

    Psum = Yp_n @ M.T
    Tm = Yt_n * M
    Tsum = Tm.sum(axis=1)

    logYp_n = np.log(np.maximum(Yp_n, eps))
    logYt_n = np.log(np.maximum(Yt_n, eps))

    term_p0logp0 = (Yp_n * logYp_n) @ M.T
    term_p0logt0 = Yp_n @ ((M * logYt_n).T)
    sum_t0logt0 = (Yt_n * logYt_n * M).sum(axis=1)
    term_t0logp0 = logYp_n @ Tm.T

    denomP = np.maximum(Psum, eps)
    denomT = np.maximum(Tsum[None, :], eps)

    SID = (term_p0logp0 - term_p0logt0) / denomP + (sum_t0logt0[None, :] - term_t0logp0) / denomT
    S = 1.0 / (1.0 + np.maximum(SID, 0.0))
    invalid = (M.sum(axis=1) == 0)
    if np.any(invalid):
        S[:, invalid] = np.nan
    return S.astype(np.float32)


def compute_morgan_fps(mol_dir: str, ids: np.ndarray, radius: int = 2, nbits: int = 2048):
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception as e:
        raise RuntimeError("RDKit is required for Tanimoto usage.") from e

    def load_mol(i: int):
        sdf = os.path.join(mol_dir, f"{i}conf001.sdf")
        suppl = Chem.SDMolSupplier(sdf, removeHs=False)
        return suppl[0] if suppl and len(suppl) > 0 else None

    fps = []
    for i in tqdm(ids, desc="Fingerprints", leave=False):
        m = load_mol(int(i))
        if m is None:
            raise FileNotFoundError(f"Missing SDF for {i}")
        gen = AllChem.GetMorganGenerator(radius, nbits)
        fp = gen.GetFingerprint(m)
        fps.append(fp)
    return fps


class P2Median:
    """P² quantile estimator for median (q=0.5)."""
    def __init__(self):
        self.n = 0
        self.initial = []

        self.q = 0.5
        self.m = None
        self.np = None
        self.ni = None

    def update(self, x: float):
        if not np.isfinite(x):
            return
        if self.n < 5:
            self.initial.append(x)
            self.n += 1
            if self.n == 5:
                self.initial.sort()
                self.m = np.array(self.initial, dtype=np.float64)
                self.ni = np.array([1, 2, 3, 4, 5], dtype=np.float64)
                self.np = np.array([1, 1 + 2 * self.q, 1 + 4 * self.q, 3 + 2 * self.q, 5], dtype=np.float64)
            return

        self.n += 1
        k = 0
        if x < self.m[0]:
            self.m[0] = x; k = 0
        elif x < self.m[1]:
            k = 0
        elif x < self.m[2]:
            k = 1
        elif x < self.m[3]:
            k = 2
        elif x <= self.m[4]:
            k = 3
        else:
            self.m[4] = x; k = 3

        self.ni[:k+1] += 1
        self.np += np.array([0, self.q/2, self.q, (1+self.q)/2, 1])
        self._adjust(1, 2); self._adjust(2, 2); self._adjust(3, 2)

    def _adjust(self, i, d):
        di = self.np[i] - self.ni[i]
        if (di >= 1 and self.ni[i+1]-self.ni[i] > 1) or (di <= -1 and self.ni[i-1]-self.ni[i] < -1):
            s = int(np.sign(di))
            hp = self.m[i] + s * ( (self.ni[i] - self.ni[i-1] + s) * (self.m[i+1] - self.m[i]) / (self.ni[i+1] - self.ni[i])
                                   + (self.ni[i+1] - self.ni[i] - s) * (self.m[i] - self.m[i-1]) / (self.ni[i] - self.ni[i-1]) ) / (self.ni[i+1] - self.ni[i-1])
            if self.m[i-1] < hp < self.m[i+1]:
                self.m[i] = hp
            else:
                self.m[i] += s * (self.m[i + s] - self.m[i]) / (self.ni[i + s] - self.ni[i])
            self.ni[i] += s

    def median(self) -> float:
        if self.n == 0:
            return float('nan')
        if self.n < 5:
            return float(np.median(self.initial))
        return float(self.m[2])

class PlotAggregates:
    def __init__(self,
                 tan_bins: int = 200,
                 score_bins: int = 200,
                 emp_bins: int = 200,
                 roc_bins: int = 200,
                 median_bins: int = 12):
        self.tan_edges = np.linspace(0.0, 1.0, tan_bins + 1).astype(np.float32)
        self.score_edges = np.linspace(0.0, 1.0, score_bins + 1).astype(np.float32)
        self.emp_edges = np.linspace(0.0, 1.0, emp_bins + 1).astype(np.float32)
        self.roc_edges = np.linspace(0.0, 1.0, roc_bins + 1).astype(np.float32)

        self.hex_tan_score = np.zeros((tan_bins, score_bins), dtype=np.int64)
        self.hex_emp_score = np.zeros((emp_bins, score_bins), dtype=np.int64)

        self.pos_hist = np.zeros(roc_bins, dtype=np.int64)
        self.neg_hist = np.zeros(roc_bins, dtype=np.int64)

        self.median_bins = median_bins
        self.tan_median_edges = np.linspace(0.0, 1.0, median_bins + 1).astype(np.float32)
        self.tan_median_centers = 0.5 * (self.tan_median_edges[:-1] + self.tan_median_edges[1:])
        self._median_estimators = [P2Median() for _ in range(median_bins)]
        self._median_counts = np.zeros(median_bins, dtype=np.int64)

    def _bin_ids(self, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(edges, values, side='right') - 1
        idx[(values < edges[0]) | (values >= edges[-1])] = -1
        return idx

    def ingest_pos(self, score_vec: np.ndarray):
        b = self._bin_ids(score_vec, self.roc_edges)
        mask = (b >= 0)
        bc = np.bincount(b[mask], minlength=self.pos_hist.size)
        self.pos_hist += bc

    def ingest_neg(self, score_vec: np.ndarray):
        b = self._bin_ids(score_vec, self.roc_edges)
        mask = (b >= 0)
        bc = np.bincount(b[mask], minlength=self.neg_hist.size)
        self.neg_hist += bc

    def ingest_hex_tan(self, tan_vals: np.ndarray, scores: np.ndarray):
        tb = self._bin_ids(tan_vals, self.tan_edges)
        sb = self._bin_ids(scores, self.score_edges)
        mask = (tb >= 0) & (sb >= 0)
        if not np.any(mask):
            return
        tb = tb[mask]; sb = sb[mask]
        np.add.at(self.hex_tan_score, (tb, sb), 1)

        mb = self._bin_ids(tan_vals, self.tan_median_edges)
        maskm = (mb >= 0) & np.isfinite(scores)
        for k, s_val in zip(mb[maskm], scores[maskm]):
            self._median_estimators[int(k)].update(float(s_val))
            self._median_counts[int(k)] += 1

    def ingest_hex_emp(self, emp_vals: np.ndarray, scores: np.ndarray):
        eb = self._bin_ids(emp_vals, self.emp_edges)
        sb = self._bin_ids(scores, self.score_edges)
        mask = (eb >= 0) & (sb >= 0)
        if not np.any(mask):
            return
        np.add.at(self.hex_emp_score, (eb[mask], sb[mask]), 1)

    def finalize(self) -> dict:
        medians = np.array([est.median() for est in self._median_estimators], dtype=np.float32)
        return dict(
            tan_edges=self.tan_edges, score_edges=self.score_edges, emp_edges=self.emp_edges, roc_edges=self.roc_edges,
            hex_tan_score=self.hex_tan_score, hex_emp_score=self.hex_emp_score,
            pos_hist=self.pos_hist, neg_hist=self.neg_hist,
            tan_median_centers=self.tan_median_centers, tan_median=medians, tan_median_counts=self._median_counts,
        )


def topk_ranks_and_aggregates(
    batch: SpectraBatch,
    metric: str,
    k_list: List[int],
    sigma: float,
    batch_queries: int,
    fps: Optional[list],
    tanimoto_filter: Optional[str],
    tanimoto_thresh: Optional[float],
    empirical_filter: Optional[Tuple[str, float, float]],
    agg: PlotAggregates,
    query_whitelist_ids: Optional[Set[int]] = None,
    sis_eps: float = 1e-12,
    sis_mode: str = "local",
) -> Tuple[Dict[int, float], Dict[int, np.ndarray], Dict[int, int], np.ndarray]:
    N, _ = batch.y_true.shape
    print(f'total number of molecules: {N}')
    ids = batch.ids
    idxs = np.arange(N, dtype=np.int32)

    Yp_safe, Yp_sq, Yt_full_safe, Yt_full_sq = _prepare_cached_arrays(batch)

    Yp_s = None
    Yt_s_all = None
    sis_fn = sis_scores_block_global if sis_mode == "global" else sis_scores_block
    if metric == 'masked_sis':
        dx = float(batch.x[1] - batch.x[0])
        kern = gaussian_kernel(dx, sigma).astype(np.float32)
        Yp_s = fft_convolve_same_batch(Yp_safe, kern)
        Yt_s_all = fft_convolve_same_batch(Yt_full_safe, kern)

    want_emp = True

    acc_hits = {k: np.zeros(N, dtype=bool) for k in k_list}
    valid_q  = np.zeros(N, dtype=bool)
    true_ranks: Dict[int, int] = {}
    fold_ids = batch.fold_ids if batch.fold_ids is not None else None

    def tanimoto_row(j: int) -> Optional[np.ndarray]:
        if fps is None:
            return None
        from rdkit import DataStructs
        return np.array(DataStructs.BulkTanimotoSimilarity(fps[j], fps), dtype=np.float32)

    for start in tqdm(range(0, N, batch_queries), desc=f"Scoring ({metric})", leave=False):
        end = min(start + batch_queries, N)
        B = end - start

        Yt = batch.y_true[start:end]
        Mj = batch.mask[start:end]

        if metric in ('masked_cosine', 'masked_cauchy'):
            S, _, _ = cosine_scores_block(batch.y_pred, Yt, Mj, Yp_safe=Yp_safe, Yp_sq=Yp_sq)
            if metric == 'masked_cauchy':
                S = cauchy_from_cosine(S)
        else:
            S = sis_fn(Yp_s, Yt_s_all[start:end], Mj, eps=sis_eps)

        E_cos = None; E_sis = None
        if want_emp:
            E_cos, _, _ = cosine_scores_block(batch.y_true, Yt, Mj, Yp_safe=Yt_full_safe, Yp_sq=Yt_full_sq)
            if Yt_s_all is None:
                dx = float(batch.x[1] - batch.x[0])
                kern = gaussian_kernel(dx, sigma).astype(np.float32)
                Yt_s_all = fft_convolve_same_batch(Yt_full_safe, kern)
            E_sis = sis_fn(Yt_s_all, Yt_s_all[start:end], Mj, eps=sis_eps)

        if empirical_filter is not None:
            basis, emin, emax = empirical_filter
            if basis in ('sis','cosine','cauchy') and (emin is not None or emax is not None):
                if basis == 'sis':
                    E_gate = E_sis
                else:
                    E_gate = E_cos
                    if basis == 'cauchy' and E_gate is not None:
                        E_gate = cauchy_from_cosine(E_gate)
                if E_gate is not None:
                    if emin is not None:
                        S[E_gate < emin] = np.nan
                    if emax is not None:
                        S[E_gate > emax] = np.nan

        for j_local in range(B):
            j = start + j_local
            if query_whitelist_ids is not None and int(ids[j]) not in query_whitelist_ids:
                continue

            scores = S[:, j_local].astype(np.float32)
            self_idx = j

            sims = tanimoto_row(j)
            allowed = np.isfinite(scores)
            fold_value = None
            if fold_ids is not None:
                fv = int(fold_ids[j])
                if fv >= 0:
                    fold_value = fv
            if fold_value is not None:
                allowed &= (fold_ids == fold_value)
            if tanimoto_filter is not None and sims is not None and tanimoto_thresh is not None:
                if tanimoto_filter == 'greater':
                    allowed &= (sims >= tanimoto_thresh)
                else:
                    allowed &= (sims <= tanimoto_thresh)
            allowed[self_idx] = True

            s = scores.copy()
            s[~allowed] = np.nan
            if not np.isfinite(s).any():
                continue

            s_fill = s.copy()
            s_fill[~np.isfinite(s_fill)] = -np.inf
            s_self = s_fill[self_idx]
            greater = (s_fill > s_self)
            equal   = (s_fill == s_self)
            equal_lower = equal & (idxs < self_idx)
            rank = int(greater.sum() + equal_lower.sum() + 1)

            valid_q[j] = True
            true_ranks[int(ids[j])] = rank
            for k in k_list:
                acc_hits[k][j] = (rank <= k)

            if np.isfinite(s[self_idx]):
                agg.ingest_pos(np.array([s[self_idx]]))
            neg_mask = allowed.copy()
            neg_mask[self_idx] = False
            neg_vals = s[neg_mask]
            neg_vals = neg_vals[np.isfinite(neg_vals)]
            if neg_vals.size:
                agg.ingest_neg(neg_vals)

            if sims is not None:
                mask_pairs = allowed & np.isfinite(scores) & np.isfinite(sims)
                if np.any(mask_pairs):
                    agg.ingest_hex_tan(sims[mask_pairs], scores[mask_pairs])

            E_here = None
            if metric == 'masked_sis' and E_sis is not None:
                E_here = E_sis[:, j_local]
            elif metric in ('masked_cosine', 'masked_cauchy') and E_cos is not None:
                E_here = E_cos[:, j_local]
                if metric == 'masked_cauchy' and E_here is not None:
                    E_here = (E_here * E_here)
            if E_here is not None:
                mask_emp = allowed & np.isfinite(scores) & np.isfinite(E_here)
                if np.any(mask_emp):
                    agg.ingest_hex_emp(E_here[mask_emp], scores[mask_emp])

    denom = int(valid_q.sum())
    acc1_by_k = {k: (float((acc_hits[k] & valid_q).sum()) / denom if denom > 0 else float('nan')) for k in k_list}
    topk_hits = {k: acc_hits[k] for k in k_list}
    return acc1_by_k, topk_hits, true_ranks, valid_q


def _read_id_list(path: str) -> Set[int]:
    ids: Set[int] = set()
    if path.lower().endswith('.csv'):
        df = pd.read_csv(path)
        preferred = ['id','true_id','nist_id','mol_id','molecule_id']
        col = None
        for c in preferred:
            if c in df.columns:
                col = c; break
        if col is None:
            for c in df.columns:
                try:
                    tmp = pd.to_numeric(df[c], errors='coerce')
                    if tmp.notna().sum() > 0:
                        col = c; break
                except Exception:
                    continue
        if col is None:
            raise ValueError(f"Could not find an ID column in {path}")
        vals = pd.to_numeric(df[col], errors='coerce').dropna().astype(int).tolist()
        ids.update(int(v) for v in vals)
    else:
        with open(path, 'r') as fp:
            for line in fp:
                s = line.strip()
                if not s:
                    continue
                try:
                    ids.add(int(s))
                except Exception:
                    pass
    if not ids:
        raise ValueError(f"No IDs parsed from {path}")
    return ids


def main():
    ap = argparse.ArgumentParser(description="Fast plot pipeline (aggregate-only; no pairwise CSVs)")
    ap.add_argument('--pred_range', default='500_3500')
    ap.add_argument('--windows', default='500_1800,1000_1800,500_1800_2500_3500,500_3500,1250_1600,500_1600', help='comma list, e.g. 500_1800 or 500_1800_2500_3500')
    ap.add_argument('--models', default='consensus_dimenet_mpnn,dimenet_pretrained_dimenet_e128_h256_s32,dimenet_pretrained_dimenet_e128_h256_s32_b6,mpnn_pretrained_mpnn_e128_h256_s32,mpnn_pretrained_mpnn_e128_h256_s32_m4,mpnn_mpnn_e128_h256_s32_m4,dimenet_dimenet_e128_h256_s32_b6,xtb_calc,dft_calc')
    ap.add_argument('--metrics', default='cosine,sis')
    ap.add_argument('--k_list', default='1,2,3,4,5,6,7,8,9,10')
    ap.add_argument('--out_dir', default='analysis/pipeline/data')
    ap.add_argument('--plots_dir', default='analysis/pipeline/plots')
    ap.add_argument('--loss_function', choices=['mse_pearson','cosine_mse'], default='mse_pearson')

    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--batch_queries', type=int, default=128)
    ap.add_argument('--sis_sigma', type=float, default=10.0)
    ap.add_argument('--sis_eps', type=float, default=1e-12)
    ap.add_argument('--sis_mode', choices=['local', 'global'], default='local',
                    help="SIS formulation: 'local' is current masked normalization; 'global' matches the older global-normalization variant.")

    ap.add_argument('--empirical_basis', choices=['none','sis','cosine','cauchy'], default='none')
    ap.add_argument('--empirical_min', type=float, default=None)
    ap.add_argument('--empirical_max', type=float, default=None)

    ap.add_argument('--mols_dir', default=str(DEFAULT_MOLS_DIR))
    ap.add_argument('--tanimoto_filter', choices=['none','greater','less'], default='none')
    ap.add_argument('--tanimoto_thresh', type=float, default=0.2)
    ap.add_argument('--tanimoto_mode', choices=['auto','enable','disable'], default='auto',
                    help="Control fingerprint/Tanimoto computation. 'auto' disables it for large datasets unless a filter is requested.")
    ap.add_argument('--tanimoto_auto_threshold', type=int, default=6000,
                    help="When --tanimoto_mode=auto, skip Tanimoto if #molecules exceeds this threshold.")

    ap.add_argument('--hex_tan_bins', type=int, default=40)
    ap.add_argument('--hex_score_bins', type=int, default=40)
    ap.add_argument('--hex_emp_bins', type=int, default=200)
    ap.add_argument('--roc_score_bins', type=int, default=200)
    ap.add_argument('--median_tan_bins', type=int, default=12)

    ap.add_argument('--molecule_list', default=None, help='CSV/TXT of integer IDs to use as QUERIES only')
    ap.add_argument('--subset_label', default=None, help='Used to suffix output CSV names; defaults to basename of molecule_list')

    args = ap.parse_args()

    set_numpy_threads(args.threads)
    dotenv.load_dotenv()
    pasgen_dir = str(PASGEN_DIR)

    models = [m.strip() for m in args.models.split(',') if m.strip()]
    metric_map = {'cosine': 'masked_cosine', 'sis': 'masked_sis', 'cauchy': 'masked_cauchy'}
    metrics = [metric_map[m.strip().lower()] for m in args.metrics.split(',') if m.strip()]
    k_list = [int(k) for k in args.k_list.split(',') if k.strip()]
    tan_filter_opt = None if args.tanimoto_filter == 'none' else args.tanimoto_filter

    def parse_window(w: str) -> List[Tuple[int,int]]:
        parts = [int(x) for x in w.split('_')]
        return [(parts[i], parts[i+1]) for i in range(0, len(parts), 2)]
    windows = [parse_window(w) for w in args.windows.split(',') if w.strip()]

    query_whitelist_ids: Optional[Set[int]] = None
    subset_label = args.subset_label
    if args.molecule_list:
        query_whitelist_ids = _read_id_list(args.molecule_list)
        if subset_label is None:
            subset_label = os.path.splitext(os.path.basename(args.molecule_list))[0]
        print(f"[info] Restricting queries to {len(query_whitelist_ids)} IDs (subset_label={subset_label}).")

    os.makedirs(args.out_dir, exist_ok=True)
    agg_dir = os.path.join(args.out_dir, 'pairwise_aggregates')
    os.makedirs(agg_dir, exist_ok=True)
    def _csv_path(stem: str) -> str:
        return os.path.join(args.out_dir, f"{stem}{('_' + subset_label) if subset_label else ''}.csv")

    rows_summary = []
    rows_summary_k = []
    rows_raw = []
    rows_ranks = []
    lifts_rows = []

    fps_cache: Dict[Tuple[int, ...], list] = {}
    tanimoto_skip_logged = False

    for window_ranges in windows:
        window_key = '_'.join(f"{a}_{b}" for a,b in window_ranges)
        for model in models:
            print(f'\n Processing model {model} window {window_key} ...')
            try:
                batch = load_model_arrays(pasgen_dir, model, args.pred_range, args.loss_function, window_ranges)
            except Exception as e:
                print(f"[skip] {model} {window_key}: {e}")
                continue

            phases_all = np.array([phase_for_id(int(i)) for i in batch.ids], dtype=object)
            phase_lookup = {int(i): phases_all[idx] for idx, i in enumerate(batch.ids.tolist())}
            fold_lookup: Optional[Dict[int, Optional[int]]] = None
            if batch.fold_ids is not None:
                fold_lookup = {}
                for mol_id, fold_val in zip(batch.ids.tolist(), batch.fold_ids.tolist()):
                    fold_lookup[int(mol_id)] = None if int(fold_val) < 0 else int(fold_val)
            fold_values_present: List[int] = []
            if batch.fold_ids is not None:
                fold_values_present = sorted({int(f) for f in batch.fold_ids.tolist() if int(f) >= 0})

            fps = None
            need_tanimoto = False
            if args.tanimoto_mode == 'enable':
                need_tanimoto = True
            elif args.tanimoto_mode == 'auto':
                if tan_filter_opt is not None:
                    need_tanimoto = True
                elif len(batch.ids) <= args.tanimoto_auto_threshold:
                    need_tanimoto = True
                else:
                    if not tanimoto_skip_logged:
                        print(f"[info] Skipping Tanimoto (N={len(batch.ids)} > {args.tanimoto_auto_threshold}); use --tanimoto_mode enable to force.")
                        tanimoto_skip_logged = True
            else:
                if not tanimoto_skip_logged:
                    print("[info] Skipping Tanimoto as requested (--tanimoto_mode=disable).")
                    tanimoto_skip_logged = True

            if need_tanimoto:
                try:
                    key = tuple(batch.ids.tolist())
                    if key not in fps_cache:
                        fps_cache[key] = compute_morgan_fps(args.mols_dir, batch.ids)
                    fps = fps_cache[key]
                except Exception as e:
                    print(f"[warn] Tanimoto aggregates disabled for {model} ({window_key}): {e}")
                    fps = None

            pred_safe, pred_sq, true_safe, true_sq = _prepare_cached_arrays(batch)
            sis_fn = sis_scores_block_global if args.sis_mode == 'global' else sis_scores_block
            for metric in metrics:
                if metric in ('masked_cosine', 'masked_cauchy'):
                    Sself, _, _ = cosine_scores_block(batch.y_pred, batch.y_true, batch.mask,
                                                      Yp_safe=pred_safe, Yp_sq=pred_sq)
                    diag = np.diag(Sself)
                    if metric == 'masked_cauchy':
                        diag = diag * diag
                else:
                    dx = float(batch.x[1] - batch.x[0])
                    kern = gaussian_kernel(dx, args.sis_sigma).astype(np.float32)
                    Yp_s = fft_convolve_same_batch(pred_safe, kern)
                    Yt_s = fft_convolve_same_batch(true_safe, kern)
                    S = sis_fn(Yp_s, Yt_s, batch.mask, eps=args.sis_eps)
                    diag = np.diag(S)

                if query_whitelist_ids is not None:
                    keep = np.isin(batch.ids, np.array(list(query_whitelist_ids), dtype=int))
                    diag = diag[keep]
                    phases_diag = phases_all[keep]
                else:
                    phases_diag = phases_all

                rows_raw.append({
                    'model': model,
                    'pred_range': args.pred_range,
                    'wavenumber_range': window_key,
                    'window': window_key.replace('_', '-'),
                    'metric': metric,
                    'mean_metric': float(np.nanmean(diag)) if diag.size else float('nan'),
                    'fold': None,
                })

                if phases_diag.size:
                    for phase_label in PHASE_KEYWORDS:
                        mask = (phases_diag == phase_label)
                        if not mask.any():
                            continue
                        diag_phase = diag[mask]
                        if diag_phase.size == 0 or not np.isfinite(diag_phase).any():
                            continue
                        rows_raw.append({
                            'model': model,
                            'pred_range': args.pred_range,
                            'wavenumber_range': window_key,
                            'window': window_key.replace('_', '-'),
                            'metric': metric,
                            'mean_metric': float(np.nanmean(diag_phase)),
                            'phase': phase_label,
                            'fold': None,
                        })

                if fold_values_present:
                    for fold_val in fold_values_present:
                        fold_mask = (batch.fold_ids == fold_val)
                        diag_fold = diag[fold_mask]
                        if diag_fold.size == 0 or not np.isfinite(diag_fold).any():
                            continue
                        rows_raw.append({
                            'model': model,
                            'pred_range': args.pred_range,
                            'wavenumber_range': window_key,
                            'window': window_key.replace('_', '-'),
                            'metric': metric,
                            'mean_metric': float(np.nanmean(diag_fold)),
                            'fold': int(fold_val),
                        })

            emp = None
            if args.empirical_basis != 'none' and (args.empirical_min is not None or args.empirical_max is not None):
                emp = (args.empirical_basis, args.empirical_min, args.empirical_max)

            for metric in metrics:
                agg = PlotAggregates(
                    tan_bins=args.hex_tan_bins,
                    score_bins=args.hex_score_bins,
                    emp_bins=args.hex_emp_bins,
                    roc_bins=args.roc_score_bins,
                    median_bins=args.median_tan_bins,
                )
                acc_by_k, topk_hits, true_ranks, valid_mask = topk_ranks_and_aggregates(
                    batch=batch,
                    metric=metric,
                    k_list=k_list,
                    sigma=args.sis_sigma,
                    batch_queries=args.batch_queries,
                    fps=fps,
                    tanimoto_filter=tan_filter_opt,
                    tanimoto_thresh=args.tanimoto_thresh,
                    empirical_filter=emp,
                    agg=agg,
                    query_whitelist_ids=query_whitelist_ids,
                    sis_eps=args.sis_eps,
                    sis_mode=args.sis_mode,
                )
                print("[dbg] true_ranks size:", len(true_ranks))

                setup = ('pretrain-ft' if ('pretrain' in model or 'pretrained' in model) else 'exp-only')
                model_base = model.replace('_pretrained','')
                min_k = min(k_list)
                for k, acc in acc_by_k.items():
                    rows_summary_k.append({
                        'model': model, 'pred_range': args.pred_range,
                        'wavenumber_range': window_key, 'window': window_key.replace('_','-'),
                        'metric': metric, 'k': k, 'accuracy': acc,
                        'fold': None,
                    })
                rows_summary.append({
                    'model': model, 'model_base': model_base,
                    'setup': setup, 'pred_range': args.pred_range,
                    'wavenumber_range': window_key, 'window': window_key.replace('_','-'),
                    'metric': metric, 'accuracy': acc_by_k[min_k],
                    'fold': None,
                })

                if fold_values_present:
                    for fold_val in fold_values_present:
                        fold_mask = (batch.fold_ids == fold_val)
                        valid_fold = valid_mask & fold_mask
                        denom_fold = int(valid_fold.sum())
                        if denom_fold == 0:
                            continue
                        for k, hits in topk_hits.items():
                            acc_fold = float((hits & valid_fold).sum()) / denom_fold
                            rows_summary_k.append({
                                'model': model,
                                'pred_range': args.pred_range,
                                'wavenumber_range': window_key,
                                'window': window_key.replace('_','-'),
                                'metric': metric,
                                'k': k,
                                'accuracy': acc_fold,
                                'fold': int(fold_val),
                            })
                        rows_summary.append({
                            'model': model,
                            'model_base': model_base,
                            'setup': setup,
                            'pred_range': args.pred_range,
                            'wavenumber_range': window_key,
                            'window': window_key.replace('_','-'),
                            'metric': metric,
                            'accuracy': float((topk_hits[min_k] & valid_fold).sum()) / denom_fold,
                            'fold': int(fold_val),
                        })

                phase_ranks: Dict[str, List[int]] = {}
                phase_fold_ranks: Dict[Tuple[str, int], List[int]] = {}
                for qid, rnk in true_ranks.items():
                    phase_label = phase_lookup.get(int(qid))
                    if phase_label:
                        phase_ranks.setdefault(phase_label, []).append(int(rnk))
                        if fold_lookup is not None:
                            fold_val = fold_lookup.get(int(qid))
                            if fold_val is not None:
                                phase_fold_ranks.setdefault((phase_label, fold_val), []).append(int(rnk))
                    rows_ranks.append({
                        'model': model, 'pred_range': args.pred_range,
                        'wavenumber_range': window_key, 'window': window_key.replace('_','-'),
                        'metric': metric, 'true_id': qid,
                        'cand_count': int(batch.ids.shape[0]), 'true_rank': int(rnk),
                        'phase': phase_label,
                        'fold': (fold_lookup.get(int(qid)) if fold_lookup is not None else None),
                    })

                for phase_label, ranks_list in phase_ranks.items():
                    if not ranks_list:
                        continue
                    ranks_arr = np.asarray(ranks_list, dtype=float)
                    for k in k_list:
                        acc_phase = float(np.mean(ranks_arr <= k)) if ranks_arr.size else float('nan')
                        rows_summary_k.append({
                            'model': model, 'pred_range': args.pred_range,
                            'wavenumber_range': window_key, 'window': window_key.replace('_','-'),
                            'metric': metric, 'k': k, 'accuracy': acc_phase, 'phase': phase_label,
                            'fold': None,
                        })
                    rows_summary.append({
                        'model': model, 'model_base': model_base,
                        'setup': setup, 'pred_range': args.pred_range,
                        'wavenumber_range': window_key, 'window': window_key.replace('_','-'),
                        'metric': metric, 'accuracy': float(np.mean(ranks_arr <= min_k)),
                        'phase': phase_label,
                        'fold': None,
                    })

                    if fold_values_present:
                        for fold_val in fold_values_present:
                            sub_ranks = phase_fold_ranks.get((phase_label, fold_val))
                            if not sub_ranks:
                                continue
                            ranks_phase_fold = np.asarray(sub_ranks, dtype=float)
                            for k in k_list:
                                acc_phase_fold = float(np.mean(ranks_phase_fold <= k)) if ranks_phase_fold.size else float('nan')
                                rows_summary_k.append({
                                    'model': model,
                                    'pred_range': args.pred_range,
                                    'wavenumber_range': window_key,
                                    'window': window_key.replace('_','-'),
                                    'metric': metric,
                                    'k': k,
                                    'accuracy': acc_phase_fold,
                                    'phase': phase_label,
                                    'fold': int(fold_val),
                                })
                            rows_summary.append({
                                'model': model,
                                'model_base': model_base,
                                'setup': setup,
                                'pred_range': args.pred_range,
                                'wavenumber_range': window_key,
                                'window': window_key.replace('_','-'),
                                'metric': metric,
                                'accuracy': float(np.mean(ranks_phase_fold <= min_k)) if ranks_phase_fold.size else float('nan'),
                                'phase': phase_label,
                                'fold': int(fold_val),
                            })

                if query_whitelist_ids is None:
                    meta = dict(model=model, metric=metric, wavenumber_range=window_key,
                                pred_range=args.pred_range, setup=setup)
                    data = agg.finalize()
                    out = {**data, **{f"meta_{k}": v for k, v in meta.items()}}
                    np.savez_compressed(
                        os.path.join(agg_dir, f"agg_{model}_{metric}_{window_key}_{args.pred_range}.npz"),
                        **out
                    )

    df_sum = pd.DataFrame(rows_summary)
    if not df_sum.empty:
        for metric in sorted(df_sum['metric'].unique()):
            sub = df_sum[(df_sum['metric']==metric) & (df_sum['fold'].isna())]
            for base, ft in PRETRAIN_PAIRS:
                l = sub[sub['model']==base][['pred_range','wavenumber_range','window','accuracy']]
                r = sub[sub['model']==ft][['pred_range','wavenumber_range','window','accuracy']]
                m = pd.merge(l, r, on=['pred_range','wavenumber_range','window'], suffixes=('_base','_ft'))
                if not m.empty:
                    for _, row in m.iterrows():
                        lifts_rows.append({
                            'metric': metric, 'base_model': base, 'finetuned_model': ft,
                            'pred_range': row['pred_range'], 'wavenumber_range': row['wavenumber_range'],
                            'window': row['window'],
                            'delta_accuracy': float(row['accuracy_ft'] - row['accuracy_base'])
                        })

    pd.DataFrame(rows_summary).to_csv(_csv_path('summary_accuracy'), index=False)
    pd.DataFrame(rows_summary_k).to_csv(_csv_path('summary_accuracy_k'), index=False)
    pd.DataFrame(rows_raw).to_csv(_csv_path('raw_mean_metrics'), index=False)
    pd.DataFrame(rows_ranks).to_csv(_csv_path('true_ranks'), index=False)
    if lifts_rows:
        pd.DataFrame(lifts_rows).to_csv(_csv_path('pretrain_lift'), index=False)

    print("Done. Wrote:")
    for f in ['summary_accuracy','summary_accuracy_k','raw_mean_metrics','true_ranks','pretrain_lift']:
        p = _csv_path(f)
        if os.path.exists(p):
            print("  ", p)
    print("Aggregates in:", agg_dir)
    if query_whitelist_ids is not None:
        print("Note: NPZ aggregates were NOT written for subset runs.")

if __name__ == '__main__':
    main()
