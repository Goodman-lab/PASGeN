#!/usr/bin/env python3

from __future__ import annotations
import os
import re
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt

import dotenv
from pasgen.paths import repo_root

dotenv.load_dotenv()
PASGEN_DIR = Path(os.getenv("PASGEN_DIR", repo_root())).resolve()
CALC_DIR = os.getenv("CALCULATIONS_DIR")
TEST_SET_CSV = os.getenv("TEST_SET_CSV")
if TEST_SET_CSV:
    TEST_SET_PATH = Path(TEST_SET_CSV)
elif CALC_DIR:
    TEST_SET_PATH = Path(CALC_DIR) / "test_set.csv"
else:
    TEST_SET_PATH = PASGEN_DIR / "test_set.csv"
DEFAULT_MOL_DIR = (
    Path(CALC_DIR) / "mols"
    if CALC_DIR
    else PASGEN_DIR / "data" / "ir" / "nist" / "mols"
)

try:
    from pasgen.util.nist_util import log_error, log_warning, log_info, log_debug  # type: ignore
    from pasgen.util.spectra import normalize_pracht  # type: ignore
except Exception:
    def log_info(msg, *_): print(msg)
    def log_warning(msg, *_): print("[warn]", msg)
    def log_error(msg, *_): print("[err]", msg)
    def log_debug(msg, *_): pass

logger = logging.getLogger(__name__)

# =============================================================================
# Parsers for calc logs
# =============================================================================

class GaussLog:
    """Parse Gaussian .log/.out for frequencies, intensities, and energies."""
    def __init__(self, file: str):
        if not (file.endswith(".log") or file.endswith(".out")):
            raise TypeError("A Gaussian .log/.out file must be provided")
        self.file = file
        self.name = os.path.basename(file)
        self.termination = False
        self.wavenum: np.ndarray | None = None
        self.ir_intensities: np.ndarray | None = None
        self.E: float | None = None
        self.G: float | None = None
        self._get_termination()
        self._get_freq_ir()
        self._get_energies()

    def _get_termination(self):
        pat = re.compile(r"Normal termination of Gaussian", re.IGNORECASE)
        with open(self.file, "r", errors="ignore") as fh:
            for line in fh:
                if pat.search(line):
                    self.termination = True
                    return
        self.termination = False

    def _get_freq_ir(self):
        freq_pat = re.compile(r"^\s*Frequencies\s*--\s*(.*)$")
        ir_pat   = re.compile(r"^\s*IR\s+Inten\s*--\s*(.*)$")
        freqs, intens = [], []
        with open(self.file, "r", errors="ignore") as fh:
            lines = fh.readlines()
        i, n = 0, len(lines)
        while i < n:
            m = freq_pat.match(lines[i])
            if m:
                these = [float(x) for x in m.group(1).split()]
                j, block_ir = i + 1, None
                while j < n:
                    m2 = ir_pat.match(lines[j])
                    if m2:
                        block_ir = [float(x) for x in m2.group(1).split()]
                        break
                    if freq_pat.match(lines[j]):  # next block
                        break
                    j += 1
                if block_ir is not None:
                    take = min(len(these), len(block_ir))
                    for k in range(take):
                        if these[k] != 0.0:
                            freqs.append(these[k])
                            intens.append(block_ir[k])
            i += 1
        if freqs and intens and len(freqs) == len(intens):
            self.wavenum = np.array(freqs, dtype=np.float32)
            self.ir_intensities = np.array(intens, dtype=np.float32)

    def _get_energies(self):
        scf_pat = re.compile(r"SCF Done:\s+E\([^)]+\)\s*=\s*(-?\d+\.\d+)\s+A\.U\.", re.IGNORECASE)
        g_pat   = re.compile(r"Sum of electronic and thermal Free Energies=\s*(-?\d+\.\d+)", re.IGNORECASE)
        E_last = None; G_last = None
        with open(self.file, "r", errors="ignore") as fh:
            for line in fh:
                m1 = scf_pat.search(line)
                if m1:
                    try: E_last = float(m1.group(1))
                    except: pass
                m2 = g_pat.search(line)
                if m2:
                    try: G_last = float(m2.group(1))
                    except: pass
        if E_last is not None: self.E = float(E_last)
        if G_last is not None: self.G = float(G_last)

class XtbLog:
    """Parse xtb freq.log + opt.xyz energies."""
    def __init__(self, file: str):
        if ".log" not in file:
            raise TypeError("An xtb .log file must be provided")
        self.file = file
        self.name = os.path.basename(file)
        self.termination = False
        self.wavenum: np.ndarray | None = None
        self.ir_intensities: np.ndarray | None = None
        self.E: float | None = None
        self.G: float | None = None
        self._get_termination()
        if not self.termination:
            log_warning(f"xtb not normally terminated: {self.name}", logger)
        else:
            self._get_freq()
            self._get_energy()

    def _get_termination(self):
        with open(self.file, "r", errors="ignore") as fh:
            for line in fh:
                if "normal termination" in line:
                    self.termination = True
                    return
        self.termination = False

    def _get_freq(self):
        with open(self.file, "r", errors="ignore") as fh:
            txt = [x.strip() for x in fh.readlines()]
        # locate frequency printout
        for i, line in enumerate(txt):
            if "Frequency Printout" in line:
                txt = txt[i + 3:]
                break
        # frequencies
        w = []
        for i, line in enumerate(txt):
            if "reduced masses" in line:
                txt = txt[i + 1:]
                break
            m = re.findall(r"\s+(-?\d+\.\d+)", line)
            if m:
                w.extend([float(v) for v in m])
        # IR intensities
        ints = []
        for i, line in enumerate(txt):
            if "IR intensities" in line:
                txt = txt[i + 1:]
                break
        for i, line in enumerate(txt):
            if "Raman intensities" in line:
                break
            m = re.findall(r"\d+:\s+(\d+\.\d+)", line)
            if m:
                ints.extend([float(v) for v in m])
        # remove zero-freqs
        pairs = [(fv, iv) for fv, iv in zip(w, ints) if fv != 0]
        if pairs:
            ww, ii = list(zip(*pairs))
            self.wavenum = np.array(ww, dtype=np.float32)
            self.ir_intensities = np.array(ii, dtype=np.float32)

    def _get_energy(self):
        with open(self.file, "r", errors="ignore") as fh:
            txt = [x.strip() for x in fh.readlines()]
        for line in txt:
            m = re.search(r"TOTAL ENERGY\s+(-?\d+\.\d+)", line)
            if m: 
                try: self.E = float(m.group(1)); continue
                except: pass
            m = re.search(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)", line)
            if m:
                try: self.G = float(m.group(1))
                except: pass

# =============================================================================
# Fast broadening & helpers
# =============================================================================

def make_lorentz_kernel(dx: float, fwhm: float) -> np.ndarray:
    """Discrete Lorentz kernel normalised so that sum(k)*dx ≈ 1."""
    gamma = fwhm / 2.0
    half = int(np.ceil(8.0 * gamma / dx))          # wide tails
    x = np.arange(-half, half + 1, dtype=np.float32) * dx
    k = (gamma / np.pi) / (x * x + gamma * gamma)
    k = k.astype(np.float32)
    k /= (k.sum() * dx + 1e-12)
    return k

def fft_convolve_same(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Real-FFT 'same' convolution (float32)."""
    n, m = y.shape[0], k.shape[0]
    L = 1 << (n + m - 1 - 1).bit_length()
    Y = np.fft.rfft(y, n=L)
    K = np.fft.rfft(k, n=L)
    z = np.fft.irfft(Y * K, n=L)
    start = (m - 1) // 2
    out = z[start:start + n]
    return out.astype(np.float32)

def sticks_to_grid(freqs: np.ndarray, intens: np.ndarray, grid_min: float, dx: float, n: int) -> np.ndarray:
    """Linearly splat sticks into nearest two bins on the fixed grid."""
    y = np.zeros(n, dtype=np.float32)
    if freqs.size == 0:
        return y
    t = (freqs - grid_min) / dx
    i0 = np.floor(t).astype(np.int64)
    w1 = (t - i0).astype(np.float32)
    w0 = 1.0 - w1
    # bounds checks for both bins
    mask0 = (i0 >= 0) & (i0 < n)
    mask1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    if mask0.any():
        np.add.at(y, i0[mask0], (w0[mask0] * intens[mask0]).astype(np.float32))
    if mask1.any():
        np.add.at(y, (i0 + 1)[mask1], (w1[mask1] * intens[mask1]).astype(np.float32))
    return y

def boltzmann_weights(energies: np.ndarray, temperature: float) -> np.ndarray:
    """
    Boltzmann weights from absolute energies in Hartree (A.U.).
    k_B = 3.166811563e-6 Hartree/K.
    """
    E = np.asarray(energies, dtype=np.float64)
    if E.size == 0 or not np.isfinite(E).any():
        return np.array([], dtype=np.float32)
    E = E - np.nanmin(E)  # stability
    kT = 3.166811563e-6 * float(temperature)
    if kT <= 0:
        w = np.zeros_like(E); w[0] = 1.0
        return w.astype(np.float32)
    w = np.exp(-E / kT)
    w[~np.isfinite(w)] = 0.0
    s = w.sum()
    if s > 0:
        w /= s
    else:
        w = np.ones_like(E) / E.size
    return w.astype(np.float32)

# =============================================================================
# Main
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Preprocess calculated IR spectra to JSON (fast Lorentz, no PyTorch).")
    p.add_argument("--calc_dir", required=True, help="Directory containing calc outputs (see patterns below).")
    p.add_argument("--mol_dir",  default=str(DEFAULT_MOL_DIR), help="Directory of .sdf structures (for ID enumeration).")
    p.add_argument("--metadata_csv", default=str(PASGEN_DIR / "data" / "ir" / "nist" / "refined" / "metadata.csv"), help="CSV with id→CAS/InChI.")
    p.add_argument("--test_set", action="store_true", help="Only molecules listed in TEST_SET_CSV (or CALCULATIONS_DIR/test_set.csv).")
    p.add_argument("--output_dir", default=str(PASGEN_DIR / "data" / "ir" / "nist_xtb" / "calculated_lorentz"), help="Where to write JSON & CSV.")
    p.add_argument("--calc_type", choices=["xtb","dft"], default="xtb")
    p.add_argument("--max_confs", type=int, default=15, help="Max conformer index to attempt.")
    p.add_argument("--temperature", type=float, default=298.15, help="K for Boltzmann weighting.")
    p.add_argument("--scaling_factor", type=float, default=None, help="Override default freq scaling (xtb=0.99, dft=0.97).")
    p.add_argument("--fwhm", type=float, default=24.0, help="Lorentz FWHM for broadening (cm^-1).")
    p.add_argument("--plot", action="store_true", help="Write PNG next to JSON.")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    patterns = {
        "xtb": {
            "freq_file": "{id}conf{c:03d}freq.log",
            "geom_file": "{id}conf{c:03d}opt.xyz",  # presence used as existence check
            "parser": XtbLog,
        },
        "dft": {
            "freq_file": "{id}conf{c:03d}gzinp001.out",
            "geom_file": "{id}conf{c:03d}gzinp001.out",
            "parser": GaussLog,
        },
    }

    # target grid (float32) — single 4 cm^-1 grid used everywhere
    freq = np.arange(400.0, 4000.0 + 4.0, 4.0, dtype=np.float32)
    dx = float(freq[1] - freq[0])
    kernel = make_lorentz_kernel(dx, fwhm=args.fwhm)  # reused for all conformers

    # defaults + optional override
    scaling_factor = 0.99 if args.calc_type == "xtb" else 0.97
    if args.scaling_factor is not None:
        scaling_factor = float(args.scaling_factor)

    # metadata maps
    meta = pd.read_csv(args.metadata_csv)
    id_to_cas       = dict(zip(meta["ID"], meta["CAS"]))
    id_to_inchi     = dict(zip(meta["ID"], meta.get("InChI", pd.Series(index=meta.index, dtype=str))))
    id_to_inchikey  = dict(zip(meta["ID"], meta.get("inchikey", pd.Series(index=meta.index, dtype=str))))

    # optional test-set filter
    test_set = None
    if args.test_set:
        try:
            ts_df = pd.read_csv(TEST_SET_PATH)
            test_set = set(ts_df["id_num"])
            print(f"Test set has {len(test_set)} molecules")
        except Exception as e:
            log_warning(f"Could not load test set: {e}", logger)

    metadata_rows: List[dict] = []
    failed_rows:   List[Tuple[str, str]] = []

    pat = patterns[args.calc_type]
    Parser = pat["parser"]

    for sdf_name in tqdm(os.listdir(args.mol_dir), desc="Processing molecules"):
        if not sdf_name.endswith(".sdf"):
            failed_rows.append((sdf_name, "not an sdf file"))
            continue

        try:
            id_number = int(sdf_name.split("conf")[0])
        except Exception:
            failed_rows.append((sdf_name, "could not parse id from filename"))
            continue

        if args.test_set and test_set is not None and id_number not in test_set:
            continue

        cas_number  = id_to_cas.get(id_number)
        inchi       = id_to_inchi.get(id_number, "")
        inchikey    = id_to_inchikey.get(id_number, "")
        if cas_number is None:
            failed_rows.append((sdf_name, "id not in metadata csv"))
            continue

        # ---- collect conformers ----
        conformers: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for c in range(1, args.max_confs + 1):
            fpath = os.path.join(args.calc_dir, pat["freq_file"].format(id=id_number, c=c))
            gpath = os.path.join(args.calc_dir, pat["geom_file"].format(id=id_number, c=c))
            if not (os.path.exists(fpath) and os.path.exists(gpath)):
                if c == 1:
                    failed_rows.append((sdf_name, "no conformer files found"))
                break
            log_obj = Parser(fpath)
            try:
                freqs = np.asarray(log_obj.wavenum, dtype=np.float32)
                ints  = np.asarray(log_obj.ir_intensities, dtype=np.float32)
                assert freqs is not None and ints is not None and freqs.size == ints.size
                E = float(log_obj.G if (log_obj.G is not None) else (log_obj.E if log_obj.E is not None else np.nan))
            except Exception as e:
                failed_rows.append((sdf_name, f"problem reading conformer {c:03d}: {e}"))
                continue
            conformers.append((freqs, ints, E))

        if not conformers:
            continue

        # ---- Boltzmann weights ----
        energies = np.array([c[2] for c in conformers], dtype=np.float64)
        weights  = boltzmann_weights(energies, args.temperature)
        if weights.size != len(conformers):
            failed_rows.append((sdf_name, "no valid energies for Boltzmann weighting"))
            continue

        # ---- broaden + combine on the 4 cm^-1 grid ----
        y_sum = np.zeros_like(freq, dtype=np.float32)
        for (freqs_c, ints_c, _E), w in zip(conformers, weights):
            f = (np.asarray(freqs_c, dtype=np.float32) * scaling_factor)
            i = np.asarray(ints_c, dtype=np.float32)
            if i.size == 0:
                continue
            i = i / (i.max() + 1e-12)  # normalise stick heights
            stick = sticks_to_grid(f, i, grid_min=float(freq[0]), dx=dx, n=freq.size)
            broadened = fft_convolve_same(stick, kernel)
            y_sum += (w * broadened).astype(np.float32)

        # ---- normalise (Pracht) over >1000 cm^-1 ----
        inten = normalize_pracht(freq, y_sum, freq > 1000.0)

        # ---- write JSON ----
        json_data = {
            "wavenumber":   freq.tolist(),
            "transmittance": inten.tolist(),
            "state":         "calculated_gas",
        }
        json_path = os.path.join(args.output_dir, f"{id_number}.json")
        with open(json_path, "w") as fh:
            json.dump(json_data, fh)

        # optional plot
        if args.plot:
            plt.figure(figsize=(6, 3))
            ax = plt.gca()
            ax.plot(freq, inten, linewidth=1)
            ax.invert_xaxis()
            ax.set_xlabel(r"Wavenumber / cm$^{-1}$")
            ax.set_ylabel("Normalised absorbance")
            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, f"{id_number}.png"), dpi=300)
            plt.close()

        # metadata row
        metadata_rows.append({
            "ID": id_number,
            "CAS": cas_number,
            "NAME": "",
            "InChI": inchi,
            "inchikey": inchikey,
        })

    # ---- write sidecar CSVs ----
    pd.DataFrame(metadata_rows).to_csv(os.path.join(args.output_dir, "metadata.csv"), index=False)
    pd.DataFrame(failed_rows, columns=["mol_file", "reason"]).to_csv(
        os.path.join(args.output_dir, "failed_mols.csv"), index=False
    )
    log_info(f"Completed! {len(metadata_rows)} spectra written → {args.output_dir}", logger)

if __name__ == "__main__":
    main()
