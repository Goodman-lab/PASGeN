#!/usr/bin/env python3
"""Generate descriptor_table.csv and top/bottom descriptor ID lists."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import dotenv
import numpy as np
import pandas as pd
from tqdm import tqdm
from pasgen.paths import repo_root

dotenv.load_dotenv()

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Descriptors3D, AllChem, rdMolDescriptors, rdMolAlign
except ImportError as exc:  # pragma: no cover - runtime guard
    raise SystemExit("RDKit is required to generate descriptor tables.") from exc


REPO_ROOT = repo_root()
PASGEN_DIR = Path(os.getenv("PASGEN_DIR", REPO_ROOT)).resolve()
CALCULATIONS_DIR = os.getenv("CALCULATIONS_DIR")
DEFAULT_MOLS_DIR = (
    Path(CALCULATIONS_DIR) / "mols"
    if CALCULATIONS_DIR
    else PASGEN_DIR / "data" / "ir" / "nist" / "mols"
)
DEFAULT_META_CSV = PASGEN_DIR / "data" / "ir" / "nist" / "refined" / "metadata.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "analysis" / "top_bottom_mols"
DEFAULT_TOP_FRACTION = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute descriptor_table.csv plus top/bottom descriptor ID lists.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_META_CSV)
    parser.add_argument("--mols-dir", type=Path, default=DEFAULT_MOLS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-fraction", type=float, default=DEFAULT_TOP_FRACTION)
    parser.add_argument("--skip-top-bottom", action="store_true")
    return parser.parse_args()


def mol_from_mol_file(mol_file: str):
    try:
        mol = Chem.MolFromMolFile(mol_file)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def ensure_3d(mol):
    """Single-conformer ETKDG+MMFF (used only if the input SDF lacks coords)."""
    mol = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xC0FFEE
    cid = AllChem.EmbedMolecule(mol, params)
    if cid < 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass
    return mol


def add_etkdg_confs(mol, n=10, seed=0xC0FFEE, maxIters=200):
    """Return a copy bearing n ETKDGv3 conformers, MMFF-minimized."""
    mol_h = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cids = AllChem.EmbedMultipleConfs(mol_h, numConfs=n, params=params)
    if len(cids) == 0:
        return None
    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=maxIters)
    except Exception:
        pass
    return mol_h


def conformer_spread_descriptors(multi_mol):
    """Max/median pairwise RMSD and MMFF energy IQR across conformers."""
    nconf = multi_mol.GetNumConformers()
    if nconf < 2:
        return {
            "max_pairwise_rmsd": np.nan,
            "median_pairwise_rmsd": np.nan,
            "conf_energy_iqr": np.nan,
        }

    try:
        props = AllChem.MMFFGetMoleculeProperties(multi_mol, mmffVariant="MMFF94s")
        energies = []
        for cid in range(nconf):
            ff = AllChem.MMFFGetMoleculeForceField(multi_mol, props, confId=cid)
            energies.append(ff.CalcEnergy() if ff is not None else np.nan)
        e_iqr = float(np.nanpercentile(energies, 75) - np.nanpercentile(energies, 25))
    except Exception:
        e_iqr = float("nan")

    rmsds = []
    for i in range(nconf):
        for j in range(i + 1, nconf):
            rmsds.append(rdMolAlign.GetBestRMS(multi_mol, multi_mol, i, j))

    if rmsds:
        return {
            "max_pairwise_rmsd": float(np.max(rmsds)),
            "median_pairwise_rmsd": float(np.median(rmsds)),
            "conf_energy_iqr": e_iqr,
        }
    return {
        "max_pairwise_rmsd": 0.0,
        "median_pairwise_rmsd": 0.0,
        "conf_energy_iqr": e_iqr,
    }


def count_intramolecular_hbonds(mol, confId=0, max_HA=2.6, min_angle=130.0):
    """Simple D-H...A count; donors/acceptors: N/O/S."""
    import numpy as np

    def _is_hba(atom):
        sym = atom.GetSymbol()
        return sym in ("N", "O", "S") and atom.GetTotalDegree() > 0

    def _is_hbd(atom):
        sym = atom.GetSymbol()
        if sym not in ("N", "O", "S"):
            return False
        return any(neigh.GetAtomicNum() == 1 for neigh in atom.GetNeighbors())

    def _angle(p, q, r):
        v1 = p - q
        v2 = r - q
        c = float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        c = max(-1.0, min(1.0, c))
        return float(np.degrees(np.arccos(c)))

    if mol.GetNumConformers() == 0:
        return {"n_intra_hbond": 0}

    conf = mol.GetConformer(confId)
    donors = [atom for atom in mol.GetAtoms() if _is_hbd(atom)]
    acceptors = [atom for atom in mol.GetAtoms() if _is_hba(atom)]
    n = 0
    for donor in donors:
        dpos = np.array(conf.GetAtomPosition(donor.GetIdx()), float)
        hydrogens = [neigh for neigh in donor.GetNeighbors() if neigh.GetAtomicNum() == 1]
        for acceptor in acceptors:
            if acceptor.GetIdx() == donor.GetIdx():
                continue
            apos = np.array(conf.GetAtomPosition(acceptor.GetIdx()), float)
            for hydrogen in hydrogens:
                hpos = np.array(conf.GetAtomPosition(hydrogen.GetIdx()), float)
                if np.linalg.norm(hpos - apos) <= max_HA and _angle(dpos, hpos, apos) >= min_angle:
                    n += 1
                    break
    return {"n_intra_hbond": int(n)}


def count_pi_pairs(mol, confId=0, dmin=3.3, dmax=6.0):
    """Count aromatic ring centroid pairs within [dmin, dmax] A."""
    import numpy as np

    if mol.GetNumConformers() == 0:
        return {"n_pi_pairs": 0}
    conf = mol.GetConformer(confId)
    aro_rings = []
    for ring in Chem.GetSymmSSSR(mol):
        atoms = list(ring)
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms):
            aro_rings.append(atoms)
    cents = []
    for atoms in aro_rings:
        coords = np.array([conf.GetAtomPosition(i) for i in atoms], float)
        cents.append(coords.mean(axis=0))
    n = 0
    for i in range(len(cents)):
        for j in range(i + 1, len(cents)):
            d = float(np.linalg.norm(cents[i] - cents[j]))
            if dmin <= d <= dmax:
                n += 1
    return {"n_pi_pairs": n}


def polar_clustering(mol, confId=0, cutoff=3.5):
    """Fraction of heteroatom-heteroatom pairs within cutoff A."""
    import numpy as np

    het_idx = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in (7, 8, 15, 16, 9, 17, 35, 53)
    ]
    if mol.GetNumConformers() == 0 or len(het_idx) < 2:
        return {"polar_pair_frac_le_3p5": float("nan")}
    conf = mol.GetConformer(confId)
    coords = np.array([conf.GetAtomPosition(i) for i in het_idx], float)
    n = len(het_idx)
    total = n * (n - 1) // 2
    close = 0
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(coords[i] - coords[j])) <= cutoff:
                close += 1
    return {"polar_pair_frac_le_3p5": close / total if total > 0 else float("nan")}


def ring_puckering_rmsd(mol, confId=0):
    """Median RMSD from best-fit plane for non-aromatic 5/6-membered rings."""
    import numpy as np
    from numpy.linalg import svd

    if mol.GetNumConformers() == 0:
        return {"median_ring_plane_rmsd": float("nan")}
    conf = mol.GetConformer(confId)
    values = []
    for ring in Chem.GetSymmSSSR(mol):
        atoms = list(ring)
        if len(atoms) not in (5, 6):
            continue
        if any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms):
            continue
        pts = np.array([conf.GetAtomPosition(i) for i in atoms], float)
        ctr = pts.mean(axis=0)
        xmat = pts - ctr
        _, _, vh = svd(xmat, full_matrices=False)
        normal = vh[-1]
        dists = np.abs(xmat @ normal)
        values.append(float(np.sqrt((dists ** 2).mean())))
    if not values:
        return {"median_ring_plane_rmsd": float("nan")}
    return {"median_ring_plane_rmsd": float(np.median(values))}


def descs_2d(mol):
    heavy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    n_heavy = len(heavy_atoms)
    try:
        Chem.AssignStereochemistry(
            mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
        )
        n_stereo_centers = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    except Exception:
        n_stereo_centers = 0

    return {
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "logp": Descriptors.MolLogP(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "bertz": Descriptors.BertzCT(mol),
        "balabanJ": Descriptors.BalabanJ(mol),
        "hallkier": Descriptors.HallKierAlpha(mol),
        "kappa1": Descriptors.Kappa1(mol),
        "kappa2": Descriptors.Kappa2(mol),
        "kappa3": Descriptors.Kappa3(mol),
        "chi0v": Descriptors.Chi0v(mol),
        "chi1v": Descriptors.Chi1v(mol),
        "frac_sp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "mw_exact": rdMolDescriptors.CalcExactMolWt(mol),
        "n_arom_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "n_arom_hetero": rdMolDescriptors.CalcNumAromaticHeterocycles(mol),
        "n_arom_carb": rdMolDescriptors.CalcNumAromaticCarbocycles(mol),
        "n_sat_rings": rdMolDescriptors.CalcNumSaturatedRings(mol),
        "n_aliph_hetero": rdMolDescriptors.CalcNumAliphaticHeterocycles(mol),
        "n_aliph_carb": rdMolDescriptors.CalcNumAliphaticCarbocycles(mol),
        "n_stereo_centers": n_stereo_centers,
        "n_heavy": Descriptors.HeavyAtomCount(mol),
        "n_valence_e": Descriptors.NumValenceElectrons(mol),
        "n_halogens": sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() in ("F", "Cl", "Br", "I")),
        "frac_heavy_atoms_in_ring": (
            sum(1 for atom in heavy_atoms if atom.IsInRing()) / n_heavy if n_heavy > 0 else 0.0
        ),
        "frac_heavy_atoms_in_aliphatic_ring": (
            sum(1 for atom in heavy_atoms if atom.IsInRing() and not atom.GetIsAromatic()) / n_heavy
            if n_heavy > 0
            else 0.0
        ),
    }


def _dipole_from_gasteiger(mol3d):
    try:
        mol = Chem.Mol(mol3d)
        AllChem.ComputeGasteigerCharges(mol)
        conf = mol.GetConformer()
        charges = np.array(
            [
                float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
                for atom in mol.GetAtoms()
            ],
            dtype=float,
        )
        coords = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())], dtype=float)
        mu = (charges[:, None] * coords).sum(axis=0)
        return float(np.linalg.norm(mu))
    except Exception:
        return np.nan


def mmff_energy(mol3d):
    try:
        mol_h = Chem.AddHs(Chem.Mol(mol3d))
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        return float(ff.CalcEnergy())
    except Exception:
        return np.nan


def descs_3d(mol3d):
    if hasattr(Descriptors3D, "PBF"):
        pbf_value = Descriptors3D.PBF(mol3d)
    else:
        try:
            pbf_value = rdMolDescriptors.CalcPBF(mol3d)
        except Exception:
            pbf_value = float("nan")
    out = {
        "rgyr": Descriptors3D.RadiusOfGyration(mol3d),
        "asphericity": Descriptors3D.Asphericity(mol3d),
        "eccentricity": Descriptors3D.Eccentricity(mol3d),
        "isf": Descriptors3D.InertialShapeFactor(mol3d),
        "npr1": Descriptors3D.NPR1(mol3d),
        "npr2": Descriptors3D.NPR2(mol3d),
        "pbf": pbf_value,
        "dipole_gasteiger": _dipole_from_gasteiger(mol3d),
        "pmi1": Descriptors3D.PMI1(mol3d),
        "pmi2": Descriptors3D.PMI2(mol3d),
        "pmi3": Descriptors3D.PMI3(mol3d),
    }
    out.update(count_pi_pairs(mol3d))
    out.update(polar_clustering(mol3d))
    out.update(ring_puckering_rmsd(mol3d))
    return out


def main() -> int:
    args = parse_args()
    if args.top_fraction <= 0.0 or args.top_fraction >= 0.5:
        raise SystemExit("--top-fraction must lie within (0, 0.5)")

    if not args.metadata_csv.exists():
        raise SystemExit(f"Metadata CSV not found: {args.metadata_csv}")
    if not args.mols_dir.exists():
        raise SystemExit(f"Molecule directory not found: {args.mols_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.metadata_csv)
    if "ID" not in meta.columns:
        raise SystemExit(f"Metadata CSV missing required 'ID' column: {args.metadata_csv}")

    meta["mol"] = [
        mol_from_mol_file(str(args.mols_dir / f"{mol_id}conf001.sdf"))
        for mol_id in tqdm(meta["ID"].tolist(), desc="Load mols")
    ]
    meta = meta[meta["mol"].notna()].reset_index(drop=True)

    meta["mol3d"] = meta["mol"]
    meta3d = meta[meta["mol3d"].notna()].copy()

    rows = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Compute 2D"):
        mol = row["mol"]
        out = {"ID": int(row["ID"])}
        out.update(descs_2d(mol))
        rows.append(out)
    df2d = pd.DataFrame(rows).set_index("ID")

    rows3d = []
    for _, row in tqdm(meta3d.iterrows(), total=len(meta3d), desc="Compute 3D"):
        mol3d = row["mol3d"]
        out = {"ID": int(row["ID"])}
        out.update(descs_3d(mol3d))
        rows3d.append(out)
    df3d = pd.DataFrame(rows3d).set_index("ID")

    desc_df = df2d.join(df3d, how="left").reset_index()
    desc_path = args.output_dir / "descriptor_table.csv"
    desc_df.to_csv(desc_path, index=False)
    print(f"Wrote full descriptor table to {desc_path}")

    if args.skip_top_bottom:
        return 0

    props = [
        "tpsa",
        "logp",
        "hbd",
        "hba",
        "mw_exact",
        "n_heavy",
        "n_valence_e",
        "n_halogens",
        "n_arom_rings",
        "n_arom_hetero",
        "n_arom_carb",
        "n_sat_rings",
        "n_aliph_hetero",
        "n_aliph_carb",
        "frac_heavy_atoms_in_ring",
        "frac_heavy_atoms_in_aliphatic_ring",
        "bertz",
        "balabanJ",
        "hallkier",
        "kappa1",
        "kappa2",
        "kappa3",
        "chi0v",
        "chi1v",
        "frac_sp3",
        "rot_bonds",
        "rgyr",
        "asphericity",
        "eccentricity",
        "isf",
        "npr1",
        "npr2",
        "pbf",
        "dipole_gasteiger",
        "n_stereo_centers",
        "pmi1",
        "pmi2",
        "pmi3",
        "n_pi_pairs",
        "polar_pair_frac_le_3p5",
        "median_ring_plane_rmsd",
    ]

    for prop in props:
        if prop not in desc_df.columns:
            continue
        subset = desc_df[["ID", prop]].dropna()
        if subset.empty:
            continue
        subset = subset.sort_values(prop, ascending=False)
        k = max(1, int(len(subset) * args.top_fraction))
        top = subset.head(k)
        bottom = subset.tail(k)
        top[["ID", prop]].to_csv(args.output_dir / f"top_{prop}.csv", index=False)
        bottom[["ID", prop]].to_csv(args.output_dir / f"bottom_{prop}.csv", index=False)
        subset.to_csv(args.output_dir / f"{prop}.csv", index=False)

    print(f"Wrote stratified ID lists to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
