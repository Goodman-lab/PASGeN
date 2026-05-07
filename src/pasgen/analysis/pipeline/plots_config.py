"""Shared configuration for plot generation."""
from __future__ import annotations

from pathlib import Path

from pasgen.paths import repo_root

MODEL_ORDER = [
    'painn_painn_e128_h256_s32_i6_fix20260403',
    'mpnn_mpnn_e128_h256_s32_m4',
    'chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_fixed_split_gpu_full_prepmask_only',
    'dft_calc',
    'xtb_calc',
]
TOPK_MODEL_ORDER = MODEL_ORDER + [
    'painn_painn_e128_h256_s32_i6_10_folds_fix20260403',
    'mpnn_mpnn_e128_h256_s32_m4_10_folds',
    'chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_split_10_folds_gpu_full_prepmask_only',
]
BARS_STRAT_MODEL_ORDER = [
    'painn_painn_e128_h256_s32_i6_10_folds_fix20260403',
    'mpnn_mpnn_e128_h256_s32_m4_10_folds',
]
HEATMAP_MODEL_ORDER = [
    'xtb_calc',
    'dft_calc',
    'mpnn_mpnn_e128_h256_s32_m4',
    'painn_painn_e128_h256_s32_i6_fix20260403',
]
SKIP_MODELS: list[str] = []

FOLD_FILTER: int | None = None
FOLD_COLUMN: str = 'fold'

_MODEL_DISPLAY = {
    'xtb_calc': 'GFN2-xTB',
    'dft_calc': 'DFT (B3LYP/6-31G(d))',
    'mpnn_mpnn_e128_h256_s32_m4': 'MPNN',
    'painn_painn_e128_h256_s32_i6_fix20260403': 'PaiNN',
    'chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_fixed_split_gpu_full_prepmask_only': 'Chemprop-IR',
    'mpnn_mpnn_e128_h256_s32_m4_10_folds': 'MPNN',
    'painn_painn_e128_h256_s32_i6_10_folds_fix20260403': 'PaiNN',
    'chemprop_ir_published_experimental_recipe_single_model_mpnn_pretrained_split_10_folds_gpu_full_prepmask_only': 'Chemprop-IR',
}

DESC_DISPLAY = {
    'asphericity': 'Asphericity',
    'balabanj': 'Balaban J index',
    'eccentricity': 'Eccentricity',
    'frac_heavy_atoms_in_aliphatic_ring': 'Fraction of heavy atoms in aliphatic rings',
    'frac_heavy_atoms_in_ring': 'Fraction of heavy atoms in rings',
    'frac_sp3': 'Fraction of sp$^3$ carbon atoms',
    'hallkier': 'Hall-Kier alpha',
    'hba': 'Number of hydrogen-bond acceptors',
    'hbd': 'Number of hydrogen-bond donors',
    'kappa1': 'Kappa shape index 1',
    'kappa2': 'Kappa shape index 2',
    'kappa3': 'Kappa shape index 3',
    'logp': 'Octanol-water partition coefficient',
    'n_aliph_carb': 'Number of aliphatic carbocycles',
    'n_aliph_hetero': 'Number of aliphatic heterocycles',
    'n_arom_carb': 'Number of aromatic carbocycles',
    'n_arom_hetero': 'Number of aromatic heterocycles',
    'n_arom_rings': 'Number of aromatic rings',
    'n_sat_rings': 'Number of saturated rings',
    'npr1': 'Normalized principal moment ratio 1',
    'npr2': 'Normalized principal moment ratio 2',
    'pbf': 'Plane-of-best-fit distance',
    'pmi1': 'Principal moment of inertia 1',
    'pmi2': 'Principal moment of inertia 2',
    'pmi3': 'Principal moment of inertia 3',
    'rgyr': 'Radius of gyration',
    'rot_bonds': 'Number of rotatable bonds',
    'tpsa': 'Topological polar surface area',
}

PASGEN_DIR = Path(repo_root()).resolve()
REFINED_DIR = PASGEN_DIR / 'data' / 'ir' / 'nist' / 'refined'

PHASE_KEYWORDS: dict[str, tuple[str, ...]] = {
    'gas': ('gas', 'vapor', 'calculated_gas'),
    'liquid': ('liquid', 'melt', 'solution'),
    'solid': ('solid', 'film', 'pellet', 'kbr', 'nujol', 'fluorolube'),
}
PHASE_ORDER = ['gas', 'liquid', 'solid']
