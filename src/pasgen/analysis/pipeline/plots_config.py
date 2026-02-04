"""Shared configuration for plot generation."""
from __future__ import annotations

from pathlib import Path

from pasgen.paths import repo_root

MODEL_ORDER = ['mpnn_pretrained', 'dimenet_pretrained', 'consensus', 'dft_calc', 'xtb_calc']
TOPK_MODEL_ORDER = MODEL_ORDER
BARS_STRAT_MODEL_ORDER = ['consensus', 'mpnn_pretrained', 'dft_calc', 'xtb_calc']
HEATMAP_MODEL_ORDER = ['xtb_calc,', 'dft_calc', 'mpnn_pretrained_e128_h256_s32', 'dimenet_pretrained_dimenet_e128_h256_s32', 'consensus']
SKIP_MODELS = ['chemprop']

FOLD_FILTER: int | None = None
FOLD_COLUMN: str = 'fold'

_MODEL_DISPLAY = {
    'xtb_calc': 'GFN2-xTB',
    'dft_calc': 'DFT (B3LYP/6-31G(d))',
    'mpnn_pretrained': 'MPNN',
    'dimenet_pretrained': 'DimeNet',
    'avg_mpnn_dimenet': 'Avg(MPNN,DimeNet)',
    'consensus': 'Consensus',
    'dimenet_pretrained_dimenet_e128_h256_s32_b6': 'DimeNet',
    'mpnn_pretrained_mpnn_e128_h256_s32_m4': 'MPNN',
    'consensus_dimenet_mpnn': 'Consensus',
    'consensus_dimenet_mpnn_mmff': 'Consensus',
    'dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff': 'DimeNet',
    'mpnn_pretrained_mpnn_e128_h256_s32_m4_10_folds': 'MPNN',
    'dimenet_pretrained_dimenet_e128_h256_s32_b6_10_folds': 'DimeNet',
    'dimenet_pretrained_dimenet_e128_h256_s32_b6_mmff_10_folds': 'DimeNet',
    'mpnn_mpnn_e128_h256_s32_m4_10_folds': 'MPNN (scratch)',
    'dimenet_dimenet_e128_h256_s32_b6_10_folds': 'DimeNet (scratch)',
}

DESC_DISPLAY = {
    'n_aliph_carb': 'N Aliphatic Carbocycles',
    'balabanj': 'Balaban J',
    'hbd': 'Hydrogen Bond Donors',
}

PASGEN_DIR = Path(repo_root()).resolve()
REFINED_DIR = PASGEN_DIR / 'data' / 'ir' / 'nist' / 'refined'

PHASE_KEYWORDS: dict[str, tuple[str, ...]] = {
    'gas': ('gas', 'vapor', 'calculated_gas'),
    'liquid': ('liquid', 'melt', 'solution'),
    'solid': ('solid', 'film', 'pellet', 'kbr', 'nujol', 'fluorolube'),
}
PHASE_ORDER = ['gas', 'liquid', 'solid']
