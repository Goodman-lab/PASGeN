import re
from collections import defaultdict
from typing import Dict, List, Tuple, Union

import numpy as np

# Preparation method keywords grouped by solvent/technique
PREP_METHODS: Dict[str, List[str]] = {
    'nujol': ['nujol', 'mull', 'mineral oil', 'oil mull', 'arneel c', 'split mull'],
    'fluorolube': ['fluorolube'],
    'kel-f': ['kel-f'],
    'hexachlorobutadiene': ['hexachlorobutadiene', 'hcb'],
    'ccl4': ['ccl4', 'ccl₄', 'carbon tetrachloride'],
    'cs2': ['cs2', 'cs₂', 'carbon disulfide'],
    'c2cl4': ['c2cl4', 'c2cl₄', 'tetrachloroethylene'],
    'chcl3': ['chcl3', 'chloroform'],
    'heptane': ['heptane'],
}

# Ranges to suppress for each preparation method (high, low) in cm^-1
MASK_WAVENUMBER_RANGES: Dict[str, List[Tuple[float, float]]] = {
    # source: "Ozonated Mineral Oil: Preparation, Characterization and Evaluation of the Microbicidal Activity"
    'nujol': [
        (3050, 2750),
        (1475, 1450),
        (1390, 1355),
        (740, 720),
    ],
    # source: "Infrared Spectra of High Polymers. III. Polytetrafluoroethylene and Polychlorotrifluoroethylene"
    'fluorolube': [
        (1300, 400),
    ],
    # source: "Infrared Spectra of High Polymers. III. Polytetrafluoroethylene and Polychlorotrifluoroethylene"
    'kel-f': [
        (1400, 400),
    ],
    # source for the rest: NIST WebBook
    'hexachlorobutadiene': [
        (1300, 400),
    ],
    'cs2': [
        (2400, 2000),
        (1800, 1300),
        (875, 845),
    ],
    'ccl4': [
        (850, 700),
    ],
    'c2cl4': [
        (950, 860),
    ],
    'chcl3': [
        (3300, 2850),
        (2550, 2300),
        (1600, 500),
    ],
    'heptane': [
        (3100, 2700),
        (1550, 1250),
        (800, 675),
    ],
    'default': [],
}

TOKEN_PATTERNS: Dict[str, re.Pattern[str]] = {
    key: re.compile('|'.join(map(re.escape, labels)), re.I)
    for key, labels in PREP_METHODS.items()
}

RANGE_RE = re.compile(
    r'\b(?:FOR|IN|BETWEEN)\b\s*'
    r'([0-9]*\.?[0-9]+)\s*[-–]\s*([0-9]*\.?[0-9]+)'
    r'(?:\s*(CM\s*[-^]?\s*1|MICRON\S*|µM?|MICRONS?)\b)?',
    re.I,
)

PLAIN_RANGE_RE = re.compile(r'([0-9]*\.?[0-9]+)\s*[-–]\s*([0-9]*\.?[0-9]+)')


def um_to_wavenumber(v: float) -> float:
    return 1e4 / v


def _add_range(target: Dict[str, list], meth: str, lo: float, hi: float, unit: str) -> None:
    mic = (unit and 'mic' in unit.lower()) or (lo < 50 and hi < 50)
    if mic:
        lo, hi = um_to_wavenumber(lo), um_to_wavenumber(hi)
    target[meth].append((max(lo, hi), min(lo, hi)))


def _closest_method(text: str) -> Union[str, None]:
    best, best_pos = None, -1
    for meth, pat in TOKEN_PATTERNS.items():
        for match in pat.finditer(text):
            if match.end() > best_pos:
                best, best_pos = meth, match.end()
    return best


def parse_prep_methods(txt: str) -> Dict[str, List[Tuple[float, float]]]:
    lower = txt.lower()
    is_solution = 'solution' in lower
    out: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    last_methods: List[str] = []

    for segment in re.split(r'[;,]', txt):
        seg_low = segment.lower()
        seg_methods = [k for k, pat in TOKEN_PATTERNS.items() if pat.search(seg_low)]
        seg_methods = seg_methods or last_methods
        if not seg_methods:
            continue
        last_methods = seg_methods

        keyword_spans: List[Tuple[int, int]] = []

        for rng in RANGE_RE.finditer(segment):
            lo, hi = map(float, rng.groups()[:2])
            unit = rng.group(3) or ''
            before = segment[:rng.start()].lower()
            before_meth = _closest_method(before)
            assign_to = [before_meth] if before_meth else seg_methods
            for meth in assign_to:
                _add_range(out, meth, lo, hi, unit)
            keyword_spans.append(rng.span())

        if seg_methods:
            last_end = max((end for _, end in keyword_spans), default=-1)
            for match in PLAIN_RANGE_RE.finditer(segment):
                if match.start() <= last_end:
                    continue
                lo, hi = map(float, match.groups())
                for meth in seg_methods:
                    _add_range(out, meth, lo, hi, '')

        if not keyword_spans:
            for meth in seg_methods:
                out.setdefault(meth, [])

    for solvent in ('ccl4', 'cs2', 'chcl3', 'heptane', 'c2cl4'):
        if solvent in out and not out[solvent] and not is_solution:
            del out[solvent]

    return dict(out) or {'default': []}


def get_preparation_method(state: str) -> Union[str, Dict[str, List[Tuple[float, float]]]]:
    parsed = parse_prep_methods(state or '')
    methods = [m for m in parsed if m != 'default']
    if not methods:
        return 'default'
    if len(methods) == 1 and not parsed[methods[0]]:
        return methods[0]
    return parsed


def build_mask(
    wavenumbers: Union[np.ndarray, List[float]],
    prep_method: Union[str, Dict[str, List[Tuple[float, float]]]],
) -> np.ndarray:
    wavenumbers = np.asarray(wavenumbers, dtype=float)
    mask = np.ones_like(wavenumbers, dtype=bool)

    if isinstance(prep_method, dict):
        for method, used_ranges in prep_method.items():
            mask_ranges = MASK_WAVENUMBER_RANGES.get(method, [])
            if not mask_ranges:
                continue
            for used_hi, used_lo in used_ranges:
                for mask_hi, mask_lo in mask_ranges:
                    overlap_start = max(mask_lo, used_lo)
                    overlap_end = min(mask_hi, used_hi)
                    if overlap_start < overlap_end:
                        idx = (wavenumbers >= overlap_start) & (wavenumbers <= overlap_end)
                        mask[idx] = False
    elif isinstance(prep_method, str):
        for mask_hi, mask_lo in MASK_WAVENUMBER_RANGES.get(prep_method, []):
            idx = (wavenumbers >= mask_lo) & (wavenumbers <= mask_hi)
            mask[idx] = False

    return mask


def prep_method_to_jsonable(prep_method: Union[str, Dict[str, List[Tuple[float, float]]]]):
    if isinstance(prep_method, dict):
        return {k: [list(rng) for rng in ranges] for k, ranges in prep_method.items()}
    return prep_method


__all__ = [
    'MASK_WAVENUMBER_RANGES',
    'PREP_METHODS',
    'build_mask',
    'get_preparation_method',
    'parse_prep_methods',
    'prep_method_to_jsonable',
]
