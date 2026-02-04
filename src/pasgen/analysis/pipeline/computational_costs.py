#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, median
from typing import Callable, Iterable, List, Mapping, MutableMapping, Sequence

from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    Chem = None
    AllChem = None



@dataclass
class RuntimeStats:
    label: str
    kind: str  
    total_seconds: float
    count: int | None
    source: str | None = None
    durations: list[float] | None = None

    @property
    def mean_seconds(self) -> float:
        if self.durations:
            return float(mean(self.durations))
        if self.count and self.count > 0:
            return float(self.total_seconds / self.count)
        return float(self.total_seconds)

    @property
    def median_seconds(self) -> float:
        if self.durations:
            return float(median(self.durations))
        return self.mean_seconds

    @property
    def per_sample_seconds(self) -> float | None:
        if self.count and self.count > 0:
            return float(self.total_seconds / self.count)
        return None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["mean_seconds"] = self.mean_seconds
        payload["median_seconds"] = self.median_seconds
        payload["per_sample_seconds"] = self.per_sample_seconds
        return payload


def load_test_ids(csv_path: Path) -> set[str]:
    import csv

    ids: set[str] = set()
    with csv_path.open('r', newline='') as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return ids
        id_idx = 0
        header_lower = [h.lower() for h in header]
        for candidate in ("id_num", "id", "ir_id", "irid"):
            if candidate in header_lower:
                id_idx = header_lower.index(candidate)
                break
        else:
            first_row = header
            try:
                ids.add(str(int(first_row[id_idx]).strip()))
            except Exception:
                pass
        for row in reader:
            if not row:
                continue
            token = row[id_idx].strip()
            if not token:
                continue
            try:
                ids.add(str(int(token)))
            except ValueError:
                continue
    return ids


def load_existing_results(path: Path) -> list[RuntimeStats]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    entries: list[RuntimeStats] = []
    for item in raw:
        source = item.get("source")
        if source:
            source = os.path.expandvars(os.path.expanduser(source))
        entries.append(
            RuntimeStats(
                label=item["label"],
                kind=item["kind"],
                total_seconds=item["total_seconds"],
                count=item.get("count"),
                source=source,
                durations=item.get("durations"),
            )
        )
    return entries


def dump_results(path: Path, entries: Sequence[RuntimeStats]) -> None:
    data = [entry.to_dict() for entry in entries]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    print(f"[info] Saved {len(entries)} runtime entries to {path}")



import re

XTB_PATTERN = re.compile(r"\* wall-time:\s*(\d+) d,\s*(\d+) h,\s*(\d+) min,\s*([0-9.]+) sec")
XTB_CPU_PATTERN = re.compile(r"\*\s+cpu-time:\s*(\d+) d,\s*(\d+) h,\s*(\d+) min,\s*([0-9.]+) sec", re.IGNORECASE)
XTB_FILENAME_PATTERN = re.compile(r"(?P<id>\d+)conf\d+(?P<kind>opt|freq)\.log$", re.IGNORECASE)
DFT_ID_PATTERN = re.compile(r"(?P<id>\d+)conf\d+", re.IGNORECASE)

DFT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)job\s+cpu\s+time:\s*(\d+)\s*days?\s*(\d+)\s*hours?\s*(\d+)\s*minutes?\s*([0-9.]+)\s*seconds?\."), "dhms"),
    (re.compile(r"(?i)(?:total\s+run\s+time|elapsed\s+time):\s*(\d+)\s*days?\s*(\d+)\s*hours?\s*(\d+)\s*minutes?\s*([0-9.]+)\s*seconds?"), "dhms"),
    (re.compile(r"(?i)total(?:\s+wall)?\s+time\s*=\s*([0-9.]+)\s*(?:seconds|secs|s)"), "seconds"),
    (re.compile(r"(?i)cpu\s+time\s*=\s*([0-9.]+)\s*(?:seconds|secs|s)"), "seconds"),
    (re.compile(r"(?i)elapsed\s+time\s*=\s*(\d+):(\d+):([0-9.]+)"), "hms"),
]


def convert_match_to_seconds(kind: str, groups: Sequence[str]) -> float:
    if kind == "dhms":
        days, hours, minutes, seconds = groups
        total = (((int(days) * 24) + int(hours)) * 60 + int(minutes)) * 60 + float(seconds)
        return float(total)
    if kind == "hms":
        hours, minutes, seconds = groups
        total = ((int(hours) * 60) + int(minutes)) * 60 + float(seconds)
        return float(total)
    if kind == "seconds":
        return float(groups[0])
    raise ValueError(f"Unknown conversion kind {kind}")


def extract_xtb_times(log_path: Path) -> tuple[float | None, float | None]:
    wall_time: float | None = None
    cpu_time: float | None = None
    capture_total = False
    try:
        with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                line = raw_line.strip().lower()
                if line == "total:":
                    capture_total = True
                    continue
                wall_match = XTB_PATTERN.search(raw_line)
                cpu_match = XTB_CPU_PATTERN.search(raw_line)
                if wall_match:
                    value = convert_match_to_seconds("dhms", wall_match.groups())
                    if capture_total or wall_time is None:
                        wall_time = value
                if cpu_match:
                    value = convert_match_to_seconds("dhms", cpu_match.groups())
                    if capture_total or cpu_time is None:
                        cpu_time = value
    except OSError:
        return None, None
    return wall_time, cpu_time


def extract_dft_runtime(log_path: Path, patterns: Sequence[tuple[re.Pattern[str], str]]) -> float | None:
    try:
        with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                for pattern, kind in patterns:
                    match = pattern.search(line)
                    if match:
                        return convert_match_to_seconds(kind, match.groups())
    except OSError:
        return None
    return None


def gather_runtimes(
    root: Path,
    extractor,
    *,
    sample_size: int | None = None,
    seed: int | None = None,
    glob_pattern: str = "*.log",
    filter_fn: Callable[[Path], bool] | None = None,
) -> list[float]:
    all_logs = sorted(root.rglob(glob_pattern))
    if filter_fn is not None:
        all_logs = [path for path in all_logs if filter_fn(path)]
    if not all_logs:
        print(f"[warn] No log files found under {root}")
        return []
    if sample_size is not None and sample_size < len(all_logs):
        rng = random.Random(seed)
        chosen = rng.sample(all_logs, sample_size)
    else:
        chosen = all_logs
    runtimes: list[float] = []
    skipped = 0
    for log_file in tqdm(chosen, desc=f"Parsing logs in {root}", unit="log", ncols=80, file=sys.stdout, total=len(chosen)):
        value = extractor(log_file)
        if value is None:
            skipped += 1
            continue
        runtimes.append(float(value))
    print(f"[info] Parsed {len(runtimes)}/{len(chosen)} logs from {root} (skipped {skipped})")
    return runtimes


def measure_conformer_generation(
    mol_dir: Path,
    *,
    test_ids: set[str] | None,
    sample_size: int | None,
    seed: int | None,
) -> list[float]:
    if Chem is None or AllChem is None:
        raise SystemExit("RDKit is required for conformer timing")

    mol_dir = mol_dir.resolve()
    all_files: list[Path] = []
    if test_ids:
        for tid in sorted(test_ids):
            matches = sorted(mol_dir.glob(f"{tid}conf*.sdf"))
            if matches:
                all_files.append(matches[0])
    else:
        all_files = sorted(mol_dir.glob("*.sdf"))

    if not all_files:
        print(f"[warn] No SDF files found under {mol_dir}")
        return []

    if sample_size is not None and sample_size < len(all_files):
        rng = random.Random(seed)
        all_files = rng.sample(all_files, sample_size)

    timings: list[float] = []
    for sdf_path in tqdm(all_files, desc="Conformers", unit="mol", ncols=80, file=sys.stdout):
        mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False)
        if mol is None:
            continue
        working = Chem.Mol(mol)
        working.RemoveAllConformers()

        params = AllChem.ETKDGv3()
        params.numThreads = 0
        params.maxAttempts = 10
        params.pruneRmsThresh = 0.5
        params.useRandomCoords = True
        params.randomSeed = 10

        start = time.perf_counter()
        conf_ids = AllChem.EmbedMultipleConfs(
            working,
            numConfs=10,
            params=params,
        )
        if not conf_ids:
            continue
        for cid in conf_ids:
            try:
                AllChem.MMFFOptimizeMolecule(working, confId=cid)
            except Exception:
                pass
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    return timings


def collect_xtb_runtimes(
    roots: Sequence[Path],
    *,
    test_ids: set[str] | None,
    sample_size: int | None,
    seed: int | None,
    cpu_divisor: float,
) -> Mapping[str, list[float]]:
    rng = random.Random(seed)
    grouped: dict[str, list[Path]] = defaultdict(list)

    for root in roots:
        for log_path in root.rglob("*.log"):
            match = XTB_FILENAME_PATTERN.search(log_path.name)
            if not match:
                continue
            mol_id = match.group('id')
            if test_ids and mol_id not in test_ids:
                continue
            kind = match.group('kind').lower()
            grouped[kind].append(log_path)

    results: dict[str, list[float]] = {}
    divisor = cpu_divisor if cpu_divisor and cpu_divisor > 0 else 1.0
    for kind, paths in grouped.items():
        if not paths:
            continue
        chosen = paths
        if sample_size is not None and sample_size < len(paths):
            chosen = rng.sample(paths, sample_size)
        scaled: list[float] = []
        skipped = 0
        for log_path in tqdm(chosen, desc=f"GFN2-xTB {kind}", unit="log", ncols=80, file=sys.stdout, total=len(chosen)):
            wall_time, cpu_time = extract_xtb_times(log_path)
            if cpu_time is not None:
                scaled.append(float(cpu_time) / divisor)
            elif wall_time is not None:
                scaled.append(float(wall_time))
            else:
                skipped += 1
        if skipped:
            print(f"[warn] xTB {kind}: skipped {skipped} logs without runtimes")
        if scaled:
            results[kind] = scaled
            print(f"[info] xTB {kind} mean runtime (scaled): {np.mean(scaled):.2f} sec over {len(scaled)} jobs")
    if not results:
        print("[warn] No xTB runtimes collected after filtering.")
    return results


def cmd_collect(args: argparse.Namespace) -> None:
    entries = load_existing_results(args.save)

    test_ids: set[str] | None = None
    if args.test_set:
        test_ids = load_test_ids(args.test_set)
        print(f"[info] Loaded {len(test_ids)} test IDs from {args.test_set}")

    if args.conformer_dir:
        conformer_times = measure_conformer_generation(
            Path(args.conformer_dir),
            test_ids=test_ids,
            sample_size=args.conformer_sample_size,
            seed=args.seed,
        )
        if conformer_times:
            label = args.conformer_label or "Conformer generation"
            entries = [entry for entry in entries if entry.label != label]
            entries.append(RuntimeStats(
                label=label,
                kind="conformer",
                total_seconds=float(sum(conformer_times)),
                count=len(conformer_times),
                source=str(Path(args.conformer_dir).resolve()),
                durations=[float(d) for d in conformer_times],
            ))
            print(f"[info] Conformer generation mean runtime: {np.mean(conformer_times):.2f} sec over {len(conformer_times)} molecules")
        else:
            print("[warn] No conformer timings were collected")

    if args.xtb_logs:
        xtb_roots = [Path(p) for p in args.xtb_logs]
        xtb_results = collect_xtb_runtimes(
            xtb_roots,
            test_ids=test_ids,
            sample_size=args.xtb_sample_size,
            seed=args.seed,
            cpu_divisor=args.xtb_cpu_divisor,
        )
        prefix = args.xtb_label or "GFN2-xTB"
        default_labels = {
            'opt': args.xtb_label_opt or f"{prefix} (opt)",
            'freq': args.xtb_label_freq or f"{prefix} (freq)",
        }
        source_paths = ', '.join(str(root.resolve()) for root in xtb_roots)
        for kind, durations in xtb_results.items():
            label = default_labels.get(kind, f"{prefix} ({kind})")
            entries = [entry for entry in entries if entry.label != label]
            entries.append(RuntimeStats(
                label=label,
                kind=f"xtb_{kind}",
                total_seconds=float(sum(durations)),
                count=len(durations),
                source=source_paths,
            ))
            print(f"[info] xTB {kind} total (scaled): {sum(durations):.2f} sec over {len(durations)} jobs")

    if args.dft_logs:
        patterns = list(DFT_PATTERNS)
        if args.dft_regex:
            custom = re.compile(args.dft_regex, re.IGNORECASE)
            patterns.insert(0, (custom, args.dft_regex_kind))
        id_pattern = DFT_ID_PATTERN
        divisor = args.dft_cpu_divisor if args.dft_cpu_divisor and args.dft_cpu_divisor > 0 else 1.0
        for root in args.dft_logs:
            def _filter(path: Path) -> bool:
                match = id_pattern.search(path.name)
                if not match:
                    return False
                mol_id = match.group('id')
                return not test_ids or mol_id in test_ids

            runtimes = gather_runtimes(
                root,
                lambda path: extract_dft_runtime(path, patterns),
                sample_size=args.dft_sample_size,
                seed=args.seed,
                glob_pattern=args.dft_glob,
                filter_fn=_filter,
            )
            if not runtimes:
                continue
            adjusted = [float(r) / divisor for r in runtimes]
            label = args.dft_label or f"DFT ({root.name})"
            entries = [entry for entry in entries if entry.label != label]
            entries.append(RuntimeStats(
                label=label,
                kind="dft",
                total_seconds=float(sum(adjusted)),
                count=len(adjusted),
                source=str(root.resolve()),
            ))
            print(f"[info] DFT mean runtime (scaled): {np.mean(adjusted):.2f} sec over {len(adjusted)} jobs")

    dump_results(args.save, entries)




def humanise(seconds: float, unit: str) -> float:
    if unit == "seconds":
        return seconds
    if unit == "minutes":
        return seconds / 60.0
    if unit == "hours":
        return seconds / 3600.0
    raise ValueError(f"Unsupported unit {unit}")


def cmd_plot(args: argparse.Namespace) -> None:
    entries = load_existing_results(args.data)
    if not entries:
        raise SystemExit(f"No entries found in {args.data}")

    totals: dict[str, dict] = {}
    for entry in entries:
        totals[entry.kind] = {
            'label': entry.label,
            'total_seconds': entry.total_seconds,
            'count': entry.count,
        }

    def _fetch_total(kind: str) -> float:
        data = totals.get(kind)
        return float(data['total_seconds']) if data else 0.0

    ordered_labels = []
    values_seconds = []

    if 'dft' in totals:
        ordered_labels.append(totals['dft']['label'])
        values_seconds.append(_fetch_total('dft'))

    xtb_opt_total = _fetch_total('xtb_opt') or _fetch_total('xtb')
    xtb_freq_total = _fetch_total('xtb_freq')
    conformer_total = _fetch_total('conformer')

    combined_xtb = conformer_total
    if xtb_opt_total:
        combined_xtb += xtb_opt_total
    if xtb_freq_total:
        combined_xtb += xtb_freq_total
    elif not xtb_opt_total:
        combined_xtb += _fetch_total('xtb')
    if combined_xtb:
        ordered_labels.append('GFN2-xTB')
        values_seconds.append(combined_xtb)

    dimenet_total = _fetch_total('dimenet')
    if dimenet_total:
        dimenet_combined = dimenet_total
        if conformer_total:
            dimenet_combined += conformer_total
        ordered_labels.append('DimeNet')
        values_seconds.append(dimenet_combined)

    if 'mpnn' in totals:
        ordered_labels.append(totals['mpnn']['label'])
        values_seconds.append(_fetch_total('mpnn'))

    if not ordered_labels:
        raise SystemExit("No runtime entries available for plotting")

    values_hours = [v / 3600.0 for v in values_seconds]

    fig, ax = plt.subplots(figsize=(max(6, len(ordered_labels) * 1.3), 4.8))
    x = np.arange(len(ordered_labels))
    bar = ax.bar(x, values_hours, color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(ordered_labels, rotation=25, ha="right")
    ax.set_ylabel("Total time (hours, log scale)")
    ax.set_title("Computational cost comparison (total runtime)")
    ax.set_yscale('log')

    def _format_hours(value: float) -> str:
        if value >= 1000:
            return f"{value:.0f} h"
        if value >= 100:
            return f"{value:.1f} h"
        if value >= 1:
            return f"{value:.2f} h"
        minutes = value * 60.0
        if minutes >= 1:
            return f"{minutes:.2f} min"
        return f"{value * 3600.0:.1f} s"

    for rect, hours in zip(bar, values_hours):
        height = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            height,
            _format_hours(hours),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    print(f"[info] Saved plot to {output_path}")




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and plot computational cost metrics")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="Parse logs / time inference and write JSON")
    collect.add_argument("--save", type=Path, required=True, help="Path to JSON file for aggregated results")
    collect.add_argument("--seed", type=int, default=None, help="Random seed for sampling logs")

    collect.add_argument("--xtb-logs", type=Path, action="append", help="Directory containing GFN2-xTB log files (recurses)")
    collect.add_argument("--xtb-label", type=str, default=None, help="Display label prefix for xTB runtimes (legacy; opt/freq suffixes appended)")
    collect.add_argument("--xtb-label-opt", type=str, default=None, help="Label for xTB optimisation runtimes")
    collect.add_argument("--xtb-label-freq", type=str, default=None, help="Label for xTB frequency runtimes")
    collect.add_argument("--xtb-sample-size", type=int, default=None, help="Sample size for xTB logs (process all if omitted)")
    collect.add_argument("--xtb-cpu-divisor", type=float, default=16.0, help="Divisor to convert xTB CPU-seconds to approximate wall time")

    collect.add_argument("--dft-logs", type=Path, action="append", help="Directory containing DFT log files (recurses)")
    collect.add_argument("--dft-label", type=str, default=None, help="Display label for DFT runtimes")
    collect.add_argument("--dft-sample-size", type=int, default=None, help="Sample size for DFT logs (process all if omitted)")
    collect.add_argument("--dft-regex", type=str, default=None, help="Optional custom regex for extracting DFT wall time")
    collect.add_argument("--dft-regex-kind", choices=["dhms", "hms", "seconds"], default="seconds", help="Match kind for custom DFT regex")
    collect.add_argument("--dft-glob", type=str, default="*.out", help="Glob pattern used to locate DFT output files")

    collect.add_argument("--test-set", type=Path, default=None, help="CSV containing test set IDs for filtering calculator logs")
    collect.add_argument("--dft-cpu-divisor", type=float, default=16.0, help="Divisor used to convert DFT CPU-seconds to approximate wall time")
    collect.add_argument("--conformer-dir", type=Path, default=None, help="Directory containing SDF files for conformer timing")
    collect.add_argument("--conformer-label", type=str, default="Conformer generation", help="Label for conformer runtimes")
    collect.add_argument("--conformer-sample-size", type=int, default=None, help="Sample size for conformer timing (process all if omitted)")

    collect.set_defaults(func=cmd_collect)

    plot = subparsers.add_parser("plot", help="Create a bar chart from aggregated JSON")
    plot.add_argument("--data", type=Path, required=True, help="JSON file produced by the collect subcommand")
    plot.add_argument("--output", type=Path, required=True, help="Path to save the bar chart (PNG/SVG)")
    plot.add_argument("--unit", choices=["seconds", "minutes", "hours"], default="seconds", help="Unit for the y-axis")
    plot.add_argument("--dpi", type=int, default=300, help="Output resolution for the figure")
    plot.set_defaults(func=cmd_plot)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
