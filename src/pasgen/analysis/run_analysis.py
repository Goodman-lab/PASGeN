#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from pasgen.paths import repo_root

REPO_ROOT = repo_root()
SCRIPT_ROOT = Path(__file__).resolve().parent

COMMANDS: dict[str, dict[str, str]] = {
    "plots-suite": {
        "script": "pipeline/plots_suite.py",
        "help": "Generate plot/figure outputs from a config file.",
    },
    "stats": {
        "script": "pipeline/get_stats.py",
        "help": "Compute retrieval stats and refresh manuscript tables.",
    },
    "plots-fast": {
        "script": "pipeline/plots_fast.py",
        "help": "Generate aggregate CSV/NPZ outputs consumed by plots/tables.",
    },
    "plots-render": {
        "script": "pipeline/plots_render.py",
        "help": "Generate individual plots from plots_fast outputs.",
    },
    "top1-pca-pls": {
        "script": "pipeline/top1_pca_pls.py",
        "help": "Run PCA/PLS descriptor analyses used in the manuscript.",
    },
    "model-comparison": {
        "script": "pipeline/plot_model_comparison.py",
        "help": "Render case-study comparisons between model spectra.",
    },
    "computational-costs": {
        "script": "pipeline/computational_costs.py",
        "help": "Collect/plot computational cost metrics.",
    },
    "summarize-from-ranks": {
        "script": "pipeline/legacy/summarize_from_ranks.py",
        "help": "Summarize rank CSVs into aggregate tables.",
    },
    "plot-summaries": {
        "script": "pipeline/legacy/plot_summaries.py",
        "help": "Plot figures from summarize_from_ranks outputs.",
    },
    "heat-map": {
        "script": "pipeline/legacy/heat_map.py",
        "help": "Generate heatmaps from plots_fast outputs.",
    },
    "compare-preds": {
        "script": "pipeline/legacy/compare_pred_dirs.py",
        "help": "Compare prediction directory contents between runs.",
    },
}


def _strip_passthrough(args: Sequence[str]) -> list[str]:
    if not args:
        return []
    if args[0] == "--":
        return list(args[1:])
    return list(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified entry point for PASGeN analysis scripts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved command without executing it.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, spec in COMMANDS.items():
        sub = subparsers.add_parser(name, help=spec["help"])
        sub.add_argument(
            "args",
            nargs=argparse.REMAINDER,
            help="Arguments forwarded to the underlying script (prefix with --).",
        )
        sub.set_defaults(script=spec["script"])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    script_path = (SCRIPT_ROOT / args.script).resolve()
    if not script_path.exists():
        parser.error(f"Missing script: {script_path}")

    cmd = [sys.executable, str(script_path)] + _strip_passthrough(args.args)
    if args.dry_run:
        print(" ".join(shlex.quote(part) for part in cmd))
        return 0

    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
