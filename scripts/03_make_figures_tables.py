#!/usr/bin/env python3
"""Regenerate all 5 publication figures (PNG + PDF) and summary CSV tables."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bystander_ceiling.figures import generate_all_figures_and_tables
from bystander_ceiling.paths import resolve_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate all publication figures and summary tables.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()

    paths = resolve_paths(data_dir=args.data_dir, results_dir=args.results_dir)
    generate_all_figures_and_tables(paths)
    print(f"Generated publication figures and cohort tables under {paths.results_dir / 'tables'}", flush=True)


if __name__ == "__main__":
    main()
