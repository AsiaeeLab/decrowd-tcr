#!/usr/bin/env python3
"""Run all Bystander Ceiling statistical evaluations, depth-transition curves, and theory checks."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bystander_ceiling.benchmark import run_gate0, run_phase1_benchmark
from bystander_ceiling.depth_transition import run_depth_transition
from bystander_ceiling.paths import resolve_paths
from bystander_ceiling.theory import run_theory_verification


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all primary statistical analyses for 04-tcr-ceiling.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=2, help="Worker processes (kept <= 4 for interactive safety).")
    ap.add_argument("--only", choices=["prop1", "all", "gate0", "phase1", "depth", "theory"], default="prop1")
    args = ap.parse_args()

    paths = resolve_paths(data_dir=args.data_dir, results_dir=args.results_dir)
    workers = max(1, min(8, args.workers))

    if args.only in ("all", "prop1"):
        env = dict(os.environ, RESULTS_DIR=str(paths.results_dir))
        scripts = Path(__file__).parent / "prop1_bayes"
        for name in ("run_prop1_bayes_full.py", "prop1_archived_scores.py", "prop1_context_tables.py", "prop1_yield_cells.py", "run_prop1_downsampling.py"):
            subprocess.run([sys.executable, str(scripts/name)], env=env, check=True)

    if args.only in ("all", "gate0"):
        g0 = run_gate0(paths, workers=workers)
        print("Gate 0 complete:", json.dumps(g0, indent=2), flush=True)
    if args.only in ("all", "phase1"):
        p1 = run_phase1_benchmark(paths, workers=workers)
        print("Phase 1 benchmark complete:", json.dumps(p1, indent=2), flush=True)
    if args.only in ("all", "depth"):
        dt = run_depth_transition(paths)
        print(f"Depth transition complete: {len(dt['hpv_overlay'])} HPV biopsies", flush=True)
    if args.only in ("all", "theory"):
        th = run_theory_verification(paths)
        print("Theory verification complete:", json.dumps({k: v for k, v in th.items() if not k.endswith("_rows")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
