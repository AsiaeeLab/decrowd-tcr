#!/usr/bin/env python3
"""Preprocess healthy reference sharing index and clean repertoire summaries."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bystander_ceiling.io_loaders import load_healthy335_index
from bystander_ceiling.paths import RepoPaths, resolve_paths


def _parse_one_healthy(path_str: str) -> dict:
    aa_counts: Counter = Counter()
    with gzip.open(path_str, "rt") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        idx_aa = header.index("junction_aa")
        idx_dc = header.index("duplicate_count")
        idx_pr = header.index("productive")
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(idx_aa, idx_dc, idx_pr):
                continue
            if parts[idx_pr] not in ("True", "true", "T", "1"):
                continue
            aa = parts[idx_aa]
            if not aa or "*" in aa or "_" in aa:
                continue
            try:
                dc = int(float(parts[idx_dc]))
            except ValueError:
                continue
            if dc > 0:
                aa_counts[aa] += dc
    total = sum(aa_counts.values())
    if total == 0:
        return {}
    sorted_vals = sorted(aa_counts.values(), reverse=True)
    top200_cut = sorted_vals[min(199, len(sorted_vals) - 1)]
    return {
        aa: (c / total, 1 if (c / total) >= 1e-4 else 0, 1 if (c >= top200_cut and c >= 2) else 0)
        for aa, c in aa_counts.items()
    }


def build_healthy335_index(paths: RepoPaths, workers: int) -> Path:
    out_file = paths.processed_dir / "healthy335_aa_index.tsv.gz"
    if out_file.exists() and out_file.stat().st_size > 1000:
        return out_file
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((paths.data_dir / "adc" / "stage_b" / "manifest.json").read_text())
    tasks = [
        str(paths.data_dir / "adc" / "stage_b" / it["cohort"] / f"{str(it['rid']).replace('/', '_')}.tsv.gz")
        for it in manifest
        if it["cohort"] in ("rawat_c1", "karakus") and it["arm"] == "control_unrelated"
    ]
    tasks = [p for p in tasks if Path(p).exists()]
    if not tasks:
        raise FileNotFoundError("No Rawat/Karakus unrelated control repertoires found under adc/stage_b.")

    n_donors: Counter = Counter()
    sum_log10f: defaultdict = defaultdict(float)
    max_f: defaultdict = defaultdict(float)
    n_exp1e4: Counter = Counter()
    n_top200: Counter = Counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_parse_one_healthy, tasks, chunksize=8):
            for aa, (fv, e1, t2) in res.items():
                n_donors[aa] += 1
                sum_log10f[aa] += math.log10(fv)
                if fv > max_f[aa]:
                    max_f[aa] = fv
                if e1:
                    n_exp1e4[aa] += 1
                if t2:
                    n_top200[aa] += 1

    total_d = len(tasks)
    tmp = out_file.with_suffix(".tsv.gz.part")
    with gzip.open(tmp, "wt") as out_f:
        out_f.write("cdr3_aa\tn_donors\ttotal_donors\tmean_log10_freq\tmax_freq\tn_exp_1e4\tn_top200\n")
        for aa, nd in n_donors.items():
            if nd >= 2 or n_exp1e4[aa] >= 1 or n_top200[aa] >= 1:
                out_f.write(
                    f"{aa}\t{nd}\t{total_d}\t{sum_log10f[aa]/nd:.5f}\t{max_f[aa]:.6e}\t{n_exp1e4[aa]}\t{n_top200[aa]}\n"
                )
    os.replace(tmp, out_file)
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess healthy population sharing index and verify caches.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    paths = resolve_paths(data_dir=args.data_dir, results_dir=args.results_dir)
    workers = max(1, min(4, args.workers))
    try:
        idx = load_healthy335_index(paths)
        print(f"Verified healthy335 AA index with {len(idx):,} CDR3 sequences.", flush=True)
    except FileNotFoundError:
        out = build_healthy335_index(paths, workers=workers)
        print(f"Built healthy335 AA index at {out.name}.", flush=True)


if __name__ == "__main__":
    main()
