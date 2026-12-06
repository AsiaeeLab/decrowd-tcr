"""Path resolution via environment variables and CLI arguments (no machine-specific paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepoPaths:
    repo_root: Path
    data_dir: Path
    results_dir: Path
    processed_dir: Path
    migec_cache_dir: Path | None
    seam_results_dir: Path | None
    t1d_summary_tsv: Path | None


def resolve_paths(
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> RepoPaths:
    repo_root = Path(__file__).resolve().parents[2]
    d_dir = Path(data_dir or os.environ.get("DATA_DIR") or os.environ.get("DATA_CACHE") or (repo_root / "data")).expanduser().resolve()
    r_dir = Path(results_dir or os.environ.get("RESULTS_DIR") or os.environ.get("RESULTS_CACHE") or (repo_root / "results")).expanduser().resolve()
    proc_dir = d_dir / "processed"

    migec_env = os.environ.get("MIGEC_CACHE_DIR")
    migec_dir = Path(migec_env).expanduser().resolve() if migec_env else (proc_dir / "migec_cache")
    if not migec_dir.exists() and (d_dir.parent / "paper1-calling" / "results").exists():
        migec_dir = (d_dir.parent / "paper1-calling" / "results").resolve()

    seam_env = os.environ.get("SEAM_RESULTS_DIR")
    if seam_env:
        seam_dir = Path(seam_env).expanduser().resolve()
    elif (proc_dir / "seam_test").exists():
        seam_dir = proc_dir / "seam_test"
    elif (migec_dir / "e2" / "seam_test" / "results").exists():
        seam_dir = migec_dir / "e2" / "seam_test" / "results"
    else:
        seam_dir = proc_dir / "seam_test"

    t1d_env = os.environ.get("T1D_SUMMARY_TSV")
    if t1d_env:
        t1d_tsv = Path(t1d_env).expanduser().resolve()
    elif (proc_dir / "t1d_per_repertoire.tsv").exists():
        t1d_tsv = proc_dir / "t1d_per_repertoire.tsv"
    elif (r_dir / "t1d_per_repertoire.tsv").exists():
        t1d_tsv = r_dir / "t1d_per_repertoire.tsv"
    elif (r_dir / "results" / "t1d_per_repertoire.tsv").exists():
        t1d_tsv = r_dir / "results" / "t1d_per_repertoire.tsv"
    else:
        t1d_tsv = proc_dir / "t1d_per_repertoire.tsv"

    return RepoPaths(
        repo_root=repo_root,
        data_dir=d_dir,
        results_dir=r_dir,
        processed_dir=proc_dir,
        migec_cache_dir=migec_dir,
        seam_results_dir=seam_dir,
        t1d_summary_tsv=t1d_tsv,
    )
