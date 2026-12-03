"""Clean repository I/O loaders parameterized solely through `RepoPaths`."""
from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .core import canonicalize_repertoire, compute_core_ceiling_metrics
from .paths import RepoPaths


def load_healthy335_index(paths: RepoPaths) -> Dict[str, Tuple[int, float, float, int, int]]:
    candidates = [
        paths.processed_dir / "healthy335_aa_index.tsv.gz",
        paths.data_dir / "_manifests" / "healthy335_aa_index.tsv.gz",
    ]
    if paths.migec_cache_dir is not None:
        candidates.append(paths.migec_cache_dir / "e3_innovation" / "healthy335_aa_index.tsv.gz")
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        raise FileNotFoundError(
            "healthy335_aa_index.tsv.gz not found; run scripts/01_preprocess.py first or set MIGEC_CACHE_DIR."
        )
    h: Dict[str, Tuple[int, float, float, int, int]] = {}
    with gzip.open(p, "rt") as f:
        _ = f.readline()
        for ln in f:
            parts = ln.rstrip("\r\n").split("\t")
            h[parts[0]] = (int(parts[1]), float(parts[3]), float(parts[4]), int(parts[5]), int(parts[6]))
    return h


def load_vdjdb_chronic(paths: RepoPaths) -> set:
    candidates = [
        paths.data_dir / "_manifests" / "pogorelyy2018_SI_sd01_vdjdb_export.txt",
        paths.data_dir / "vdjdb" / "pogorelyy2018_SI_sd01_vdjdb_export.txt",
    ]
    p = next((c for c in candidates if c.exists()), None)
    out = set()
    if p is not None:
        lines = p.read_text().replace("\r\n", "\n").splitlines()
        hdr = lines[0].split("\t")
        ig, ia, isp, isc = hdr.index("gene"), hdr.index("cdr3"), hdr.index("antigen.species"), hdr.index("vdjdb.score")
        for ln in lines[1:]:
            ps = ln.split("\t")
            if len(ps) > max(ig, ia, isp, isc) and ps[ig] == "TRB" and ps[isp] in ("CMV", "EBV", "InfluenzaA", "HSV-2"):
                if int(ps[isc] or "0") >= 1:
                    out.add(ps[ia])
    return out


def load_sars2_known_epitopes(paths: RepoPaths) -> set:
    known = set()
    mira_p = paths.data_dir / "bystander_ceiling" / "Adaptive2020_MIRA.tsv"
    if mira_p.exists():
        df_m = pd.read_csv(mira_p, sep="\t")
        for col in ("cdr3_b_aa", "amino_acid", "junction_aa", "cdr3"):
            if col in df_m.columns:
                known.update(df_m[col].dropna().astype(str).str.strip().tolist())
    dextr_p = paths.data_dir / "minervina_covid_2021" / "cd8_only_dextr_rev_clean.tsv"
    if dextr_p.exists():
        df_d = pd.read_csv(dextr_p, sep="\t")
        for col in ("cdr3_b_aa", "CDR3b", "aaSeqCDR3", "cdr3"):
            if col in df_d.columns:
                known.update(df_d[col].dropna().astype(str).str.strip().tolist())
    s3_p = paths.data_dir / "minervina_covid_2021" / "Table_S3.tsv"
    if s3_p.exists():
        df_s3 = pd.read_csv(s3_p, sep="\t")
        if "CDR3.amino.acid.sequence" in df_s3.columns:
            known.update(df_s3["CDR3.amino.acid.sequence"].dropna().astype(str).str.strip().tolist())
    return {x for x in known if len(x) >= 8 and "*" not in x}


def read_migec_canon(paths: RepoPaths, run_acc: str) -> pd.DataFrame:
    candidates = [
        paths.processed_dir / "migec" / run_acc / "productive_molecules.tsv.gz",
    ]
    if paths.migec_cache_dir is not None:
        candidates.append(paths.migec_cache_dir / "e2" / "cohort" / "phase2" / "libraries" / run_acc / "validation" / "productive_molecules.tsv.gz")
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        raise FileNotFoundError(f"MIGEC processed table for {run_acc} not found.")
    raw = pd.read_csv(p, sep="\t").rename(
        columns={"cdr3nt": "cdr3_nt", "cdr3aa": "cdr3_aa", "v": "v_gene", "j": "j_gene", "molecule_count": "count"}
    )
    return canonicalize_repertoire(raw)


def load_pogorelyy_inventory(paths: RepoPaths) -> List[dict]:
    candidates = [paths.processed_dir / "pogorelyy_inventory.tsv"]
    if paths.migec_cache_dir is not None:
        candidates.append(paths.migec_cache_dir / "e2" / "cohort" / "inventory.tsv")
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        raise FileNotFoundError("Pogorelyy inventory TSV not found.")
    with p.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_pogorelyy_labels(paths: RepoPaths, donor: str) -> pd.DataFrame:
    candidates = [paths.processed_dir / "migec_labels" / donor / "RR_nt_labels.csv.gz"]
    if paths.migec_cache_dir is not None:
        candidates.append(paths.migec_cache_dir / "e3_innovation" / "migec_labels" / donor / "RR_nt_labels.csv.gz")
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        raise FileNotFoundError(f"RR_nt_labels.csv.gz for donor {donor} not found.")
    return pd.read_csv(p)


def read_dewitt_canon(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t").rename(
        columns={"junction": "cdr3_nt", "junction_aa": "cdr3_aa", "v_call": "v_gene", "j_call": "j_gene", "duplicate_count": "count"}
    )
    return canonicalize_repertoire(raw)


def discover_dewitt_subjects(paths: RepoPaths) -> Tuple[List[str], Dict[str, Dict[str, Path]]]:
    dw_dir = paths.data_dir / "adc" / "dewitt_2015"
    dw_by_subj: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for fp in sorted(dw_dir.glob("Subject*.tsv.gz")):
        m = re.match(r"(Subject\d+)_day(\d+)_(.+)_[0-9a-f]{12}\.tsv\.gz", fp.name)
        if not m:
            continue
        subj, desc = m.group(1), m.group(3)
        if "PBMC_Day_0" in desc:
            dw_by_subj[subj]["pbmc_0"] = fp
        elif "PBMC_Day_14" in desc:
            dw_by_subj[subj]["pbmc_14"] = fp
        elif "MemoryTCells_Day_0" in desc:
            dw_by_subj[subj]["mem_0"] = fp
        elif "ActivatedEffectorTCells_Day_14" in desc:
            dw_by_subj[subj]["act_14"] = fp
    subjects = sorted([s for s, d in dw_by_subj.items() if len(d) == 4])
    return subjects, dw_by_subj


def read_covid_canon(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        sep="\t",
        usecols=["nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", "cloneCount"],
    ).rename(columns={"nSeqCDR3": "cdr3_nt", "aaSeqCDR3": "cdr3_aa", "bestVGene": "v_gene", "bestJGene": "j_gene", "cloneCount": "count"})
    return canonicalize_repertoire(raw)


def read_vdj_dc2_canon(tsv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(tsv_path, sep="\t").rename(
        columns={"junction": "cdr3_nt", "junction_aa": "cdr3_aa", "v_call": "v_gene", "j_call": "j_gene", "duplicate_count": "count"}
    )
    return canonicalize_repertoire(raw)


def compute_omega_from_stage_b_tsv(tsv_path: Path) -> Optional[Tuple[int, float, float]]:
    if not tsv_path.exists():
        return None
    aa_counts: Counter = Counter()
    with gzip.open(tsv_path, "rt") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        ia, idc, ipr = hdr.index("junction_aa"), hdr.index("duplicate_count"), hdr.index("productive")
        for ln in f:
            ps = ln.rstrip("\r\n").split("\t")
            if len(ps) <= max(ia, idc, ipr) or ps[ipr] not in ("True", "true", "T", "1"):
                continue
            aa = ps[ia]
            if not aa or "*" in aa or "_" in aa:
                continue
            try:
                c = int(float(ps[idc]))
            except ValueError:
                continue
            if c > 0:
                aa_counts[aa] += c
    ns_vals = sorted([c for c in aa_counts.values() if c >= 2], reverse=True)
    if len(ns_vals) < 100:
        return None
    top1000 = np.array(ns_vals[: min(1000, len(ns_vals))], dtype=np.float64)
    f_core = top1000 / top1000.sum()
    omega = float(np.log10(np.sum(f_core ** 2)))
    apex25 = float(np.sum(f_core[: min(25, len(f_core))]))
    return len(ns_vals), omega, apex25


def _healthy_worker(args: Tuple[dict, str]) -> Optional[dict]:
    item, data_dir_str = args
    rid = str(item["rid"]).replace("/", "_")
    p = Path(data_dir_str) / "adc" / "stage_b" / item["cohort"] / f"{rid}.tsv.gz"
    res = compute_omega_from_stage_b_tsv(p)
    if res is None:
        return None
    n_ns, omega, apex25 = res
    age_min, age_max = item.get("age_min"), item.get("age_max")
    age = float(age_min) if age_min is not None and age_max is not None and abs(float(age_max) - float(age_min)) < 2.0 else np.nan
    return {
        "cohort": item["cohort"],
        "subject_id": str(item["subject_id"]),
        "age": age,
        "sex": str(item.get("sex", "")),
        "n_nonsing": n_ns,
        "omega_ceiling": omega,
        "apex25_share": apex25,
    }


def _emerson_worker(meta_path_str: str) -> Optional[dict]:
    mp = Path(meta_path_str)
    tp = mp.with_name(mp.name.replace(".meta.json", ".tsv.gz"))
    if not tp.exists():
        return None
    meta = json.loads(mp.read_text())
    canon = read_vdj_dc2_canon(tp)
    if len(canon) < 200:
        return None
    ceil = compute_core_ceiling_metrics(canon, k_core=1000)
    return {
        "cohort": "emerson_2017",
        "repertoire_id": meta["repertoire_id"],
        "subject_id": str(meta.get("subject_id", "")),
        "age": float(meta["age"]) if meta.get("age") is not None else np.nan,
        "sex": str(meta.get("sex", "")),
        "n_nonsing": ceil["n_nonsingleton_clones"],
        "sum_ge2_templates": int(meta.get("sum_ge2_templates", 0)),
        "omega_ceiling": ceil["omega_ceiling"],
        "apex25_share": ceil["apex25_share"],
    }


def analyze_healthy_stage_b(paths: RepoPaths, workers: int, arms: Tuple[str, ...] = ("control_unrelated",)) -> pd.DataFrame:
    manifest = json.loads((paths.data_dir / "adc" / "stage_b" / "manifest.json").read_text())
    items = [
        (it, str(paths.data_dir))
        for it in manifest
        if it["cohort"] in ("rawat_c1", "karakus", "mitchell") and it["arm"] in arms
    ]
    if workers <= 1:
        rows = [r for r in (_healthy_worker(x) for x in items) if r is not None]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = [r for r in ex.map(_healthy_worker, items, chunksize=8) if r is not None]
    return pd.DataFrame(rows).dropna(subset=["age"]).reset_index(drop=True)
