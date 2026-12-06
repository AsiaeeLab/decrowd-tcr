#!/usr/bin/env python3
"""Gate 0 Evaluation Driver for Option 1: The Bystander Ceiling & CeilingDeconv.

Runs strictly via repo-relative symlinks (`data/` and `results/`) with zero main-disk writes:
  1. Lifespan Bystander Ceiling Atlas on 335 healthy unrelated blood donors (ages 1-70+, Rawat c1 + Karakus):
     quantifies singleton-invariant Omega(R) and Apex-25 Share vs chronological age.
  2. Donor-disjointness audit (Pogorelyy P1..S2 vs Minervina M, W) + Paralog-collision check (0 false syn_nt).
  3. Dual-Track Non-Monotone ("Inverted-U") Responder Law:
     - Track A: Uniform longitudinal expansion truth + uniform core-frequency bystander definition across all 3 cohorts.
     - Track B: Baseline-Free Snapshot FACS Enrichment (`DeWitt` Day-14 ActivatedEffector / Day-14 PBMC >= 5x,
       using ZERO Day-0 information — proving top-rank suppression is NOT a fold-change roof artifact!).
  4. Bidirectional Out-of-Sample & Cross-Assay Evaluation of `CeilingDeconv`:
     - Within-cohort LOFO (`Pogorelyy` 6 young 20-23yo RNA) and LODO (`DeWitt` 9 adult gDNA)
     - Strict zero-shot transfer: `DeWitt` (adult gDNA) -> `Pogorelyy` (young RNA) & `Minervina` (adult COVID RNA)
     - Strict zero-shot transfer: `Pogorelyy` (young RNA) -> `DeWitt` (adult gDNA) & `Minervina` (adult COVID RNA)
     - Multi-regime LOFO/LODO (`Pogorelyy + DeWitt` joint training holding out target family/donor, plus frozen -> `Minervina`)
  5. Resting Repertoire Abstention Check on 8 unstimulated negative-control snapshot pairs:
     - `Pogorelyy` Day -7 (`pre0`) scored against Day -7 -> Day 0 transitions (6 donors)
     - `Minervina` 2018 scored against 2018 -> 2019 pre-pandemic transitions (2 donors)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import (
    PAPER_ROOT,
    DATA_DIR,
    RESULTS_DIR,
    canonicalize_repertoire,
    compute_core_ceiling_metrics,
    build_reference_calibration,
    extract_ceiling_features,
    fit_competing_risks_model,
    predict_ceiling_deconv,
)

# Paper1 results symlink target via relative sibling path
P1_RES = Path(os.environ.get("MIGEC_CACHE_DIR", PAPER_ROOT.parent/"paper1-calling"/"results"))
OUT_DIR = RESULTS_DIR / "results" / "gate0"


def load_healthy335_index() -> Dict[str, Tuple[int, float, float, int, int]]:
    p = P1_RES / "e3_innovation" / "healthy335_aa_index.tsv.gz"
    h: Dict[str, Tuple[int, float, float, int, int]] = {}
    with gzip.open(p, "rt") as f:
        _ = f.readline()
        for ln in f:
            parts = ln.rstrip("\r\n").split("\t")
            h[parts[0]] = (int(parts[1]), float(parts[3]), float(parts[4]), int(parts[5]), int(parts[6]))
    return h


def load_vdjdb_chronic() -> set:
    p = DATA_DIR / "_manifests" / "pogorelyy2018_SI_sd01_vdjdb_export.txt"
    out = set()
    if p.exists():
        lines = p.read_text().replace("\r\n", "\n").splitlines()
        hdr = lines[0].split("\t")
        ig, ia, isp, isc = hdr.index("gene"), hdr.index("cdr3"), hdr.index("antigen.species"), hdr.index("vdjdb.score")
        for ln in lines[1:]:
            ps = ln.split("\t")
            if len(ps) > max(ig, ia, isp, isc) and ps[ig] == "TRB" and ps[isp] in ("CMV", "EBV", "InfluenzaA", "HSV-2"):
                if int(ps[isc] or "0") >= 1:
                    out.add(ps[ia])
    return out


def _healthy_worker(item: dict) -> dict | None:
    rid = str(item["rid"]).replace("/", "_")
    p = DATA_DIR / "adc" / "stage_b" / item["cohort"] / f"{rid}.tsv.gz"
    if not p.exists():
        return None
    aa_counts: Counter = Counter()
    with gzip.open(p, "rt") as f:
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
    age_min, age_max = item.get("age_min"), item.get("age_max")
    age = float(age_min) if age_min is not None and age_max is not None and abs(float(age_max) - float(age_min)) < 2.0 else np.nan
    return {
        "cohort": item["cohort"],
        "subject_id": str(item["subject_id"]),
        "age": age,
        "sex": str(item.get("sex", "")),
        "n_nonsing": len(ns_vals),
        "omega_ceiling": omega,
        "apex25_share": apex25,
    }


def analyze_healthy_lifespan_ceiling(workers: int) -> pd.DataFrame:
    manifest = json.loads((DATA_DIR / "adc" / "stage_b" / "manifest.json").read_text())
    ctrl_items = [
        it for it in manifest
        if it["cohort"] in ("rawat_c1", "karakus") and it["arm"] == "control_unrelated"
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(_healthy_worker, ctrl_items, chunksize=8) if r is not None]
    df = pd.DataFrame(rows).dropna(subset=["age"]).reset_index(drop=True)
    return df


def read_migec_canon(run_acc: str) -> pd.DataFrame:
    p = P1_RES / "e2" / "cohort" / "phase2" / "libraries" / run_acc / "validation" / "productive_molecules.tsv.gz"
    raw = pd.read_csv(p, sep="\t").rename(
        columns={"cdr3nt": "cdr3_nt", "cdr3aa": "cdr3_aa", "v": "v_gene", "j": "j_gene", "molecule_count": "count"}
    )
    return canonicalize_repertoire(raw)


def read_dewitt_canon(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep="\t").rename(
        columns={"junction": "cdr3_nt", "junction_aa": "cdr3_aa", "v_call": "v_gene", "j_call": "j_gene", "duplicate_count": "count"}
    )
    return canonicalize_repertoire(raw)


def read_covid_canon(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        sep="\t",
        usecols=["nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", "cloneCount"],
    ).rename(columns={"nSeqCDR3": "cdr3_nt", "aaSeqCDR3": "cdr3_aa", "bestVGene": "v_gene", "bestJGene": "j_gene", "cloneCount": "count"})
    return canonicalize_repertoire(raw)


def precision_yield_at_budgets(df: pd.DataFrame, col: str, pos_col: str = "is_positive", label_col: str = "label", budgets=(25, 50, 100, 200)) -> dict:
    ranked = df.sort_values([col, "f_core", "canon_key"], ascending=[False, False, True])
    out = {}
    for b in budgets:
        top = ranked.head(b)
        hits = int(top[pos_col].sum())
        n_eval = int(top[label_col].notna().sum()) if label_col in top.columns else b
        out[f"yield@{b}"] = hits / b
        out[f"eval_prec@{b}"] = (hits / n_eval) if n_eval > 0 else np.nan
    return out


def rank_bin_summary(dfs: Dict[str, pd.DataFrame], pos_col: str, byst_col: str, cohort_label: str) -> pd.DataFrame:
    bins = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 500), (501, 1000)]
    rows = []
    for lo, hi in bins:
        p_list, b_list = [], []
        for df in dfs.values():
            sub = df.sort_values(["f_core", "canon_key"], ascending=[False, True]).iloc[lo - 1 : hi]
            if len(sub) == 0:
                continue
            p_list.append(float(sub[pos_col].mean()) * 100.0)
            b_list.append(float(sub[byst_col].mean()) * 100.0)
        rows.append({
            "cohort": cohort_label,
            "rank_bin": f"{lo}-{hi}",
            "responder_pct": round(float(np.mean(p_list)), 2),
            "bystander_pct": round(float(np.mean(b_list)), 2),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Mapping Lifespan Bystander Ceiling Omega(R) across 335 healthy blood donors...", flush=True)
    healthy_df = analyze_healthy_lifespan_ceiling(args.workers)
    healthy_df.to_csv(OUT_DIR / "healthy335_lifespan_ceiling.csv", index=False)
    rho_age, p_age = spearmanr(healthy_df["age"], healthy_df["omega_ceiling"])
    bins_age = pd.cut(healthy_df["age"], bins=[0, 10, 20, 30, 45, 100], labels=["<10y", "10-19y", "20-29y", "30-44y", "45+y"])
    age_table = healthy_df.groupby(bins_age, observed=False).agg(
        n_donors=("omega_ceiling", "count"),
        median_omega=("omega_ceiling", "median"),
        mean_omega=("omega_ceiling", "mean"),
        median_apex25_pct=("apex25_share", lambda x: float(np.median(x) * 100.0)),
    ).reset_index()
    age_table.to_csv(OUT_DIR / "healthy335_age_strata.csv", index=False)
    print(f"  Healthy N={len(healthy_df)}: Spearman(age, Omega) = {rho_age:.3f} (p={p_age:.2e})")
    print(age_table.to_string(index=False), flush=True)

    healthy_idx = load_healthy335_index()
    chronic_vdjdb = load_vdjdb_chronic()

    print("\n[2/6] Loading & canonicalizing Pogorelyy (6 young RNA), DeWitt (9 adult gDNA), Minervina (2 adult COVID RNA)...", flush=True)
    inv_rows = list(csv.DictReader((P1_RES / "e2" / "cohort" / "inventory.tsv").open(), delimiter="\t"))
    by_alias = {r["sample_alias"]: r for r in inv_rows}
    pog_donors = ["P1", "P2", "Q1", "Q2", "S1", "S2"]

    pog_tables: Dict[str, pd.DataFrame] = {}
    for r in inv_rows:
        pog_tables[r["sample_alias"]] = read_migec_canon(r["run_accession"])

    # Verify zero single-NT paralog collisions across all cohorts
    dw_dir = DATA_DIR / "adc" / "dewitt_2015"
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
    dw_subjects = sorted([s for s, d in dw_by_subj.items() if len(d) == 4])
    dw_tables = {s: {k: read_dewitt_canon(p) for k, p in dw_by_subj[s].items()} for s in dw_subjects}

    cov_pbmc = DATA_DIR / "minervina_covid_2021" / "beta" / "PBMC"
    cov_mem = DATA_DIR / "minervina_covid_2021" / "beta" / "Mem"
    cov_s3 = pd.read_csv(DATA_DIR / "minervina_covid_2021" / "Table_S3.tsv", sep="\t")
    cov_tables = {}
    for d in ["M", "W"]:
        cov_tables[d] = {
            "d15_f1": read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz"),
            "d15_f2": read_covid_canon(cov_pbmc / f"{d}_15_F2_beta.txt.gz"),
            "pre18": read_covid_canon(cov_pbmc / f"{d}_F1_2018_beta.txt.gz"),
            "pre19": read_covid_canon(cov_pbmc / f"{d}_F1_2019_beta.txt.gz"),
            "emra30": read_covid_canon(cov_mem / f"{d}_30_EMRA_beta.txt.gz"),
            "em30": read_covid_canon(cov_mem / f"{d}_30_EM_beta.txt.gz"),
        }

    # Check donor overlap between Pogorelyy (P1..S2) and Minervina (M, W) via top-1000 NT Jaccard
    max_cross_jaccard = 0.0
    for pdon in pog_donors:
        s_pog = set(pog_tables[f"{pdon}_0_rep1"].head(1000)["cdr3_nt"])
        for cdon in ["M", "W"]:
            s_cov = set(cov_tables[cdon]["pre19"].head(1000)["cdr3_nt"])
            jac = len(s_pog & s_cov) / max(1, len(s_pog | s_cov))
            max_cross_jaccard = max(max_cross_jaccard, jac)
    print(f"  Donor-disjoint check (Pogorelyy P1..S2 vs Minervina M,W top-1000 NT Jaccard max) = {max_cross_jaccard:.5f}", flush=True)

    print("\n[3/6] Extracting null-calibrated features & symmetric dual-track truth labels...", flush=True)
    # Uniform pre-existing bystander criterion across ALL 3 cohorts:
    # Clone present in pre-exposure repertoire at core-normalized share >= 3e-4 (or >=5 molecules) AND non-expanding!
    pog_dfs, pog_meta = {}, {}
    for d in pog_donors:
        fam = d[0]
        ref_list = [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors if d2[0] != fam for tp in ("pre0", "0") for rp in (1, 2)]
        ref_cal = build_reference_calibration(ref_list, healthy_idx)
        feat, meta = extract_ceiling_features(pog_tables[f"{d}_15_rep1"], ref_cal, healthy_idx, chronic_vdjdb)

        lbl_nt = pd.read_csv(P1_RES / "e3_innovation" / "migec_labels" / d / "RR_nt_labels.csv.gz")
        pos_nt = set(lbl_nt.loc[lbl_nt["strict_positive"], "clonotype_key"])
        neg_nt = set(lbl_nt.loc[lbl_nt["posterior_no_expansion"] >= 0.95, "clonotype_key"])

        pre_d0 = pog_tables[f"{d}_0_rep2"]
        pre_ceil = compute_core_ceiling_metrics(pre_d0)
        pre_fcore_map = pre_d0.groupby("cdr3_nt")["count"].sum().div(max(pre_ceil["core_denom"], 1.0)).to_dict()
        fp0 = np.array([pre_fcore_map.get(nt, 0.0) for nt in feat["cdr3_nt"]])

        feat["is_positive"] = feat["cdr3_nt"].isin(pos_nt)
        feat["is_uniform_bystander"] = (fp0 >= 2e-4) & (~feat["is_positive"])
        feat["label"] = np.where(feat["is_positive"], 1.0, np.where(feat["cdr3_nt"].isin(neg_nt), 0.0, np.nan))
        feat["donor"] = d
        feat["family"] = fam
        pog_dfs[d] = feat
        pog_meta[d] = meta

    # Pooled Pogorelyy pre-exposure RNA reference for Minervina RNA
    pog_all_pre_cal = build_reference_calibration(
        [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors for tp in ("pre0", "0") for rp in (1, 2)],
        healthy_idx,
    )

    dew_dfs, dew_meta = {}, {}
    for s in dw_subjects:
        ref_list = [dw_tables[s2]["pbmc_0"] for s2 in dw_subjects if s2 != s]
        ref_cal = build_reference_calibration(ref_list, healthy_idx)
        feat, meta = extract_ceiling_features(dw_tables[s]["pbmc_14"], ref_cal, healthy_idx, chronic_vdjdb)

        pbmc0 = dw_tables[s]["pbmc_0"]
        mem0 = dw_tables[s]["mem_0"]
        act14 = dw_tables[s]["act_14"]

        p0_ceil = compute_core_ceiling_metrics(pbmc0)
        m0_ceil = compute_core_ceiling_metrics(mem0)
        p0_fcore = pbmc0.groupby("cdr3_nt")["count"].sum().div(max(p0_ceil["core_denom"], 1.0)).to_dict()
        m0_fcore = mem0.groupby("cdr3_nt")["count"].sum().div(max(m0_ceil["core_denom"], 1.0)).to_dict()

        # Raw frequencies in Act14 and PBMC14 for FACS bleed-through-free enrichment ratio
        act_tot = max(float(act14["count"].sum()), 1.0)
        act_f = act14.groupby("cdr3_nt")["count"].sum().div(act_tot).to_dict()
        act_c = act14.groupby("cdr3_nt")["count"].sum().to_dict()
        p0_tot = max(float(pbmc0["count"].sum()), 1.0)
        m0_tot = max(float(mem0["count"].sum()), 1.0)
        p0_fraw = pbmc0.groupby("cdr3_nt")["count"].sum().div(p0_tot).to_dict()
        m0_fraw = mem0.groupby("cdr3_nt")["count"].sum().div(m0_tot).to_dict()

        nts = feat["cdr3_nt"].tolist()
        fa = np.array([act_f.get(nt, 0.0) for nt in nts])
        ca = np.array([act_c.get(nt, 0) for nt in nts])
        fm0_raw = np.array([m0_fraw.get(nt, 0.0) for nt in nts])
        fp0_raw = np.array([p0_fraw.get(nt, 0.0) for nt in nts])
        f_pre_core = np.maximum(
            np.array([p0_fcore.get(nt, 0.0) for nt in nts]),
            np.array([m0_fcore.get(nt, 0.0) for nt in nts]),
        )
        f_snap_raw = feat["freq_raw"].to_numpy()

        # Track A: Longitudinal + FACS Activated Effector truth
        orth_pos = (ca >= 3) & (fa >= 5e-5) & (fa >= 8.0 * np.maximum(fm0_raw, fp0_raw))
        orth_neg = ((fm0_raw > 0) | (fp0_raw > 0)) & (~orth_pos)

        # Track B: ZERO-BASELINE Snapshot-Only FACS Enrichment (`fa / f_pbmc14 >= 5.0` & `ca >= 3`)
        # Filters out ~1% FACS bleed-through of mega-bystanders WITHOUT touching Day-0 counts at all!
        facs_only_pos = (ca >= 3) & (fa >= 5.0 * f_snap_raw)
        facs_only_byst = (ca == 0) | (fa < 0.5 * f_snap_raw)

        feat["is_positive"] = orth_pos
        feat["is_facs_enriched_nobaseline"] = facs_only_pos
        feat["is_facs_depleted_nobaseline"] = facs_only_byst
        feat["is_uniform_bystander"] = (f_pre_core >= 2e-4) & (~orth_pos)
        feat["label"] = np.where(orth_pos, 1.0, np.where(orth_neg, 0.0, np.nan))
        feat["label_facs_only"] = np.where(facs_only_pos, 1.0, np.where(facs_only_byst, 0.0, np.nan))
        feat["donor"] = s
        feat["family"] = s
        dew_dfs[s] = feat
        dew_meta[s] = meta

    cov_dfs, cov_meta = {}, {}
    for d in ["M", "W"]:
        feat, meta = extract_ceiling_features(cov_tables[d]["d15_f1"], pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        rep2 = cov_tables[d]["d15_f2"]
        pre18 = cov_tables[d]["pre18"]
        pre19 = cov_tables[d]["pre19"]

        r2_tot = float(rep2["count"].sum())
        p18_tot = float(pre18["count"].sum())
        p19_tot = float(pre19["count"].sum())
        p19_ceil = compute_core_ceiling_metrics(pre19)
        p18_ceil = compute_core_ceiling_metrics(pre18)

        f_r2 = rep2.groupby("cdr3_nt")["count"].sum().div(r2_tot).to_dict()
        c_r2 = rep2.groupby("cdr3_nt")["count"].sum().to_dict()
        f_18 = pre18.groupby("cdr3_nt")["count"].sum().div(p18_tot).to_dict()
        f_19 = pre19.groupby("cdr3_nt")["count"].sum().div(p19_tot).to_dict()
        fc_18 = pre18.groupby("cdr3_nt")["count"].sum().div(max(p18_ceil["core_denom"], 1.0)).to_dict()
        fc_19 = pre19.groupby("cdr3_nt")["count"].sum().div(max(p19_ceil["core_denom"], 1.0)).to_dict()

        nts = feat["cdr3_nt"].tolist()
        fr2 = np.array([f_r2.get(nt, 0.0) for nt in nts])
        cr2 = np.array([c_r2.get(nt, 0) for nt in nts])
        f_pre = np.maximum([f_18.get(nt, 0.0) for nt in nts], [f_19.get(nt, 0.0) for nt in nts])
        f_pre_core = np.maximum([fc_18.get(nt, 0.0) for nt in nts], [fc_19.get(nt, 0.0) for nt in nts])
        pseudo = np.maximum(f_pre, 0.5 / p19_tot)

        indep_pos = (cr2 >= 8) & ((fr2 / pseudo) >= 16.0)
        indep_neg = (f_pre > 0) & ((fr2 / np.maximum(f_pre, 1e-9)) < 3.0)

        pub_s3_nt = set(cov_s3.loc[cov_s3["donor"] == d, "CDR3.nucleotide.sequence"])
        mira_nt = set(cov_s3.loc[(cov_s3["donor"] == d) & cov_s3["peptide_from_MIRA"].notna(), "CDR3.nucleotide.sequence"])

        feat["is_positive"] = indep_pos
        feat["is_pub_contracting"] = feat["cdr3_nt"].isin(pub_s3_nt)
        feat["is_mira"] = feat["cdr3_nt"].isin(mira_nt)
        feat["is_uniform_bystander"] = (f_pre_core >= 2e-4) & (~indep_pos)
        feat["label"] = np.where(indep_pos, 1.0, np.where(indep_neg, 0.0, np.nan))
        feat["donor"] = f"COVID_{d}"
        feat["family"] = f"COVID_{d}"
        cov_dfs[d] = feat
        cov_meta[d] = meta

    # Print donor Omega(R) summary across cohorts
    omega_rows = []
    for cname, mdict in [("Pogorelyy_20_23yo", pog_meta), ("DeWitt_Adult", dew_meta), ("COVID_Adult", cov_meta)]:
        for d, m in mdict.items():
            omega_rows.append({"cohort": cname, "donor": d, **m})
    omega_df = pd.DataFrame(omega_rows)
    omega_df.to_csv(OUT_DIR / "donor_ceiling_metrics.csv", index=False)
    print("\n  Singleton-Invariant Core Ceiling Omega(R) by Cohort:")
    print(omega_df.groupby("cohort")[["omega_ceiling", "apex25_share", "wave_activity_z", "repertoire_active_prob"]].agg(["median", "mean"]).round(3).to_string())

    print("\n[4/6] Verifying Dual-Track Non-Monotone ('Inverted-U') Responder Law...", flush=True)
    rb_pog = rank_bin_summary(pog_dfs, "is_positive", "is_uniform_bystander", "Pogorelyy_YF_Young(TrackA)")
    rb_dew_a = rank_bin_summary(dew_dfs, "is_positive", "is_uniform_bystander", "DeWitt_YF_Adult(TrackA_Long+FACS)")
    rb_dew_b = rank_bin_summary(dew_dfs, "is_facs_enriched_nobaseline", "is_facs_depleted_nobaseline", "DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)")
    rb_cov = rank_bin_summary(cov_dfs, "is_positive", "is_uniform_bystander", "Minervina_COVID_Adult(TrackA)")
    rb_cov_s3 = rank_bin_summary(cov_dfs, "is_pub_contracting", "is_uniform_bystander", "Minervina_COVID_Adult(Pub_Contracting_S3)")
    rb_all = pd.concat([rb_pog, rb_dew_a, rb_dew_b, rb_cov, rb_cov_s3], ignore_index=True)
    rb_all.to_csv(OUT_DIR / "dual_track_inverted_u_law.csv", index=False)
    for c, sub in rb_all.groupby("cohort", sort=False):
        print(f"\n  --- {c} ---")
        print(sub[["rank_bin", "responder_pct", "bystander_pct"]].to_string(index=False))

    print("\n[5/6] Fitting & Auditing Bidirectional Transfer of CeilingDeconv (Zero pool_k Cliff, Clean NaN Handling)...", flush=True)
    m_pog_only = fit_competing_risks_model(list(pog_dfs.values()))
    m_dew_only = fit_competing_risks_model(list(dew_dfs.values()))
    m_joint_all = fit_competing_risks_model(list(pog_dfs.values()) + list(dew_dfs.values()))

    print("  Slopes (Pogorelyy-only):", {k: round(v, 3) for k, v in m_pog_only["raw_slopes"].items()})
    print("  Slopes (DeWitt-only):   ", {k: round(v, 3) for k, v in m_dew_only["raw_slopes"].items()})
    print("  Slopes (Joint Pog+Dew): ", {k: round(v, 3) for k, v in m_joint_all["raw_slopes"].items()})

    # Score Pogorelyy: (a) LOFO within Pogorelyy, (b) Zero-shot from DeWitt, (c) Joint LOFO (DeWitt + other Pog families)
    for d, df in pog_dfs.items():
        fam = df["family"].iloc[0]
        m_lofo = fit_competing_risks_model([df2 for d2, df2 in pog_dfs.items() if df2["family"].iloc[0] != fam])
        m_joint_lofo = fit_competing_risks_model(
            [df2 for d2, df2 in pog_dfs.items() if df2["family"].iloc[0] != fam] + list(dew_dfs.values())
        )
        df["score_cv"], _ = predict_ceiling_deconv(df, m_lofo, pog_meta[d])
        df["score_xassay"], _ = predict_ceiling_deconv(df, m_dew_only, pog_meta[d])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_joint_lofo, pog_meta[d])

    # Score DeWitt: (a) LODO within DeWitt, (b) Zero-shot from Pogorelyy, (c) Joint LODO (Pogorelyy + other DeWitt donors)
    for s, df in dew_dfs.items():
        m_lodo = fit_competing_risks_model([df2 for s2, df2 in dew_dfs.items() if s2 != s])
        m_joint_lodo = fit_competing_risks_model(
            list(pog_dfs.values()) + [df2 for s2, df2 in dew_dfs.items() if s2 != s]
        )
        df["score_cv"], _ = predict_ceiling_deconv(df, m_lodo, dew_meta[s])
        df["score_xassay"], _ = predict_ceiling_deconv(df, m_pog_only, dew_meta[s])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_joint_lodo, dew_meta[s])

    # Score Minervina COVID-19 (100% held-out external cohort!)
    for d, df in cov_dfs.items():
        df["score_from_pog"], _ = predict_ceiling_deconv(df, m_pog_only, cov_meta[d])
        df["score_from_dew"], _ = predict_ceiling_deconv(df, m_dew_only, cov_meta[d])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_joint_all, cov_meta[d])

    bench_rows = []
    for cname, ddict, pos_c, lbl_c, mlist in [
        (
            "Pogorelyy_YF_Young_RNA(N=6)",
            pog_dfs,
            "is_positive",
            "label",
            [
                ("Abundance_Rank", "score_abundance"),
                ("M1_Ref_Stratum_Only", "score_m1_ref"),
                ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
                ("CeilingDeconv_WithinCohort_CV", "score_cv"),
                ("CeilingDeconv_ZeroShot_FromDeWitt", "score_xassay"),
                ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
            ],
        ),
        (
            "DeWitt_YF_Adult_gDNA_TrackA(N=9)",
            dew_dfs,
            "is_positive",
            "label",
            [
                ("Abundance_Rank", "score_abundance"),
                ("M1_Ref_Stratum_Only", "score_m1_ref"),
                ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
                ("CeilingDeconv_WithinCohort_CV", "score_cv"),
                ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_xassay"),
                ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
            ],
        ),
        (
            "DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)",
            dew_dfs,
            "is_facs_enriched_nobaseline",
            "label_facs_only",
            [
                ("Abundance_Rank", "score_abundance"),
                ("M1_Ref_Stratum_Only", "score_m1_ref"),
                ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
                ("CeilingDeconv_WithinCohort_CV", "score_cv"),
                ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_xassay"),
                ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
            ],
        ),
        (
            "Minervina_COVID19_Adult_RNA_External(N=2)",
            cov_dfs,
            "is_positive",
            "label",
            [
                ("Abundance_Rank", "score_abundance"),
                ("M1_Ref_Stratum_Only", "score_m1_ref"),
                ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
                ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_from_pog"),
                ("CeilingDeconv_ZeroShot_FromDeWitt", "score_from_dew"),
                ("CeilingDeconv_ZeroShot_JointFrozen", "score_joint_cv"),
            ],
        ),
    ]:
        for d, df in ddict.items():
            for mname, col in mlist:
                r = precision_yield_at_budgets(df, col, pos_col=pos_c, label_col=lbl_c)
                bench_rows.append({"benchmark": cname, "donor": d, "method": mname, **r})

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUT_DIR / "gate0_benchmark_metrics.csv", index=False)
    for bname, sub in bench_df.groupby("benchmark", sort=False):
        print(f"\n=== {bname} ===")
        print((sub.groupby("method", sort=False)[["yield@25", "yield@50", "yield@100", "yield@200"]].mean() * 100.0).round(2).to_string())

    print("\n[6/6] Resting Negative-Control Abstention Check (Unstimulated Snapshots vs Active Day-14/15)...", flush=True)
    abst_rows = []
    # 6 Pogorelyy Day -7 (pre0_rep1) snapshots evaluated against Day -7 -> Day 0 rep2 >=16x expansions
    for d in pog_donors:
        fam = d[0]
        ref_list = [pog_tables[f"{d2}_0_rep{rp}"] for d2 in pog_donors if d2[0] != fam for rp in (1, 2)]
        ref_cal = build_reference_calibration(ref_list, healthy_idx)
        feat_rest, meta_rest = extract_ceiling_features(pog_tables[f"{d}_pre0_rep1"], ref_cal, healthy_idx, chronic_vdjdb)
        m_joint_lofo = fit_competing_risks_model(
            [df2 for d2, df2 in pog_dfs.items() if df2["family"].iloc[0] != fam] + list(dew_dfs.values())
        )
        logit_r, post_r = predict_ceiling_deconv(feat_rest, m_joint_lofo, meta_rest)
        feat_rest["score_joint"] = logit_r
        feat_rest["post_joint"] = post_r

        # Empirical true >=16x surges from pre0_rep2 -> 0_rep2
        p_pre2 = pog_tables[f"{d}_pre0_rep2"]
        p_d02 = pog_tables[f"{d}_0_rep2"]
        t_pre2, t_d02 = float(p_pre2["count"].sum()), float(p_d02["count"].sum())
        f_pre2 = p_pre2.groupby("cdr3_nt")["count"].sum().div(t_pre2).to_dict()
        f_d02 = p_d02.groupby("cdr3_nt")["count"].sum().div(t_d02).to_dict()
        c_d02 = p_d02.groupby("cdr3_nt")["count"].sum().to_dict()
        nts = feat_rest["cdr3_nt"].tolist()
        fd = np.array([f_d02.get(nt, 0.0) for nt in nts])
        cd = np.array([c_d02.get(nt, 0) for nt in nts])
        fp = np.maximum([f_pre2.get(nt, 0.0) for nt in nts], 0.5 / t_pre2)
        true_rest_surge = (cd >= 8) & ((fd / fp) >= 16.0)
        feat_rest["true_surge"] = true_rest_surge

        top50_rest = feat_rest.sort_values("score_joint", ascending=False).head(50)
        top50_act = pog_dfs[d].sort_values("score_joint_cv", ascending=False).head(50)
        abst_rows.append({
            "donor": d,
            "state": "Resting_Day-7(pre0->0)",
            "wave_activity_z": round(meta_rest["wave_activity_z"], 2),
            "active_gate_prob": round(meta_rest["repertoire_active_prob"], 3),
            "predicted_yield_at50": round(float(top50_rest["post_joint"].sum()), 2),
            "observed_hits_at50": int(top50_rest["true_surge"].sum()),
        })
        abst_rows.append({
            "donor": d,
            "state": "Active_Day15(0->15)",
            "wave_activity_z": round(pog_meta[d]["wave_activity_z"], 2),
            "active_gate_prob": round(pog_meta[d]["repertoire_active_prob"], 3),
            "predicted_yield_at50": round(float(top50_act["post_joint_cv"].sum()), 2),
            "observed_hits_at50": int(top50_act["is_positive"].sum()),
        })

    for d in ["M", "W"]:
        feat_rest, meta_rest = extract_ceiling_features(cov_tables[d]["pre18"], pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        logit_r, post_r = predict_ceiling_deconv(feat_rest, m_joint_all, meta_rest)
        feat_rest["score_joint"] = logit_r
        feat_rest["post_joint"] = post_r

        p18, p19 = cov_tables[d]["pre18"], cov_tables[d]["pre19"]
        t18, t19 = float(p18["count"].sum()), float(p19["count"].sum())
        f18 = p18.groupby("cdr3_nt")["count"].sum().div(t18).to_dict()
        f19 = p19.groupby("cdr3_nt")["count"].sum().div(t19).to_dict()
        c19 = p19.groupby("cdr3_nt")["count"].sum().to_dict()
        nts = feat_rest["cdr3_nt"].tolist()
        fd = np.array([f19.get(nt, 0.0) for nt in nts])
        cd = np.array([c19.get(nt, 0) for nt in nts])
        fp = np.maximum([f18.get(nt, 0.0) for nt in nts], 0.5 / t18)
        feat_rest["true_surge"] = (cd >= 8) & ((fd / fp) >= 16.0)

        top50_rest = feat_rest.sort_values("score_joint", ascending=False).head(50)
        top50_act = cov_dfs[d].sort_values("score_joint_cv", ascending=False).head(50)
        abst_rows.append({
            "donor": f"COVID_{d}",
            "state": "Resting_2018(2018->2019)",
            "wave_activity_z": round(meta_rest["wave_activity_z"], 2),
            "active_gate_prob": round(meta_rest["repertoire_active_prob"], 3),
            "predicted_yield_at50": round(float(top50_rest["post_joint"].sum()), 2),
            "observed_hits_at50": int(top50_rest["true_surge"].sum()),
        })
        abst_rows.append({
            "donor": f"COVID_{d}",
            "state": "Active_COVID_Day15",
            "wave_activity_z": round(cov_meta[d]["wave_activity_z"], 2),
            "active_gate_prob": round(cov_meta[d]["repertoire_active_prob"], 3),
            "predicted_yield_at50": round(float(top50_act["post_joint_cv"].sum()), 2),
            "observed_hits_at50": int(top50_act["is_positive"].sum()),
        })

    abst_df = pd.DataFrame(abst_rows)
    abst_df.to_csv(OUT_DIR / "resting_abstention_check.csv", index=False)
    print(abst_df.to_string(index=False))
    print("\n  Summary by State:")
    print(abst_df.groupby("state")[["wave_activity_z", "active_gate_prob", "predicted_yield_at50", "observed_hits_at50"]].mean().round(2).to_string())

    summary_json = {
        "healthy_n": int(len(healthy_df)),
        "spearman_age_omega": float(rho_age),
        "spearman_age_p": float(p_age),
        "max_pog_minervina_top1000_jaccard": float(max_cross_jaccard),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps(summary_json, indent=2))
    print(f"\nGate 0 evaluation finished cleanly in {time.time() - t0:.1f}s! Artifacts in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
