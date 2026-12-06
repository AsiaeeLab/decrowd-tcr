#!/usr/bin/env python3
"""Audit R1, stage 1: per-donor candidate feature tables for the nested ablation.

Rebuilds exactly the candidate universes, labels, reference calibrations and splits of
`phase1_full_benchmark.py` (Pogorelyy 6 YF / DeWitt 9 YF / ImmuneCODE Jaccard-passing pairs /
Minervina 2 COVID-19) plus the Eberhardt HPV TIL biopsies, and adds:
  * leave-candidate-out Omega_{-i} and leave-neighborhood-out Omega_{-N(i)} for every apex candidate;
  * denominator-free and replicate-decoupled label variants (S1 dextramer / Day-15 FACS,
    DeWitt sorted presence, HPV tetramer presence, VDJdb YF and MIRA SARS-CoV-2 matches);
  * ImmuneCODE pairs with < 3 longitudinal responders (kept and flagged instead of dropped);
  * exact OLGA ALICE p-values for native-threshold parity on Pogorelyy.

The clone-unit V representation is set by CEILING_V_MODE (subfamily | exact | omer).
Output: results/results/audit_r1/features_<mode>.pkl
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import json
import math
import pickle
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import (  # noqa: E402
    DATA_DIR,
    RESULTS_DIR,
    build_reference_calibration,
    canonicalize_repertoire,
    compute_core_ceiling_metrics,
    extract_ceiling_features,
)
from gate0_evaluate import (  # noqa: E402
    P1_RES,
    load_healthy335_index,
    load_vdjdb_chronic,
    read_covid_canon,
    read_dewitt_canon,
    read_migec_canon,
)
from phase1_full_benchmark import (  # noqa: E402
    BC_DATA,
    attach_pure_wave_col,
    discover_immunecode_tasks,
    load_sars2_references,
    read_vdj_dc2_canon,
)

MODE = os.environ.get("CEILING_V_MODE", "subfamily")
OUT_DIR = RESULTS_DIR / "results" / "audit_r1"
POG_DONORS = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
KEEP_COLS = [
    "canon_key", "cdr3_nt", "cdr3_aa", "vfam", "j_clean", "aa_len", "count", "freq_raw", "f_core",
    "z_core", "apex_z_sq", "syn_excess", "nbr_excess", "syn_nt_raw_clean", "wave_excess", "log_naive_share",
    "healthy_chronic_hits", "noncanonical_outlier", "ceiling_solitary_apex", "omega_ceiling", "omega_shift",
    "score_ceiling_prior", "score_m2_pure_wave", "omega_loo", "omega_lno",
]


# ----------------------------------------------------------------------------------------------
# Leave-candidate-out / leave-neighborhood-out Omega
# ----------------------------------------------------------------------------------------------
def _ham_le1(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    d = 0
    for x, y in zip(a, b):
        if x != y:
            d += 1
            if d > 1:
                return False
    return True


def add_loo_omega(feat: pd.DataFrame, k_core: int) -> None:
    """Omega recomputed with candidate i (LOO) or its whole convergent neighborhood (LNO) removed.

    The neighborhood N(i) = core clonotypes sharing V key and CDR3 length with CDR3aa Hamming <= 1
    (synonymous nucleotide variants included). Removed core members are replaced by the next-ranked
    clonotypes so the core keeps min(K, M - |removed|) members. Computed for every apex candidate
    (apex_z_sq > 0); all other candidates carry no Omega-dependent term.
    """
    ns = feat.sort_values(["count", "canon_key"], ascending=[False, True])
    order = ns.index.to_numpy()
    c = ns["count"].to_numpy(dtype=np.float64)
    M = len(c)
    feat["omega_loo"] = feat["omega_ceiling"].astype(float)
    feat["omega_lno"] = feat["omega_ceiling"].astype(float)
    if M == 0:
        return
    m = min(k_core, M)
    S, Q = float(c[:m].sum()), float((c[:m] ** 2).sum())
    rank_of = {ix: r for r, ix in enumerate(order)}
    aa = ns["cdr3_aa"].to_numpy()
    vf = ns["vfam"].to_numpy()
    groups = defaultdict(list)
    for r in range(m):
        groups[(vf[r], len(aa[r]))].append(r)
    cum_c = np.concatenate([[0.0], np.cumsum(c)])
    cum_c2 = np.concatenate([[0.0], np.cumsum(c ** 2)])

    def refill(k: int):
        hi = min(M, m + k)
        return cum_c[hi] - cum_c[m], cum_c2[hi] - cum_c2[m]

    apex_idx = feat.index[feat["apex_z_sq"].to_numpy() > 0]
    loo_vals, lno_vals = {}, {}
    for ix in apex_idx:
        r = rank_of[ix]
        # leave-candidate-out
        if r < m:
            add_s, add_q = refill(1)
            Sp, Qp = S - c[r] + add_s, Q - c[r] ** 2 + add_q
            loo_vals[ix] = math.log10(Qp / Sp ** 2) if Sp > 0 and Qp > 0 else float("nan")
        # leave-neighborhood-out
        members = [rr for rr in groups.get((vf[r], len(aa[r])), []) if _ham_le1(aa[r], aa[rr])]
        if r < m and r not in members:
            members.append(r)
        if members:
            k = len(members)
            add_s, add_q = refill(k)
            Sp = S - float(c[members].sum()) + add_s
            Qp = Q - float((c[members] ** 2).sum()) + add_q
            lno_vals[ix] = math.log10(Qp / Sp ** 2) if Sp > 0 and Qp > 0 else float("nan")
    if loo_vals:
        feat.loc[list(loo_vals), "omega_loo"] = pd.Series(loo_vals)
    if lno_vals:
        feat.loc[list(lno_vals), "omega_lno"] = pd.Series(lno_vals)


def finalize(feat: pd.DataFrame, k_core: int, extra_cols: list[str]) -> pd.DataFrame:
    attach_pure_wave_col(feat)
    add_loo_omega(feat, k_core)
    cols = [c for c in KEEP_COLS + extra_cols if c in feat.columns]
    return feat[cols].copy()


def freq_maps(df: pd.DataFrame, key="cdr3_nt"):
    tot = max(float(df["count"].sum()), 1.0)
    g = df.groupby(key)["count"].sum()
    return g.to_dict(), g.div(tot).to_dict(), tot


# ----------------------------------------------------------------------------------------------
# Yellow fever development cohorts
# ----------------------------------------------------------------------------------------------
def _inventory():
    rows = list(csv.DictReader((P1_RES / "e2" / "cohort" / "inventory.tsv").open(), delimiter="\t"))
    return {r["sample_alias"]: r["run_accession"] for r in rows}


def _yf_vdjdb_aa() -> set:
    p = DATA_DIR / "_manifests" / "pogorelyy2018_SI_sd01_vdjdb_export.txt"
    d = pd.read_csv(p, sep="\t")
    d = d[(d["gene"] == "TRB") & (d["antigen.species"] == "YellowFeverVirus")]
    return set(d["cdr3"].astype(str))


def pog_worker(d: str) -> dict:
    healthy_idx = load_healthy335_index()
    chronic = load_vdjdb_chronic()
    inv = _inventory()
    fam = d[0]
    ref_tabs = [read_migec_canon(inv[f"{d2}_{tp}_rep{rp}"]) for d2 in POG_DONORS if d2[0] != fam
                for tp in ("pre0", "0") for rp in (1, 2)]
    ref_cal = build_reference_calibration(ref_tabs, healthy_idx)
    snap = read_migec_canon(inv[f"{d}_15_rep1"])
    feat, meta = extract_ceiling_features(snap, ref_cal, healthy_idx, chronic)
    key = "canon_key" if MODE == "exact" else "cdr3_nt"
    fname = "RR_nt_vj_labels.csv.gz" if MODE == "exact" else "RR_nt_labels.csv.gz"
    lbl = pd.read_csv(P1_RES / "e3_innovation" / "migec_labels" / d / fname)
    pos_nt = set(lbl.loc[lbl["strict_positive"], "clonotype_key"])
    neg_nt = set(lbl.loc[lbl["posterior_no_expansion"] >= 0.95, "clonotype_key"])
    feat["is_positive"] = feat[key].isin(pos_nt)
    feat["label"] = np.where(feat["is_positive"], 1.0, np.where(feat[key].isin(neg_nt), 0.0, np.nan))
    feat["is_vdjdb_yf"] = feat["cdr3_aa"].isin(_yf_vdjdb_aa())
    extra = ["is_positive", "label", "is_vdjdb_yf"]

    # ALICE (exact OLGA 1.3.0) scores: -log p, evaluable flags, keyed by NT (broadcast from AA+V+J)
    sp = P1_RES / "e1" / "scores" / f"{d}.csv.gz"
    alice_tests = None
    if sp.exists():
        sc = pd.read_csv(sp, usecols=["cdr3_nt", "aa_vj_key", "alice_basic", "alice_abundance",
                                      "alice_basic_evaluable", "alice_abundance_evaluable"])
        g = sc.groupby("cdr3_nt")
        feat["score_alice_basic"] = feat["cdr3_nt"].map(g["alice_basic"].max()).fillna(0.0)
        feat["score_alice_abundance"] = feat["cdr3_nt"].map(g["alice_abundance"].max()).fillna(0.0)
        feat["alice_aa_vj_key"] = feat["cdr3_nt"].map(g["aa_vj_key"].first())
        extra += ["score_alice_basic", "score_alice_abundance", "alice_aa_vj_key"]
        alice_tests = sc.drop_duplicates("aa_vj_key")[["aa_vj_key", "alice_basic", "alice_abundance",
                                                        "alice_basic_evaluable", "alice_abundance_evaluable"]]

    # Replicate-decoupled denominator: independent Day-15 replicate 2 of the same donor
    rep2 = read_migec_canon(inv[f"{d}_15_rep2"])
    c2, f2, _ = freq_maps(rep2)
    nts = feat["cdr3_nt"]
    feat["count_rep2"] = nts.map(c2).fillna(0).astype(np.int64)
    feat["freq_rep2"] = nts.map(f2).fillna(0.0)
    extra += ["count_rep2", "freq_rep2"]

    if d == "S1":
        summary = json.loads((RESULTS_DIR / "s1_orth" / "s1_orth_summary.json").read_text())
        for rec in summary:
            orth = canonicalize_repertoire(pd.read_csv(rec["path"], sep="\t").rename(columns={
                "cdr3nt": "cdr3_nt", "cdr3aa": "cdr3_aa", "v": "v_gene", "j": "j_gene", "molecule_count": "count"}))
            co, fo, _ = freq_maps(orth)
            tag = "dext" if "tet" in rec["sample_alias"] else "facs"
            feat[f"{tag}_count"] = nts.map(co).fillna(0).astype(np.int64)
            feat[f"{tag}_freq"] = nts.map(fo).fillna(0.0)
            extra += [f"{tag}_count", f"{tag}_freq"]

    # Omega of independent technical replicates at Day 0 and Day 15 (measurement-error decoupling)
    om = {}
    for tp in ("0", "15"):
        for rp in (1, 2):
            om[f"omega_{tp}_rep{rp}"] = compute_core_ceiling_metrics(read_migec_canon(inv[f"{d}_{tp}_rep{rp}"]))["omega_ceiling"]
    out = finalize(feat, 1000, extra)
    return {"donor": d, "family": fam, "df": out, "meta": meta, "replicate_omega": om, "alice_tests": alice_tests}


def _dewitt_paths():
    dw_dir = DATA_DIR / "adc" / "dewitt_2015"
    by = defaultdict(dict)
    for fp in sorted(dw_dir.glob("Subject*.tsv.gz")):
        m = re.match(r"(Subject\d+)_day(\d+)_(.+)_[0-9a-f]{12}\.tsv\.gz", fp.name)
        if not m:
            continue
        subj, desc = m.group(1), m.group(3)
        if "PBMC_Day_0" in desc:
            by[subj]["pbmc_0"] = fp
        elif "PBMC_Day_14" in desc:
            by[subj]["pbmc_14"] = fp
        elif "MemoryTCells_Day_0" in desc:
            by[subj]["mem_0"] = fp
        elif "ActivatedEffectorTCells_Day_14" in desc:
            by[subj]["act_14"] = fp
    return {s: v for s, v in by.items() if len(v) == 4}


def dew_worker(s: str) -> dict:
    healthy_idx = load_healthy335_index()
    chronic = load_vdjdb_chronic()
    paths = _dewitt_paths()
    subjects = sorted(paths)
    ref_cal = build_reference_calibration([read_dewitt_canon(paths[s2]["pbmc_0"]) for s2 in subjects if s2 != s], healthy_idx)
    tabs = {k: read_dewitt_canon(p) for k, p in paths[s].items()}
    feat, meta = extract_ceiling_features(tabs["pbmc_14"], ref_cal, healthy_idx, chronic)
    key = "canon_key" if MODE == "exact" else "cdr3_nt"
    ac, af, _ = freq_maps(tabs["act_14"], key)
    _, p0f, _ = freq_maps(tabs["pbmc_0"], key)
    _, m0f, _ = freq_maps(tabs["mem_0"], key)
    nts = feat[key]
    ca = nts.map(ac).fillna(0).to_numpy()
    fa = nts.map(af).fillna(0.0).to_numpy()
    fp0 = nts.map(p0f).fillna(0.0).to_numpy()
    fm0 = nts.map(m0f).fillna(0.0).to_numpy()
    f_snap = feat["freq_raw"].to_numpy()
    orth_pos = (ca >= 3) & (fa >= 5e-5) & (fa >= 8.0 * np.maximum(fm0, fp0))
    orth_neg = ((fm0 > 0) | (fp0 > 0)) & (~orth_pos)
    feat["is_positive"] = orth_pos
    feat["label"] = np.where(orth_pos, 1.0, np.where(orth_neg, 0.0, np.nan))
    feat["is_facs_enriched_nobaseline"] = (ca >= 3) & (fa >= 5.0 * f_snap)       # archived Track B (scored denominator)
    feat["is_facs_presence3"] = ca >= 3                                           # denominator-free sorted presence
    feat["act_count"] = ca.astype(np.int64)
    feat["is_vdjdb_yf"] = feat["cdr3_aa"].isin(_yf_vdjdb_aa())
    extra = ["is_positive", "label", "is_facs_enriched_nobaseline", "is_facs_presence3", "act_count", "is_vdjdb_yf"]
    om0 = compute_core_ceiling_metrics(tabs["pbmc_0"])["omega_ceiling"]
    out = finalize(feat, 1000, extra)
    return {"donor": s, "family": s, "df": out, "meta": meta, "replicate_omega": {"omega_0_rep1": om0, "omega_14_rep1": meta["omega_ceiling"]}}


def minervina_worker(_: int = 0) -> list:
    healthy_idx = load_healthy335_index()
    chronic = load_vdjdb_chronic()
    sars2 = load_sars2_references()
    inv = _inventory()
    pre_cal = build_reference_calibration(
        [read_migec_canon(inv[f"{d2}_{tp}_rep{rp}"]) for d2 in POG_DONORS for tp in ("pre0", "0") for rp in (1, 2)], healthy_idx)
    cov = DATA_DIR / "minervina_covid_2021" / "beta" / "PBMC"
    out = []
    for d, age in [("M", 34.0), ("W", 31.0)]:
        d15_1 = read_covid_canon(cov / f"{d}_15_F1_beta.txt.gz")
        d15_2 = read_covid_canon(cov / f"{d}_15_F2_beta.txt.gz")
        pre19 = read_covid_canon(cov / f"{d}_F1_2019_beta.txt.gz")
        pre18 = read_covid_canon(cov / f"{d}_F1_2018_beta.txt.gz")
        feat, meta = extract_ceiling_features(d15_1, pre_cal, healthy_idx, chronic)
        key = "canon_key" if MODE == "exact" else "cdr3_nt"
        cr2, fr2, _ = freq_maps(d15_2, key)
        _, f19, p19_t = freq_maps(pre19, key)
        _, f18, _ = freq_maps(pre18, key)
        p19c = compute_core_ceiling_metrics(pre19)
        fc19 = pre19.groupby(key)["count"].sum().div(max(p19c["core_denom"], 1.0)).to_dict()
        nts = feat[key]
        fr2_a = nts.map(fr2).fillna(0.0).to_numpy()
        cr2_a = nts.map(cr2).fillna(0).to_numpy()
        fp_a = np.maximum(nts.map(f18).fillna(0.0).to_numpy(), nts.map(f19).fillna(0.0).to_numpy())
        fc_a = nts.map(fc19).fillna(0.0).to_numpy()
        is_pos = (cr2_a >= 8) & ((fr2_a / np.maximum(fp_a, 0.5 / p19_t)) >= 16.0)
        is_byst = (fc_a >= 2e-4) & (~is_pos)
        feat["is_positive"] = is_pos
        feat["label"] = np.where(is_pos, 1.0, np.where(is_byst, 0.0, np.nan))
        mira, dex = sars2
        feat["is_sars2_mira"] = feat["cdr3_aa"].isin(mira)
        feat["is_sars2_mira_dextramer"] = feat["cdr3_aa"].isin(mira | dex)
        rep_om = {
            "omega_pre18": compute_core_ceiling_metrics(pre18)["omega_ceiling"],
            "omega_pre19": p19c["omega_ceiling"],
            "omega_15_rep1": meta["omega_ceiling"],
            "omega_15_rep2": compute_core_ceiling_metrics(d15_2)["omega_ceiling"],
        }
        df = finalize(feat, 1000, ["is_positive", "label", "is_sars2_mira", "is_sars2_mira_dextramer"])
        out.append({"cohort": "minervina_covid", "mode": "expanding", "donor": f"COVID_{d}", "age": age,
                    "n_positives": int(is_pos.sum()), "low_responder": False, "df": df, "meta": meta,
                    "replicate_omega": rep_om})
    return out


# ----------------------------------------------------------------------------------------------
# ImmuneCODE (all Jaccard-passing pairs, incl. < 3 responders)
# ----------------------------------------------------------------------------------------------
_G = {}


def _init(em_ref_cal, healthy_idx, chronic, sars2):
    _G.update(cal=em_ref_cal, healthy=healthy_idx, chronic=chronic, sars2=sars2)


def ic_worker(task: tuple):
    c_name, sid, r_ref, r_snap, mode = task
    snap = read_vdj_dc2_canon(Path(r_snap["tsv_path"]))
    other = read_vdj_dc2_canon(Path(r_ref["tsv_path"]))
    if len(snap) < 300 or len(other) < 300:
        return {"cohort": c_name, "donor": f"{c_name}_{sid}", "skipped": "lt300"}
    feat, meta = extract_ceiling_features(snap, _G["cal"], _G["healthy"], _G["chronic"])
    if feat.empty:
        return {"cohort": c_name, "donor": f"{c_name}_{sid}", "skipped": "empty"}
    sc = compute_core_ceiling_metrics(snap)
    oc = compute_core_ceiling_metrics(other)
    n_s, n_o = max(float(sc["core_denom"]), 1.0), max(float(oc["core_denom"]), 1.0)
    key = "canon_key" if MODE == "exact" else "cdr3_nt"
    oc_map = other.groupby(key)["count"].sum().to_dict()
    nts = feat[key]
    f_snap = feat["count"].to_numpy(dtype=np.float64) / n_s
    c_snap = feat["count"].to_numpy(dtype=np.int64)
    c_oth = nts.map(oc_map).fillna(0).to_numpy(dtype=np.int64)
    f_oth_floor = np.maximum(c_oth / n_o, 1.5 / n_o)
    f_oth_core = c_oth / n_o
    thresh = 8.0 if mode == "expanding" else 6.0
    is_pos = (c_snap >= 8) & ((f_snap / f_oth_floor) >= thresh)
    is_byst = (f_oth_core >= 2e-4) & ((f_snap / np.maximum(c_oth / n_o, 1e-9)) < 2.0)
    feat["is_positive"] = is_pos
    feat["label"] = np.where(is_pos, 1.0, np.where(is_byst & ~is_pos, 0.0, np.nan))
    mira, dex = _G["sars2"]
    feat["is_sars2_mira"] = feat["cdr3_aa"].isin(mira)
    feat["is_sars2_mira_dextramer"] = feat["cdr3_aa"].isin(mira | dex)
    df = finalize(feat, 1000, ["is_positive", "label", "is_sars2_mira", "is_sars2_mira_dextramer"])
    return {"cohort": c_name, "mode": mode, "donor": f"{c_name}_{sid}", "age": r_snap.get("age"),
            "sex": r_snap.get("sex"), "t_snap": r_snap["t_resolved"], "t_other": r_ref["t_resolved"],
            "n_positives": int(is_pos.sum()), "low_responder": bool(int(is_pos.sum()) < 3),
            "df": df, "meta": meta}


# ----------------------------------------------------------------------------------------------
# Eberhardt HPV+ HNSCC TIL scTCR (6 biopsies, 3 patients)
# ----------------------------------------------------------------------------------------------
def hpv_worker(_: int = 0, exclude_multichain=False) -> list:
    import gzip
    healthy_idx = load_healthy335_index()
    chronic = load_vdjdb_chronic()
    hpv_dir = DATA_DIR / "adc" / "hpv_hnscc_2021"
    manifest = json.loads((hpv_dir / "manifest.json").read_text())
    groups = defaultdict(lambda: {"pd1": [], "tet": []})
    for m in manifest:
        title = m["ena_title"]
        p = hpv_dir / f"{m['repertoire_id'][:16]}.tsv.gz"
        if not p.exists():
            continue
        site = "primary_tumor" if "primary tumor" in title else ("met_lymph_node" if "metastatic lymph node" in title else "other")
        if site == "other":
            continue
        key = (m["subject_id"], site)
        if "PD1+ CD8 TILS VDJ" in title:
            groups[key]["pd1"].append((m["samn"], p))
        elif "HPV " in title and "specific CD8 TILS VDJ" in title:
            groups[key]["tet"].append((m["samn"], p))

    def read_sc(items):
        first, multi = {}, set()
        for samn, path in items:
            frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            if "productive" in frame:
                frame = frame[frame.productive.str.lower().isin(["true", "t", "1"])]
            if "locus" in frame:
                frame = frame[frame.locus.isin(["TRB", ""])]
            frame = frame[frame.v_call.str.startswith("TRBV") | frame.j_call.str.startswith("TRBJ")]
            for rec in frame.itertuples(index=False):
                aa, nt = rec.junction_aa.strip().upper(), rec.junction.strip().upper()
                if not rec.cell_id or len(aa)<6 or re.search(r"[*_X]", aa) or not nt or len(nt)%3 or re.search("[^ACGT]", nt):
                    continue
                cell = (samn, rec.cell_id)
                if cell not in first:
                    first[cell] = dict(cdr3_nt=nt,cdr3_aa=aa,v_gene=rec.v_call,j_gene=rec.j_call,count=1)
                elif first[cell]["cdr3_nt"] != nt:
                    multi.add(cell)
        rows = [row for cell,row in first.items() if not exclude_multichain or cell not in multi]
        return canonicalize_repertoire(pd.DataFrame(rows)), len(multi)

    valid = sorted(k for k, v in groups.items() if v["pd1"] and v["tet"])
    scored = {k: read_sc(groups[k]["pd1"]) for k in valid}
    pd1 = {k: rec[0] for k,rec in scored.items()}
    sorted_cells = {k: read_sc(groups[k]["tet"]) for k in valid}
    tet = {k: rec[0] for k,rec in sorted_cells.items()}
    out = []
    for k in valid:
        subj, site = k
        ref_cal = build_reference_calibration([df for k2, df in pd1.items() if k2[0] != subj], healthy_idx, k_core=250)
        snap = pd1[k]
        feat, meta = extract_ceiling_features(snap, ref_cal, healthy_idx, chronic)
        if feat.empty:
            continue
        tc, tf, _ = freq_maps(tet[k])
        s_tot = max(float(snap["count"].sum()), 1.0)
        ct = feat["cdr3_nt"].map(tc).fillna(0).to_numpy()
        ft = feat["cdr3_nt"].map(tf).fillna(0.0).to_numpy()
        fs = feat["count"].to_numpy() / s_tot
        feat["is_pos"] = (ct >= 2) & (ft >= 2.5 * fs)           # archived (scored-denominator) label
        feat["is_tet_presence2"] = ct >= 2                      # denominator-free tetramer presence
        feat["tet_count"] = ct.astype(np.int64)
        df = finalize(feat, 250, ["is_pos", "is_tet_presence2", "tet_count"])
        out.append({"sample": f"{subj}_{site}", "patient": subj, "total_cells_N": int(s_tot), "multi_trb_scored": scored[k][1],
                    "multi_trb_sort": sorted_cells[k][1], "df": df, "meta": meta})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[audit_r1_extract] CEILING_V_MODE={MODE}", flush=True)

    healthy_idx = load_healthy335_index()
    chronic = load_vdjdb_chronic()
    sars2 = load_sars2_references()
    em_sorted = sorted((BC_DATA / "emerson_2017").glob("*.tsv.gz"))
    em_ref_cal = build_reference_calibration([read_vdj_dc2_canon(p) for p in em_sorted[0::2][:60]], healthy_idx)
    ic_tasks, ic_audit = discover_immunecode_tasks()
    print(f"  ImmuneCODE: {len(ic_tasks)}/{len(ic_audit)} pairs pass the top-500 Jaccard identity screen", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(em_ref_cal, healthy_idx, chronic, sars2)) as ex:
        f_pog = {d: ex.submit(pog_worker, d) for d in POG_DONORS}
        f_dew = {s: ex.submit(dew_worker, s) for s in sorted(_dewitt_paths())}
        f_min = ex.submit(minervina_worker, 0)
        f_hpv = ex.submit(hpv_worker, 0)
        ic_res = list(ex.map(ic_worker, ic_tasks, chunksize=1))
        pog = {d: f.result() for d, f in f_pog.items()}
        dew = {s: f.result() for s, f in f_dew.items()}
        mnv = f_min.result()
        hpv = f_hpv.result()

    ic_ok = [r for r in ic_res if "df" in r]
    ic_skip = [r for r in ic_res if "df" not in r]
    print(f"  ImmuneCODE evaluated: {len(ic_ok)} (low-responder <3 positives: {sum(r['low_responder'] for r in ic_ok)}); skipped {len(ic_skip)}", flush=True)
    payload = {"mode": MODE, "pog": pog, "dew": dew, "minervina": mnv, "immunecode": ic_ok,
               "immunecode_skipped": ic_skip, "immunecode_audit": ic_audit, "hpv": hpv}
    out_p = OUT_DIR / f"features_{MODE}.pkl"
    with open(out_p, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[audit_r1_extract] wrote {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
