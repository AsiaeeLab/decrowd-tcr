#!/usr/bin/env python3
"""Phase 1 Full Multi-Cohort Benchmark (~460 Healthy Lifespan Donors + 7 Longitudinal Cohorts).

Evaluates strictly via repo-relative symlinks (`data/` and `results/`):
  1. Lifespan Bystander Ceiling Atlas (`Rawat c1` 188 + `Karakus` 147 + `Emerson 2017` ~125, ages 1-74y):
     - Monotone growth of singleton-invariant Omega(R) and Apex-25 Share across 6 age brackets (<10y to 60-74y),
       verified both overall and strictly within uniform ImmunoSEQ gDNA (`Emerson 2017`).
  2. Donor-Disjoint Reference & Conformal Resting-Blood Abstention:
     - Splits `Emerson 2017` into two strictly disjoint donor sets (`60` reference calibration vs `~65` held-out conformal null).
     - Tests assay-matched conformal p-values on held-out gDNA (`DeWitt` Day-0 resting vs Day-14 active; `ImmuneCODE`
       late convalescent >=45d vs peak acute <=18d) AND leave-one-family-out UMI-RNA (`Pogorelyy` Day -7 + `Minervina` 2018
       resting vs Day-15 active).
  3. Exact `ALICE` (`OLGA_exact_1.3.0`) & Component Ablation Ladder:
     - Compares `Abundance_Rank`, `M1_Ref_Stratum_Only`, `M2_Pure_Wave_Only`, `ALICE_Basic (OLGA_exact)`,
       `ALICE_Abundance (OLGA_exact)`, `NoCeiling_Ablation` (same features & solver minus `apex_z_sq` / `ceiling_solitary_apex`),
       `CeilingDeconv_Prior (0-param)`, and `CeilingDeconv` on both longitudinal `Pogorelyy` (N=6) and zero-Day-0
       orthogonal `S1` YF pMHC-tetramer (`S1_tet_positive`) & FACS (`S1_DRp_CD38p`).
  4. Zero-Shot Frozen Cross-Pathogen & Cross-Cohort Evaluation across 7 Longitudinal Cohorts:
     - Trained EXCLUSIVELY on Yellow Fever (`Pogorelyy` 6 + `DeWitt` 9) or 0-parameter `CeilingDeconv_Prior`,
       tested FROZEN ZERO-SHOT on FIVE independent SARS-CoV-2 cohorts (`Minervina`, `ISB`, `NIH/NIAID`, `DLS`, `HUniv12Oct`).
     - Stratifies single-snapshot responder recovery & lift (`CeilingDeconv - Abundance_Rank`) by chronological age
       and by endogenous Bystander Ceiling Index `Omega(R)` tertiles, plus isolating the exact gain over `NoCeiling_Ablation`.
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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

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
from gate0_evaluate import (
    P1_RES,
    _healthy_worker,
    analyze_healthy_lifespan_ceiling,
    load_healthy335_index,
    load_vdjdb_chronic,
    read_migec_canon,
    read_dewitt_canon,
    read_covid_canon,
    precision_yield_at_budgets,
    rank_bin_summary,
)

BC_DATA = DATA_DIR / "bystander_ceiling"
OUT_DIR = RESULTS_DIR / "results" / "phase1_full"

NO_CEILING_COLS = [
    "z_core",
    "syn_excess",
    "nbr_excess",
    "log_naive_share",
    "healthy_chronic_hits",
    "noncanonical_outlier",
]


def fit_no_ceiling_ablation(train_dfs: List[pd.DataFrame], l2: float = 5.0) -> Dict[str, object]:
    """Identical competing-risks solver & IPW support as `fit_competing_risks_model`,
    omitting ONLY the Bystander Ceiling terms (`apex_z_sq`, `ceiling_solitary_apex`).
    """
    X_list, y_list, w_list = [], [], []
    rng = np.random.default_rng(20261118)
    for df in train_dfs:
        labeled = df[df["label"].notna()].sort_values("f_core", ascending=False).reset_index(drop=True)
        if len(labeled) < 20 or labeled["label"].sum() < 1:
            continue
        top_part = labeled.iloc[:1500].copy()
        top_part["_ipw"] = 1.0
        rest = labeled.iloc[1500:]
        if len(rest) > 3500:
            idx = rng.choice(len(rest), size=3500, replace=False)
            tail_part = rest.iloc[idx].copy()
            tail_part["_ipw"] = len(rest) / 3500.0
        else:
            tail_part = rest.copy()
            tail_part["_ipw"] = 1.0
        comb = pd.concat([top_part, tail_part], ignore_index=True)
        y = comb["label"].to_numpy(dtype=np.float64)
        X = comb[NO_CEILING_COLS].to_numpy(dtype=np.float64)
        w = comb["_ipw"].to_numpy(dtype=np.float64)
        w = w / w.sum()
        X_list.append(X)
        y_list.append(y)
        w_list.append(w)

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    w = np.concatenate(w_list)
    w = w * (2000.0 / w.sum())
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-5)
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    bounds = [
        (None, None),  # intercept
        (0.0, None),   # z_core
        (0.0, None),   # syn_excess
        (0.0, None),   # nbr_excess
        (None, None),  # log_naive_share
        (None, 0.0),   # healthy_chronic_hits
        (None, 0.0),   # noncanonical_outlier
    ]

    def loss_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xs @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))))
        reg = 0.5 * l2 * float(np.sum(beta[1:] ** 2))
        grad = Xs.T @ (w * (p - y))
        grad[1:] += l2 * beta[1:]
        return nll + reg, grad

    res = minimize(loss_grad, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    return {"beta": res.x, "mu": mu, "sd": sd, "cols": NO_CEILING_COLS}


def predict_no_ceiling(df: pd.DataFrame, model: Dict[str, object]) -> np.ndarray:
    if df.empty:
        return np.array([])
    X = df[NO_CEILING_COLS].to_numpy(dtype=np.float64)
    Xs = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    return np.clip(Xs @ model["beta"], -30.0, 30.0)


def attach_pure_wave_col(df: pd.DataFrame) -> None:
    df["score_m2_pure_wave"] = 1.2 * df["syn_excess"] + 0.75 * df["nbr_excess"]


def attach_precomputed_alice(df: pd.DataFrame, donor: str) -> bool:
    """Join precomputed OLGA_exact_1.3.0 `alice_basic` and `alice_abundance` onto canonical `Pogorelyy` Day-15 clones."""
    p = P1_RES / "e1" / "scores" / f"{donor}.csv.gz"
    if not p.exists():
        return False
    sc = pd.read_csv(p, usecols=["cdr3_nt", "alice_basic", "alice_abundance"])
    ab_map = sc.groupby("cdr3_nt")["alice_basic"].max().to_dict()
    aa_map = sc.groupby("cdr3_nt")["alice_abundance"].max().to_dict()
    df["score_alice_basic"] = [ab_map.get(nt, 0.0) for nt in df["cdr3_nt"]]
    df["score_alice_abundance"] = [aa_map.get(nt, 0.0) for nt in df["cdr3_nt"]]
    return True


def read_vdj_dc2_canon(tsv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(tsv_path, sep="\t").rename(
        columns={"junction": "cdr3_nt", "junction_aa": "cdr3_aa", "v_call": "v_gene", "j_call": "j_gene", "duplicate_count": "count"}
    )
    return canonicalize_repertoire(raw)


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


def load_sars2_references():
    """Independent AA lookup sets. The longitudinal Table S3 is not a reference assay."""
    mira = pd.read_csv(BC_DATA / "Adaptive2020_MIRA.tsv", sep="\t", usecols=["amino_acid"])
    dex = pd.read_csv(DATA_DIR / "minervina_covid_2021" / "cd8_only_dextr_rev_clean.tsv",
                      sep="\t", usecols=["cdr3b", "epitope"])
    annotated = dex["epitope"].fillna("").str.strip().ne("")

    def sequences(column):
        aa = column.dropna().str.strip()
        return set(aa[aa.str.len().ge(8) & ~aa.str.contains("*", regex=False)])

    return sequences(mira.amino_acid), sequences(dex.loc[annotated, "cdr3b"])


def load_sars2_known_epitopes() -> set:
    mira, dex = load_sars2_references()
    return mira | dex


def compute_convergent_burst_stat(feat: pd.DataFrame) -> float:
    """Repertoire-level Acute Convergent Burst Statistic for resting-blood conformal abstention.

    Evaluates null-subtracted synonymous & gated neighbor excess among top-100 abundant non-chronic
    candidate clones (`z_core >= 1.8` & `healthy_chronic_hits == 0`).
    """
    if feat.empty:
        return 0.0
    cand = feat[(feat["z_core"] >= 1.8) & (feat["healthy_chronic_hits"] == 0.0)]
    if cand.empty:
        return 0.0
    top_c = cand.sort_values("z_core", ascending=False).head(100)
    return float((top_c["syn_excess"] + 0.35 * (top_c["syn_nt_raw_clean"] > 0).astype(float) * top_c["nbr_excess"]).sum())


def evaluate_s1_orthogonal(s1_feat: pd.DataFrame) -> pd.DataFrame:
    s1_dir = RESULTS_DIR / "s1_orth"
    summary_file = s1_dir / "s1_orth_summary.json"
    if not summary_file.exists():
        return pd.DataFrame()
    records = json.loads(summary_file.read_text())
    out_rows = []
    f_snap_raw = s1_feat["freq_raw"].to_numpy()
    nts = s1_feat["cdr3_nt"].tolist()

    methods = [
        ("Abundance_Rank", "score_abundance"),
        ("M1_Ref_Stratum_Only", "score_m1_ref"),
        ("M2_Pure_Wave_Only", "score_m2_pure_wave"),
    ]
    if "score_alice_basic" in s1_feat.columns:
        methods.extend([
            ("ALICE_Basic(OLGA_exact)", "score_alice_basic"),
            ("ALICE_Abundance(OLGA_exact)", "score_alice_abundance"),
        ])
    methods.extend([
        ("NoCeiling_Ablation_OutOfSample", "score_no_ceiling_cv"),
        ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
        ("CeilingDeconv_ZeroShot_FromDeWitt", "score_xassay"),
        ("CeilingDeconv_OutOfSample_LOFO", "score_joint_cv"),
    ])

    for rec in records:
        p = Path(rec["path"])
        if not p.exists():
            continue
        alias = rec["sample_alias"]
        orth_df = canonicalize_repertoire(
            pd.read_csv(p, sep="\t").rename(
                columns={"cdr3nt": "cdr3_nt", "cdr3aa": "cdr3_aa", "v": "v_gene", "j": "j_gene", "molecule_count": "count"}
            )
        )
        tot = max(float(orth_df["count"].sum()), 1.0)
        f_map = orth_df.groupby("cdr3_nt")["count"].sum().div(tot).to_dict()
        c_map = orth_df.groupby("cdr3_nt")["count"].sum().to_dict()
        fo = np.array([f_map.get(nt, 0.0) for nt in nts])
        co = np.array([c_map.get(nt, 0) for nt in nts])
        min_c = 1 if "tet" in alias else 3
        is_orth = (co >= min_c) & (fo >= 5.0 * f_snap_raw)
        tmp = s1_feat.copy()
        tmp["is_orth"] = is_orth
        tmp["lbl_orth"] = np.where(is_orth, 1.0, np.where(co == 0, 0.0, np.nan))
        for mname, col in methods:
            r = precision_yield_at_budgets(tmp, col, pos_col="is_orth", label_col="lbl_orth")
            out_rows.append({"assay_truth": alias, "total_positives_in_snapshot": int(is_orth.sum()), "method": mname, **r})
    return pd.DataFrame(out_rows)


# Globals initialized in worker processes for fast parallel ImmuneCODE / Conformal extraction
_G_EM_REF_CAL = None
_G_HEALTHY_IDX = None
_G_CHRONIC_VDJDB = None
_G_SARS2_AA = None


def _init_pool(em_ref_cal: dict, healthy_idx: dict, chronic_vdjdb: set, sars2_aa: tuple[set, set]) -> None:
    global _G_EM_REF_CAL, _G_HEALTHY_IDX, _G_CHRONIC_VDJDB, _G_SARS2_AA
    _G_EM_REF_CAL = em_ref_cal
    _G_HEALTHY_IDX = healthy_idx
    _G_CHRONIC_VDJDB = chronic_vdjdb
    _G_SARS2_AA = sars2_aa


def _conformal_null_worker(tsv_path_str: str) -> float:
    c_df = read_vdj_dc2_canon(Path(tsv_path_str))
    ft, _ = extract_ceiling_features(c_df, _G_EM_REF_CAL, _G_HEALTHY_IDX, _G_CHRONIC_VDJDB)
    return compute_convergent_burst_stat(ft)


def _immunecode_pair_worker(task: tuple) -> Optional[dict]:
    c_name, sid, r_ref_tp, r_snap_tp, mode = task
    snap_canon = read_vdj_dc2_canon(Path(r_snap_tp["tsv_path"]))
    other_canon = read_vdj_dc2_canon(Path(r_ref_tp["tsv_path"]))
    if len(snap_canon) < 300 or len(other_canon) < 300:
        return None

    feat, ceil_meta = extract_ceiling_features(snap_canon, _G_EM_REF_CAL, _G_HEALTHY_IDX, _G_CHRONIC_VDJDB)
    if feat.empty:
        return None
    attach_pure_wave_col(feat)

    # Also extract burst stat on the paired reference/convalescent timepoint for conformal check if >=45d convalescent!
    conv_burst = None
    if mode == "contracting" and r_ref_tp["t_resolved"] is not None and float(r_ref_tp["t_resolved"]) >= 45.0:
        ft_conv, _ = extract_ceiling_features(other_canon, _G_EM_REF_CAL, _G_HEALTHY_IDX, _G_CHRONIC_VDJDB)
        conv_burst = compute_convergent_burst_stat(ft_conv)

    snap_ceil = compute_core_ceiling_metrics(snap_canon)
    other_ceil = compute_core_ceiling_metrics(other_canon)
    n_snap_denom = max(float(snap_ceil["core_denom"]), 1.0)
    n_other_denom = max(float(other_ceil["core_denom"]), 1.0)

    other_c_map = other_canon.groupby("cdr3_nt")["count"].sum().to_dict()
    other_fcore_map = other_canon.groupby("cdr3_nt")["count"].sum().div(n_other_denom).to_dict()

    nts = feat["cdr3_nt"].tolist()
    f_snap = feat["count"].to_numpy(dtype=np.float64) / n_snap_denom
    c_snap = feat["count"].to_numpy(dtype=np.int64)
    c_oth = np.array([other_c_map.get(nt, 0) for nt in nts], dtype=np.int64)
    f_oth_floor = np.maximum(c_oth / n_other_denom, 1.5 / n_other_denom)
    f_oth_core = np.array([other_fcore_map.get(nt, 0.0) for nt in nts], dtype=np.float64)

    thresh = 8.0 if mode == "expanding" else 6.0
    is_pos = (c_snap >= 8) & ((f_snap / f_oth_floor) >= thresh)
    is_byst = (f_oth_core >= 2e-4) & ((f_snap / np.maximum(c_oth / n_other_denom, 1e-9)) < 2.0)

    if int(is_pos.sum()) < 3:
        return None

    feat["is_positive"] = is_pos
    feat["is_uniform_bystander"] = is_byst & (~is_pos)
    feat["is_sars2_mira"] = feat["cdr3_aa"].isin(_G_SARS2_AA[0])
    feat["is_sars2_mira_dextramer"] = feat["cdr3_aa"].isin(_G_SARS2_AA[1])
    feat["label"] = np.where(is_pos, 1.0, np.where(is_byst, 0.0, np.nan))
    return {
        "cohort": c_name,
        "mode": mode,
        "donor": f"{c_name}_{sid}",
        "age": r_snap_tp.get("age"),
        "t_snap": r_snap_tp["t_resolved"],
        "t_other": r_ref_tp["t_resolved"],
        "omega_other": other_ceil["omega_ceiling"],
        "n_positives": int(is_pos.sum()),
        "acute_burst_stat": compute_convergent_burst_stat(feat),
        "conv_burst_stat": conv_burst,
        "df": feat,
        "meta": ceil_meta,
    }


def _top500_nt_jaccard(tsv_a: str, tsv_b: str) -> float:
    da = pd.read_csv(tsv_a, sep="\t", usecols=["junction", "duplicate_count"])
    db = pd.read_csv(tsv_b, sep="\t", usecols=["junction", "duplicate_count"])
    sa = set(da.sort_values("duplicate_count", ascending=False).head(500)["junction"].dropna().astype(str))
    sb = set(db.sort_values("duplicate_count", ascending=False).head(500)["junction"].dropna().astype(str))
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / max(1, len(sa | sb)))


def discover_immunecode_tasks() -> Tuple[List[tuple], pd.DataFrame]:
    cohorts = ["immunecode_isb", "immunecode_nih", "immunecode_dls", "immunecode_huniv"]
    tasks = []
    audit_rows = []
    for c_name in cohorts:
        c_dir = BC_DATA / c_name
        if not c_dir.exists():
            continue
        by_subj = defaultdict(list)
        for mp in sorted(c_dir.glob("*.meta.json")):
            tp_tsv = mp.with_name(mp.name.replace(".meta.json", ".tsv.gz"))
            if not tp_tsv.exists():
                continue
            m = json.loads(mp.read_text())
            if int(m.get("sum_ge2_templates", 0)) < 2500 or int(m.get("n_ge2_rows", 0)) < 400:
                continue
            m["tsv_path"] = str(tp_tsv)
            source = "tp_relative"
            t_num = m.get(source)
            if t_num is None:
                source = "days_from_diagnosis"
                t_num = m.get(source)
            if t_num is None:
                source = "obs_days_since_enrollment"
                t_num = m.get(source)
            smp_id = str(m.get("sample_id", ""))
            if t_num is None and "INCOV" in smp_id:
                source = "visit_name"
                if "-BL-" in smp_id:
                    t_num = 1.0
                elif "-AC-" in smp_id:
                    t_num = 10.0
                elif "-CV-" in smp_id:
                    t_num = 65.0
            m["time_source"] = source if t_num is not None else None
            m["t_resolved"] = float(t_num) if t_num is not None else None
            by_subj[str(m["subject_id"])].append(m)

        for sid, recs in by_subj.items():
            dated = [r for r in recs if r["t_resolved"] is not None]
            if len(dated) < 2:
                continue
            dated.sort(key=lambda r: (r["t_resolved"], r["repertoire_id"]))

            chosen = None
            early_cands = [r for r in dated if r["t_resolved"] <= 8.0]
            if early_cands:
                r_early = early_cands[0]
                peak_cands = [r for r in dated if r["t_resolved"] >= r_early["t_resolved"] + 4.0 and r["t_resolved"] <= 35.0]
                if peak_cands:
                    r_peak = min(peak_cands, key=lambda r: abs(r["t_resolved"] - 14.0))
                    chosen = (c_name, sid, r_early, r_peak, "expanding")

            if chosen is None:
                acute_cands = [r for r in dated if r["t_resolved"] <= 21.0]
                if acute_cands:
                    r_peak = acute_cands[0]
                    conv_cands = [r for r in dated if r["t_resolved"] >= r_peak["t_resolved"] + 14.0]
                    if conv_cands:
                        r_conv = conv_cands[-1]
                        chosen = (c_name, sid, r_conv, r_peak, "contracting")

            if chosen is not None:
                _, _, r_ref, r_snap, mode = chosen
                jac = _top500_nt_jaccard(r_ref["tsv_path"], r_snap["tsv_path"])
                is_autologous = bool(jac >= 0.02)
                audit_rows.append({
                    "cohort": c_name,
                    "subject_id": sid,
                    "mode": mode,
                    "sample_id_ref": str(r_ref.get("sample_id", "")),
                    "sample_id_snap": str(r_snap.get("sample_id", "")),
                    **{f"{k}_{draw}": row.get(k) for draw, row in (("ref", r_ref), ("snap", r_snap))
                       for k in ("t_resolved", "time_source", "days_from_symptom_onset")},
                    "top500_nt_jaccard": round(jac, 5),
                    "is_verified_autologous": is_autologous,
                })
                if is_autologous:
                    tasks.append(chosen)
    return tasks, pd.DataFrame(audit_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    healthy_idx = load_healthy335_index()
    chronic_vdjdb = load_vdjdb_chronic()
    mira, dex = load_sars2_references()
    sars2_aa = (mira, mira | dex)
    print(f"Loaded Healthy335 ({len(healthy_idx):,}), VDJdb chronic ({len(chronic_vdjdb):,}), SARS2 MIRA ({len(mira):,}), MIRA+dextramer ({len(sars2_aa[1]):,})", flush=True)

    # 1. Build Lifespan Bystander Ceiling Atlas across 4 Independent Healthy Studies (Rawat + Karakus + Mitchell + Emerson)
    print("\n[1/5] Building 4-Study Lifespan Bystander Ceiling Atlas & Multi-Year Longitudinal Stability...", flush=True)
    rk_df = analyze_healthy_lifespan_ceiling(args.workers)
    stage_b_manifest = json.loads((DATA_DIR / "adc" / "stage_b" / "manifest.json").read_text())
    mit_items = [it for it in stage_b_manifest if it["cohort"] == "mitchell" and it["arm"] == "control_unrelated"]
    kl_items = [it for it in stage_b_manifest if it["cohort"] == "karakus" and it["arm"] == "control_unrelated_longitudinal"]
    em_metas = sorted(str(p) for p in (BC_DATA / "emerson_2017").glob("*.meta.json"))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        mit_rows = [r for r in ex.map(_healthy_worker, mit_items, chunksize=8) if r is not None]
        kl_rows = [r for r in ex.map(_healthy_worker, kl_items, chunksize=8) if r is not None]
        em_rows = [r for r in ex.map(_emerson_worker, em_metas, chunksize=8) if r is not None]
    mit_df = pd.DataFrame(mit_rows).dropna(subset=["age"]).reset_index(drop=True)
    em_df = pd.DataFrame(em_rows).dropna(subset=["age"]).reset_index(drop=True)

    # Multi-year within-donor stability of Omega(R) across 16 healthy subjects (61 serial blood draws)
    kl_df = pd.DataFrame(kl_rows).dropna(subset=["age"]).sort_values(["subject_id", "age"]).reset_index(drop=True)
    kl_df.to_csv(OUT_DIR / "healthy_longitudinal_serial_draws.csv", index=False)
    kl_first = kl_df.groupby("subject_id").first()
    kl_last = kl_df.groupby("subject_id").last()
    kl_stab = pd.DataFrame({
        "subject_id": kl_first.index,
        "age_first": kl_first["age"].values,
        "age_last": kl_last["age"].values,
        "delta_years": (kl_last["age"] - kl_first["age"]).values,
        "omega_first": kl_first["omega_ceiling"].values,
        "omega_last": kl_last["omega_ceiling"].values,
    })
    kl_stab.to_csv(OUT_DIR / "healthy_longitudinal_ceiling_stability.csv", index=False)
    rho_stab, p_stab = spearmanr(kl_stab["omega_first"], kl_stab["omega_last"])

    lifespan_df = pd.concat(
        [
            rk_df[["cohort", "subject_id", "age", "sex", "n_nonsing", "omega_ceiling", "apex25_share"]],
            mit_df[["cohort", "subject_id", "age", "sex", "n_nonsing", "omega_ceiling", "apex25_share"]],
            em_df[["cohort", "subject_id", "age", "sex", "n_nonsing", "omega_ceiling", "apex25_share"]],
        ],
        ignore_index=True,
    )
    lifespan_df.to_csv(OUT_DIR / "lifespan_bystander_atlas.csv", index=False)
    rho_all, p_all = spearmanr(lifespan_df["age"], lifespan_df["omega_ceiling"])
    rho_em, p_em = spearmanr(em_df["age"], em_df["omega_ceiling"])
    age_brackets = pd.cut(
        lifespan_df["age"],
        bins=[0, 10, 20, 30, 45, 60, 100],
        labels=["<10y", "10-19y", "20-29y", "30-44y", "45-59y", "60-74y"],
    )
    life_summary = lifespan_df.groupby(age_brackets, observed=False).agg(
        n_donors=("omega_ceiling", "count"),
        median_omega=("omega_ceiling", "median"),
        mean_omega=("omega_ceiling", "mean"),
        median_apex25_pct=("apex25_share", lambda x: round(float(np.median(x) * 100.0), 2)),
    ).reset_index()
    life_summary.to_csv(OUT_DIR / "lifespan_age_brackets.csv", index=False)
    print(f"  Total Unrelated Healthy Lifespan Donors N={len(lifespan_df)} (4 cohorts) | Spearman(age, Omega)={rho_all:.3f} (p={p_all:.2e}) | Emerson-only (N={len(em_df)}) r={rho_em:.3f} (p={p_em:.2e})")
    print(f"  Multi-Year Within-Donor Ceiling Stability (N={len(kl_stab)} healthy subjects, {len(kl_df)} draws, median {kl_stab['delta_years'].median():.2f}y): Spearman r={rho_stab:.3f} (p={p_stab:.2e})")
    print(life_summary.to_string(index=False), flush=True)

    # Strictly Donor-Disjoint Split of Emerson healthy repertoires:
    # Even indices (up to 60) -> Reference Calibration; remaining strictly disjoint donors -> Held-Out Conformal Null!
    em_sorted = sorted((BC_DATA / "emerson_2017").glob("*.tsv.gz"))
    em_ref_paths = em_sorted[0::2][:60]
    em_ref_set = set(em_ref_paths)
    em_null_paths = [str(p) for p in em_sorted if p not in em_ref_set]
    em_ref_canons = [read_vdj_dc2_canon(p) for p in em_ref_paths]
    emerson_ref_cal = build_reference_calibration(em_ref_canons, healthy_idx)

    # 2. Load Yellow Fever Anchor Cohorts (Pogorelyy N=6, DeWitt N=9), Join OLGA-Exact ALICE, & Fit Models + Ablations
    print("\n[2/5] Loading Yellow Fever Anchor Cohorts, Joining OLGA-Exact ALICE, & Fitting Frozen + No-Ceiling Ablation Models...", flush=True)
    inv_rows = list(csv.DictReader((P1_RES / "e2" / "cohort" / "inventory.tsv").open(), delimiter="\t"))
    pog_donors = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
    pog_tables = {r["sample_alias"]: read_migec_canon(r["run_accession"]) for r in inv_rows}

    pog_fam_ref_cal = {}
    for fam in ("P", "Q", "S"):
        pog_fam_ref_cal[fam] = build_reference_calibration(
            [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors if d2[0] != fam for tp in ("pre0", "0") for rp in (1, 2)],
            healthy_idx,
        )
    pog_dfs, pog_meta = {}, {}
    for d in pog_donors:
        fam = d[0]
        feat, meta = extract_ceiling_features(pog_tables[f"{d}_15_rep1"], pog_fam_ref_cal[fam], healthy_idx, chronic_vdjdb)
        attach_pure_wave_col(feat)
        attach_precomputed_alice(feat, d)
        lbl_nt = pd.read_csv(P1_RES / "e3_innovation" / "migec_labels" / d / "RR_nt_labels.csv.gz")
        pos_nt = set(lbl_nt.loc[lbl_nt["strict_positive"], "clonotype_key"])
        neg_nt = set(lbl_nt.loc[lbl_nt["posterior_no_expansion"] >= 0.95, "clonotype_key"])
        feat["is_positive"] = feat["cdr3_nt"].isin(pos_nt)
        feat["label"] = np.where(feat["is_positive"], 1.0, np.where(feat["cdr3_nt"].isin(neg_nt), 0.0, np.nan))
        feat["donor"] = d
        feat["family"] = fam
        pog_dfs[d] = feat
        pog_meta[d] = meta

    dw_dir = DATA_DIR / "adc" / "dewitt_2015"
    dw_by_subj = defaultdict(dict)
    for fp in sorted(dw_dir.glob("Subject*.tsv.gz")):
        m = re.match(r"(Subject\d+)_day(\d+)_(.+)_[0-9a-f]{12}\.tsv\.gz", fp.name)
        if m:
            subj, desc = m.group(1), m.group(3)
            if "PBMC_Day_0" in desc: dw_by_subj[subj]["pbmc_0"] = fp
            elif "PBMC_Day_14" in desc: dw_by_subj[subj]["pbmc_14"] = fp
            elif "MemoryTCells_Day_0" in desc: dw_by_subj[subj]["mem_0"] = fp
            elif "ActivatedEffectorTCells_Day_14" in desc: dw_by_subj[subj]["act_14"] = fp
    dw_subjects = sorted([s for s, d in dw_by_subj.items() if len(d) == 4])
    dw_tables = {s: {k: read_dewitt_canon(p) for k, p in dw_by_subj[s].items()} for s in dw_subjects}

    dew_dfs, dew_meta, dew_ref_cal = {}, {}, {}
    for s in dw_subjects:
        ref_cal = build_reference_calibration([dw_tables[s2]["pbmc_0"] for s2 in dw_subjects if s2 != s], healthy_idx)
        dew_ref_cal[s] = ref_cal
        feat, meta = extract_ceiling_features(dw_tables[s]["pbmc_14"], ref_cal, healthy_idx, chronic_vdjdb)
        attach_pure_wave_col(feat)
        pbmc0, mem0, act14 = dw_tables[s]["pbmc_0"], dw_tables[s]["mem_0"], dw_tables[s]["act_14"]
        act_f = act14.groupby("cdr3_nt")["count"].sum().div(max(float(act14["count"].sum()), 1.0)).to_dict()
        act_c = act14.groupby("cdr3_nt")["count"].sum().to_dict()
        p0_f = pbmc0.groupby("cdr3_nt")["count"].sum().div(max(float(pbmc0["count"].sum()), 1.0)).to_dict()
        m0_f = mem0.groupby("cdr3_nt")["count"].sum().div(max(float(mem0["count"].sum()), 1.0)).to_dict()
        nts = feat["cdr3_nt"].tolist()
        fa = np.array([act_f.get(nt, 0.0) for nt in nts])
        ca = np.array([act_c.get(nt, 0) for nt in nts])
        fm0 = np.array([m0_f.get(nt, 0.0) for nt in nts])
        fp0 = np.array([p0_f.get(nt, 0.0) for nt in nts])
        orth_pos = (ca >= 3) & (fa >= 5e-5) & (fa >= 8.0 * np.maximum(fm0, fp0))
        orth_neg = ((fm0 > 0) | (fp0 > 0)) & (~orth_pos)
        feat["is_positive"] = orth_pos
        feat["label"] = np.where(orth_pos, 1.0, np.where(orth_neg, 0.0, np.nan))
        feat["donor"] = s
        feat["family"] = s
        dew_dfs[s] = feat
        dew_meta[s] = meta

    m_dew_only = fit_competing_risks_model(list(dew_dfs.values()))
    m_yf_frozen = fit_competing_risks_model(list(pog_dfs.values()) + list(dew_dfs.values()))
    m_yf_no_ceiling = fit_no_ceiling_ablation(list(pog_dfs.values()) + list(dew_dfs.values()))

    for d in pog_donors:
        fam = pog_dfs[d]["family"].iloc[0]
        tr_sub = [df2 for d2, df2 in pog_dfs.items() if df2["family"].iloc[0] != fam] + list(dew_dfs.values())
        m_lofo = fit_competing_risks_model(tr_sub)
        m_nc_lofo = fit_no_ceiling_ablation(tr_sub)
        pog_dfs[d]["score_xassay"], _ = predict_ceiling_deconv(pog_dfs[d], m_dew_only, pog_meta[d])
        pog_dfs[d]["score_joint_cv"], _ = predict_ceiling_deconv(pog_dfs[d], m_lofo, pog_meta[d])
        pog_dfs[d]["score_no_ceiling_cv"] = predict_no_ceiling(pog_dfs[d], m_nc_lofo)

    for s in dw_subjects:
        tr_sub = list(pog_dfs.values()) + [df2 for s2, df2 in dew_dfs.items() if s2 != s]
        m_lodo = fit_competing_risks_model(tr_sub)
        m_nc_lodo = fit_no_ceiling_ablation(tr_sub)
        dew_dfs[s]["score_joint_cv"], _ = predict_ceiling_deconv(dew_dfs[s], m_lodo, dew_meta[s])
        dew_dfs[s]["score_no_ceiling_cv"] = predict_no_ceiling(dew_dfs[s], m_nc_lodo)

    # Save dedicated Pogorelyy ALICE (OLGA_exact) + Component Ablation Table!
    pog_ablation_rows = []
    for d in pog_donors:
        df = pog_dfs[d]
        for mname, col in [
            ("Abundance_Rank", "score_abundance"),
            ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"),
            ("ALICE_Basic(OLGA_exact)", "score_alice_basic"),
            ("ALICE_Abundance(OLGA_exact)", "score_alice_abundance"),
            ("NoCeiling_Ablation_OutOfSample", "score_no_ceiling_cv"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
            ("CeilingDeconv_ZeroShot_FromDeWitt", "score_xassay"),
            ("CeilingDeconv_YF_OutOfSample", "score_joint_cv"),
        ]:
            if col in df.columns:
                r = precision_yield_at_budgets(df, col)
                pog_ablation_rows.append({"donor": d, "method": mname, **r})
    pog_ab_df = pd.DataFrame(pog_ablation_rows)
    pog_ab_df.to_csv(OUT_DIR / "pogorelyy_alice_and_ablation_comparison.csv", index=False)
    print("\n  --- Pogorelyy (N=6) Head-to-Head vs OLGA-Exact ALICE & Component Ablations ---")
    print((pog_ab_df.groupby("method", sort=False)[["yield@25", "yield@50", "yield@100", "yield@200"]].mean() * 100.0).round(2).to_string(), flush=True)

    print("\n[3/5] Evaluating Pogorelyy S1 Orthogonal YF Tetramer & HLA-DR+CD38+ FACS Ground Truth (Zero Day-0, Incl. ALICE)...", flush=True)
    s1_orth_df = evaluate_s1_orthogonal(pog_dfs["S1"])
    if not s1_orth_df.empty:
        s1_orth_df.to_csv(OUT_DIR / "pogorelyy_s1_tetramer_facs_validation.csv", index=False)
        for tname, sub in s1_orth_df.groupby("assay_truth", sort=False):
            print(f"  --- S1 Orthogonal Truth: {tname} (Positives={sub['total_positives_in_snapshot'].iloc[0]}) ---")
            print((sub.set_index("method")[["yield@25", "yield@50", "yield@100", "yield@200"]] * 100.0).round(2).to_string())

    print("\n[4/5] Parallel Extraction & Zero-Shot Frozen YF Evaluation on 5 Verified Autologous SARS-CoV-2 Cohorts...", flush=True)
    ic_tasks, ic_audit_df = discover_immunecode_tasks()
    ic_audit_df.to_csv(OUT_DIR / "immunecode_autologous_identity_audit.csv", index=False)
    n_mismatched = int((~ic_audit_df["is_verified_autologous"]).sum())
    print(f"  ImmuneCODE Autologous Identity Audit: {len(ic_tasks)}/{len(ic_audit_df)} pairs verified autologous (rejected {n_mismatched} cross-human subject_id collisions with Jaccard < 0.02)", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_pool,
        initargs=(emerson_ref_cal, healthy_idx, chronic_vdjdb, sars2_aa),
    ) as ex:
        resting_gdna_null = list(ex.map(_conformal_null_worker, em_null_paths, chunksize=4))
        ic_results = [r for r in ex.map(_immunecode_pair_worker, ic_tasks, chunksize=2) if r is not None]

    resting_gdna_arr = np.sort(np.array(resting_gdna_null, dtype=np.float64))
    exp_evals = [r for r in ic_results if r["mode"] == "expanding"]
    con_evals = [r for r in ic_results if r["mode"] == "contracting"]
    print(f"  Held-out Donor-Disjoint Emerson gDNA Null (N={len(resting_gdna_arr)}): median={np.median(resting_gdna_arr):.2f}, p90={np.quantile(resting_gdna_arr, 0.90):.2f}, p95={np.quantile(resting_gdna_arr, 0.95):.2f}", flush=True)
    print(f"  Extracted {len(exp_evals)} Expanding longitudinal donors and {len(con_evals)} Contracting longitudinal donors across ImmuneCODE!", flush=True)

    # Also load Minervina COVID-19 (2 donors)
    pog_all_pre_cal = build_reference_calibration(
        [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors for tp in ("pre0", "0") for rp in (1, 2)],
        healthy_idx,
    )
    cov_pbmc = DATA_DIR / "minervina_covid_2021" / "beta" / "PBMC"
    min_evals = []
    for d, approx_age in [("M", 34.0), ("W", 31.0)]:
        d15_1 = read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz")
        d15_2 = read_covid_canon(cov_pbmc / f"{d}_15_F2_beta.txt.gz")
        pre19 = read_covid_canon(cov_pbmc / f"{d}_F1_2019_beta.txt.gz")
        pre18 = read_covid_canon(cov_pbmc / f"{d}_F1_2018_beta.txt.gz")
        feat, meta = extract_ceiling_features(d15_1, pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        attach_pure_wave_col(feat)
        r2_t, p19_t, p18_t = float(d15_2["count"].sum()), float(pre19["count"].sum()), float(pre18["count"].sum())
        fr2 = d15_2.groupby("cdr3_nt")["count"].sum().div(r2_t).to_dict()
        cr2 = d15_2.groupby("cdr3_nt")["count"].sum().to_dict()
        f19 = pre19.groupby("cdr3_nt")["count"].sum().div(p19_t).to_dict()
        f18 = pre18.groupby("cdr3_nt")["count"].sum().div(p18_t).to_dict()
        p19_c = compute_core_ceiling_metrics(pre19)
        fc19 = pre19.groupby("cdr3_nt")["count"].sum().div(max(p19_c["core_denom"], 1.0)).to_dict()
        nts = feat["cdr3_nt"].tolist()
        fr2_a = np.array([fr2.get(nt, 0.0) for nt in nts])
        cr2_a = np.array([cr2.get(nt, 0) for nt in nts])
        fp_a = np.maximum([f18.get(nt, 0.0) for nt in nts], [f19.get(nt, 0.0) for nt in nts])
        fc_a = np.array([fc19.get(nt, 0.0) for nt in nts])
        is_pos = (cr2_a >= 8) & ((fr2_a / np.maximum(fp_a, 0.5 / p19_t)) >= 16.0)
        is_byst = (fc_a >= 2e-4) & (~is_pos)
        feat["is_positive"] = is_pos
        feat["is_uniform_bystander"] = is_byst
        feat["is_sars2_mira"] = feat["cdr3_aa"].isin(sars2_aa[0])
        feat["is_sars2_mira_dextramer"] = feat["cdr3_aa"].isin(sars2_aa[1])
        feat["label"] = np.where(is_pos, 1.0, np.where(is_byst, 0.0, np.nan))
        min_evals.append({
            "cohort": "minervina_covid",
            "mode": "expanding",
            "donor": f"COVID_{d}",
            "age": approx_age,
            "t_snap": 15.0,
            "t_other": 0.0,
            "omega_other": p19_c["omega_ceiling"],
            "n_positives": int(is_pos.sum()),
            "acute_burst_stat": compute_convergent_burst_stat(feat),
            "conv_burst_stat": None,
            "df": feat,
            "meta": meta,
        })

    all_covid_evals = min_evals + exp_evals + con_evals
    per_donor_rows = []
    ic_rank_dfs_exp = {}
    ic_rank_dfs_con = {}

    for d in pog_donors:
        df = pog_dfs[d]
        for mname, col in [
            ("Abundance_Rank", "score_abundance"),
            ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"),
            ("NoCeiling_Ablation", "score_no_ceiling_cv"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
            ("CeilingDeconv_Main", "score_joint_cv"),
        ]:
            r = precision_yield_at_budgets(df, col)
            per_donor_rows.append({
                "cohort": "pogorelyy_yf", "mode": "expanding_rep2", "donor": d,
                "age": 21.5, "omega_ceiling": pog_meta[d]["omega_ceiling"], "apex25_share": pog_meta[d]["apex25_share"],
                "n_positives": int(df["is_positive"].sum()), "method": mname, **r,
            })

    for s in dw_subjects:
        df = dew_dfs[s]
        for mname, col in [
            ("Abundance_Rank", "score_abundance"),
            ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"),
            ("NoCeiling_Ablation", "score_no_ceiling_cv"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
            ("CeilingDeconv_Main", "score_joint_cv"),
        ]:
            r = precision_yield_at_budgets(df, col)
            per_donor_rows.append({
                "cohort": "dewitt_yf", "mode": "expanding_orth_facs", "donor": s,
                "age": np.nan, "omega_ceiling": dew_meta[s]["omega_ceiling"], "apex25_share": dew_meta[s]["apex25_share"],
                "n_positives": int(df["is_positive"].sum()), "method": mname, **r,
            })

    for ev in all_covid_evals:
        df = ev["df"]
        df["score_yf_frozen"], _ = predict_ceiling_deconv(df, m_yf_frozen, ev["meta"])
        df["score_yf_no_ceiling"] = predict_no_ceiling(df, m_yf_no_ceiling)
        if ev["mode"] == "expanding" and ev["cohort"] != "minervina_covid":
            ic_rank_dfs_exp[ev["donor"]] = df
        elif ev["mode"] == "contracting":
            ic_rank_dfs_con[ev["donor"]] = df
        for mname, col in [
            ("Abundance_Rank", "score_abundance"),
            ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"),
            ("NoCeiling_Ablation", "score_yf_no_ceiling"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"),
            ("CeilingDeconv_Main", "score_yf_frozen"),
        ]:
            r = precision_yield_at_budgets(df, col)
            top50 = df.sort_values([col, "f_core", "canon_key"], ascending=[False, False, True]).head(50)
            per_donor_rows.append({
                "cohort": ev["cohort"], "mode": ev["mode"], "donor": ev["donor"],
                "age": ev["age"], "omega_ceiling": ev["meta"]["omega_ceiling"], "apex25_share": ev["meta"]["apex25_share"],
                "n_positives": ev["n_positives"], "method": mname, "mira_hit_rate@50": float(top50["is_sars2_mira"].mean()),
                "mira_dextramer_hit_rate@50": float(top50["is_sars2_mira_dextramer"].mean()), **r,
            })

    full_df = pd.DataFrame(per_donor_rows)
    full_df.to_csv(OUT_DIR / "phase1_all_cohorts_per_donor.csv", index=False)

    n_total_eval_donors = full_df["donor"].nunique()
    print(f"\n================ GRAND MULTI-COHORT BENCHMARK (Total Longitudinal Evaluation Donors N = {n_total_eval_donors}) ================")
    for (coh, md), sub in full_df.groupby(["cohort", "mode"], sort=False):
        nd = sub["donor"].nunique()
        print(f"\n--- {coh} [{md}] (N = {nd} donors) ---")
        cols_show = ["yield@25", "yield@50", "yield@100", "yield@200"]
        if "mira_hit_rate@50" in sub.columns and sub["mira_hit_rate@50"].notna().any():
            cols_show.append("mira_hit_rate@50")
        print((sub.groupby("method", sort=False)[cols_show].mean() * 100.0).round(2).to_string())

    if ic_rank_dfs_exp:
        rb_ic_exp = rank_bin_summary(ic_rank_dfs_exp, "is_positive", "is_uniform_bystander", f"ImmuneCODE_Expanding(N={len(ic_rank_dfs_exp)})")
        rb_ic_exp.to_csv(OUT_DIR / "immunecode_expanding_inverted_u.csv", index=False)
        print(f"\n=== Empirical Non-Monotone Rank Law on Newly Ingested ImmuneCODE Expanding Donors (N={len(ic_rank_dfs_exp)}) ===")
        print(rb_ic_exp.to_string(index=False))
    if ic_rank_dfs_con:
        rb_ic_con = rank_bin_summary(ic_rank_dfs_con, "is_positive", "is_uniform_bystander", f"ImmuneCODE_Contracting(N={len(ic_rank_dfs_con)})")
        rb_ic_con.to_csv(OUT_DIR / "immunecode_contracting_inverted_u.csv", index=False)
        print(f"\n=== Empirical Non-Monotone Rank Law on Newly Ingested ImmuneCODE Contracting Donors (N={len(ic_rank_dfs_con)}) ===")
        print(rb_ic_con.to_string(index=False))

    # 5. Stratify Lift by Chronological Age & Endogenous Bystander Ceiling Omega(R), Including Gain Over NoCeiling_Ablation!
    print("\n[5/5] Stratifying Single-Snapshot Lift by Age & Endogenous Ceiling Omega(R) + Conformal Resting Abstention...", flush=True)
    ab_sub = full_df[full_df["method"] == "Abundance_Rank"].set_index("donor")
    nc_sub = full_df[full_df["method"] == "NoCeiling_Ablation"].set_index("donor")
    pr_sub = full_df[full_df["method"] == "CeilingDeconv_Prior(0-param)"].set_index("donor")
    cd_sub = full_df[full_df["method"] == "CeilingDeconv_Main"].set_index("donor")

    common_d = ab_sub.index.intersection(cd_sub.index)
    lift_df = pd.DataFrame({
        "donor": common_d,
        "cohort": ab_sub.loc[common_d, "cohort"].values,
        "mode": ab_sub.loc[common_d, "mode"].values,
        "age": ab_sub.loc[common_d, "age"].values,
        "omega_ceiling": ab_sub.loc[common_d, "omega_ceiling"].values,
        "abund_y25": ab_sub.loc[common_d, "yield@25"].values * 100.0,
        "noceil_y25": nc_sub.loc[common_d, "yield@25"].values * 100.0,
        "prior_y25": pr_sub.loc[common_d, "yield@25"].values * 100.0,
        "frozen_y25": cd_sub.loc[common_d, "yield@25"].values * 100.0,
        "abund_y50": ab_sub.loc[common_d, "yield@50"].values * 100.0,
        "noceil_y50": nc_sub.loc[common_d, "yield@50"].values * 100.0,
        "prior_y50": pr_sub.loc[common_d, "yield@50"].values * 100.0,
        "frozen_y50": cd_sub.loc[common_d, "yield@50"].values * 100.0,
    })
    lift_df["lift_frozen_y25_pp"] = lift_df["frozen_y25"] - lift_df["abund_y25"]
    lift_df["lift_frozen_y50_pp"] = lift_df["frozen_y50"] - lift_df["abund_y50"]
    lift_df["lift_prior_y25_pp"] = lift_df["prior_y25"] - lift_df["abund_y25"]
    lift_df["ceiling_specific_gain_y25_pp"] = lift_df["frozen_y25"] - lift_df["noceil_y25"]
    lift_df["fold_gain_y25"] = (lift_df["frozen_y25"] + 1.0) / (lift_df["abund_y25"] + 1.0)
    lift_df.to_csv(OUT_DIR / "donor_level_lifts_and_strata.csv", index=False)

    _, p_w25 = wilcoxon(lift_df["frozen_y25"], lift_df["abund_y25"], alternative="greater")
    _, p_w50 = wilcoxon(lift_df["frozen_y50"], lift_df["abund_y50"], alternative="greater")
    _, p_ceil_ab25 = wilcoxon(lift_df["frozen_y25"], lift_df["noceil_y25"], alternative="greater")
    print(f"  Overall Paired Wilcoxon (N={len(lift_df)} donors): Yield@25 Abund={lift_df['abund_y25'].mean():.2f}% -> NoCeil={lift_df['noceil_y25'].mean():.2f}% -> CeilingDeconv={lift_df['frozen_y25'].mean():.2f}% (vs Abund p={p_w25:.2e}; vs NoCeil p={p_ceil_ab25:.2e})")
    print(f"  Overall Yield@50: Abund={lift_df['abund_y50'].mean():.2f}% -> NoCeil={lift_df['noceil_y50'].mean():.2f}% -> CeilingDeconv={lift_df['frozen_y50'].mean():.2f}% (vs Abund p={p_w50:.2e})")

    # Also test External Zero-Shot COVID-Only Paired Wilcoxon (100% held-out from YF training!)
    covid_only = lift_df[~lift_df["cohort"].isin(["pogorelyy_yf", "dewitt_yf"])]
    _, p_cov_w25 = wilcoxon(covid_only["frozen_y25"], covid_only["abund_y25"], alternative="greater")
    _, p_cov_w50 = wilcoxon(covid_only["frozen_y50"], covid_only["abund_y50"], alternative="greater")
    print(f"  External Zero-Shot COVID-19 Only (N={len(covid_only)} donors across 5 cohorts): Yield@25 {covid_only['abund_y25'].mean():.2f}% -> {covid_only['frozen_y25'].mean():.2f}% (p={p_cov_w25:.2e}); Yield@50 {covid_only['abund_y50'].mean():.2f}% -> {covid_only['frozen_y50'].mean():.2f}% (p={p_cov_w50:.2e})")

    lift_df["omega_tertile"] = pd.qcut(lift_df["omega_ceiling"], q=3, labels=["T1_Low_Ceiling(Young-like)", "T2_Mid_Ceiling", "T3_High_Ceiling(Inflated)"])
    omega_strat = lift_df.groupby("omega_tertile", observed=False)[
        ["abund_y25", "noceil_y25", "prior_y25", "frozen_y25", "lift_frozen_y25_pp", "ceiling_specific_gain_y25_pp", "fold_gain_y25"]
    ].agg(["count", "mean"]).round(2)
    omega_strat.to_csv(OUT_DIR / "lift_by_omega_tertile.csv")
    print("\n  --- Performance by Endogenous Bystander Ceiling Omega(R) Tertile ---")
    print(omega_strat.to_string())

    aged_sub = lift_df.dropna(subset=["age"]).copy()
    if len(aged_sub) >= 15:
        aged_sub["age_group"] = pd.cut(aged_sub["age"], bins=[0, 35, 60, 100], labels=["20-35y", "36-60y", "61-89y"])
        age_strat = aged_sub.groupby("age_group", observed=False)[
            ["omega_ceiling", "abund_y25", "noceil_y25", "prior_y25", "frozen_y25", "lift_frozen_y25_pp", "ceiling_specific_gain_y25_pp", "fold_gain_y25"]
        ].mean().round(2)
        age_counts = aged_sub.groupby("age_group", observed=False)["donor"].count()
        age_strat.insert(0, "n_donors", age_counts)
        age_strat.to_csv(OUT_DIR / "lift_by_age_group.csv")
        print("\n  --- Performance by Chronological Age Group ---")
        print(age_strat.to_string())

    # Assay-Matched Donor-Disjoint Conformal Resting-Blood Abstention Check!
    conf_rows = []
    # Track 1: gDNA Conformal Check (calibrated strictly on held-out donor-disjoint Emerson healthy gDNA N=len(resting_gdna_arr))
    for s in dw_subjects:
        ft_d0, _ = extract_ceiling_features(dw_tables[s]["pbmc_0"], dew_ref_cal[s], healthy_idx, chronic_vdjdb)
        b_d0 = compute_convergent_burst_stat(ft_d0)
        b_d14 = compute_convergent_burst_stat(dew_dfs[s])
        p_d0 = float((1 + np.sum(resting_gdna_arr >= b_d0)) / (len(resting_gdna_arr) + 1))
        p_d14 = float((1 + np.sum(resting_gdna_arr >= b_d14)) / (len(resting_gdna_arr) + 1))
        conf_rows.append({"assay": "gDNA_ImmunoSEQ", "cohort": "dewitt_yf", "donor": s, "state": "Resting_Unstimulated", "burst_stat": round(b_d0, 2), "conformal_p": round(p_d0, 4)})
        conf_rows.append({"assay": "gDNA_ImmunoSEQ", "cohort": "dewitt_yf", "donor": s, "state": "Active_Acute_Peak", "burst_stat": round(b_d14, 2), "conformal_p": round(p_d14, 4)})

    # Track 2: UMI-RNA LOFO Conformal Check (reusing cached 3-family reference calibrations)
    rna_rest_feats = {}
    for d in pog_donors:
        fam = d[0]
        for tp in ("pre0", "0"):
            for rp in (1, 2):
                ft_r, _ = extract_ceiling_features(pog_tables[f"{d}_{tp}_rep{rp}"], pog_fam_ref_cal[fam], healthy_idx, chronic_vdjdb)
                rna_rest_feats[(d, tp, rp)] = compute_convergent_burst_stat(ft_r)

    for d in pog_donors:
        fam = d[0]
        null_lofo = np.sort(np.array([v for (d2, _, _), v in rna_rest_feats.items() if d2[0] != fam], dtype=np.float64))
        b_rest = rna_rest_feats[(d, "pre0", 1)]
        b_act = compute_convergent_burst_stat(pog_dfs[d])
        p_rest = float((1 + np.sum(null_lofo >= b_rest)) / (len(null_lofo) + 1))
        p_act = float((1 + np.sum(null_lofo >= b_act)) / (len(null_lofo) + 1))
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "pogorelyy_yf", "donor": d, "state": "Resting_Unstimulated", "burst_stat": round(b_rest, 2), "conformal_p": round(p_rest, 4)})
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "pogorelyy_yf", "donor": d, "state": "Active_Acute_Peak", "burst_stat": round(b_act, 2), "conformal_p": round(p_act, 4)})

    all_pog_rest_null = np.sort(np.array(list(rna_rest_feats.values()), dtype=np.float64))
    for ev in min_evals:
        d_raw = ev["donor"].split("_")[1]
        ft_r, _ = extract_ceiling_features(read_covid_canon(cov_pbmc / f"{d_raw}_F1_2018_beta.txt.gz"), pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        b_rest = compute_convergent_burst_stat(ft_r)
        b_act = ev["acute_burst_stat"]
        p_rest = float((1 + np.sum(all_pog_rest_null >= b_rest)) / (len(all_pog_rest_null) + 1))
        p_act = float((1 + np.sum(all_pog_rest_null >= b_act)) / (len(all_pog_rest_null) + 1))
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "minervina_covid", "donor": ev["donor"], "state": "Resting_Unstimulated", "burst_stat": round(b_rest, 2), "conformal_p": round(p_rest, 4)})
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "minervina_covid", "donor": ev["donor"], "state": "Active_Acute_Peak", "burst_stat": round(b_act, 2), "conformal_p": round(p_act, 4)})

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(OUT_DIR / "conformal_resting_abstention_per_sample.csv", index=False)
    conf_summary = conf_df.groupby(["assay", "state"], sort=False).agg(
        n_samples=("burst_stat", "count"),
        median_burst=("burst_stat", "median"),
        mean_burst=("burst_stat", "mean"),
        median_conformal_p=("conformal_p", "median"),
        frac_flagged_p_le_0_10=("conformal_p", lambda x: round(float(np.mean(x <= 0.10)), 3)),
    ).reset_index()
    conf_summary.to_csv(OUT_DIR / "conformal_resting_abstention_summary.csv", index=False)
    print("\n  --- Donor-Disjoint Assay-Matched Conformal Resting-Blood Abstention ---")
    print(conf_summary.to_string(index=False))

    summary_payload = {
        "n_healthy_lifespan_atlas": int(len(lifespan_df)),
        "spearman_age_omega_all": float(rho_all),
        "spearman_age_omega_p": float(p_all),
        "spearman_age_omega_emerson_only": float(rho_em),
        "spearman_age_omega_emerson_p": float(p_em),
        "multiyear_ceiling_stability_n_subjects": int(len(kl_stab)),
        "multiyear_ceiling_stability_n_draws": int(len(kl_df)),
        "multiyear_ceiling_stability_median_years": round(float(kl_stab["delta_years"].median()), 2),
        "multiyear_ceiling_stability_spearman_r": round(float(rho_stab), 4),
        "multiyear_ceiling_stability_p": float(p_stab),
        "n_emerson_ref_calibration": int(len(em_ref_paths)),
        "n_emerson_disjoint_conformal_null": int(len(resting_gdna_arr)),
        "n_immunecode_mismatched_subject_collisions_rejected": n_mismatched,
        "n_total_longitudinal_donors": int(len(lift_df)),
        "n_external_zeroshot_covid_donors": int(len(covid_only)),
        "mean_abund_yield25": round(float(lift_df["abund_y25"].mean()), 2),
        "mean_noceil_yield25": round(float(lift_df["noceil_y25"].mean()), 2),
        "mean_prior_yield25": round(float(lift_df["prior_y25"].mean()), 2),
        "mean_frozen_yield25": round(float(lift_df["frozen_y25"].mean()), 2),
        "paired_wilcoxon_y25_p": float(p_w25),
        "paired_wilcoxon_y50_p": float(p_w50),
        "paired_wilcoxon_vs_noceil_y25_p": float(p_ceil_ab25),
        "covid_zeroshot_wilcoxon_y25_p": float(p_cov_w25),
        "covid_zeroshot_wilcoxon_y50_p": float(p_cov_w50),
        "wall_seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "phase1_grand_summary.json").write_text(json.dumps(summary_payload, indent=2))
    print("\nPHASE 1 FULL BENCHMARK COMPLETE:", json.dumps(summary_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
