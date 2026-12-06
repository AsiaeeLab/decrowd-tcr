"""Multi-cohort Gate 0 + Phase 1 full benchmark runners."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .core import (
    build_reference_calibration,
    canonicalize_repertoire,
    compute_core_ceiling_metrics,
    extract_ceiling_features,
    fit_competing_risks_model,
    fit_no_ceiling_ablation,
    predict_ceiling_deconv,
    predict_no_ceiling,
)
from .io_loaders import (
    _emerson_worker,
    analyze_healthy_stage_b,
    discover_dewitt_subjects,
    load_healthy335_index,
    load_pogorelyy_inventory,
    load_pogorelyy_labels,
    load_sars2_references,
    load_vdjdb_chronic,
    read_covid_canon,
    read_dewitt_canon,
    read_migec_canon,
    read_vdj_dc2_canon,
)
from .paths import RepoPaths


def precision_yield_at_budgets(
    df: pd.DataFrame,
    col: str,
    pos_col: str = "is_positive",
    label_col: str = "label",
    budgets: Tuple[int, ...] = (25, 50, 100, 200),
) -> dict:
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


def compute_convergent_burst_stat(feat: pd.DataFrame) -> float:
    """Repertoire-level acute convergent burst statistic among top-100 non-chronic candidates."""
    if feat.empty:
        return 0.0
    cand = feat[(feat["z_core"] >= 1.8) & (feat["healthy_chronic_hits"] == 0.0)]
    if cand.empty:
        return 0.0
    top_c = cand.sort_values("z_core", ascending=False).head(100)
    return float((top_c["syn_excess"] + 0.35 * (top_c["syn_nt_raw_clean"] > 0).astype(float) * top_c["nbr_excess"]).sum())


def attach_precomputed_alice(paths: RepoPaths, df: pd.DataFrame, donor: str) -> bool:
    candidates = [paths.processed_dir / "alice_scores" / f"{donor}.csv.gz"]
    if paths.migec_cache_dir is not None:
        candidates.append(paths.migec_cache_dir / "e1" / "scores" / f"{donor}.csv.gz")
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        return False
    sc = pd.read_csv(p, usecols=["cdr3_nt", "alice_basic", "alice_abundance"])
    ab_map = sc.groupby("cdr3_nt")["alice_basic"].max().to_dict()
    aa_map = sc.groupby("cdr3_nt")["alice_abundance"].max().to_dict()
    df["score_alice_basic"] = [ab_map.get(nt, 0.0) for nt in df["cdr3_nt"]]
    df["score_alice_abundance"] = [aa_map.get(nt, 0.0) for nt in df["cdr3_nt"]]
    return True


def _resolve_s1_orth_table(paths: RepoPaths, rec: dict) -> Optional[Path]:
    run_acc = rec.get("run_accession", "")
    candidates = [
        paths.processed_dir / "s1_orth" / run_acc / "productive_molecules.tsv.gz",
        paths.results_dir / "s1_orth" / run_acc / "productive_molecules.tsv.gz",
    ]
    if rec.get("path"):
        candidates.append(Path(rec["path"]))
    return next((c for c in candidates if c.exists()), None)


def evaluate_s1_orthogonal(paths: RepoPaths, s1_feat: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        paths.results_dir / "s1_orth" / "s1_orth_summary.json",
        paths.processed_dir / "s1_orth" / "s1_orth_summary.json",
    ]
    summary_file = next((c for c in candidates if c.exists()), None)
    if summary_file is None:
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
        p = _resolve_s1_orth_table(paths, rec)
        if p is None:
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


def _top500_nt_jaccard(tsv_a: str, tsv_b: str) -> float:
    da = pd.read_csv(tsv_a, sep="\t", usecols=["junction", "duplicate_count"])
    db = pd.read_csv(tsv_b, sep="\t", usecols=["junction", "duplicate_count"])
    sa = set(da.sort_values("duplicate_count", ascending=False).head(500)["junction"].dropna().astype(str))
    sb = set(db.sort_values("duplicate_count", ascending=False).head(500)["junction"].dropna().astype(str))
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / max(1, len(sa | sb)))


def discover_immunecode_tasks(paths: RepoPaths) -> Tuple[List[tuple], pd.DataFrame]:
    bc_data = paths.data_dir / "bystander_ceiling"
    cohorts = ["immunecode_isb", "immunecode_nih", "immunecode_dls", "immunecode_huniv"]
    tasks, audit_rows = [], []
    for c_name in cohorts:
        c_dir = bc_data / c_name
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
                        chosen = (c_name, sid, conv_cands[-1], r_peak, "contracting")
            if chosen is not None:
                _, _, r_ref, r_snap, mode = chosen
                jac = _top500_nt_jaccard(r_ref["tsv_path"], r_snap["tsv_path"])
                is_auto = bool(jac >= 0.02)
                audit_rows.append({
                    "cohort": c_name,
                    "subject_id": sid,
                    "mode": mode,
                    "sample_id_ref": str(r_ref.get("sample_id", "")),
                    "sample_id_snap": str(r_snap.get("sample_id", "")),
                    **{f"{k}_{draw}": row.get(k) for draw, row in (("ref", r_ref), ("snap", r_snap))
                       for k in ("t_resolved", "time_source", "days_from_symptom_onset")},
                    "top500_nt_jaccard": round(jac, 5),
                    "is_verified_autologous": is_auto,
                })
                if is_auto:
                    tasks.append(chosen)
    return tasks, pd.DataFrame(audit_rows)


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


def _load_yf_and_covid_anchor_cohorts(paths: RepoPaths, healthy_idx: dict, chronic_vdjdb: set):
    inv_rows = load_pogorelyy_inventory(paths)
    pog_donors = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
    pog_tables = {r["sample_alias"]: read_migec_canon(paths, r["run_accession"]) for r in inv_rows}

    pog_fam_ref_cal = {
        fam: build_reference_calibration(
            [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors if d2[0] != fam for tp in ("pre0", "0") for rp in (1, 2)],
            healthy_idx,
        )
        for fam in ("P", "Q", "S")
    }
    pog_dfs, pog_meta = {}, {}
    for d in pog_donors:
        fam = d[0]
        feat, meta = extract_ceiling_features(pog_tables[f"{d}_15_rep1"], pog_fam_ref_cal[fam], healthy_idx, chronic_vdjdb)
        attach_precomputed_alice(paths, feat, d)
        lbl_nt = load_pogorelyy_labels(paths, d)
        pos_nt = set(lbl_nt.loc[lbl_nt["strict_positive"], "clonotype_key"])
        neg_nt = set(lbl_nt.loc[lbl_nt["posterior_no_expansion"] >= 0.95, "clonotype_key"])
        pre_d0 = pog_tables[f"{d}_0_rep2"]
        pre_ceil = compute_core_ceiling_metrics(pre_d0)
        pre_fcore = pre_d0.groupby("cdr3_nt")["count"].sum().div(max(pre_ceil["core_denom"], 1.0)).to_dict()
        fp0 = np.array([pre_fcore.get(nt, 0.0) for nt in feat["cdr3_nt"]])
        feat["is_positive"] = feat["cdr3_nt"].isin(pos_nt)
        feat["is_uniform_bystander"] = (fp0 >= 2e-4) & (~feat["is_positive"])
        feat["label"] = np.where(feat["is_positive"], 1.0, np.where(feat["cdr3_nt"].isin(neg_nt), 0.0, np.nan))
        feat["donor"] = d
        feat["family"] = fam
        pog_dfs[d] = feat
        pog_meta[d] = meta

    pog_all_pre_cal = build_reference_calibration(
        [pog_tables[f"{d2}_{tp}_rep{rp}"] for d2 in pog_donors for tp in ("pre0", "0") for rp in (1, 2)],
        healthy_idx,
    )

    dw_subjects, dw_by = discover_dewitt_subjects(paths)
    dw_tables = {s: {k: read_dewitt_canon(p) for k, p in dw_by[s].items()} for s in dw_subjects}
    dew_dfs, dew_meta, dew_ref_cal = {}, {}, {}
    for s in dw_subjects:
        ref_cal = build_reference_calibration([dw_tables[s2]["pbmc_0"] for s2 in dw_subjects if s2 != s], healthy_idx)
        dew_ref_cal[s] = ref_cal
        feat, meta = extract_ceiling_features(dw_tables[s]["pbmc_14"], ref_cal, healthy_idx, chronic_vdjdb)
        pbmc0, mem0, act14 = dw_tables[s]["pbmc_0"], dw_tables[s]["mem_0"], dw_tables[s]["act_14"]
        p0_c = compute_core_ceiling_metrics(pbmc0)
        m0_c = compute_core_ceiling_metrics(mem0)
        p0_fcore = pbmc0.groupby("cdr3_nt")["count"].sum().div(max(p0_c["core_denom"], 1.0)).to_dict()
        m0_fcore = mem0.groupby("cdr3_nt")["count"].sum().div(max(m0_c["core_denom"], 1.0)).to_dict()
        act_f = act14.groupby("cdr3_nt")["count"].sum().div(max(float(act14["count"].sum()), 1.0)).to_dict()
        act_c = act14.groupby("cdr3_nt")["count"].sum().to_dict()
        p0_fraw = pbmc0.groupby("cdr3_nt")["count"].sum().div(max(float(pbmc0["count"].sum()), 1.0)).to_dict()
        m0_fraw = mem0.groupby("cdr3_nt")["count"].sum().div(max(float(mem0["count"].sum()), 1.0)).to_dict()

        nts = feat["cdr3_nt"].tolist()
        fa = np.array([act_f.get(nt, 0.0) for nt in nts])
        ca = np.array([act_c.get(nt, 0) for nt in nts])
        fm0 = np.array([m0_fraw.get(nt, 0.0) for nt in nts])
        fp0 = np.array([p0_fraw.get(nt, 0.0) for nt in nts])
        f_pre_core = np.maximum([p0_fcore.get(nt, 0.0) for nt in nts], [m0_fcore.get(nt, 0.0) for nt in nts])
        f_snap_raw = feat["freq_raw"].to_numpy()

        orth_pos = (ca >= 3) & (fa >= 5e-5) & (fa >= 8.0 * np.maximum(fm0, fp0))
        orth_neg = ((fm0 > 0) | (fp0 > 0)) & (~orth_pos)
        facs_pos = (ca >= 3) & (fa >= 5.0 * f_snap_raw)
        facs_byst = (ca == 0) | (fa < 0.5 * f_snap_raw)

        feat["is_positive"] = orth_pos
        feat["is_facs_enriched_nobaseline"] = facs_pos
        feat["is_facs_depleted_nobaseline"] = facs_byst
        feat["is_uniform_bystander"] = (f_pre_core >= 2e-4) & (~orth_pos)
        feat["label"] = np.where(orth_pos, 1.0, np.where(orth_neg, 0.0, np.nan))
        feat["label_facs_only"] = np.where(facs_pos, 1.0, np.where(facs_byst, 0.0, np.nan))
        feat["donor"] = s
        feat["family"] = s
        dew_dfs[s] = feat
        dew_meta[s] = meta

    return (
        pog_donors, pog_tables, pog_fam_ref_cal, pog_all_pre_cal, pog_dfs, pog_meta,
        dw_subjects, dw_tables, dew_ref_cal, dew_dfs, dew_meta,
    )


def run_gate0(paths: RepoPaths, workers: int = 2) -> dict:
    t0 = time.time()
    out_dir = paths.results_dir / "results" / "gate0"
    out_dir.mkdir(parents=True, exist_ok=True)

    healthy_df = analyze_healthy_stage_b(paths, workers=workers)
    healthy_df = healthy_df[healthy_df["cohort"].isin(["rawat_c1", "karakus"])].reset_index(drop=True)
    healthy_df.to_csv(out_dir / "healthy335_lifespan_ceiling.csv", index=False)
    rho_age, p_age = spearmanr(healthy_df["age"], healthy_df["omega_ceiling"])
    bins_age = pd.cut(healthy_df["age"], bins=[0, 10, 20, 30, 45, 100], labels=["<10y", "10-19y", "20-29y", "30-44y", "45+y"])
    age_table = healthy_df.groupby(bins_age, observed=False).agg(
        n_donors=("omega_ceiling", "count"),
        median_omega=("omega_ceiling", "median"),
        mean_omega=("omega_ceiling", "mean"),
        median_apex25_pct=("apex25_share", lambda x: float(np.median(x) * 100.0)),
    ).reset_index()
    age_table.to_csv(out_dir / "healthy335_age_strata.csv", index=False)

    healthy_idx = load_healthy335_index(paths)
    chronic_vdjdb = load_vdjdb_chronic(paths)
    (
        pog_donors, pog_tables, _, pog_all_pre_cal, pog_dfs, pog_meta,
        dw_subjects, dw_tables, _, dew_dfs, dew_meta,
    ) = _load_yf_and_covid_anchor_cohorts(paths, healthy_idx, chronic_vdjdb)

    cov_pbmc = paths.data_dir / "minervina_covid_2021" / "beta" / "PBMC"
    cov_mem = paths.data_dir / "minervina_covid_2021" / "beta" / "Mem"
    cov_s3 = pd.read_csv(paths.data_dir / "minervina_covid_2021" / "Table_S3.tsv", sep="\t")
    cov_tables = {
        d: {
            "d15_f1": read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz"),
            "d15_f2": read_covid_canon(cov_pbmc / f"{d}_15_F2_beta.txt.gz"),
            "pre18": read_covid_canon(cov_pbmc / f"{d}_F1_2018_beta.txt.gz"),
            "pre19": read_covid_canon(cov_pbmc / f"{d}_F1_2019_beta.txt.gz"),
            "emra30": read_covid_canon(cov_mem / f"{d}_30_EMRA_beta.txt.gz"),
            "em30": read_covid_canon(cov_mem / f"{d}_30_EM_beta.txt.gz"),
        }
        for d in ["M", "W"]
    }

    max_cross_jaccard = 0.0
    for pdon in pog_donors:
        s_pog = set(pog_tables[f"{pdon}_0_rep1"].head(1000)["cdr3_nt"])
        for cdon in ["M", "W"]:
            s_cov = set(cov_tables[cdon]["pre19"].head(1000)["cdr3_nt"])
            max_cross_jaccard = max(max_cross_jaccard, len(s_pog & s_cov) / max(1, len(s_pog | s_cov)))

    cov_dfs, cov_meta = {}, {}
    for d in ["M", "W"]:
        feat, meta = extract_ceiling_features(cov_tables[d]["d15_f1"], pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        rep2, pre18, pre19 = cov_tables[d]["d15_f2"], cov_tables[d]["pre18"], cov_tables[d]["pre19"]
        r2_tot, p18_tot, p19_tot = float(rep2["count"].sum()), float(pre18["count"].sum()), float(pre19["count"].sum())
        p19_c, p18_c = compute_core_ceiling_metrics(pre19), compute_core_ceiling_metrics(pre18)
        f_r2 = rep2.groupby("cdr3_nt")["count"].sum().div(r2_tot).to_dict()
        c_r2 = rep2.groupby("cdr3_nt")["count"].sum().to_dict()
        f_18 = pre18.groupby("cdr3_nt")["count"].sum().div(p18_tot).to_dict()
        f_19 = pre19.groupby("cdr3_nt")["count"].sum().div(p19_tot).to_dict()
        fc_18 = pre18.groupby("cdr3_nt")["count"].sum().div(max(p18_c["core_denom"], 1.0)).to_dict()
        fc_19 = pre19.groupby("cdr3_nt")["count"].sum().div(max(p19_c["core_denom"], 1.0)).to_dict()
        nts = feat["cdr3_nt"].tolist()
        fr2 = np.array([f_r2.get(nt, 0.0) for nt in nts])
        cr2 = np.array([c_r2.get(nt, 0) for nt in nts])
        f_pre = np.maximum([f_18.get(nt, 0.0) for nt in nts], [f_19.get(nt, 0.0) for nt in nts])
        f_pre_core = np.maximum([fc_18.get(nt, 0.0) for nt in nts], [fc_19.get(nt, 0.0) for nt in nts])
        indep_pos = (cr2 >= 8) & ((fr2 / np.maximum(f_pre, 0.5 / p19_tot)) >= 16.0)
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
        cov_dfs[d], cov_meta[d] = feat, meta

    omega_rows = [
        {"cohort": cname, "donor": d, **m}
        for cname, mdict in [("Pogorelyy_20_23yo", pog_meta), ("DeWitt_Adult", dew_meta), ("COVID_Adult", cov_meta)]
        for d, m in mdict.items()
    ]
    pd.DataFrame(omega_rows).to_csv(out_dir / "donor_ceiling_metrics.csv", index=False)

    rb_all = pd.concat([
        rank_bin_summary(pog_dfs, "is_positive", "is_uniform_bystander", "Pogorelyy_YF_Young(TrackA)"),
        rank_bin_summary(dew_dfs, "is_positive", "is_uniform_bystander", "DeWitt_YF_Adult(TrackA_Long+FACS)"),
        rank_bin_summary(dew_dfs, "is_facs_enriched_nobaseline", "is_facs_depleted_nobaseline", "DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)"),
        rank_bin_summary(cov_dfs, "is_positive", "is_uniform_bystander", "Minervina_COVID_Adult(TrackA)"),
        rank_bin_summary(cov_dfs, "is_pub_contracting", "is_uniform_bystander", "Minervina_COVID_Adult(Pub_Contracting_S3)"),
    ], ignore_index=True)
    rb_all.to_csv(out_dir / "dual_track_inverted_u_law.csv", index=False)

    m_pog_only = fit_competing_risks_model(list(pog_dfs.values()))
    m_dew_only = fit_competing_risks_model(list(dew_dfs.values()))
    m_joint_all = fit_competing_risks_model(list(pog_dfs.values()) + list(dew_dfs.values()))

    for d, df in pog_dfs.items():
        fam = df["family"].iloc[0]
        m_lofo = fit_competing_risks_model([df2 for df2 in pog_dfs.values() if df2["family"].iloc[0] != fam])
        m_jlofo = fit_competing_risks_model([df2 for df2 in pog_dfs.values() if df2["family"].iloc[0] != fam] + list(dew_dfs.values()))
        df["score_cv"], _ = predict_ceiling_deconv(df, m_lofo, pog_meta[d])
        df["score_xassay"], _ = predict_ceiling_deconv(df, m_dew_only, pog_meta[d])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_jlofo, pog_meta[d])

    for s, df in dew_dfs.items():
        m_lodo = fit_competing_risks_model([df2 for s2, df2 in dew_dfs.items() if s2 != s])
        m_jlodo = fit_competing_risks_model(list(pog_dfs.values()) + [df2 for s2, df2 in dew_dfs.items() if s2 != s])
        df["score_cv"], _ = predict_ceiling_deconv(df, m_lodo, dew_meta[s])
        df["score_xassay"], _ = predict_ceiling_deconv(df, m_pog_only, dew_meta[s])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_jlodo, dew_meta[s])

    for d, df in cov_dfs.items():
        df["score_from_pog"], _ = predict_ceiling_deconv(df, m_pog_only, cov_meta[d])
        df["score_from_dew"], _ = predict_ceiling_deconv(df, m_dew_only, cov_meta[d])
        df["score_joint_cv"], df["post_joint_cv"] = predict_ceiling_deconv(df, m_joint_all, cov_meta[d])

    bench_rows = []
    bench_specs = [
        ("Pogorelyy_YF_Young_RNA(N=6)", pog_dfs, "is_positive", "label", [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_WithinCohort_CV", "score_cv"),
            ("CeilingDeconv_ZeroShot_FromDeWitt", "score_xassay"), ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
        ]),
        ("DeWitt_YF_Adult_gDNA_TrackA(N=9)", dew_dfs, "is_positive", "label", [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_WithinCohort_CV", "score_cv"),
            ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_xassay"), ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
        ]),
        ("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", dew_dfs, "is_facs_enriched_nobaseline", "label_facs_only", [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_WithinCohort_CV", "score_cv"),
            ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_xassay"), ("CeilingDeconv_MultiRegime_OutOfSample", "score_joint_cv"),
        ]),
        ("Minervina_COVID19_Adult_RNA_External(N=2)", cov_dfs, "is_positive", "label", [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_ZeroShot_FromPogorelyy", "score_from_pog"),
            ("CeilingDeconv_ZeroShot_FromDeWitt", "score_from_dew"), ("CeilingDeconv_ZeroShot_JointFrozen", "score_joint_cv"),
        ]),
    ]
    for cname, ddict, pos_c, lbl_c, mlist in bench_specs:
        for d, df in ddict.items():
            for mname, col in mlist:
                bench_rows.append({"benchmark": cname, "donor": d, "method": mname, **precision_yield_at_budgets(df, col, pos_col=pos_c, label_col=lbl_c)})
    pd.DataFrame(bench_rows).to_csv(out_dir / "gate0_benchmark_metrics.csv", index=False)

    abst_rows = []
    for d in pog_donors:
        fam = d[0]
        ref_list = [pog_tables[f"{d2}_0_rep{rp}"] for d2 in pog_donors if d2[0] != fam for rp in (1, 2)]
        ref_cal = build_reference_calibration(ref_list, healthy_idx)
        feat_rest, meta_rest = extract_ceiling_features(pog_tables[f"{d}_pre0_rep1"], ref_cal, healthy_idx, chronic_vdjdb)
        m_jlofo = fit_competing_risks_model([df2 for df2 in pog_dfs.values() if df2["family"].iloc[0] != fam] + list(dew_dfs.values()))
        logit_r, post_r = predict_ceiling_deconv(feat_rest, m_jlofo, meta_rest)
        feat_rest["score_joint"], feat_rest["post_joint"] = logit_r, post_r
        p_pre2, p_d02 = pog_tables[f"{d}_pre0_rep2"], pog_tables[f"{d}_0_rep2"]
        t_pre2, t_d02 = float(p_pre2["count"].sum()), float(p_d02["count"].sum())
        f_pre2 = p_pre2.groupby("cdr3_nt")["count"].sum().div(t_pre2).to_dict()
        f_d02 = p_d02.groupby("cdr3_nt")["count"].sum().div(t_d02).to_dict()
        c_d02 = p_d02.groupby("cdr3_nt")["count"].sum().to_dict()
        nts = feat_rest["cdr3_nt"].tolist()
        feat_rest["true_surge"] = (np.array([c_d02.get(nt, 0) for nt in nts]) >= 8) & (
            (np.array([f_d02.get(nt, 0.0) for nt in nts]) / np.maximum([f_pre2.get(nt, 0.0) for nt in nts], 0.5 / t_pre2)) >= 16.0
        )
        t50_r = feat_rest.sort_values("score_joint", ascending=False).head(50)
        t50_a = pog_dfs[d].sort_values("score_joint_cv", ascending=False).head(50)
        abst_rows.append({"donor": d, "state": "Resting_Day-7(pre0->0)", "wave_activity_z": round(meta_rest["wave_activity_z"], 2), "active_gate_prob": round(meta_rest["repertoire_active_prob"], 3), "predicted_yield_at50": round(float(t50_r["post_joint"].sum()), 2), "observed_hits_at50": int(t50_r["true_surge"].sum())})
        abst_rows.append({"donor": d, "state": "Active_Day15(0->15)", "wave_activity_z": round(pog_meta[d]["wave_activity_z"], 2), "active_gate_prob": round(pog_meta[d]["repertoire_active_prob"], 3), "predicted_yield_at50": round(float(t50_a["post_joint_cv"].sum()), 2), "observed_hits_at50": int(t50_a["is_positive"].sum())})

    for d in ["M", "W"]:
        feat_rest, meta_rest = extract_ceiling_features(cov_tables[d]["pre18"], pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        logit_r, post_r = predict_ceiling_deconv(feat_rest, m_joint_all, meta_rest)
        feat_rest["score_joint"], feat_rest["post_joint"] = logit_r, post_r
        p18, p19 = cov_tables[d]["pre18"], cov_tables[d]["pre19"]
        t18, t19 = float(p18["count"].sum()), float(p19["count"].sum())
        f18, f19 = p18.groupby("cdr3_nt")["count"].sum().div(t18).to_dict(), p19.groupby("cdr3_nt")["count"].sum().div(t19).to_dict()
        c19 = p19.groupby("cdr3_nt")["count"].sum().to_dict()
        nts = feat_rest["cdr3_nt"].tolist()
        feat_rest["true_surge"] = (np.array([c19.get(nt, 0) for nt in nts]) >= 8) & (
            (np.array([f19.get(nt, 0.0) for nt in nts]) / np.maximum([f18.get(nt, 0.0) for nt in nts], 0.5 / t18)) >= 16.0
        )
        t50_r = feat_rest.sort_values("score_joint", ascending=False).head(50)
        t50_a = cov_dfs[d].sort_values("score_joint_cv", ascending=False).head(50)
        abst_rows.append({"donor": f"COVID_{d}", "state": "Resting_2018(2018->2019)", "wave_activity_z": round(meta_rest["wave_activity_z"], 2), "active_gate_prob": round(meta_rest["repertoire_active_prob"], 3), "predicted_yield_at50": round(float(t50_r["post_joint"].sum()), 2), "observed_hits_at50": int(t50_r["true_surge"].sum())})
        abst_rows.append({"donor": f"COVID_{d}", "state": "Active_COVID_Day15", "wave_activity_z": round(cov_meta[d]["wave_activity_z"], 2), "active_gate_prob": round(cov_meta[d]["repertoire_active_prob"], 3), "predicted_yield_at50": round(float(t50_a["post_joint_cv"].sum()), 2), "observed_hits_at50": int(t50_a["is_positive"].sum())})

    pd.DataFrame(abst_rows).to_csv(out_dir / "resting_abstention_check.csv", index=False)
    summary_json = {
        "healthy_n": int(len(healthy_df)),
        "spearman_age_omega": float(rho_age),
        "spearman_age_p": float(p_age),
        "max_pog_minervina_top1000_jaccard": float(max_cross_jaccard),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "gate0_summary.json").write_text(json.dumps(summary_json, indent=2))
    return summary_json


def run_phase1_benchmark(paths: RepoPaths, workers: int = 2) -> dict:
    t0 = time.time()
    out_dir = paths.results_dir / "results" / "phase1_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    bc_data = paths.data_dir / "bystander_ceiling"

    healthy_idx = load_healthy335_index(paths)
    chronic_vdjdb = load_vdjdb_chronic(paths)
    mira, dex = load_sars2_references(paths)
    sars2_aa = (mira, mira | dex)

    ctrl_df = analyze_healthy_stage_b(paths, workers=workers, arms=("control_unrelated",))
    kl_df = analyze_healthy_stage_b(paths, workers=workers, arms=("control_unrelated_longitudinal",))
    em_metas = sorted(str(p) for p in (bc_data / "emerson_2017").glob("*.meta.json"))
    if workers <= 1:
        em_rows = [r for r in (_emerson_worker(m) for m in em_metas) if r is not None]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            em_rows = [r for r in ex.map(_emerson_worker, em_metas, chunksize=8) if r is not None]
    em_df = pd.DataFrame(em_rows).dropna(subset=["age"]).reset_index(drop=True)

    kl_df = kl_df.sort_values(["subject_id", "age"]).reset_index(drop=True)
    kl_df.to_csv(out_dir / "healthy_longitudinal_serial_draws.csv", index=False)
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
    kl_stab.to_csv(out_dir / "healthy_longitudinal_ceiling_stability.csv", index=False)
    rho_stab, p_stab = spearmanr(kl_stab["omega_first"], kl_stab["omega_last"])

    lifespan_df = pd.concat([
        ctrl_df[["cohort", "subject_id", "age", "sex", "n_nonsing", "omega_ceiling", "apex25_share"]],
        em_df[["cohort", "subject_id", "age", "sex", "n_nonsing", "omega_ceiling", "apex25_share"]],
    ], ignore_index=True)
    lifespan_df.to_csv(out_dir / "lifespan_bystander_atlas.csv", index=False)
    rho_all, p_all = spearmanr(lifespan_df["age"], lifespan_df["omega_ceiling"])
    rho_em, p_em = spearmanr(em_df["age"], em_df["omega_ceiling"])
    age_brackets = pd.cut(lifespan_df["age"], bins=[0, 10, 20, 30, 45, 60, 100], labels=["<10y", "10-19y", "20-29y", "30-44y", "45-59y", "60-74y"])
    life_summary = lifespan_df.groupby(age_brackets, observed=False).agg(
        n_donors=("omega_ceiling", "count"),
        median_omega=("omega_ceiling", "median"),
        mean_omega=("omega_ceiling", "mean"),
        median_apex25_pct=("apex25_share", lambda x: round(float(np.median(x) * 100.0), 2)),
    ).reset_index()
    life_summary.to_csv(out_dir / "lifespan_age_brackets.csv", index=False)

    em_sorted = sorted((bc_data / "emerson_2017").glob("*.tsv.gz"))
    em_ref_paths = em_sorted[0::2][:60]
    em_ref_set = set(em_ref_paths)
    em_null_paths = [str(p) for p in em_sorted if p not in em_ref_set]
    emerson_ref_cal = build_reference_calibration([read_vdj_dc2_canon(p) for p in em_ref_paths], healthy_idx)

    (
        pog_donors, pog_tables, pog_fam_ref_cal, pog_all_pre_cal, pog_dfs, pog_meta,
        dw_subjects, dw_tables, dew_ref_cal, dew_dfs, dew_meta,
    ) = _load_yf_and_covid_anchor_cohorts(paths, healthy_idx, chronic_vdjdb)

    m_dew_only = fit_competing_risks_model(list(dew_dfs.values()))
    m_yf_frozen = fit_competing_risks_model(list(pog_dfs.values()) + list(dew_dfs.values()))
    m_yf_no_ceiling = fit_no_ceiling_ablation(list(pog_dfs.values()) + list(dew_dfs.values()))

    for d in pog_donors:
        fam = pog_dfs[d]["family"].iloc[0]
        tr_sub = [df2 for df2 in pog_dfs.values() if df2["family"].iloc[0] != fam] + list(dew_dfs.values())
        m_lofo = fit_competing_risks_model(tr_sub)
        m_nc = fit_no_ceiling_ablation(tr_sub)
        pog_dfs[d]["score_xassay"], _ = predict_ceiling_deconv(pog_dfs[d], m_dew_only, pog_meta[d])
        pog_dfs[d]["score_joint_cv"], _ = predict_ceiling_deconv(pog_dfs[d], m_lofo, pog_meta[d])
        pog_dfs[d]["score_no_ceiling_cv"] = predict_no_ceiling(pog_dfs[d], m_nc)

    for s in dw_subjects:
        tr_sub = list(pog_dfs.values()) + [df2 for s2, df2 in dew_dfs.items() if s2 != s]
        m_lodo = fit_competing_risks_model(tr_sub)
        m_nc = fit_no_ceiling_ablation(tr_sub)
        dew_dfs[s]["score_joint_cv"], _ = predict_ceiling_deconv(dew_dfs[s], m_lodo, dew_meta[s])
        dew_dfs[s]["score_no_ceiling_cv"] = predict_no_ceiling(dew_dfs[s], m_nc)

    pog_ablation_rows = []
    for d in pog_donors:
        df = pog_dfs[d]
        for mname, col in [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"), ("ALICE_Basic(OLGA_exact)", "score_alice_basic"),
            ("ALICE_Abundance(OLGA_exact)", "score_alice_abundance"), ("NoCeiling_Ablation_OutOfSample", "score_no_ceiling_cv"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_ZeroShot_FromDeWitt", "score_xassay"),
            ("CeilingDeconv_YF_OutOfSample", "score_joint_cv"),
        ]:
            if col in df.columns:
                pog_ablation_rows.append({"donor": d, "method": mname, **precision_yield_at_budgets(df, col)})
    pd.DataFrame(pog_ablation_rows).to_csv(out_dir / "pogorelyy_alice_and_ablation_comparison.csv", index=False)

    s1_orth_df = evaluate_s1_orthogonal(paths, pog_dfs["S1"])
    if not s1_orth_df.empty:
        s1_orth_df.to_csv(out_dir / "pogorelyy_s1_tetramer_facs_validation.csv", index=False)

    ic_tasks, ic_audit_df = discover_immunecode_tasks(paths)
    ic_audit_df.to_csv(out_dir / "immunecode_autologous_identity_audit.csv", index=False)
    n_mismatched = int((~ic_audit_df["is_verified_autologous"]).sum()) if not ic_audit_df.empty else 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_pool, initargs=(emerson_ref_cal, healthy_idx, chronic_vdjdb, sars2_aa)) as ex:
        resting_gdna_null = list(ex.map(_conformal_null_worker, em_null_paths, chunksize=4))
        ic_results = [r for r in ex.map(_immunecode_pair_worker, ic_tasks, chunksize=2) if r is not None]
    resting_gdna_arr = np.sort(np.array(resting_gdna_null, dtype=np.float64))

    cov_pbmc = paths.data_dir / "minervina_covid_2021" / "beta" / "PBMC"
    min_evals = []
    for d, approx_age in [("M", 34.0), ("W", 31.0)]:
        d15_1 = read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz")
        d15_2 = read_covid_canon(cov_pbmc / f"{d}_15_F2_beta.txt.gz")
        pre19 = read_covid_canon(cov_pbmc / f"{d}_F1_2019_beta.txt.gz")
        pre18 = read_covid_canon(cov_pbmc / f"{d}_F1_2018_beta.txt.gz")
        feat, meta = extract_ceiling_features(d15_1, pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        r2_t, p19_t, p18_t = float(d15_2["count"].sum()), float(pre19["count"].sum()), float(pre18["count"].sum())
        fr2 = d15_2.groupby("cdr3_nt")["count"].sum().div(r2_t).to_dict()
        cr2 = d15_2.groupby("cdr3_nt")["count"].sum().to_dict()
        f19 = pre19.groupby("cdr3_nt")["count"].sum().div(p19_t).to_dict()
        f18 = pre18.groupby("cdr3_nt")["count"].sum().div(p18_t).to_dict()
        p19_c = compute_core_ceiling_metrics(pre19)
        fc19 = pre19.groupby("cdr3_nt")["count"].sum().div(max(p19_c["core_denom"], 1.0)).to_dict()
        nts = feat["cdr3_nt"].tolist()
        is_pos = (np.array([cr2.get(nt, 0) for nt in nts]) >= 8) & ((np.array([fr2.get(nt, 0.0) for nt in nts]) / np.maximum(np.maximum([f18.get(nt, 0.0) for nt in nts], [f19.get(nt, 0.0) for nt in nts]), 0.5 / p19_t)) >= 16.0)
        is_byst = (np.array([fc19.get(nt, 0.0) for nt in nts]) >= 2e-4) & (~is_pos)
        feat["is_positive"] = is_pos
        feat["is_uniform_bystander"] = is_byst
        feat["is_sars2_mira"] = feat["cdr3_aa"].isin(sars2_aa[0])
        feat["is_sars2_mira_dextramer"] = feat["cdr3_aa"].isin(sars2_aa[1])
        feat["label"] = np.where(is_pos, 1.0, np.where(is_byst, 0.0, np.nan))
        min_evals.append({
            "cohort": "minervina_covid", "mode": "expanding", "donor": f"COVID_{d}",
            "age": approx_age, "t_snap": 15.0, "t_other": 0.0, "omega_other": p19_c["omega_ceiling"],
            "n_positives": int(is_pos.sum()), "acute_burst_stat": compute_convergent_burst_stat(feat),
            "conv_burst_stat": None, "df": feat, "meta": meta,
        })

    per_donor_rows = []
    for coh_name, mode_name, d_items, age_default in [
        ("pogorelyy_yf", "expanding_rep2", [(d, pog_dfs[d], pog_meta[d], 21.5) for d in pog_donors], 21.5),
        ("dewitt_yf", "expanding_orth_facs", [(s, dew_dfs[s], dew_meta[s], np.nan) for s in dw_subjects], np.nan),
    ]:
        for d_id, df, meta, ag in d_items:
            for mname, col in [
                ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
                ("M2_Pure_Wave_Only", "score_m2_pure_wave"), ("NoCeiling_Ablation", "score_no_ceiling_cv"),
                ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_Main", "score_joint_cv"),
            ]:
                per_donor_rows.append({
                    "cohort": coh_name, "mode": mode_name, "donor": d_id, "age": ag,
                    "omega_ceiling": meta["omega_ceiling"], "apex25_share": meta["apex25_share"],
                    "n_positives": int(df["is_positive"].sum()), "method": mname, **precision_yield_at_budgets(df, col),
                })

    ic_rank_dfs_exp, ic_rank_dfs_con = {}, {}
    for ev in min_evals + ic_results:
        df = ev["df"]
        df["score_yf_frozen"], _ = predict_ceiling_deconv(df, m_yf_frozen, ev["meta"])
        df["score_yf_no_ceiling"] = predict_no_ceiling(df, m_yf_no_ceiling)
        if ev["mode"] == "expanding" and ev["cohort"] != "minervina_covid":
            ic_rank_dfs_exp[ev["donor"]] = df
        elif ev["mode"] == "contracting":
            ic_rank_dfs_con[ev["donor"]] = df
        for mname, col in [
            ("Abundance_Rank", "score_abundance"), ("M1_Ref_Stratum_Only", "score_m1_ref"),
            ("M2_Pure_Wave_Only", "score_m2_pure_wave"), ("NoCeiling_Ablation", "score_yf_no_ceiling"),
            ("CeilingDeconv_Prior(0-param)", "score_ceiling_prior"), ("CeilingDeconv_Main", "score_yf_frozen"),
        ]:
            r = precision_yield_at_budgets(df, col)
            top50 = df.sort_values([col, "f_core", "canon_key"], ascending=[False, False, True]).head(50)
            per_donor_rows.append({
                "cohort": ev["cohort"], "mode": ev["mode"], "donor": ev["donor"], "age": ev["age"],
                "omega_ceiling": ev["meta"]["omega_ceiling"], "apex25_share": ev["meta"]["apex25_share"],
                "n_positives": ev["n_positives"], "method": mname, "mira_hit_rate@50": float(top50["is_sars2_mira"].mean()),
                "mira_dextramer_hit_rate@50": float(top50["is_sars2_mira_dextramer"].mean()), **r,
            })

    full_df = pd.DataFrame(per_donor_rows)
    full_df.to_csv(out_dir / "phase1_all_cohorts_per_donor.csv", index=False)

    if ic_rank_dfs_exp:
        rank_bin_summary(ic_rank_dfs_exp, "is_positive", "is_uniform_bystander", f"ImmuneCODE_Expanding(N={len(ic_rank_dfs_exp)})").to_csv(out_dir / "immunecode_expanding_inverted_u.csv", index=False)
    if ic_rank_dfs_con:
        rank_bin_summary(ic_rank_dfs_con, "is_positive", "is_uniform_bystander", f"ImmuneCODE_Contracting(N={len(ic_rank_dfs_con)})").to_csv(out_dir / "immunecode_contracting_inverted_u.csv", index=False)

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
    lift_df.to_csv(out_dir / "donor_level_lifts_and_strata.csv", index=False)

    _, p_w25 = wilcoxon(lift_df["frozen_y25"], lift_df["abund_y25"], alternative="greater")
    _, p_w50 = wilcoxon(lift_df["frozen_y50"], lift_df["abund_y50"], alternative="greater")
    _, p_ceil_ab25 = wilcoxon(lift_df["frozen_y25"], lift_df["noceil_y25"], alternative="greater")
    covid_only = lift_df[~lift_df["cohort"].isin(["pogorelyy_yf", "dewitt_yf"])]
    _, p_cov_w25 = wilcoxon(covid_only["frozen_y25"], covid_only["abund_y25"], alternative="greater")
    _, p_cov_w50 = wilcoxon(covid_only["frozen_y50"], covid_only["abund_y50"], alternative="greater")

    lift_df["omega_tertile"] = pd.qcut(lift_df["omega_ceiling"], q=3, labels=["T1_Low_Ceiling(Young-like)", "T2_Mid_Ceiling", "T3_High_Ceiling(Inflated)"])
    lift_df.groupby("omega_tertile", observed=False)[["abund_y25", "noceil_y25", "prior_y25", "frozen_y25", "lift_frozen_y25_pp", "ceiling_specific_gain_y25_pp", "fold_gain_y25"]].agg(["count", "mean"]).round(2).to_csv(out_dir / "lift_by_omega_tertile.csv")

    aged_sub = lift_df.dropna(subset=["age"]).copy()
    if len(aged_sub) >= 15:
        aged_sub["age_group"] = pd.cut(aged_sub["age"], bins=[0, 35, 60, 100], labels=["20-35y", "36-60y", "61-89y"])
        age_strat = aged_sub.groupby("age_group", observed=False)[["omega_ceiling", "abund_y25", "noceil_y25", "prior_y25", "frozen_y25", "lift_frozen_y25_pp", "ceiling_specific_gain_y25_pp", "fold_gain_y25"]].mean().round(2)
        age_strat.insert(0, "n_donors", aged_sub.groupby("age_group", observed=False)["donor"].count())
        age_strat.to_csv(out_dir / "lift_by_age_group.csv")

    conf_rows = []
    for s in dw_subjects:
        ft_d0, _ = extract_ceiling_features(dw_tables[s]["pbmc_0"], dew_ref_cal[s], healthy_idx, chronic_vdjdb)
        b_d0, b_d14 = compute_convergent_burst_stat(ft_d0), compute_convergent_burst_stat(dew_dfs[s])
        conf_rows.append({"assay": "gDNA_ImmunoSEQ", "cohort": "dewitt_yf", "donor": s, "state": "Resting_Unstimulated", "burst_stat": round(b_d0, 2), "conformal_p": round(float((1 + np.sum(resting_gdna_arr >= b_d0)) / (len(resting_gdna_arr) + 1)), 4)})
        conf_rows.append({"assay": "gDNA_ImmunoSEQ", "cohort": "dewitt_yf", "donor": s, "state": "Active_Acute_Peak", "burst_stat": round(b_d14, 2), "conformal_p": round(float((1 + np.sum(resting_gdna_arr >= b_d14)) / (len(resting_gdna_arr) + 1)), 4)})

    rna_rest_feats = {
        (d, tp, rp): compute_convergent_burst_stat(extract_ceiling_features(pog_tables[f"{d}_{tp}_rep{rp}"], pog_fam_ref_cal[d[0]], healthy_idx, chronic_vdjdb)[0])
        for d in pog_donors for tp in ("pre0", "0") for rp in (1, 2)
    }
    for d in pog_donors:
        fam = d[0]
        null_lofo = np.sort(np.array([v for (d2, _, _), v in rna_rest_feats.items() if d2[0] != fam], dtype=np.float64))
        b_rest, b_act = rna_rest_feats[(d, "pre0", 1)], compute_convergent_burst_stat(pog_dfs[d])
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "pogorelyy_yf", "donor": d, "state": "Resting_Unstimulated", "burst_stat": round(b_rest, 2), "conformal_p": round(float((1 + np.sum(null_lofo >= b_rest)) / (len(null_lofo) + 1)), 4)})
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "pogorelyy_yf", "donor": d, "state": "Active_Acute_Peak", "burst_stat": round(b_act, 2), "conformal_p": round(float((1 + np.sum(null_lofo >= b_act)) / (len(null_lofo) + 1)), 4)})

    all_pog_rest_null = np.sort(np.array(list(rna_rest_feats.values()), dtype=np.float64))
    for ev in min_evals:
        d_raw = ev["donor"].split("_")[1]
        ft_r, _ = extract_ceiling_features(read_covid_canon(cov_pbmc / f"{d_raw}_F1_2018_beta.txt.gz"), pog_all_pre_cal, healthy_idx, chronic_vdjdb)
        b_rest, b_act = compute_convergent_burst_stat(ft_r), ev["acute_burst_stat"]
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "minervina_covid", "donor": ev["donor"], "state": "Resting_Unstimulated", "burst_stat": round(b_rest, 2), "conformal_p": round(float((1 + np.sum(all_pog_rest_null >= b_rest)) / (len(all_pog_rest_null) + 1)), 4)})
        conf_rows.append({"assay": "UMI_RNA_MIGEC", "cohort": "minervina_covid", "donor": ev["donor"], "state": "Active_Acute_Peak", "burst_stat": round(b_act, 2), "conformal_p": round(float((1 + np.sum(all_pog_rest_null >= b_act)) / (len(all_pog_rest_null) + 1)), 4)})

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(out_dir / "conformal_resting_abstention_per_sample.csv", index=False)
    conf_df.groupby(["assay", "state"], sort=False).agg(
        n_samples=("burst_stat", "count"),
        median_burst=("burst_stat", "median"),
        mean_burst=("burst_stat", "mean"),
        median_conformal_p=("conformal_p", "median"),
        frac_flagged_p_le_0_10=("conformal_p", lambda x: round(float(np.mean(x <= 0.10)), 3)),
    ).reset_index().to_csv(out_dir / "conformal_resting_abstention_summary.csv", index=False)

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
    (out_dir / "phase1_grand_summary.json").write_text(json.dumps(summary_payload, indent=2))
    return summary_payload
