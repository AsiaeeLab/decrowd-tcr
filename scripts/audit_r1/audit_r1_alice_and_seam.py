#!/usr/bin/env python3
"""Regenerate official ALICE native-threshold parity table & export S2 seam paralog-rescue CSV."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import RESULTS_DIR, MODEL_COLS, OMER_INDISTINGUISHABLE, _normalize_gene_name, strip_gene  # noqa: E402
from audit_r1_evaluate import fit_logit, predict, topk_hits, add_derived  # noqa: E402

AUD = RESULTS_DIR / "results" / "audit_r1"
P1_CALLING_SEAM = Path(__file__).resolve().parents[2] / "paper1-calling" / "results" / "e2" / "seam_test"


def main():
    # 1. Export S2 AA paralog-split rescue audit CSV (for Figure 5A and Omer 2022 comparison)
    seam_df = pd.read_csv(P1_CALLING_SEAM / "results" / "fixed_budget_yield_at50.csv").set_index("configuration")
    top50_aa = pd.read_csv(P1_CALLING_SEAM / "results" / "top50_audit.csv")
    sub_aa = top50_aa[(top50_aa["configuration"] == "AA") & (top50_aa["method"] == "ref_vj_len")]
    lbl_aa = pd.read_csv(P1_CALLING_SEAM / "expansion" / "AA" / "labels.csv.gz")
    pos_nt_map = {}
    for ck, sp in zip(lbl_aa["clonotype_key"], lbl_aa["strict_positive"]):
        if bool(sp):
            nt, vg, jg = str(ck).split("|")
            pos_nt_map[nt] = (vg, jg)

    rescued_rows = []
    for ck, sp in zip(sub_aa["clonotype_key"], sub_aa["strict_positive"]):
        if sp is not True and str(sp) != "True":
            nt, vg_snap, jg_snap = str(ck).split("|")
            if nt in pos_nt_map:
                vg_lbl, jg_lbl = pos_nt_map[nt]
                v1 = _normalize_gene_name(strip_gene(vg_snap))
                v2 = _normalize_gene_name(strip_gene(vg_lbl))
                omer1 = OMER_INDISTINGUISHABLE.get(v1, v1)
                omer2 = OMER_INDISTINGUISHABLE.get(v2, v2)
                rescued_rows.append({
                    "cdr3_nt": nt,
                    "v_snapshot": v1,
                    "v_label": v2,
                    "j_snapshot": jg_snap,
                    "j_label": jg_lbl,
                    "same_j": jg_snap == jg_lbl,
                    "same_subfamily": v1.split("-")[0] == v2.split("-")[0],
                    "same_omer_indistinguishable_set": omer1 == omer2,
                })
    rescued_df = pd.DataFrame(rescued_rows)
    rescued_df.to_csv(AUD / "seam_s2_aa_rescued_clones.csv", index=False)

    abund_hits = int(seam_df.loc["AA", "abundance_rank_strict_hits"])
    exact_hits = int(seam_df.loc["AA", "ref_vj_len_strict_hits"])
    omer_rescued = int(rescued_df["same_omer_indistinguishable_set"].sum()) if len(rescued_df) else 0
    subfam_rescued = int(rescued_df["same_subfamily"].sum()) if len(rescued_df) else 0

    seam_summary = pd.DataFrame([
        {
            "configuration": "AA_exact_nt_v_j",
            "budget": 50,
            "abundance_hits": abund_hits,
            "method_hits": exact_hits,
            "rescued_hits": 0,
            "yield_lift_pp": round((exact_hits - abund_hits) * 2.0, 2),
        },
        {
            "configuration": "AA_omer_indistinguishable",
            "budget": 50,
            "abundance_hits": abund_hits,
            "method_hits": exact_hits + omer_rescued,
            "rescued_hits": omer_rescued,
            "yield_lift_pp": round((exact_hits + omer_rescued - abund_hits) * 2.0, 2),
        },
        {
            "configuration": "AA_subfamily_canonical",
            "budget": 50,
            "abundance_hits": abund_hits,
            "method_hits": exact_hits + subfam_rescued,
            "rescued_hits": subfam_rescued,
            "yield_lift_pp": round((exact_hits + subfam_rescued - abund_hits) * 2.0, 2),
        },
    ])
    seam_summary.to_csv(AUD / "seam_paralog_rescue_summary.csv", index=False)
    print("=== S2 AA Seam Paralog Rescue Clones ===")
    print(rescued_df.to_string(index=False))
    print("\n=== S2 AA Seam Summary ===")
    print(seam_summary.to_string(index=False))

    # 2. Regenerate official ALICE native-threshold parity table cleanly
    with open(AUD / "features_subfamily.pkl", "rb") as fh:
        P = pickle.load(fh)
    pog_ids = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
    pog = {d: P["pog"][d]["df"] for d in pog_ids}
    dew_ids = sorted(P["dew"])
    dew = {s: P["dew"][s]["df"] for s in dew_ids}
    yf_omegas = [P["pog"][d]["meta"]["omega_ceiling"] for d in pog_ids] + [P["dew"][s]["meta"]["omega_ceiling"] for s in dew_ids]
    omega_const_shift = float(np.median([max(0.0, o + 2.35) for o in yf_omegas]))
    for df in list(pog.values()) + list(dew.values()):
        add_derived(df, omega_const_shift)

    ld_scores = {}
    for d in pog_ids:
        m = fit_logit([pog[d2] for d2 in pog_ids if d2[0] != d[0]] + list(dew.values()), MODEL_COLS)
        ld_scores[d] = predict(pog[d], m)

    al_rows = []
    for d in pog_ids:
        df = pog[d]
        tests = P["pog"][d]["alice_tests"]
        for kind in ("basic", "abundance"):
            ev_mask = tests[f"alice_{kind}_evaluable"].astype(str).isin(["True", "true", "1"]) & (tests[f"alice_{kind}"].to_numpy(dtype=float) > 0)
            ev = tests[ev_mask].copy()
            ev["vj_stratum"] = ev["aa_vj_key"].str.split("|").str[1:].str.join("|")
            pvals = np.exp(-ev[f"alice_{kind}"].to_numpy(dtype=float))
            n = len(pvals)
            called_pooled = set()
            if n:
                o = np.argsort(pvals)
                q = np.minimum.accumulate((pvals[o] * n / np.arange(1, n + 1))[::-1])[::-1]
                called_pooled = set(ev["aa_vj_key"].to_numpy()[o][q < 1e-3])
            called_vj = set()
            for _, g_vj in ev.groupby("vj_stratum", sort=False):
                pv = np.exp(-g_vj[f"alice_{kind}"].to_numpy(dtype=float))
                m_vj = len(pv)
                if m_vj:
                    ov = np.argsort(pv)
                    qv = np.minimum.accumulate((pv[ov] * m_vj / np.arange(1, m_vj + 1))[::-1])[::-1]
                    called_vj.update(g_vj["aa_vj_key"].to_numpy()[ov][qv < 1e-3])
            for bh_scope, called in (("official_pooled_Dgt2", called_pooled), ("per_VJ_stratum", called_vj)):
                is_call = df["alice_aa_vj_key"].isin(called).to_numpy()
                n_call = int(is_call.sum())
                hits_call = int((is_call & df["is_positive"].to_numpy(dtype=bool)).sum())
                lab_call = int((is_call & df["label"].notna().to_numpy()).sum())
                rec = {
                    "donor": d,
                    "alice": kind,
                    "bh_scope": bh_scope,
                    "n_tests_Dgt2": n,
                    "native_calls_BH_q<0.001": n_call,
                    "native_call_hits": hits_call,
                    "native_call_yield_pct": round(100.0 * hits_call / n_call, 2) if n_call else np.nan,
                    "native_call_labeled": lab_call,
                    "native_labeled_precision": round(hits_call / lab_call, 4) if lab_call else np.nan,
                    "n_positive_candidates": int(df["is_positive"].sum()),
                    "L_D_hits_at_matched_budget": topk_hits(df, ld_scores[d], "is_positive", (n_call,))[n_call] if n_call else 0,
                    "fw_D_hits_at_matched_budget": topk_hits(df, df["fw_D"].to_numpy(), "is_positive", (n_call,))[n_call] if n_call else 0,
                    "A_abundance_hits_at_matched_budget": topk_hits(df, df["f_core"].to_numpy(), "is_positive", (n_call,))[n_call] if n_call else 0,
                    "fixed_budget_completion_hits@25": topk_hits(df, df[f"score_alice_{kind}"].to_numpy(), "is_positive")[25],
                    "fixed_budget_completion_hits@50": topk_hits(df, df[f"score_alice_{kind}"].to_numpy(), "is_positive")[50],
                }
                al_rows.append(rec)
    al_df = pd.DataFrame(al_rows)
    al_df.to_csv(AUD / "alice_native_threshold_parity.csv", index=False)
    print("\n=== OFFICIAL ALICE NATIVE-THRESHOLD PARITY (Pogorelyy N=6) ===")
    print(al_df[al_df["bh_scope"] == "official_pooled_Dgt2"].to_string(index=False))


if __name__ == "__main__":
    main()
