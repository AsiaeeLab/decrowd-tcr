#!/usr/bin/env python3
"""
Compute Donor S1 orthogonal sorts, DeWitt denominator-free labels, Pogorelyy
per-donor comparison, and HPV TIL evaluation for Prop1-Bayes (DecrowdTCR),
importing the exact fitted/scoring functions from run_prop1_bayes_full.py.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_prop1_bayes_full import (
    fit_prop1_bayes,
    score_prop1_components,
    topk_hits,
)

AUD = Path("results/results/audit_r1")
OUT = Path("results/results/prop1_bayes")


def main():
    pkl_path = AUD / "features_subfamily.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    pog = data["pog"]
    dew = data["dew"]
    hpv = data.get("hpv", [])
    pog_ids = sorted(pog.keys())
    dew_ids = sorted(dew.keys())

    yf_all = list(pog.values()) + list(dew.values())
    frozen_yf15 = fit_prop1_bayes(yf_all)
    m_from_dew = fit_prop1_bayes(list(dew.values()))
    m_from_pog = fit_prop1_bayes(list(pog.values()))

    # 1. Donor S1 orthogonal sorts (family S held out!)
    s1_rec = pog["S1"]
    s1 = s1_rec["df"].copy()
    tr_s1 = [r for k, r in pog.items() if r["family"] != s1_rec["family"]] + list(dew.values())
    m_s1 = fit_prop1_bayes(tr_s1)
    comp_s1 = score_prop1_components(s1, m_s1)
    comp_s1_xfer = score_prop1_components(s1, m_from_dew)
    s1_scores = {
        "A_abund": s1["f_core"].to_numpy(dtype=float),
        "A_refstd": s1["z_core"].to_numpy(dtype=float),
        "B_curv": comp_s1["B_curv"],
        "C_const": comp_s1["C_const"],
        "D_prop1": comp_s1["D_full"],
        "D_xfer": comp_s1_xfer["D_full"],
    }

    old_s1 = pd.read_csv(AUD / "s1_endpoint_denominator_sensitivity.csv")
    fr = s1["freq_raw"].to_numpy()
    s1_labels = {
        "dext2y_archived_vs_scoredD15": (s1["dext_count"] >= 1) & (s1["dext_freq"] >= 5.0 * fr),
        "dext2y_presence_c1": s1["dext_count"] >= 1,
        "dext2y_presence_c2": s1["dext_count"] >= 2,
        "dext2y_presence_c3": s1["dext_count"] >= 3,
        "dext2y_vs_D15rep2": (s1["dext_count"] >= 1) & (s1["dext_freq"] >= 5.0 * s1["freq_rep2"]),
        "facsD15_archived_vs_scoredD15": (s1["facs_count"] >= 3) & (s1["facs_freq"] >= 5.0 * fr),
        "facsD15_presence_c3": s1["facs_count"] >= 3,
        "facsD15_vs_D15rep2": (s1["facs_count"] >= 3) & (s1["facs_freq"] >= 5.0 * s1["freq_rep2"]),
        "vdjdb_yf_public_match": s1["is_vdjdb_yf"].astype(bool),
        "longitudinal_rep2_label": s1["is_positive"].astype(bool),
    }
    s1_rows = []
    for lname, lab in s1_labels.items():
        s1[f"_lab_{lname}"] = lab.to_numpy(dtype=bool)
        for mname in ["A_abund", "A_refstd", "B_curv", "C_const", "D_prop1", "D_xfer"]:
            h25 = topk_hits(s1, s1_scores[mname], f"_lab_{lname}", 25)
            h50 = topk_hits(s1, s1_scores[mname], f"_lab_{lname}", 50)
            s1_rows.append({
                "label": lname,
                "n_label_positive_candidates": int(lab.sum()),
                "method": mname,
                "hits@25": h25,
                "hits@50": h50,
            })
        for am in ["alice_basic", "alice_abundance"]:
            ar = old_s1[(old_s1["label"] == lname) & (old_s1["method"] == am)]
            if len(ar):
                s1_rows.append({
                    "label": lname,
                    "n_label_positive_candidates": int(lab.sum()),
                    "method": am,
                    "hits@25": int(ar.iloc[0]["hits@25"]),
                    "hits@50": int(ar.iloc[0]["hits@50"]),
                })
    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(OUT / "prop1_s1_orthogonal_sorts.csv", index=False)
    print("\n=== Donor S1 Orthogonal Sorts (family S held out, @25) ===")
    print(s1_df.pivot(index="label", columns="method", values="hits@25")[
        ["A_abund", "alice_abundance", "B_curv", "C_const", "D_prop1", "D_xfer"]
    ].to_string())
    print("\n=== Donor S1 Orthogonal Sorts (family S held out, @50) ===")
    print(s1_df.pivot(index="label", columns="method", values="hits@50")[
        ["A_abund", "alice_abundance", "B_curv", "C_const", "D_prop1", "D_xfer"]
    ].to_string())

    # 2. DeWitt denominator-free labels (donor-disjoint CV)
    dw_rows = []
    dw_models = {
        s: fit_prop1_bayes(list(pog.values()) + [r for k, r in dew.items() if k != s])
        for s in dew_ids
    }
    for lname in ("is_positive", "is_facs_enriched_nobaseline", "is_facs_presence3", "is_vdjdb_yf"):
        for mname in ["A_abund", "A_refstd", "B_curv", "C_const", "D_prop1", "D_xfer"]:
            tot25, tot50, npos = 0, 0, 0
            for s in dew_ids:
                df = dew[s]["df"]
                comp = score_prop1_components(df, dw_models[s])
                comp_x = score_prop1_components(df, m_from_pog)
                sc_map = {
                    "A_abund": df["f_core"].to_numpy(dtype=float),
                    "A_refstd": df["z_core"].to_numpy(dtype=float),
                    "B_curv": comp["B_curv"],
                    "C_const": comp["C_const"],
                    "D_prop1": comp["D_full"],
                    "D_xfer": comp_x["D_full"],
                }
                tot25 += topk_hits(df, sc_map[mname], lname, 25)
                tot50 += topk_hits(df, sc_map[mname], lname, 50)
                npos += int(df[lname].sum())
            dw_rows.append({
                "label": lname,
                "n_donors": len(dew_ids),
                "n_label_positive_candidates": npos,
                "method": mname,
                "hits@25": tot25,
                "hits@50": tot50,
                "yield@25_pct": 100.0 * tot25 / (25 * len(dew_ids)),
                "yield@50_pct": 100.0 * tot50 / (50 * len(dew_ids)),
            })
    dw_df = pd.DataFrame(dw_rows)
    dw_df.to_csv(OUT / "prop1_dewitt_denominator_sensitivity.csv", index=False)
    print("\n=== DeWitt (n=9) Denominator Sensitivity ===")
    print(dw_df[dw_df["method"].isin(["A_abund", "C_const", "D_prop1", "D_xfer"])][
        ["label", "method", "hits@25", "yield@25_pct", "hits@50"]
    ].to_string(index=False))

    # 3. HPV TIL (scRNA-seq, n=3) under frozen YF15 Prop1-Bayes
    hpv_rows = []
    for h_ in hpv:
        df = h_["df"]
        comp = score_prop1_components(df, frozen_yf15)
        scs = {
            "A_abund": df["f_core"].to_numpy(dtype=float),
            "C_const": comp["C_const"],
            "D_prop1": comp["D_full"],
        }
        for lname in ("is_pos", "is_tet_presence2"):
            for mname, sc in scs.items():
                hpv_rows.append({
                    "sample": h_["sample"],
                    "patient": h_["patient"],
                    "total_cells_N": h_["total_cells_N"],
                    "nonsingleton_clones": len(df),
                    "label": lname,
                    "n_label_positive": int(df[lname].sum()),
                    "method": mname,
                    "hits@25": topk_hits(df, sc, lname, 25),
                    "hits@50": topk_hits(df, sc, lname, 50),
                })
    hpv_df = pd.DataFrame(hpv_rows)
    hpv_df.to_csv(OUT / "prop1_hpv_til.csv", index=False)
    print("\n=== HPV TIL (n=3) Summary ===")
    print(hpv_df[hpv_df["label"] == "is_pos"].pivot(index="sample", columns="method", values="hits@25").to_string())


if __name__ == "__main__":
    main()
