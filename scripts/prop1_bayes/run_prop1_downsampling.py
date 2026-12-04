#!/usr/bin/env python3
"""Hypergeometric downsampling curve for Prop1-Bayes (DecrowdTCR) on Pogorelyy YF (n=6)
and Minervina COVID-19 (n=2), replacing the legacy fixed-weight rule in Fig. 4B."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import DATA_DIR, build_reference_calibration, extract_ceiling_features, RESULTS_DIR
from gate0_evaluate import (
    load_healthy335_index,
    load_vdjdb_chronic,
    read_migec_canon,
    read_covid_canon,
    P1_RES,
)
from phase2_depth_transition import DEPTH_GRID, hypergeometric_subsample
from run_prop1_bayes_full import fit_prop1_bayes, score_prop1_components

AUD = RESULTS_DIR / "results" / "audit_r1"
OUT = RESULTS_DIR / "results" / "prop1_bayes"


def main():
    with open(AUD / "features_subfamily.pkl", "rb") as f:
        data = pickle.load(f)
    pog = data["pog"]
    dew = data["dew"]
    yf_all = list(pog.values()) + list(dew.values())
    frozen_yf15 = fit_prop1_bayes(yf_all)
    cv_pog = {
        fam: fit_prop1_bayes([r for r in pog.values() if r["family"] != fam] + list(dew.values()))
        for fam in sorted({r["family"] for r in pog.values()})
    }

    healthy_idx = load_healthy335_index()
    chronic_vdjdb = load_vdjdb_chronic()
    rng = np.random.default_rng(2026)

    inv_rows = list(csv.DictReader((P1_RES / "e2" / "cohort" / "inventory.tsv").open(), delimiter="\t"))
    pog_donors = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
    pog_tables = {r["sample_alias"]: read_migec_canon(r["run_accession"]) for r in inv_rows if r["timepoint"] in ("0", "15") and r["replicate"] == "1"}

    # Positive sets from Pogorelyy longitudinal truth
    pog_pos = {}
    for d in pog_donors:
        df_full = pog[d]["df"]
        pog_pos[d] = set(df_full.loc[df_full["is_positive"].astype(bool), "cdr3_nt"].astype(str))

    cov_pbmc = DATA_DIR / "minervina_covid_2021" / "beta" / "PBMC"
    cov_snaps = {d: read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz") for d in ["M", "W"]}
    min_d = data["minervina"]
    min_list = list(min_d.values()) if isinstance(min_d, dict) else min_d
    cov_pos = {}
    for d in ["M", "W"]:
        rec = [r for r in min_list if str(r.get("donor", r.get("id", ""))).endswith(d)][0]
        df_full = rec["df"]
        cov_pos[d] = set(df_full.loc[df_full["is_positive"].astype(bool), "cdr3_nt"].astype(str))

    rows = []
    for target_n in DEPTH_GRID:
        sub_d0 = {d: hypergeometric_subsample(pog_tables[f"{d}_0_rep1"], target_n, rng) for d in pog_donors}
        k_c = min(1000, max(100, target_n // 15))
        for d in pog_donors:
            snap_sub = hypergeometric_subsample(pog_tables[f"{d}_15_rep1"], target_n, rng)
            if (snap_sub["count"] >= 2).sum() < 25:
                rows.append({
                    "cohort": "Pogorelyy_YF", "donor": d, "depth_N": target_n,
                    "nonsing_clones": int((snap_sub["count"] >= 2).sum()),
                    "abundance_yield25": 0.0, "prop1_yield25": 0.0, "lift_yield25_pp": 0.0,
                })
                continue
            ref_cal = build_reference_calibration(
                [r if (r["count"] >= 2).sum() >= 100 else pog_tables[f"{d2}_0_rep1"] for d2, r in sub_d0.items() if d2[0] != d[0]],
                healthy_idx, k_core=k_c,
            )
            feat, _ = extract_ceiling_features(snap_sub, ref_cal, healthy_idx, chronic_vdjdb)
            feat["is_pos"] = feat["cdr3_nt"].astype(str).isin(pog_pos[d])
            sc = score_prop1_components(feat, cv_pog[d[0]])["D_full"]
            feat["_sc"] = sc
            ab25 = float(feat.sort_values("f_core", ascending=False).head(25)["is_pos"].mean()) * 100.0
            d25 = float(feat.sort_values("_sc", ascending=False).head(25)["is_pos"].mean()) * 100.0
            rows.append({
                "cohort": "Pogorelyy_YF", "donor": d, "depth_N": target_n,
                "nonsing_clones": int(len(feat)),
                "abundance_yield25": round(ab25, 2),
                "prop1_yield25": round(d25, 2),
                "lift_yield25_pp": round(d25 - ab25, 2),
            })

        ref_all_sub = build_reference_calibration(
            [r if (r["count"] >= 2).sum() >= 100 else pog_tables[f"{d2}_0_rep1"] for d2, r in sub_d0.items()],
            healthy_idx, k_core=k_c,
        )
        for d in ["M", "W"]:
            snap_sub = hypergeometric_subsample(cov_snaps[d], target_n, rng)
            if (snap_sub["count"] >= 2).sum() < 25:
                continue
            feat, _ = extract_ceiling_features(snap_sub, ref_all_sub, healthy_idx, chronic_vdjdb)
            feat["is_pos"] = feat["cdr3_nt"].astype(str).isin(cov_pos[d])
            sc = score_prop1_components(feat, frozen_yf15)["D_full"]
            feat["_sc"] = sc
            ab25 = float(feat.sort_values("f_core", ascending=False).head(25)["is_pos"].mean()) * 100.0
            d25 = float(feat.sort_values("_sc", ascending=False).head(25)["is_pos"].mean()) * 100.0
            rows.append({
                "cohort": "Minervina_COVID", "donor": d, "depth_N": target_n,
                "nonsing_clones": int(len(feat)),
                "abundance_yield25": round(ab25, 2),
                "prop1_yield25": round(d25, 2),
                "lift_yield25_pp": round(d25 - ab25, 2),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "prop1_downsampling_curve.csv", index=False)
    print(out_df.groupby(["cohort", "depth_N"])[["abundance_yield25", "prop1_yield25", "lift_yield25_pp"]].mean().to_string())


if __name__ == "__main__":
    main()
