"""Numerical verification of Propositions 1, 2, and 3 on synthetic & empirical repertoires."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .core import compute_core_ceiling_metrics
from .io_loaders import (
    discover_dewitt_subjects,
    load_pogorelyy_inventory,
    load_pogorelyy_labels,
    read_covid_canon,
    read_dewitt_canon,
    read_migec_canon,
)
from .paths import RepoPaths


def simpson_pc2(counts: np.ndarray) -> float:
    tot = float(counts.sum())
    if tot <= 0:
        return 0.0
    f = counts / tot
    return float(np.sum(f ** 2))


def verify_prop1(out_dir: Path) -> dict:
    rng = np.random.default_rng(42)
    mu1, sd1 = -6.8, 0.85
    x_min = math.log(1e-5)
    m0 = 50000
    rows = []
    for alpha in [2.6, 2.0, 1.5, 1.15]:
        x_star_theory = mu1 + alpha * (sd1 ** 2)
        h_m0 = float(np.sum(1.0 / np.arange(1, m0 + 1)))
        ex_max_theory = x_min + h_m0 / alpha
        mc_max = np.mean([x_min + rng.exponential(1.0 / alpha, size=m0).max() for _ in range(400)])
        assert abs(mc_max - ex_max_theory) < 0.12, (mc_max, ex_max_theory)
        rows.append({
            "pareto_alpha": alpha,
            "x_star_log_f": round(x_star_theory, 4),
            "f_star": float(f"{math.exp(x_star_theory):.3e}"),
            "expected_apex_log_f": round(ex_max_theory, 4),
            "mc_apex_log_f": round(float(mc_max), 4),
            "apex_minus_x_star": round(ex_max_theory - x_star_theory, 4),
            "regime": "Monotone_Top" if ex_max_theory <= x_star_theory + 0.3 else "Inverted_U_Interior_Peak",
        })
    pd.DataFrame(rows).to_csv(out_dir / "prop1_pareto_lognormal_verification.csv", index=False)
    return {"prop1_rows": rows}


def verify_prop2(out_dir: Path) -> dict:
    target = 2.0 ** (-0.5)
    lam = 1.1
    for _ in range(30):
        f_val = (1.0 + lam) * math.exp(-lam) - target
        df_val = -lam * math.exp(-lam)
        lam -= f_val / df_val
    assert abs((1.0 + lam) * math.exp(-lam) - target) < 1e-12

    rng = np.random.default_rng(7)
    f_sec = 3e-5
    m_lin = 2
    rows = []
    for n in [3000, 10000, int(round(lam / f_sec)), 100000, 250000]:
        u = n * f_sec
        p_exact = 1.0 - (((1.0 + u) * math.exp(-u)) ** m_lin)
        draws = rng.poisson(u, size=(50000, m_lin))
        p_mc = float(np.mean(np.any(draws >= 2, axis=1)))
        assert abs(p_exact - p_mc) < 0.008, (p_exact, p_mc)
        rows.append({
            "depth_N": n,
            "lambda_Nf": round(u, 4),
            "p_wave_exact": round(p_exact, 5),
            "p_wave_mc": round(p_mc, 5),
        })
    pd.DataFrame(rows).to_csv(out_dir / "prop2_collision_threshold_verification.csv", index=False)
    return {"lambda_50pct_M2": round(lam, 6), "N_50pct_at_3e-5": lam / f_sec, "N_50pct_min_integer": math.ceil(lam / f_sec), "prop2_rows": rows}


def _wave_dilution_record(cohort: str, donor: str, df_snap: pd.DataFrame, pos_nt: set) -> dict:
    is_w = df_snap["cdr3_nt"].isin(pos_nt)
    wave_cnts = df_snap.loc[is_w, "count"].to_numpy(dtype=np.float64)
    bg_cnts = df_snap.loc[~is_w, "count"].to_numpy(dtype=np.float64)
    pc2_bg = simpson_pc2(bg_cnts)
    pc2_tot = simpson_pc2(df_snap["count"].to_numpy(dtype=np.float64))
    delta = float(wave_cnts.sum() / max(bg_cnts.sum(), 1.0))
    w_norm = wave_cnts / max(wave_cnts.sum(), 1.0)
    h_w = float(np.sum(w_norm ** 2)) if len(w_norm) > 0 else 0.0
    pc2_formula = (pc2_bg + (delta ** 2) * h_w) / ((1.0 + delta) ** 2)
    assert abs(pc2_tot - pc2_formula) < 1e-11
    lhs = delta * h_w
    rhs = (2.0 + delta) * pc2_bg
    return {
        "cohort": cohort,
        "donor": donor,
        "log10_pC2_bg": round(math.log10(pc2_bg), 4),
        "log10_pC2_total": round(math.log10(pc2_tot), 4),
        "wave_influx_Delta": round(delta, 4),
        "wave_Herfindahl_HW": round(h_w, 5),
        "LHS_over_RHS": round(lhs / max(rhs, 1e-12), 4),
        "predicted_dilutes_bg": bool(lhs < rhs),
        "observed_dilutes_bg": bool(pc2_tot < pc2_bg),
        "exact_identity_error": abs(pc2_tot - pc2_formula),
    }


def verify_prop3_empirical(paths: RepoPaths, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    inv_rows = load_pogorelyy_inventory(paths)
    by_alias = {r["sample_alias"]: r["run_accession"] for r in inv_rows}
    decomp_rows, long_rows = [], []

    for d in ["P1", "P2", "Q1", "Q2", "S1", "S2"]:
        d0 = read_migec_canon(paths, by_alias[f"{d}_0_rep1"])
        d15 = read_migec_canon(paths, by_alias[f"{d}_15_rep1"])
        lbl = load_pogorelyy_labels(paths, d)
        pos_nt = set(lbl.loc[lbl["strict_positive"], "clonotype_key"])
        decomp_rows.append(_wave_dilution_record("Pogorelyy_YF", d, d15, pos_nt))
        c0 = compute_core_ceiling_metrics(d0)
        c15 = compute_core_ceiling_metrics(d15)
        long_rows.append({
            "cohort": "Pogorelyy_YF",
            "donor": d,
            "omega_day0": round(c0["omega_ceiling"], 4),
            "omega_acute": round(c15["omega_ceiling"], 4),
            "delta_omega": round(c15["omega_ceiling"] - c0["omega_ceiling"], 4),
            "net_diluted": bool(c15["omega_ceiling"] < c0["omega_ceiling"]),
        })

    dw_subjects, dw_by = discover_dewitt_subjects(paths)
    for s in dw_subjects:
        p0 = read_dewitt_canon(dw_by[s]["pbmc_0"])
        p14 = read_dewitt_canon(dw_by[s]["pbmc_14"])
        m0 = read_dewitt_canon(dw_by[s]["mem_0"])
        a14 = read_dewitt_canon(dw_by[s]["act_14"])
        act_f = a14.groupby("cdr3_nt")["count"].sum().div(max(float(a14["count"].sum()), 1.0)).to_dict()
        act_c = a14.groupby("cdr3_nt")["count"].sum().to_dict()
        p0_f = p0.groupby("cdr3_nt")["count"].sum().div(max(float(p0["count"].sum()), 1.0)).to_dict()
        m0_f = m0.groupby("cdr3_nt")["count"].sum().div(max(float(m0["count"].sum()), 1.0)).to_dict()
        pos_nt = {
            nt for nt in p14["cdr3_nt"]
            if act_c.get(nt, 0) >= 3 and act_f.get(nt, 0.0) >= 5e-5 and act_f.get(nt, 0.0) >= 8.0 * max(p0_f.get(nt, 0.0), m0_f.get(nt, 0.0))
        }
        decomp_rows.append(_wave_dilution_record("DeWitt_YF", s, p14, pos_nt))
        c0 = compute_core_ceiling_metrics(p0)
        c14 = compute_core_ceiling_metrics(p14)
        long_rows.append({
            "cohort": "DeWitt_YF",
            "donor": s,
            "omega_day0": round(c0["omega_ceiling"], 4),
            "omega_acute": round(c14["omega_ceiling"], 4),
            "delta_omega": round(c14["omega_ceiling"] - c0["omega_ceiling"], 4),
            "net_diluted": bool(c14["omega_ceiling"] < c0["omega_ceiling"]),
        })

    cov_pbmc = paths.data_dir / "minervina_covid_2021" / "beta" / "PBMC"
    for d in ["M", "W"]:
        d0 = read_covid_canon(cov_pbmc / f"{d}_F1_2019_beta.txt.gz")
        d15 = read_covid_canon(cov_pbmc / f"{d}_15_F1_beta.txt.gz")
        d15_2 = read_covid_canon(cov_pbmc / f"{d}_15_F2_beta.txt.gz")
        t2, t0_m = float(d15_2["count"].sum()), float(d0["count"].sum())
        fr2 = d15_2.groupby("cdr3_nt")["count"].sum().div(t2).to_dict()
        cr2 = d15_2.groupby("cdr3_nt")["count"].sum().to_dict()
        f0 = d0.groupby("cdr3_nt")["count"].sum().div(t0_m).to_dict()
        pos_nt = {nt for nt, c in cr2.items() if c >= 8 and fr2[nt] / max(f0.get(nt, 0.0), 0.5 / t0_m) >= 16.0}
        decomp_rows.append(_wave_dilution_record("Minervina_COVID", f"COVID_{d}", d15, pos_nt))

    df_dec = pd.DataFrame(decomp_rows)
    df_long = pd.DataFrame(long_rows)
    df_dec.to_csv(out_dir / "prop3_exact_wave_dilution_decomposition.csv", index=False)
    df_long.to_csv(out_dir / "prop3_longitudinal_day0_to_acute_omega.csv", index=False)

    exact_matches = int((df_dec["predicted_dilutes_bg"] == df_dec["observed_dilutes_bg"]).sum())
    n_wave_dilutes = int(df_dec["observed_dilutes_bg"].sum())
    high_ceil = df_long[df_long["omega_day0"] > -1.42]
    rho_long, p_long = spearmanr(df_long["omega_day0"], df_long["delta_omega"])
    stats = {
        "prop3_exact_sign_agreement": f"{exact_matches}/{len(df_dec)}",
        "prop3_n_snapshots_where_wave_dilutes_repertoire": f"{n_wave_dilutes}/{len(df_dec)}",
        "prop3_yf_net_longitudinal_dilution": f"{int(df_long['net_diluted'].sum())}/{len(df_long)}",
        "prop3_high_ceiling_dilution_rate": f"{int(high_ceil['net_diluted'].sum())}/{len(high_ceil)}",
        "prop3_spearman_omega0_vs_delta_omega": round(float(rho_long), 4),
        "prop3_spearman_p": round(float(p_long), 4),
    }
    return df_dec, df_long, stats


def run_theory_verification(paths: RepoPaths) -> Dict[str, object]:
    out_dir = paths.results_dir / "results" / "theory_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    r1 = verify_prop1(out_dir)
    r2 = verify_prop2(out_dir)
    df_dec, df_long, s3 = verify_prop3_empirical(paths, out_dir)
    payload = {**r1, **r2, **s3}
    (out_dir / "theory_summary.json").write_text(json.dumps(payload, indent=2))
    return payload
