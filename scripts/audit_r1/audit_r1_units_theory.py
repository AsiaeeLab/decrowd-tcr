#!/usr/bin/env python3
"""Audit R1: statistical-unit fixes for the lifespan atlas and T1D sensitivity, plus the
mathematical addenda (Prop. 1 interior-peak condition, overlap-generalized Simpson mixture
identity, finite-count estimator, Prop. 2 count-rule variants, Omega gate geometry).
Output: results/results/audit_r1/units_and_theory_addendum.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, poisson, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import DATA_DIR, RESULTS_DIR  # noqa: E402

P1 = RESULTS_DIR / "results" / "phase1_full"
OUT = RESULTS_DIR / "results" / "audit_r1"
T1D_TSV = Path(os.environ.get("T1D_REPERTOIRE_TSV", DATA_DIR / "stage_b_per_repertoire.tsv"))


def ols_cluster(X, y, clusters):
    xtx = np.linalg.pinv(X.T @ X)
    b = xtx @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    cl = pd.Series(np.arange(len(y))).groupby(np.asarray(clusters)).indices
    for idx in cl.values():
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    G, n, k = len(cl), len(y), X.shape[1]
    v = (G / (G - 1)) * ((n - 1) / (n - k)) * xtx @ meat @ xtx
    se = np.sqrt(np.diag(v))
    return b, se, 2 * norm.sf(np.abs(b / se))


def ols_hc3(X, y):
    xtx = np.linalg.pinv(X.T @ X)
    b = xtx @ X.T @ y
    e = y - X @ b
    h = np.clip(np.einsum("ij,jk,ik->i", X, xtx, X), 0, 1 - 1e-12)
    v = xtx @ ((X * ((e / (1 - h)) ** 2)[:, None]).T @ X) @ xtx
    se = np.sqrt(np.diag(v))
    return b, se, 2 * norm.sf(np.abs(b / se))


def lifespan_units() -> dict:
    a = pd.read_csv(P1 / "lifespan_bystander_atlas.csv")
    a["cluster"] = a["cohort"] + ":" + a["subject_id"].astype(str)
    coh = sorted(a["cohort"].unique())
    X = np.column_stack([np.ones(len(a)), a["age"]] + [(a["cohort"] == c).astype(float) for c in coh[1:]])
    b, se_cl, p_cl = ols_cluster(X, a["omega_ceiling"].to_numpy(), a["cluster"])
    _, se_h, p_h = ols_hc3(X, a["omega_ceiling"].to_numpy())
    dedup = a.sort_values(["cohort", "subject_id", "age"]).groupby(["cohort", "subject_id"], as_index=False).first()
    r_d, p_d = spearmanr(dedup["age"], dedup["omega_ceiling"])
    return {
        "n_repertoires": int(len(a)), "n_unique_donors": int(a["cluster"].nunique()),
        "per_cohort_rows_unique": {c: [int((a.cohort == c).sum()), int(a.loc[a.cohort == c, "subject_id"].nunique())] for c in coh},
        "age_slope_cohortFE": float(b[1]), "age_slope_se_donor_clustered": float(se_cl[1]), "age_slope_p_donor_clustered": float(p_cl[1]),
        "age_slope_se_hc3_rowlevel": float(se_h[1]),
        "spearman_unique_donor_rho": float(r_d), "spearman_unique_donor_p": float(p_d),
        "oldest_bin_60_74_n": int(((a.age > 60) & (a.age <= 100)).sum()),
        "oldest_bin_from_emerson": int(((a.age > 60) & (a.age <= 100) & (a.cohort == "emerson_2017")).sum()),
    }


def t1d_units() -> dict:
    d = pd.read_csv(T1D_TSV, sep="\t")
    d = d[d["selected_primary"].astype(str).isin(["True", "true", "1"])]
    out = {}
    for coh in ("rawat_c1", "karakus", "mitchell"):
        s = d[(d.cohort == coh) & d.arm.isin(["case_t1d", "control_unrelated"])]
        out[coh] = {"rows": int(len(s)), "unique_subjects": int(s["subject_id"].nunique()),
                    "missing_sex": int(s["sex"].isna().sum()), "missing_frac_nonproductive": int(s["frac_nonproductive"].isna().sum())}
    return out


# ----------------------------------------------------------------------------------------------
def theory() -> dict:
    out = {}
    # Prop. 1: interior peak iff x* = mu + alpha sigma^2 > x_min
    mu, sd, xmin = -6.8, 0.85, math.log(1e-5)
    out["prop1_manuscript_params"] = {a: {"x_star": mu + a * sd ** 2, "interior": mu + a * sd ** 2 > xmin} for a in (2.6, 2.0, 1.5, 1.15)}
    out["prop1_boundary_counterexample"] = {"xmin": 0.0, "mu": -2.0, "sigma": 0.5, "alpha": 2.0, "x_star": -2.0 + 2.0 * 0.25,
                                            "interior": False, "posterior": "monotone decreasing on support"}
    # Overlap-generalized mixture identity H1 = (H0 + 2 D <f0,w> + D^2 HW)/(1+D)^2
    rng = np.random.default_rng(7)
    max_err = 0.0
    n_valid = 0
    for _ in range(2000):
        k = rng.integers(2, 40)
        f0 = rng.dirichlet(np.ones(k) * rng.uniform(0.1, 3))
        w = rng.dirichlet(np.ones(k) * rng.uniform(0.1, 3)) * (rng.random(k) < 0.6)
        if w.sum() == 0:
            continue
        n_valid += 1
        w = w / w.sum()
        D = rng.uniform(0.01, 3)
        f1 = (f0 + D * w) / (1 + D)
        lhs = np.sum(f1 ** 2)
        rhs = (np.sum(f0 ** 2) + 2 * D * np.dot(f0, w) + D ** 2 * np.sum(w ** 2)) / (1 + D) ** 2
        max_err = max(max_err, abs(lhs - rhs))
    f0, w, D = np.array([0.9, 0.1]), np.array([1.0, 0.0]), 0.1
    H0, HW, J = float(np.sum(f0 ** 2)), float(np.sum(w ** 2)), float(np.dot(f0, w))
    out["overlap_identity"] = {
        "max_abs_error_2000_random": max_err, "n_attempted": 2000, "n_valid": n_valid,
        "counterexample": {"H0": H0, "H1_true": (H0 + 2 * D * J + D ** 2 * HW) / (1 + D) ** 2,
                           "H1_disjoint_formula": (H0 + D ** 2 * HW) / (1 + D) ** 2},
        "dilution_condition": "2<f0,w> + Delta*HW < (2 + Delta)*H0",
    }
    # Finite-count unbiased estimator for disjoint partitions
    def U(c):
        c = np.asarray(c, float); n = c.sum()
        return float(np.sum(c * (c - 1)) / (n * (n - 1)))
    bg, wv = [2, 2], [2, 2]
    n0, nW = sum(bg), sum(wv)
    out["finite_count_U"] = {"U0": U(bg), "UW": U(wv), "U_total": U(bg + wv),
                             "U_total_formula": (n0 * (n0 - 1) * U(bg) + nW * (nW - 1) * U(wv)) / ((n0 + nW) * (n0 + nW - 1)),
                             "plugin_substitution_wrong": (U(bg) + (nW / n0) ** 2 * U(wv)) / (1 + nW / n0) ** 2}
    # Prop. 2 variants
    f = 3e-5
    p2 = lambda N, r=2, M=2: 1 - poisson.cdf(r - 1, N * f) ** M
    out["prop2"] = {
        "N50_count2_M2": brentq(lambda N: p2(N) - 0.5, 1e3, 1e6),
        "N50_count5_M2": brentq(lambda N: p2(N, 5) - 0.5, 1e3, 1e7),
        "p_count5_at_N50_count2": p2(brentq(lambda N: p2(N) - 0.5, 1e3, 1e6), 5),
        "inflection_lambda_M2": 1 / math.sqrt(2),
        "joint_primary_capture_N3000": {"conditional": p2(3000), "joint_with_primary_count2": p2(3000) * (1 - poisson.cdf(1, 3000 * f))},
        "depth_grid_span_log10": math.log10(250000 / 3000),
    }
    out["omega_gate"] = {"inverse_concentration_at_-2.35": 10 ** 2.35,
                         "uniform_core_max_size_opening_gate": int(math.floor(10 ** 2.35))}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"lifespan": lifespan_units(), "t1d": t1d_units(), "theory": theory()}
    (OUT / "units_and_theory_addendum.json").write_text(json.dumps(res, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    print(json.dumps(res, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))


if __name__ == "__main__":
    main()
