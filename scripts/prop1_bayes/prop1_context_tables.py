"""Endpoint-specific HC3 fits, serial-alias exclusion, independent baseline checks and depth roots."""

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson, spearmanr, norm

from run_prop1_bayes_full import DEPOSIT, OUT_DIR


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = DEPOSIT / "results" / "audit_r1"
    d = pd.read_csv(audit / "cmv_construct_per_donor.csv")
    X = np.column_stack([np.ones(len(d)), d[["cmv_pos", "age", "male", "log10_templates"]]])
    inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, inv, X)
    fits = []
    for endpoint, y in (
        ("Simpson core concentration", d.omega_subfamily),
        ("top-25 core share", np.log10(d.apex25_subfamily)),
    ):
        b = inv @ X.T @ y
        res = (y - X @ b) / (1 - h)
        mat = X * res.to_numpy()[:, None]
        se = np.sqrt((inv @ mat.T @ mat @ inv)[1, 1])
        fits.append(
            dict(
                endpoint=endpoint,
                n=len(d),
                beta=b[1],
                se_hc3=se,
                ci_lo=b[1] - 1.96 * se,
                ci_hi=b[1] + 1.96 * se,
                fold=10 ** b[1],
                fold_lo=10 ** (b[1] - 1.96 * se),
                fold_hi=10 ** (b[1] + 1.96 * se),
                p=2 * norm.sf(abs(b[1] / se)),
            )
        )
    pd.DataFrame(fits).to_csv(OUT_DIR / "prop1_cmv_endpoints.csv", index=False)
    serial = pd.read_csv(DEPOSIT / "results" / "phase1_full" / "healthy_longitudinal_ceiling_stability.csv")
    overlaps = ["Daisy_33", "Daisy_34", "Daisy_35"]
    results = []
    for label, sub in (
        ("all", serial),
        ("excluding three probable aliases", serial[~serial.subject_id.isin(overlaps)]),
    ):
        rho, p = spearmanr(sub.omega_first, sub.omega_last)
        results.append(dict(set=label, n=len(sub), rho=rho, p=p))
    pd.DataFrame(results).to_csv(OUT_DIR / "prop1_serial_alias_sensitivity.csv", index=False)
    rep = pd.read_csv(audit / "replicate_decoupled_delta_omega.csv")
    rep["baseline_pair"] = np.where(rep.cohort == "Pogorelyy_YF", "day 0 rep1 / rep2", "2019 / 2018")
    rep["delta_other_acute_minus_other_baseline"] = rep.omega_acute_independent - rep.omega0_independent
    rep.to_csv(OUT_DIR / "prop1_replicate_deltas.csv", index=False)
    rr = []
    for group, d in (("all8", rep), ("Pogorelyy6", rep[rep.cohort == "Pogorelyy_YF"])):
        for x, y in (
            ("omega0_scored", "omega0_independent"),
            ("omega_acute_scored", "omega_acute_independent"),
            ("omega0_independent", "delta_coupled"),
            ("omega0_scored", "delta_other_acute_minus_other_baseline"),
        ):
            rho, p = spearmanr(d[x], d[y])
            rr.append(dict(set=group, x=x, y=y, n=len(d), rho=rho, p=p))
    pd.DataFrame(rr).to_csv(OUT_DIR / "prop1_replicate_correlations.csv", index=False)
    roots = []
    for threshold in (2, 5):

        def prob(n):
            return 1 - poisson.cdf(threshold - 1, n * 3e-5) ** 2

        root = brentq(lambda n: prob(n) - 0.5, 0, 1e6)
        n = math.ceil(root)
        roots.append(
            dict(
                min_count=threshold, continuous=root, min_integer=n, p_previous=prob(n - 1), p_at_min=prob(n)
            )
        )
    pd.DataFrame(roots).to_csv(OUT_DIR / "prop1_depth_roots.csv", index=False)


if __name__ == "__main__":
    main()
