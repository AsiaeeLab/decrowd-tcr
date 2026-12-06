#!/usr/bin/env python3
"""Production benchmark for DecrowdTCR (Proposition-1 Generative Bayes, zero hand-picked weights).

Computes canonical summary tables in the prop1_bayes directory under RESULTS_DIR:
  - prop1_per_donor_hits_{subfamily,omer,exact}.csv
  - prop1_ablation_summary_{subfamily,omer,exact}.csv
  - prop1_ablation_paired_tests_{subfamily,omer,exact}.csv
  - prop1_s1_orthogonal_sorts.csv
  - prop1_alice_native_parity.csv
  - prop1_tertile_summary.csv
  - prop1_headline.json
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, expit
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve()
DEPOSIT = next(
    (p for p in HERE.parents if (p / "Makefile").exists() and (p / "src").exists()),
    HERE.parents[1] / "code-deposit",
)
RESULTS_ROOT = Path(os.environ.get("RESULTS_DIR", DEPOSIT / "results"))
INPUT_DIR = Path(os.environ.get("PROP1_INPUT_DIR", DEPOSIT / "inputs" / "prop1"))
AUD_DIR = RESULTS_ROOT / "audit_r1"
OUT_DIR = RESULTS_ROOT / "prop1_bayes"


TOP_K_CAND = 1500
L2_REG = 10.0
N_PERM = 20
N_BOOT = 4000
RNG_SEED = 20261203


def donor_tail_alpha(u_top: np.ndarray) -> float:
    """Exact MLE of upper-tail exponential rate alpha_R on z_core exceedances above cutoff."""
    u_min = float(u_top.min())
    ex = u_top - u_min
    return float(len(ex) / max(float(ex.sum()), 1e-6))


def donor_tail_alpha_loo(u_top: np.ndarray) -> np.ndarray:
    """Leave-candidate-out Pareto MLE alpha_{R,-i} for each clone i in u_top."""
    n = len(u_top)
    u_min = float(u_top.min())
    ex = u_top - u_min
    tot = float(ex.sum())
    # Conditional leave-one-out at the original shortlist cutoff u_R (as in the R equation).
    return (n - 1.0) / np.maximum(tot - ex, 1e-6)


def fit_truncnorm_mle(
    x_pos_list: list[np.ndarray], u_mins: list[float], prior_precision=1.0, return_status=False
) -> tuple[float, float]:
    """Donor-balanced truncated-Normal MLE for acute responder (mu, sigma) on z >= u_R."""
    xs, us, ws = [], [], []
    for xp, um in zip(x_pos_list, u_mins):
        if len(xp) == 0:
            continue
        xs.append(xp)
        us.append(np.full(len(xp), um, dtype=np.float64))
        ws.append(np.full(len(xp), 1.0 / len(xp), dtype=np.float64))
    x = np.concatenate(xs)
    u = np.concatenate(us)
    w = np.concatenate(ws)

    def nll(par):
        mu, log_sd = par
        sd = math.exp(np.clip(log_sd, -5.0, 5.0))
        z = (x - mu) / sd
        zu = (u - mu) / sd
        ll = -0.5 * z * z - math.log(sd) - log_ndtr(-zu)
        # Canonical unit-Normal weakly informative MAP prior log(sd) ~ N(0, 1)
        return -float(np.sum(w * ll)) + 0.5 * prior_precision * (log_sd**2)

    init_mu = float(np.average(x, weights=w))
    init_sd = max(float(np.sqrt(np.average((x - init_mu) ** 2, weights=w))), 0.5)
    res = minimize(nll, [init_mu, math.log(init_sd)], method="BFGS")
    if prior_precision > 0 and not res.success:
        raise RuntimeError(f"Truncated-normal fit failed: {res.message}")
    params = float(res.x[0]), float(math.exp(np.clip(res.x[1], -5.0, 5.0)))
    return (*params, bool(res.success), str(res.message)) if return_status else params


def build_mark_matrix(df: pd.DataFrame) -> np.ndarray:
    """Zero-magic-constant mark vector:
    [I(syn>0), syn_excess, I(nbr>0), nbr_excess, I(syn>0 & nbr>0),
     healthy_chronic_hits, log_naive_share, noncanonical_outlier]
    """
    s = np.maximum(0.0, df["syn_excess"].to_numpy(dtype=np.float64))
    m = np.maximum(0.0, df["nbr_excess"].to_numpy(dtype=np.float64))
    h = df["healthy_chronic_hits"].to_numpy(dtype=np.float64)
    g = df["log_naive_share"].to_numpy(dtype=np.float64)
    o = (df["noncanonical_outlier"].to_numpy(dtype=np.float64) > 0.5).astype(np.float64)
    return np.column_stack(
        [
            (s > 0.0).astype(np.float64),
            s,
            (m > 0.0).astype(np.float64),
            m,
            ((s > 0.0) & (m > 0.0)).astype(np.float64),
            h,
            g,
            o,
        ]
    )


def shortlist(df, k):
    if f"eligible_{k}" in df:
        return np.flatnonzero(df[f"eligible_{k}"].to_numpy())
    z = df["z_core"].to_numpy()
    k = min(len(z), k)
    return np.argpartition(-z, k - 1)[:k]


def fit_prop1_bayes(
    train_recs, top_k_cand: int = TOP_K_CAND, l2: float = L2_REG, prior_precision=1.0, constant_offset=False
) -> dict:
    """Fit Proposition-1 Generative Bayes (DecrowdTCR) strictly on training donors."""
    x_pos_list, u_mins, alphas = [], [], []
    for rec in train_recs:
        df = rec["df"]
        u_all = df["z_core"].to_numpy(dtype=np.float64)
        idx = shortlist(df, top_k_cand)
        ut = u_all[idx]
        um = float(ut.min())
        alphas.append(donor_tail_alpha(ut))
        pos = df["is_positive"].to_numpy(dtype=bool)[idx]
        if pos.any():
            x_pos_list.append(ut[pos])
            u_mins.append(um)

    mu, sigma, converged, message = fit_truncnorm_mle(x_pos_list, u_mins, prior_precision, return_status=True)
    med_alpha = float(np.median(alphas))

    X_list, y_list, w_list, off_list = [], [], [], []
    for rec in train_recs:
        df = rec["df"]
        u_all = df["z_core"].to_numpy(dtype=np.float64)
        idx = shortlist(df, top_k_cand)
        sub = df.iloc[idx]
        lab = sub["label"].notna().to_numpy()
        if lab.sum() < 20 or sub["label"].sum() < 1:
            continue
        ut = u_all[idx]
        um = float(ut.min())
        a_R = med_alpha if constant_offset else donor_tail_alpha(ut)
        A_R = -0.5 * ((ut - mu) / sigma) ** 2 + a_R * (ut - um)
        A_R = A_R - float(np.median(A_R))

        X_list.append(build_mark_matrix(sub)[lab])
        y = sub["label"].to_numpy(dtype=np.float64)[lab]
        y_list.append(y)
        w_list.append(np.full(len(y), 1.0 / len(y), dtype=np.float64))
        off_list.append(A_R[lab])

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    w = np.concatenate(w_list)
    w = w * (2000.0 / w.sum())
    off = np.concatenate(off_list)

    m_mu = X.mean(axis=0)
    m_sd = np.maximum(X.std(axis=0), 1e-5)
    Xs = np.column_stack([np.ones(len(X)), (X - m_mu) / m_sd])
    bounds = [(None, None)] + [(0.0, None)] * 5 + [(None, 0.0)] * 3

    def obj(beta):
        z = off + Xs @ beta
        p = expit(z)
        nll = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))
        g = Xs.T @ (w * (p - y))
        g[1:] += l2 * beta[1:]
        return nll + 0.5 * l2 * float(np.sum(beta[1:] ** 2)), g

    res = minimize(
        obj,
        np.zeros(Xs.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-14, "gtol": 1e-9, "maxls": 50},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return {
        "burst_converged": converged,
        "burst_message": message,
        "marks_converged": bool(res.success),
        "mu": mu,
        "sigma": sigma,
        "med_alpha": med_alpha,
        "beta": res.x,
        "m_mu": m_mu,
        "m_sd": m_sd,
        "top_k_cand": top_k_cand,
    }


def score_prop1_components(
    df: pd.DataFrame, model: dict, override_alpha: float | None = None, loo: bool = False
):
    """Return full-repertoire scores for:
    - B_donor: donor-specific abundance alone; A_const: constant-tail abundance alone
    - C_const: Marks + Proposition-1 abundance with constant alpha_bar
    - D_full: Marks + Proposition-1 abundance with donor-specific alpha_R (or override_alpha / LOO)
    """
    M = len(df)
    u_all = df["z_core"].to_numpy(dtype=np.float64)
    idx = shortlist(df, model["top_k_cand"])
    ut = u_all[idx]
    um = float(ut.min())

    a_R = donor_tail_alpha(ut)
    a_bar = model["med_alpha"]
    if loo:
        a_use = donor_tail_alpha_loo(ut)
    elif override_alpha is not None:
        a_use = float(override_alpha)
    else:
        a_use = a_R

    quad = -0.5 * ((ut - model["mu"]) / model["sigma"]) ** 2
    A_const = quad + a_bar * (ut - um)
    A_donor = quad + a_use * (ut - um)

    M_mat = build_mark_matrix(df.iloc[idx])
    Xs = np.column_stack([np.ones(len(idx)), (M_mat - model["m_mu"]) / model["m_sd"]])
    mark_lr = Xs @ model["beta"]

    def _embed(vals):
        full = np.full(M, -1e6, dtype=np.float64) + 0.01 * u_all
        full[idx] = vals
        return full

    return {
        "alpha_R": a_R,
        "A_const": _embed(A_const),
        "B_donor": _embed(quad + a_R * (ut - um)),
        "C_const": _embed(A_const + mark_lr),
        "D_full": _embed(A_donor + mark_lr),
    }


def topk_hits(df: pd.DataFrame, score: np.ndarray, pos_col: str = "is_positive", k: int = 25) -> int:
    order = np.lexsort(
        (df["canon_key"].to_numpy(), -df["f_core"].to_numpy(), -np.asarray(score, dtype=np.float64))
    )
    return int(df[pos_col].to_numpy(dtype=bool)[order][:k].sum())


def cluster_boot_ci(
    vals: np.ndarray,
    clusters: np.ndarray,
    denom_per_donor: int,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
):
    uniq = np.unique(clusters)
    counts = np.array([(clusters == c).sum() for c in uniq])
    sums = np.array([vals[clusters == c].sum() for c in uniq])
    draws = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    boots = 100.0 * sums[draws].sum(axis=1) / (denom_per_donor * counts[draws].sum(axis=1))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi)


def load_inputs(unit):
    with gzip.open(INPUT_DIR / f"evaluation_{unit}.pkl.gz", "rb") as f:
        data = pickle.load(f)
    with gzip.open(INPUT_DIR / f"training_{unit}.pkl.gz", "rb") as f:
        folds = pickle.load(f)
    return data, folds


def fit_models(data, folds):
    pog, dew = data["pog"], data["dew"]
    models = {
        "pooled": fit_prop1_bayes([*pog.values(), *dew.values()]),
        "from_dew": fit_prop1_bayes(dew.values()),
        "from_pog": fit_prop1_bayes(pog.values()),
    }
    for outer, inner in folds.items():
        if outer in dew:
            train = [*pog.values(), *inner.values()]
        else:
            train = [*inner.values(), *dew.values()]
        models[outer] = fit_prop1_bayes(train)
    return models


def signed_ranks(diff, exact=False):
    """Exact conditional sign-flips for small clustered tests, asymptotic tie-corrected otherwise."""
    from scipy.stats import rankdata

    nz = np.asarray(diff)[np.asarray(diff) != 0]
    if not len(nz):
        return 1.0, 1.0
    if exact:
        ranks = np.rint(2 * rankdata(np.abs(nz))).astype(int)
        sums = np.array([0])
        for rank in ranks:
            sums = np.concatenate([sums, sums + rank])
        obs = ranks[nz > 0].sum()
        greater = (sums >= obs).mean()
        return min(1.0, 2 * min(greater, (sums <= obs).mean())), greater
    return tuple(
        float(wilcoxon(nz, alternative=alt, method="approx", correction=False).pvalue)
        for alt in ("two-sided", "greater")
    )


def model_hits(unit, data, models):
    rows, alice, native, s1, dew_sorts, hpv, thresholds = [], [], [], [], [], [], []
    for cohort, recs in (
        ("pogorelyy_yf", data["pog"].values()),
        ("dewitt_yf", data["dew"].values()),
        ("external", data["external"]),
        ("hpv", data.get("hpv", [])),
    ):
        for r in recs:
            df = r["df"]
            yf = cohort in ("pogorelyy_yf", "dewitt_yf")
            model = models[r["family"]] if yf else models["pooled"]
            comp = score_prop1_components(df, model)
            scores = {
                "A_abund": df.f_core,
                "A_refstd": df.z_core,
                "A_const": comp["A_const"],
                "B_donor": comp["B_donor"],
                "C_const": comp["C_const"],
                "D_prop1": comp["D_full"],
                "D_loo": score_prop1_components(df, model, loo=True)["D_full"],
            }
            if yf:
                transfer = "from_dew" if cohort == "pogorelyy_yf" else "from_pog"
                scores["Xfer"] = score_prop1_components(df, models[transfer])["D_full"]
            orders = {m: np.lexsort((df.canon_key, -df.f_core, -np.asarray(sc))) for m, sc in scores.items()}

            def hits(method, label, k):
                return int(df[label].to_numpy()[orders[method][:k]].sum())

            if cohort == "hpv":
                for lab in ("is_pos", "is_tet_presence2"):
                    for m in ("A_abund", "C_const", "D_prop1"):
                        hpv.append(
                            dict(
                                sample=r["sample"],
                                patient=r["patient"],
                                total_cells_N=r["total_cells_N"],
                                nonsingleton_clones=r["n_full"],
                                barcode_rule=r["barcode_rule"],
                                multi_trb_scored=r["multi_trb_scored"],
                                multi_trb_sort=r["multi_trb_sort"],
                                label=lab,
                                n_label_positive=r["counts"][lab],
                                method=m,
                                **{f"hits@{k}": hits(m, lab, k) for k in (25, 50)},
                            )
                        )
                continue
            donor = r["donor"]
            cluster = (("pog_" if cohort == "pogorelyy_yf" else "dew_") + r["family"]) if yf else donor
            row = dict(
                cohort=r.get("cohort", cohort),
                donor=donor,
                cluster=cluster,
                sets="yf15|pub79" if yf else ("ext66" if r["low_responder"] else "ext66|ext64|pub79"),
                omega=df.omega_ceiling.iloc[0],
                alpha_R=comp["alpha_R"],
            )
            for m in scores:
                for k in (25, 50):
                    row[f"{m}@{k}"] = hits(m, "is_positive", k)
            for lab, prefix in (
                [("is_vdjdb_yf", "VDJdb")]
                if yf
                else [("is_sars2_mira", "MIRA"), ("is_sars2_mira_dextramer", "MIRA_dextramer")]
            ):
                for m, tag in (("A_abund", "ab"), ("D_prop1", "D")):
                    for k in (25, 50):
                        row[f"{prefix}_{tag}@{k}"] = hits(m, lab, k)
            rows.append(row)
            if unit != "subfamily" or not yf:
                continue
            if cohort == "pogorelyy_yf":
                for threshold, lab in ((16, "positive16"), (32, "is_positive")):
                    for m in scores:
                        thresholds.append(
                            dict(
                                donor=donor,
                                fold=threshold,
                                method=m,
                                source_positives=r[f"source{threshold}"],
                                candidate_positives=r["counts"][lab],
                                **{f"hits@{k}": hits(m, lab, k) for k in (25, 50)},
                            )
                        )
                for kind in ("basic", "abundance"):
                    name = "alice_" + kind
                    raw = df["score_" + name].to_numpy()
                    for eligible in ("bundled", "shared1500"):
                        eligible_scores = (
                            raw if eligible == "bundled" else np.where(df.eligible_1500, raw, -np.inf)
                        )
                        order = np.lexsort((df.canon_key, -df.f_core, -eligible_scores))
                        if eligible == "bundled":
                            orders[name] = order
                        for k in (25, 50, 100, 200):
                            alice.append(
                                dict(
                                    donor=donor,
                                    method=name,
                                    eligibility=eligible,
                                    budget=k,
                                    hits=int(df.is_positive.to_numpy()[order[:k]].sum()),
                                    positive_scores=int((raw[order[:k]] > 0).sum()),
                                    D_hits=hits("D_prop1", "is_positive", k),
                                )
                            )
                    calls = r["native"][kind]
                    budget = calls["native_calls"]
                    native.append(
                        dict(
                            donor=donor,
                            alice=kind,
                            **calls,
                            prop1_hits_at_B=hits("D_prop1", "is_positive", budget),
                            abund_hits_at_B=hits("A_abund", "is_positive", budget),
                        )
                    )
            labels = r.get("sort_labels", [])
            for lab in labels:
                for m in orders:
                    record = dict(
                        label=lab,
                        donor=donor,
                        n_label_positive_candidates=r["counts"][lab],
                        method="D_xfer" if m == "Xfer" else m,
                        **{f"hits@{k}": hits(m, lab, k) for k in (25, 50)},
                    )
                    (s1 if donor == "S1" else dew_sorts).append(record)
    if unit == "subfamily":
        for name, table in (
            ("alice_comparison", alice),
            ("alice_native_parity", native),
            ("s1_orthogonal_sorts", s1),
            ("hpv_til", hpv),
            ("threshold_sensitivity", thresholds),
        ):
            pd.DataFrame(table).to_csv(OUT_DIR / f"prop1_{name}.csv", index=False)
        dw = pd.DataFrame(dew_sorts)
        sens = dw.groupby(["label", "method"], as_index=False).agg(
            n_donors=("donor", "size"),
            **{c: (c, "sum") for c in ("n_label_positive_candidates", "hits@25", "hits@50")},
        )
        for k in (25, 50):
            sens[f"yield@{k}_pct"] = 100 * sens[f"hits@{k}"] / (k * sens.n_donors)
        sens.to_csv(OUT_DIR / "prop1_dewitt_denominator_sensitivity.csv", index=False)
        wide = dw[dw.label == "is_facs_enriched_nobaseline"].pivot(
            index="donor", columns="method", values="hits@25"
        )
        wide.rename(
            columns={
                "A_abund": "FACS_ab@25",
                "D_xfer": "FACS_xfer@25",
                "D_prop1": "FACS_D@25",
                "C_const": "FACS_const@25",
            }
        ).to_csv(OUT_DIR / "prop1_dewitt_facs.csv")
    return pd.DataFrame(rows)


def shuffle_control(ext, model, n=2000):
    rng = np.random.default_rng(RNG_SEED)
    cohorts = {}
    for r in ext:
        if not r["low_responder"]:
            cohorts.setdefault(r["cohort"], []).append(r)
    lookup = {}
    for cohort, records in cohorts.items():
        arrays = []
        for r in records:
            df = r["df"].iloc[shortlist(r["df"], model["top_k_cand"])]
            z = df.z_core.to_numpy()
            u = z - z.min()
            marks = (build_mark_matrix(df) - model["m_mu"]) / model["m_sd"] @ model["beta"][1:]
            arrays.append(
                (df, u, marks - 0.5 * ((z - model["mu"]) / model["sigma"]) ** 2, donor_tail_alpha(z))
            )
        pairs = np.zeros((len(arrays), len(arrays), 2), dtype=int)
        for i, (df, u, base, _) in enumerate(arrays):
            for j, (_, _, _, alpha) in enumerate(arrays):
                order = np.lexsort((df.canon_key, -df.f_core, -(base + alpha * u)))[:50]
                pos = df.is_positive.to_numpy()[order]
                pairs[i, j] = [pos[:25].sum(), pos.sum()]
        lookup[cohort] = pairs
    ids = [r["donor"] for group in cohorts.values() for r in group]
    hits = np.empty((n, len(ids), 2), dtype=int)
    for b in range(n):
        offset = 0
        for pairs in lookup.values():
            size = len(pairs)
            hits[b, offset : offset + size] = pairs[np.arange(size), rng.permutation(size)]
            offset += size
    return ids, hits


def evaluate(unit):
    data, folds = load_inputs(unit)
    models = fit_models(data, folds)
    h = model_hits(unit, data, models)

    def dump(x):
        return x.tolist() if isinstance(x, np.ndarray) else x

    (OUT_DIR / f"prop1_checkpoints_{unit}.json").write_text(json.dumps(models, default=dump, indent=2) + "\n")
    ids, perms = shuffle_control(data["external"], models["pooled"])
    totals = perms.sum(axis=1)
    pd.DataFrame(totals, columns=["hits25", "hits50"]).rename_axis("permutation_zero_based").to_csv(
        OUT_DIR / f"prop1_shuffles_{unit}.csv"
    )
    for j, k in enumerate((25, 50)):
        h[f"shuffled_alpha@{k}"] = h.donor.map(dict(zip(ids, perms[:, :, j].mean(axis=0))))
    h.to_csv(OUT_DIR / f"prop1_per_donor_hits_{unit}.csv", index=False)
    tests, summary = [], []
    ext = h[h.sets.str.contains("ext64")]
    for name in ("ext64", "yf15", "pub79", "ext66"):
        sub = h[h.sets.str.contains(name)]
        for k in (25, 50):
            for m in ("A_abund", "A_refstd", "A_const", "B_donor", "C_const", "D_prop1", "D_loo"):
                values = sub[f"{m}@{k}"]
                lo, hi = cluster_boot_ci(
                    values.to_numpy(), sub.cluster.to_numpy(), k, np.random.default_rng(RNG_SEED)
                )
                summary.append(
                    dict(
                        set=name,
                        model=m,
                        budget=k,
                        n_donors=len(sub),
                        n_clusters=sub.cluster.nunique(),
                        hits=int(values.sum()),
                        yield_pct=100 * values.mean() / k,
                        ci_lo=lo,
                        ci_hi=hi,
                    )
                )
            comparisons = [("D_prop1", m) for m in ("A_abund", "A_const", "B_donor", "C_const")]
            comparisons.append(("D_loo", "C_const"))
            if name == "ext64":
                comparisons.append(("D_prop1", "shuffled_alpha"))
            for a, b in comparisons:
                sa, sb = sub[f"{a}@{k}"], sub[f"{b}@{k}"]
                dif = (sa - sb).groupby(sub.cluster).sum().to_numpy()
                p, pg = signed_ranks(dif, exact=name == "yf15")
                ci_lo, ci_hi = cluster_boot_ci(
                    (sa - sb).to_numpy(), sub.cluster.to_numpy(), k, np.random.default_rng(RNG_SEED)
                )
                tests.append(
                    dict(
                        set=name,
                        budget=k,
                        model_a=a,
                        model_b=b,
                        hits_a=sa.sum(),
                        hits_b=sb.sum(),
                        delta=dif.sum(),
                        n_donors=len(sub),
                        n_clusters=len(dif),
                        wins=int((dif > 0).sum()),
                        losses=int((dif < 0).sum()),
                        ties=int((dif == 0).sum()),
                        p_two_sided=p,
                        p_one_sided_greater=pg,
                        delta_yield_ci95_lo_pp=ci_lo,
                        delta_yield_ci95_hi_pp=ci_hi,
                    )
                )
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / f"prop1_set_summary_{unit}.csv", index=False)
    external_summary = summary[summary["set"] == "ext64"]
    wide = external_summary.pivot(
        index="model", columns="budget", values=["hits", "yield_pct", "ci_lo", "ci_hi"]
    )
    wide.columns = [
        {"hits": f"hits{k}", "yield_pct": f"yield{k}_pct", "ci_lo": f"ci{k}_lo", "ci_hi": f"ci{k}_hi"}[label]
        for label, k in wide.columns
    ]
    wide[["hits25", "hits50"]] = wide[["hits25", "hits50"]].astype(int)
    wide.to_csv(OUT_DIR / f"prop1_ablation_summary_{unit}.csv")
    pd.DataFrame(tests).to_csv(OUT_DIR / f"prop1_ablation_paired_tests_{unit}.csv", index=False)
    headline = dict(
        unit=unit,
        yf_mu=models["pooled"]["mu"],
        yf_sigma=models["pooled"]["sigma"],
        yf_med_alpha=models["pooled"]["med_alpha"],
        references=data["reference_sizes"],
    )
    for j, k in enumerate((25, 50)):
        observed = ext[f"D_prop1@{k}"].sum()
        headline.update(
            {
                f"ext64_D{k}": int(observed),
                f"ext64_shuf{k}_mean20": totals[:20, j].mean(),
                f"ext64_shuf{k}_mean2000": totals[:, j].mean(),
                f"ext64_shuf{k}_mc_p": (1 + (totals[:, j] >= observed).sum()) / (1 + len(totals)),
                f"yf15_hits{k}": int(h[h.sets.str.contains("yf15")][f"D_prop1@{k}"].sum()),
            }
        )
    pub = h[h.sets.str.contains("pub79")]
    for k in (25, 50):
        for key, column in (
            ("ab", "A_abund"),
            ("const", "C_const"),
            ("A_const", "A_const"),
            ("B_donor", "B_donor"),
            ("D_loo", "D_loo"),
            ("mira_ab", "MIRA_ab"),
            ("mira_D", "MIRA_D"),
            ("mira_dextramer_ab", "MIRA_dextramer_ab"),
            ("mira_dextramer_D", "MIRA_dextramer_D"),
        ):
            headline[f"ext64_{key}{k}"] = int(ext[f"{column}@{k}"].sum())
        headline[f"ext64_shuf{k}_mean"] = headline[f"ext64_shuf{k}_mean20"]
        for key, col in (("ab", "A_abund"), ("D", "D_prop1")):
            headline[f"pub79_{key}{k}_pct"] = 100 * pub[f"{col}@{k}"].mean() / k
            headline[f"pub79_{key}{k}_hits"] = int(pub[f"{col}@{k}"].sum())
    for prefix, cohort in (("pog", "pogorelyy_yf"), ("dew_l", "dewitt_yf")):
        for tag, column in (("", "D_prop1"), ("_xfer", "Xfer")):
            headline[f"{prefix}{tag}_y25_pct"] = 4 * h.loc[h.cohort == cohort, f"{column}@25"].mean()
    mnv = ext[ext.cohort == "minervina_covid"]
    headline["minervina_D25_pct"] = 4 * mnv["D_prop1@25"].mean()
    headline["minervina_mira50_pct"] = 2 * mnv["MIRA_D@50"].mean()
    if unit == "subfamily":
        dw = pd.read_csv(OUT_DIR / "prop1_dewitt_facs.csv")
        headline["dew_facs_y25_pct"] = 4 * dw["FACS_D@25"].mean()
        headline["dew_facs_xfer_y25_pct"] = 4 * dw["FACS_xfer@25"].mean()
        extra_analyses(data, h, models)
    return headline


def extra_analyses(data, h, models):
    from scipy.stats import spearmanr
    from scipy.stats import norm

    pub = h[h.sets.str.contains("pub79")].copy()
    ext = pub[pub.sets.str.contains("ext64")]
    pub["tertile"] = pd.qcut(pub.omega, 3, labels=["T1_low", "T2_mid", "T3_high"])
    pub["absolute_gain"] = 4 * (pub["D_prop1@25"] - pub["A_abund@25"])
    results = []
    for group, sub in pub.groupby("tertile", observed=True):
        a, d = sub["A_abund@25"], sub["D_prop1@25"]
        results.append(
            dict(
                tertile=group,
                n=len(a),
                zero_abundance=int(a.eq(0).sum()),
                ab_hits=a.sum(),
                d_hits=d.sum(),
                ab_y25=4 * a.mean(),
                c_y25=4 * sub["C_const@25"].mean(),
                d_y25=4 * d.mean(),
                gain_pp=4 * (d - a).mean(),
                mean_ratio_plus_1pp=((4 * d + 1) / (4 * a + 1)).mean(),
                mean_ratio_plus_1hit=((d + 1) / (a + 1)).mean(),
                pooled_ratio=d.sum() / a.sum(),
            )
        )
    pd.DataFrame(results).to_csv(OUT_DIR / "prop1_tertile_summary.csv", index=False)
    correlations = []
    for group, sub in (("pub79", pub), ("ext64", ext)):
        r, p = spearmanr(sub.omega, sub.alpha_R)
        correlations.append(dict(set=group, contrast="alpha vs omega", estimate=r, p=p))
    r, p = spearmanr(pub.omega, pub.absolute_gain)
    correlations.append(dict(set="pub79", contrast="gain vs omega (Spearman)", estimate=r, p=p))
    X = np.column_stack([np.ones(len(pub)), pub.omega, pd.get_dummies(pub.cohort, drop_first=True)])
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ X.T @ pub.absolute_gain.to_numpy()
    leverage = np.einsum("ij,jk,ik->i", X, inv, X)
    residual = (pub.absolute_gain.to_numpy() - X @ beta) / (1 - leverage)
    covariance = inv @ ((X * residual[:, None]).T @ (X * residual[:, None])) @ inv
    correlations.append(
        dict(
            set="pub79",
            contrast="gain vs omega (cohort-adjusted HC3)",
            estimate=beta[1],
            p=2 * norm.sf(abs(beta[1]) / np.sqrt(covariance[1, 1])),
        )
    )
    pd.DataFrame(correlations).to_csv(OUT_DIR / "prop1_correlations.csv", index=False)
    configs = [("primary", 1500, 1, 10, False)] + [
        ("cutoff", k, 1, 10, False) for k in (750, 1000, 2000, 3000)
    ]
    configs += [("prior", 1500, p, 10, False) for p in (0, 0.25, 4)] + [
        ("penalty", 1500, 1, l, False) for l in (1, 100)
    ]
    configs += [("constant-offset refit", 1500, 1, 10, True)]
    train = [*data["pog"].values(), *data["dew"].values()]
    sensitivities = []
    for what, k, prior, l2, constant in configs:
        model = fit_prop1_bayes(train, k, l2, prior, constant)
        diffs = {25: [], 50: []}
        for rec in data["external"]:
            if rec["low_responder"]:
                continue
            df = rec["df"]
            sc = score_prop1_components(df, model)
            d = score_prop1_components(df, models["pooled"])["D_full"] if constant else sc["D_full"]
            for budget in diffs:
                diffs[budget].append([topk_hits(df, x, k=budget) for x in (sc["C_const"], d)])
        for budget, pairs in diffs.items():
            c, d = np.array(pairs).T
            p, pg = signed_ranks(d - c)
            sensitivities.append(
                dict(
                    variant=what,
                    cutoff=k,
                    prior_precision=prior,
                    l2=l2,
                    budget=budget,
                    mu=model["mu"],
                    sigma=model["sigma"],
                    burst_converged=model["burst_converged"],
                    burst_message=model["burst_message"],
                    C_hits=c.sum(),
                    D_hits=d.sum(),
                    p_two_sided=p,
                    p_one_sided_greater=pg,
                )
            )
    pd.DataFrame(sensitivities).to_csv(OUT_DIR / "prop1_hyperparameter_sensitivity.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=["subfamily", "omer", "exact"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for unit in [args.unit] if args.unit else ["subfamily", "omer", "exact"]:
        headline = evaluate(unit)
        (OUT_DIR / f"prop1_headline_{unit}.json").write_text(json.dumps(headline, indent=2) + "\n")
    units = ("subfamily", "omer", "exact")
    if all((OUT_DIR / f"prop1_headline_{u}.json").exists() for u in units):
        all_h = {u: json.loads((OUT_DIR / f"prop1_headline_{u}.json").read_text()) for u in units}
        (OUT_DIR / "prop1_headline.json").write_text(json.dumps(all_h, indent=2) + "\n")


if __name__ == "__main__":
    main()
