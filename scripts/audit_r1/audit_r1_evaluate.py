#!/usr/bin/env python3
"""Audit R1, stage 2: nested A -> B -> C -> D ablation, fixed-weight rule vs learned score,
leave-candidate-out Omega, shuffled/constant Omega controls, exact integer Top-25/Top-50 hit
vectors with donor/family-clustered uncertainty, denominator-free label checks, ALICE parity.

Model ladder (identical candidate universe, labels, IPW sampling, L2 = 5, solver and folds as the
published learned score; YF folds hold out the whole monozygotic twin family / DeWitt donor;
external COVID-19 donors are scored by the model fitted on all 15 YF donors):
  A   abundance (raw core frequency) and reference-standardized abundance z
  B   abundance-only curvature: z + (z-2)_+^2            [B_flex: z + four hinge-squared terms]
  C   B + reference-adjusted convergence W + healthy-sharing terms (no Omega)
  C_const  C + apex curvature with Omega fixed at the YF-development median (generic curvature)
  C_shuf   C + apex curvature with Omega permuted across donors within cohort
  D   C + repertoire-specific Omega x apex interaction  (published learned score)
  D_LOO / D_LNO   D with Omega recomputed leaving the candidate / its convergent neighborhood out
Fixed-weight rule (published coefficients, no supervised fitting): FW_C (no Omega term),
FW_Cconst (constant Omega), FW_D (published), FW_D_LOO / FW_D_LNO / FW_D_shuf.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import RESULTS_DIR, MODEL_COLS  # noqa: E402

AUD = RESULTS_DIR / "results" / "audit_r1"
P1_DIR = RESULTS_DIR / "results" / "phase1_full"
BUDGETS = (25, 50)
RNG_SEED = 20261120
N_BOOT = 10000
N_PERM = 20

BASE_FW = {"z_core": 1.0, "syn_excess": 1.2, "nbr_excess": 0.75, "log_naive_share": 0.15,
           "healthy_chronic_hits": -0.9, "noncanonical_outlier": -0.4}
C_COLS = [c for c in MODEL_COLS if c != "ceiling_solitary_apex"]
NO_CEIL_PUBLISHED = ["z_core", "syn_excess", "nbr_excess", "log_naive_share", "healthy_chronic_hits", "noncanonical_outlier"]
BOUNDS = {"z_core": (0.0, None), "apex_z_sq": (None, 0.0), "ceiling_solitary_apex": (None, 0.0),
          "ceil_const": (None, 0.0), "ceil_shuf": (None, 0.0), "ceil_loo": (None, 0.0), "ceil_lno": (None, 0.0),
          "syn_excess": (0.0, None), "nbr_excess": (0.0, None), "healthy_chronic_hits": (None, 0.0),
          "noncanonical_outlier": (None, 0.0)}
LEARNED = {
    "L_B": ["z_core", "apex_z_sq"],
    "L_Bflex": ["z_core", "h0", "h1", "h2", "h3"],
    "L_C": C_COLS,
    "L_Cconst": C_COLS + ["ceil_const"],
    "L_D": MODEL_COLS,
    "L_D_LOO": C_COLS + ["ceil_loo"],
    "L_D_LNO": C_COLS + ["ceil_lno"],
    "L_NoCeil_published": NO_CEIL_PUBLISHED,
}
FLEX_FREE = {"h0", "h1", "h2", "h3"}


# ----------------------------------------------------------------------------------------------
def fit_logit(train_dfs, cols, l2=5.0):
    """Exactly the published IPW-weighted, sign-constrained, L2 logistic solver, for any column set."""
    X_list, y_list, w_list = [], [], []
    rng = np.random.default_rng(20261118)
    for df in train_dfs:
        lab = df[df["label"].notna()].sort_values("f_core", ascending=False).reset_index(drop=True)
        if len(lab) < 20 or lab["label"].sum() < 1:
            continue
        top = lab.iloc[:1500].copy()
        top["_ipw"] = 1.0
        rest = lab.iloc[1500:]
        if len(rest) > 3500:
            idx = rng.choice(len(rest), size=3500, replace=False)
            tail = rest.iloc[idx].copy()
            tail["_ipw"] = len(rest) / 3500.0
        else:
            tail = rest.copy()
            tail["_ipw"] = 1.0
        comb = pd.concat([top, tail], ignore_index=True)
        w = comb["_ipw"].to_numpy(dtype=np.float64)
        X_list.append(comb[cols].to_numpy(dtype=np.float64))
        y_list.append(comb["label"].to_numpy(dtype=np.float64))
        w_list.append(w / w.sum())
    X, y, w = np.vstack(X_list), np.concatenate(y_list), np.concatenate(w_list)
    w = w * (2000.0 / w.sum())
    mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-5)
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    bounds = [(None, None)] + [(None, None) if c in FLEX_FREE else BOUNDS.get(c, (None, None)) for c in cols]

    def lg(beta):
        z = np.clip(Xs @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))))
        g = Xs.T @ (w * (p - y))
        g[1:] += l2 * beta[1:]
        return nll + 0.5 * l2 * float(np.sum(beta[1:] ** 2)), g

    res = minimize(lg, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    return {"cols": list(cols), "beta": res.x, "mu": mu, "sd": sd,
            "raw_slopes": {c: float(res.x[i + 1] / sd[i]) for i, c in enumerate(cols)}}


def predict(df, model):
    X = df[model["cols"]].to_numpy(dtype=np.float64)
    return np.clip(np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]]) @ model["beta"], -30, 30)


def topk_hits(df, score, pos_col, budgets=BUDGETS):
    order = np.lexsort((df["canon_key"].to_numpy(), -df["f_core"].to_numpy(), -np.asarray(score, dtype=np.float64)))
    pos = df[pos_col].to_numpy(dtype=bool)[order]
    return {b: int(pos[:b].sum()) for b in budgets}


# ----------------------------------------------------------------------------------------------
def add_derived(df, omega_const_shift):
    sol = np.exp(-1.5 * df["wave_excess"].to_numpy(dtype=np.float64))
    a2 = df["apex_z_sq"].to_numpy(dtype=np.float64)
    df["solitary"] = sol
    df["ceil_const"] = a2 * omega_const_shift * sol
    for tag, col in (("loo", "omega_loo"), ("lno", "omega_lno")):
        om = df[col].to_numpy(dtype=np.float64)
        df[f"ceil_{tag}"] = a2 * np.where(np.isfinite(om), np.maximum(0.0, om + 2.35), 0.0) * sol
    z = df["z_core"].to_numpy(dtype=np.float64)
    for k in range(4):
        df[f"h{k}"] = np.maximum(0.0, z - k) ** 2
    base = sum(w * df[c].to_numpy(dtype=np.float64) for c, w in BASE_FW.items())
    df["fw_C"] = base
    df["fw_Cconst"] = base - 0.35 * df["ceil_const"]
    df["fw_D"] = base - 0.35 * df["ceiling_solitary_apex"].to_numpy(dtype=np.float64)
    df["fw_D_LOO"] = base - 0.35 * df["ceil_loo"]
    df["fw_D_LNO"] = base - 0.35 * df["ceil_lno"]
    df["fw_B"] = z - 0.35 * omega_const_shift * a2
    assert np.allclose(df["fw_D"], df["score_ceiling_prior"], atol=1e-8), "fixed-weight rule mismatch"


def set_shuffled(dfs, omegas, perm):
    for df, om in zip(dfs, omegas[perm]):
        shift = max(0.0, om + 2.35) if math.isfinite(om) else 0.0
        df["ceil_shuf"] = df["apex_z_sq"].to_numpy(dtype=np.float64) * shift * df["solitary"].to_numpy()
        base = df["fw_C"].to_numpy()
        df["fw_D_shuf"] = base - 0.35 * df["ceil_shuf"]


# ----------------------------------------------------------------------------------------------
def wilcox_p(diff, alternative):
    diff = np.asarray(diff, dtype=float)
    if np.all(diff == 0):
        return float("nan")
    return float(wilcoxon(diff, alternative=alternative).pvalue)


def cluster_boot_ci(diff, clusters, rng, n=N_BOOT):
    diff = np.asarray(diff, dtype=float)
    cl = pd.Series(diff).groupby(np.asarray(clusters))
    sums = cl.sum().to_numpy()
    sizes = cl.size().to_numpy()
    k = len(sums)
    idx = rng.integers(0, k, size=(n, k))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(tab, a, b, budget, clusters, rng, label):
    x = tab[f"{a}@{budget}"].to_numpy(dtype=float)
    y = tab[f"{b}@{budget}"].to_numpy(dtype=float)
    d = x - y
    cl = pd.Series(d).groupby(np.asarray(clusters)).sum().to_numpy()
    lo, hi = cluster_boot_ci(d, clusters, rng)
    return {"set": label, "budget": budget, "model": a, "comparator": b, "n_donors": len(d),
            "n_clusters": int(len(np.unique(clusters))), "hits_model": float(x.sum()), "hits_comparator": float(y.sum()),
            "delta_hits": float(d.sum()), "mean_delta_per_donor": float(d.mean()), "boot95_lo": lo, "boot95_hi": hi,
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum()),
            "wilcoxon_p_two_sided": wilcox_p(d, "two-sided"), "wilcoxon_p_greater": wilcox_p(d, "greater"),
            "cluster_wilcoxon_p_two_sided": wilcox_p(cl, "two-sided"), "cluster_wilcoxon_p_greater": wilcox_p(cl, "greater")}


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=os.environ.get("CEILING_V_MODE", "subfamily"))
    ap.add_argument("--perms", type=int, default=N_PERM)
    args = ap.parse_args()
    sfx = "" if args.mode == "subfamily" else f"_{args.mode}"
    with open(AUD / f"features_{args.mode}.pkl", "rb") as fh:
        P = pickle.load(fh)
    rng = np.random.default_rng(RNG_SEED)

    pog_ids = ["P1", "P2", "Q1", "Q2", "S1", "S2"]
    pog = {d: P["pog"][d]["df"] for d in pog_ids}
    dew_ids = sorted(P["dew"])
    dew = {s: P["dew"][s]["df"] for s in dew_ids}
    ext = list(P["minervina"]) + sorted(P["immunecode"], key=lambda r: r["donor"])
    hpv = P["hpv"]

    # Generic-curvature constant: median Omega shift over the 15 YF development donors only.
    yf_omegas = [P["pog"][d]["meta"]["omega_ceiling"] for d in pog_ids] + [P["dew"][s]["meta"]["omega_ceiling"] for s in dew_ids]
    omega_const_shift = float(np.median([max(0.0, o + 2.35) for o in yf_omegas]))
    for df in list(pog.values()) + list(dew.values()) + [e["df"] for e in ext] + [h["df"] for h in hpv]:
        add_derived(df, omega_const_shift)

    # ---------------------------------------------------- learned models: CV for YF, frozen for external
    yf_scores = {d: {} for d in pog_ids + dew_ids}
    ext_scores = {e["donor"]: {} for e in ext}
    frozen = {}
    for name, cols in LEARNED.items():
        full = fit_logit(list(pog.values()) + list(dew.values()), cols)
        frozen[name] = full
        for e in ext:
            ext_scores[e["donor"]][name] = predict(e["df"], full)
        for d in pog_ids:
            m = fit_logit([pog[d2] for d2 in pog_ids if d2[0] != d[0]] + list(dew.values()), cols)
            yf_scores[d][name] = predict(pog[d], m)
        for s in dew_ids:
            m = fit_logit(list(pog.values()) + [dew[s2] for s2 in dew_ids if s2 != s], cols)
            yf_scores[s][name] = predict(dew[s], m)

    fixed = ["fw_B", "fw_C", "fw_Cconst", "fw_D", "fw_D_LOO", "fw_D_LNO"]

    def score_of(donor, df, name):
        if name == "A_abundance":
            return df["f_core"].to_numpy()
        if name == "A_refstd":
            return df["z_core"].to_numpy()
        if name.startswith("fw_"):
            return df[name].to_numpy()
        if name.startswith("alice_"):
            return df[f"score_{name}"].to_numpy()
        src = yf_scores if donor in yf_scores else ext_scores
        return src[donor][name]

    model_names = ["A_abundance", "A_refstd"] + list(LEARNED) + fixed

    rows = []
    def add_rows(cohort, donor, cluster, df, set_tags, n_pos, low):
        rec = {"cohort": cohort, "donor": donor, "cluster": cluster, "sets": "|".join(set_tags),
               "n_positives": n_pos, "low_responder": low, "omega": float(df["omega_ceiling"].iloc[0])}
        for nm in model_names:
            h = topk_hits(df, score_of(donor, df, nm), "is_positive")
            for b in BUDGETS:
                rec[f"{nm}@{b}"] = h[b]
            if "is_sars2_mira" in df.columns:
                hm = topk_hits(df, score_of(donor, df, nm), "is_sars2_mira")
                for b in BUDGETS:
                    rec[f"mira:{nm}@{b}"] = hm[b]
        rows.append(rec)

    for d in pog_ids:
        add_rows("pogorelyy_yf", d, f"fam_{d[0]}", pog[d], ["yf15", "pub79"], int(pog[d]["is_positive"].sum()), False)
    for s in dew_ids:
        add_rows("dewitt_yf", s, s, dew[s], ["yf15", "pub79"], int(dew[s]["is_positive"].sum()), False)
    for e in ext:
        tags = ["ext66"] + ([] if e["low_responder"] else ["ext64", "pub79"])
        add_rows(e["cohort"], e["donor"], e["donor"], e["df"], tags, e["n_positives"], e["low_responder"])
    hits = pd.DataFrame(rows)

    # ---------------------------------------------------- shuffled-Omega controls (within cohort)
    groups = {}
    for i, r in hits.iterrows():
        groups.setdefault(r["cohort"], []).append(i)
    all_dfs = [pog[d] for d in pog_ids] + [dew[s] for s in dew_ids] + [e["df"] for e in ext]
    omegas = np.array([float(df["omega_ceiling"].iloc[0]) for df in all_dfs])
    shuf_acc = {f"{nm}@{b}": np.zeros(len(all_dfs)) for nm in ("L_Cshuf", "fw_D_shuf") for b in BUDGETS}
    shuf_acc.update({f"mira:{nm}@{b}": np.zeros(len(all_dfs)) for nm in ("L_Cshuf", "fw_D_shuf") for b in BUDGETS})
    shuf_totals = []
    for p_i in range(args.perms):
        perm = np.arange(len(all_dfs))
        for coh, idxs in groups.items():
            perm[idxs] = rng.permutation(idxs)
        set_shuffled(all_dfs, omegas, perm)
        cols = C_COLS + ["ceil_shuf"]
        full = fit_logit(list(pog.values()) + list(dew.values()), cols)
        sc = {}
        for d in pog_ids:
            sc[d] = predict(pog[d], fit_logit([pog[d2] for d2 in pog_ids if d2[0] != d[0]] + list(dew.values()), cols))
        for s in dew_ids:
            sc[s] = predict(dew[s], fit_logit(list(pog.values()) + [dew[s2] for s2 in dew_ids if s2 != s], cols))
        for e in ext:
            sc[e["donor"]] = predict(e["df"], full)
        tot = {}
        for j, r in hits.iterrows():
            df = all_dfs[j]
            for nm, s_ in (("L_Cshuf", sc[r["donor"]]), ("fw_D_shuf", df["fw_D_shuf"].to_numpy())):
                h = topk_hits(df, s_, "is_positive")
                for b in BUDGETS:
                    shuf_acc[f"{nm}@{b}"][j] += h[b] / args.perms
                if "is_sars2_mira" in df.columns:
                    hm = topk_hits(df, s_, "is_sars2_mira")
                    for b in BUDGETS:
                        shuf_acc[f"mira:{nm}@{b}"][j] += hm[b] / args.perms
                if "ext64" in r["sets"]:
                    tot[f"{nm}@25"] = tot.get(f"{nm}@25", 0) + h[25]
        shuf_totals.append({"perm": p_i, **tot})
    for k, v in shuf_acc.items():
        hits[k] = v
    model_names_all = model_names + ["L_Cshuf", "fw_D_shuf"]
    pd.DataFrame(shuf_totals).to_csv(AUD / f"shuffled_omega_permutation_totals{sfx}.csv", index=False)
    hits.to_csv(AUD / f"per_donor_integer_hits{sfx}.csv", index=False)

    # ---------------------------------------------------- summaries and paired comparisons
    sets = {"yf15": "15 YF development donors (3 twin families + 9 DeWitt)", "ext64": "64 external COVID-19 (published)",
            "ext66": "66 external COVID-19 (all Jaccard-passing pairs)", "pub79": "79 donors (15 YF CV + 64 external)"}
    summ, comps = [], []
    pairs = [("L_B", "A_abundance"), ("L_C", "L_B"), ("L_Cconst", "L_C"), ("L_D", "L_C"), ("L_D", "L_Cconst"),
             ("L_D", "L_Cshuf"), ("L_D", "L_B"), ("L_D", "A_abundance"), ("L_D", "L_NoCeil_published"),
             ("L_D_LOO", "L_C"), ("L_D_LNO", "L_C"), ("L_D_LOO", "L_D"), ("L_Bflex", "L_B"), ("L_D", "L_Bflex"),
             ("fw_C", "A_abundance"), ("fw_Cconst", "fw_C"), ("fw_D", "fw_C"), ("fw_D", "fw_Cconst"), ("fw_D", "fw_D_shuf"),
             ("fw_D", "A_abundance"), ("fw_D_LOO", "fw_C"), ("fw_D_LNO", "fw_C"), ("fw_D", "L_D"), ("fw_B", "A_abundance")]
    for tag, desc in sets.items():
        sub = hits[hits["sets"].str.contains(tag)].reset_index(drop=True)
        for nm in model_names_all:
            rec = {"set": tag, "description": desc, "n_donors": len(sub), "model": nm}
            for b in BUDGETS:
                rec[f"hits@{b}"] = float(sub[f"{nm}@{b}"].sum())
                rec[f"yield@{b}_pct"] = 100.0 * float(sub[f"{nm}@{b}"].sum()) / (b * len(sub))
                if f"mira:{nm}@{b}" in sub.columns and tag.startswith("ext"):
                    rec[f"mira_hits@{b}"] = float(sub[f"mira:{nm}@{b}"].sum())
            summ.append(rec)
        for a, b_ in pairs:
            for b in BUDGETS:
                comps.append(compare(sub, a, b_, b, sub["cluster"].to_numpy(), rng, tag))
        if tag.startswith("ext"):
            for a, b_ in (("fw_D", "A_abundance"), ("L_D", "A_abundance"), ("fw_D", "fw_C"), ("L_D", "L_C"), ("fw_D", "fw_Cconst")):
                for b in BUDGETS:
                    sub2 = sub.rename(columns={f"mira:{a}@{b}": f"MIRA_{a}@{b}", f"mira:{b_}@{b}": f"MIRA_{b_}@{b}"})
                    comps.append(compare(sub2, f"MIRA_{a}", f"MIRA_{b_}", b, sub["cluster"].to_numpy(), rng, f"{tag}_MIRA"))
    summ_df = pd.DataFrame(summ)
    comp_df = pd.DataFrame(comps)
    summ_df.to_csv(AUD / f"nested_ablation_summary{sfx}.csv", index=False)
    comp_df.to_csv(AUD / f"nested_ablation_paired_tests{sfx}.csv", index=False)

    # frozen checkpoints (coefficients fitted on all 15 YF donors)
    ckpt = {nm: {"cols": m["cols"], "beta": m["beta"].tolist(), "mu": m["mu"].tolist(), "sd": m["sd"].tolist(),
                 "raw_slopes": m["raw_slopes"]} for nm, m in frozen.items()}
    ckpt["_fixed_weight_rule"] = {"coefficients": {**BASE_FW, "ceiling_solitary_apex": -0.35},
                                  "omega_threshold": -2.35, "apex_z_threshold": 2.0, "solitary_decay": 1.5,
                                  "nbr_weight_in_wave": 0.7, "k_core": 1000}
    ckpt["_omega_const_shift_yf_median"] = omega_const_shift
    (AUD / f"frozen_model_checkpoints{sfx}.json").write_text(json.dumps(ckpt, indent=2))

    if args.mode != "subfamily":
        print(summ_df[summ_df["set"].isin(["ext64", "yf15"])][["set", "model", "hits@25", "hits@50"]].to_string(index=False))
        return

    # ---------------------------------------------------- S1: corrected endpoints and denominator decoupling
    s1 = pog["S1"]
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
    s1_methods = ["A_abundance", "A_refstd", "alice_alice_basic", "alice_alice_abundance", "L_B", "L_C", "L_Cconst", "L_D",
                  "L_D_LOO", "fw_C", "fw_Cconst", "fw_D", "fw_D_LOO"]
    s1_rows = []
    for lname, lab in s1_labels.items():
        s1[f"_lab_{lname}"] = lab.to_numpy(dtype=bool)
        for nm in s1_methods:
            sname = nm.replace("alice_alice_", "alice_")
            h = topk_hits(s1, score_of("S1", s1, sname), f"_lab_{lname}")
            s1_rows.append({"label": lname, "n_label_positive_candidates": int(lab.sum()), "method": sname,
                            "hits@25": h[25], "hits@50": h[50]})
    pd.DataFrame(s1_rows).to_csv(AUD / "s1_endpoint_denominator_sensitivity.csv", index=False)

    # ---------------------------------------------------- DeWitt Track B and HPV denominator-free labels
    dw_rows = []
    for lname in ("is_positive", "is_facs_enriched_nobaseline", "is_facs_presence3", "is_vdjdb_yf"):
        for nm in ["A_abundance", "A_refstd", "L_B", "L_C", "L_Cconst", "L_D", "fw_C", "fw_Cconst", "fw_D"]:
            tot = {25: 0, 50: 0}
            npos = 0
            for s in dew_ids:
                h = topk_hits(dew[s], score_of(s, dew[s], nm), lname)
                tot[25] += h[25]; tot[50] += h[50]
                npos += int(dew[s][lname].sum())
            dw_rows.append({"label": lname, "n_donors": len(dew_ids), "n_label_positive_candidates": npos, "method": nm,
                            "hits@25": tot[25], "hits@50": tot[50]})
    pd.DataFrame(dw_rows).to_csv(AUD / "dewitt_label_denominator_sensitivity.csv", index=False)

    hpv_rows = []
    for h_ in hpv:
        df = h_["df"]
        for lname in ("is_pos", "is_tet_presence2"):
            for nm in ["A_abundance", "fw_C", "fw_Cconst", "fw_D"]:
                hh = topk_hits(df, df["f_core"].to_numpy() if nm == "A_abundance" else df[nm].to_numpy(), lname)
                hpv_rows.append({"sample": h_["sample"], "patient": h_["patient"], "total_cells_N": h_["total_cells_N"],
                                 "nonsingleton_clones": len(df), "label": lname, "n_label_positive": int(df[lname].sum()),
                                 "method": nm, "hits@25": hh[25], "hits@50": hh[50]})
    pd.DataFrame(hpv_rows).to_csv(AUD / "hpv_til_label_denominator_sensitivity.csv", index=False)

    # ---------------------------------------------------- rank-bin profiles under denominator-free labels
    bins = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 500), (501, 1000)]
    def rank_profile(dfs, lab, name):
        out = []
        for lo, hi in bins:
            vals = []
            for df in dfs:
                o = np.lexsort((df["canon_key"].to_numpy(), -df["f_core"].to_numpy()))
                seg = df[lab].to_numpy(dtype=bool)[o][lo - 1:hi]
                if len(seg):
                    vals.append(100.0 * seg.mean())
            out.append({"track": name, "rank_bin": f"{lo}-{hi}", "positive_pct": float(np.mean(vals)) if vals else np.nan})
        return out
    rp = []
    rp += rank_profile([dew[s] for s in dew_ids], "is_facs_presence3", "DeWitt_D14_activated_sort_presence_c3")
    rp += rank_profile([dew[s] for s in dew_ids], "is_facs_enriched_nobaseline", "DeWitt_TrackB_archived_5x")
    rp += rank_profile([dew[s] for s in dew_ids], "is_positive", "DeWitt_TrackA")
    rp += rank_profile([s1], "_lab_dext2y_presence_c1", "S1_dextramer_2y_presence_c1")
    rp += rank_profile([s1], "_lab_facsD15_presence_c3", "S1_D15_FACS_presence_c3")
    rp += rank_profile([s1], "_lab_facsD15_vs_D15rep2", "S1_D15_FACS_vs_rep2")
    rp += rank_profile([pog[d] for d in pog_ids], "is_positive", "Pogorelyy_TrackA")
    rp += rank_profile([e["df"] for e in ext if e["cohort"] != "minervina_covid" and not e["low_responder"]], "is_sars2_mira", "ImmuneCODE_MIRA_match")
    rp += rank_profile([h_["df"] for h_ in hpv], "is_tet_presence2", "HPV_TIL_tetramer_presence_c2")
    rp_df = pd.DataFrame(rp)
    rp_df.to_csv(AUD / "rank_bin_profiles_denominator_free.csv", index=False)

    # ---------------------------------------------------- ALICE native-threshold parity (Pogorelyy)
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
            # Official ALICE.R select_sign: BH q < 0.001 over D > 2 & space != 0 (pooled and per-VJ stratum)
            called_pooled = set()
            if n:
                o = np.argsort(pvals)
                q = pvals[o] * n / np.arange(1, n + 1)
                q = np.minimum.accumulate(q[::-1])[::-1]
                called_pooled = set(ev["aa_vj_key"].to_numpy()[o][q < 1e-3])
            called_vj = set()
            for _, g_vj in ev.groupby("vj_stratum", sort=False):
                pv = np.exp(-g_vj[f"alice_{kind}"].to_numpy(dtype=float))
                m_vj = len(pv)
                if m_vj:
                    ov = np.argsort(pv)
                    qv = np.minimum.accumulate((pv[ov] * m_vj / np.arange(1, m_vj + 1))[::-1])[::-1]
                    called_vj.update(g_vj["aa_vj_key"].to_numpy()[ov][qv < 1e-3])
            for bh_scope, called in (("pooled_Dgt2", called_pooled), ("per_VJ_stratum", called_vj)):
                is_call = df["alice_aa_vj_key"].isin(called).to_numpy()
                n_call = int(is_call.sum())
                hits_call = int((is_call & df["is_positive"].to_numpy(dtype=bool)).sum())
                lab_call = int((is_call & df["label"].notna().to_numpy()).sum())
                rec = {"donor": d, "alice": kind, "bh_scope": bh_scope, "n_tests_Dgt2": n,
                       "native_calls_BH_q<0.001": n_call, "native_call_hits": hits_call,
                       "native_call_yield_pct": (100.0 * hits_call / n_call) if n_call else np.nan,
                       "native_call_labeled": lab_call,
                       "native_labeled_precision": hits_call / lab_call if lab_call else np.nan,
                       "n_positive_candidates": int(df["is_positive"].sum())}
                for nm in ("L_D", "fw_D", "A_abundance"):
                    rec[f"{nm}_hits_at_matched_budget"] = topk_hits(df, score_of(d, df, nm), "is_positive", (n_call,))[n_call] if n_call else 0
                h = topk_hits(df, df[f"score_alice_{kind}"].to_numpy(), "is_positive")
                rec["fixed_budget_completion_hits@25"] = h[25]
                rec["fixed_budget_completion_hits@50"] = h[50]
                al_rows.append(rec)
    pd.DataFrame(al_rows).to_csv(AUD / "alice_native_threshold_parity.csv", index=False)

    # ---------------------------------------------------- replicate-decoupled Delta Omega
    ro = []
    for d in pog_ids:
        r = P["pog"][d]["replicate_omega"]
        ro.append({"cohort": "Pogorelyy_YF", "donor": d, "omega0_scored": r["omega_0_rep1"], "omega0_independent": r["omega_0_rep2"],
                   "omega_acute_scored": r["omega_15_rep1"], "omega_acute_independent": r["omega_15_rep2"]})
    for e in P["minervina"]:
        r = e["replicate_omega"]
        ro.append({"cohort": "Minervina_COVID", "donor": e["donor"], "omega0_scored": r["omega_pre19"], "omega0_independent": r["omega_pre18"],
                   "omega_acute_scored": r["omega_15_rep1"], "omega_acute_independent": r["omega_15_rep2"]})
    ro = pd.DataFrame(ro)
    ro["delta_coupled"] = ro["omega_acute_scored"] - ro["omega0_scored"]
    ro["delta_independent_acute"] = ro["omega_acute_independent"] - ro["omega0_scored"]
    ro.to_csv(AUD / "replicate_decoupled_delta_omega.csv", index=False)
    rho_c, p_c = spearmanr(ro["omega0_scored"], ro["delta_coupled"])
    rho_d, p_d = spearmanr(ro["omega0_independent"], ro["delta_coupled"])
    rho_r, p_r = spearmanr(ro["omega0_scored"], ro["omega0_independent"])
    rho_a, p_a = spearmanr(ro["omega_acute_scored"], ro["omega_acute_independent"])

    # ---------------------------------------------------- headline JSON
    def S(tag, nm, b=25):
        r = summ_df[(summ_df["set"] == tag) & (summ_df["model"] == nm)].iloc[0]
        return float(r[f"hits@{b}"])
    def C(tag, a, b_, b=25):
        r = comp_df[(comp_df["set"] == tag) & (comp_df["model"] == a) & (comp_df["comparator"] == b_) & (comp_df["budget"] == b)].iloc[0]
        return {k: (float(r[k]) if isinstance(r[k], (float, np.floating, int, np.integer)) else r[k]) for k in
                ("delta_hits", "mean_delta_per_donor", "boot95_lo", "boot95_hi", "wins", "ties", "losses",
                 "wilcoxon_p_two_sided", "wilcoxon_p_greater", "cluster_wilcoxon_p_two_sided")}
    head = {"omega_const_shift_yf_median": omega_const_shift, "n_ext64": int(hits["sets"].str.contains("ext64").sum()),
            "n_ext66": int(hits["sets"].str.contains("ext66").sum()), "n_yf15": int(hits["sets"].str.contains("yf15").sum())}
    for tag in sets:
        for nm in model_names_all:
            for b in BUDGETS:
                head[f"{tag}:{nm}@{b}"] = S(tag, nm, b)
    for tag in ("ext64", "ext66", "yf15", "pub79"):
        for a, b_ in pairs:
            for b in BUDGETS:
                head[f"{tag}:{a}_vs_{b_}@{b}"] = C(tag, a, b_, b)
    head["replicate_delta_omega"] = {"n": len(ro), "spearman_coupled_rho": rho_c, "spearman_coupled_p": p_c,
                                     "spearman_decoupled_rho": rho_d, "spearman_decoupled_p": p_d,
                                     "baseline_replicate_rho": rho_r, "acute_replicate_rho": rho_a,
                                     "n_decrease_coupled": int((ro["delta_coupled"] < 0).sum()),
                                     "n_decrease_independent_acute": int((ro["delta_independent_acute"] < 0).sum())}
    old = pd.read_csv(P1_DIR / "phase1_all_cohorts_per_donor.csv")
    top50 = {}
    for m_ in ("Abundance_Rank", "NoCeiling_Ablation", "CeilingDeconv_Prior(0-param)", "CeilingDeconv_Main"):
        sub = old[old["method"] == m_]
        top50[m_] = {"hits@25": int(np.rint(sub["yield@25"] * 25).sum()), "hits@50": int(np.rint(sub["yield@50"] * 50).sum()),
                     "n": int(sub["donor"].nunique())}
    head["published_per_donor_csv_exact_integer_totals"] = top50
    (AUD / "audit_r1_headline.json").write_text(json.dumps(head, indent=2, default=float))

    show = summ_df[summ_df["set"].isin(["yf15", "ext64", "ext66", "pub79"])][["set", "model", "hits@25", "hits@50"] + [c for c in summ_df.columns if c.startswith("mira_hits")]]
    print(show.to_string(index=False))
    print(comp_df[comp_df["budget"] == 25][["set", "model", "comparator", "delta_hits", "boot95_lo", "boot95_hi", "wins", "ties", "losses",
                                          "wilcoxon_p_two_sided", "cluster_wilcoxon_p_two_sided"]].to_string(index=False))
    print(json.dumps(head["replicate_delta_omega"], indent=2, default=float))
    print(json.dumps(top50, indent=2))


if __name__ == "__main__":
    main()
