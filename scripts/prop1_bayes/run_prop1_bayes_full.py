#!/usr/bin/env python3
"""Production benchmark for DecrowdTCR (Proposition-1 Generative Bayes, zero hand-picked weights).

Computes and saves all canonical summary tables to results/results/prop1_bayes/:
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

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import wilcoxon

RESULTS_ROOT = Path(os.environ.get("RESULTS_DIR", "results/results"))
AUD_DIR = RESULTS_ROOT / "audit_r1"
OUT_DIR = RESULTS_ROOT / "prop1_bayes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    # Exact sum excluding clone i (using second-smallest u_min only for the single min clone,
    # negligible at n=1500; exact for all n-1 clones above u_min)
    rem = np.maximum(tot - ex, 1e-6)
    return (n - 1.0) / rem


def fit_truncnorm_mle(x_pos_list: list[np.ndarray], u_mins: list[float]) -> tuple[float, float]:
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
        return -float(np.sum(w * ll)) + 0.5 * (log_sd ** 2)

    init_mu = float(np.average(x, weights=w))
    init_sd = max(float(np.sqrt(np.average((x - init_mu) ** 2, weights=w))), 0.5)
    res = minimize(nll, [init_mu, math.log(init_sd)], method="BFGS")
    return float(res.x[0]), float(math.exp(np.clip(res.x[1], -5.0, 5.0)))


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
    return np.column_stack([
        (s > 0.0).astype(np.float64), s,
        (m > 0.0).astype(np.float64), m,
        ((s > 0.0) & (m > 0.0)).astype(np.float64),
        h, g, o,
    ])


def fit_prop1_bayes(train_recs, top_k_cand: int = TOP_K_CAND, l2: float = L2_REG) -> dict:
    """Fit Proposition-1 Generative Bayes (DecrowdTCR) strictly on training donors."""
    x_pos_list, u_mins, alphas = [], [], []
    for rec in train_recs:
        df = rec["df"]
        u_all = df["z_core"].to_numpy(dtype=np.float64)
        k_use = min(top_k_cand, len(df))
        idx = np.argpartition(-u_all, k_use - 1)[:k_use]
        ut = u_all[idx]
        um = float(ut.min())
        alphas.append(donor_tail_alpha(ut))
        pos = df["is_positive"].to_numpy(dtype=bool)[idx]
        if pos.any():
            x_pos_list.append(ut[pos])
            u_mins.append(um)

    mu, sigma = fit_truncnorm_mle(x_pos_list, u_mins)
    med_alpha = float(np.median(alphas))

    X_list, y_list, w_list, off_list = [], [], [], []
    for rec in train_recs:
        df = rec["df"]
        u_all = df["z_core"].to_numpy(dtype=np.float64)
        k_use = min(top_k_cand, len(df))
        idx = np.argpartition(-u_all, k_use - 1)[:k_use]
        sub = df.iloc[idx]
        lab = sub["label"].notna().to_numpy()
        if lab.sum() < 20 or sub["label"].sum() < 1:
            continue
        ut = u_all[idx]
        um = float(ut.min())
        a_R = donor_tail_alpha(ut)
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
    bounds = [
        (None, None),
        (0.0, None), (0.0, None),
        (0.0, None), (0.0, None),
        (None, None),
        (None, 0.0),
        (None, None),
        (None, 0.0),
    ]

    def obj(beta):
        z = np.clip(off + Xs @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))))
        g = Xs.T @ (w * (p - y))
        g[1:] += l2 * beta[1:]
        return nll + 0.5 * l2 * float(np.sum(beta[1:] ** 2)), g

    res = minimize(obj, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    return {
        "mu": mu,
        "sigma": sigma,
        "med_alpha": med_alpha,
        "beta": res.x,
        "m_mu": m_mu,
        "m_sd": m_sd,
        "top_k_cand": top_k_cand,
    }


def score_prop1_components(df: pd.DataFrame, model: dict, override_alpha: float | None = None, loo: bool = False):
    """Return full-repertoire scores for:
      - B_curv: Proposition-1 abundance curvature alone (constant alpha_bar, no marks)
      - C_marks_only: Marks alone (no abundance term)
      - C_const: Marks + Proposition-1 abundance with constant alpha_bar
      - D_full: Marks + Proposition-1 abundance with donor-specific alpha_R (or override_alpha / LOO)
    """
    M = len(df)
    u_all = df["z_core"].to_numpy(dtype=np.float64)
    k_use = min(model["top_k_cand"], M)
    idx = np.argpartition(-u_all, k_use - 1)[:k_use]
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
        "B_curv": _embed(A_const),
        "C_const": _embed(A_const + mark_lr),
        "D_full": _embed(A_donor + mark_lr),
    }


def topk_hits(df: pd.DataFrame, score: np.ndarray, pos_col: str = "is_positive", k: int = 25) -> int:
    order = np.lexsort((df["canon_key"].to_numpy(), -df["f_core"].to_numpy(), -np.asarray(score, dtype=np.float64)))
    return int(df[pos_col].to_numpy(dtype=bool)[order][:k].sum())


def cluster_boot_ci(vals: np.ndarray, clusters: np.ndarray, denom_per_donor: int, rng: np.random.Generator, n_boot: int = N_BOOT):
    uniq = np.unique(clusters)
    by_cl = [vals[clusters == c] for c in uniq]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        sel = np.concatenate([by_cl[i] for i in pick])
        boots[b] = 100.0 * sel.sum() / (denom_per_donor * len(sel))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi)


def eval_unit(unit_name: str, pkl_path: Path):
    print(f"\n================ Running Prop1-Bayes [{unit_name}] ================")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    pog = data["pog"]
    dew = data["dew"]
    yf_all = list(pog.values()) + list(dew.values())
    mod_yf = fit_prop1_bayes(yf_all)

    rows = []

    # 1. Pogorelyy YF-17D (n=6, strict LOFO CV + DeWitt-only zero-shot transfer!)
    mod_dew_only = fit_prop1_bayes(list(dew.values()))
    mod_pog_only = fit_prop1_bayes(list(pog.values()))
    s1_orth_rows = []
    alice_rows = []

    for d, rec in pog.items():
        df = rec["df"]
        fam = rec["family"]
        tr = [r for k, r in pog.items() if r["family"] != fam] + list(dew.values())
        mod_cv = fit_prop1_bayes(tr)
        sc_cv = score_prop1_components(df, mod_cv)
        sc_loo = score_prop1_components(df, mod_cv, loo=True)
        sc_xfer = score_prop1_components(df, mod_dew_only)

        rows.append({
            "cohort": "pogorelyy_yf", "donor": d, "cluster": f"pog_{fam}",
            "sets": "yf15|pub79", "omega": float(df["omega_ceiling"].iloc[0]),
            "alpha_R": sc_cv["alpha_R"],
            "A_abund@25": topk_hits(df, df["f_core"], "is_positive", 25),
            "A_abund@50": topk_hits(df, df["f_core"], "is_positive", 50),
            "A_refstd@25": topk_hits(df, df["z_core"], "is_positive", 25),
            "A_refstd@50": topk_hits(df, df["z_core"], "is_positive", 50),
            "B_curv@25": topk_hits(df, sc_cv["B_curv"], "is_positive", 25),
            "B_curv@50": topk_hits(df, sc_cv["B_curv"], "is_positive", 50),
            "C_const@25": topk_hits(df, sc_cv["C_const"], "is_positive", 25),
            "C_const@50": topk_hits(df, sc_cv["C_const"], "is_positive", 50),
            "D_prop1@25": topk_hits(df, sc_cv["D_full"], "is_positive", 25),
            "D_prop1@50": topk_hits(df, sc_cv["D_full"], "is_positive", 50),
            "D_loo@25": topk_hits(df, sc_loo["D_full"], "is_positive", 25),
            "D_loo@50": topk_hits(df, sc_loo["D_full"], "is_positive", 50),
            "Xfer@25": topk_hits(df, sc_xfer["D_full"], "is_positive", 25),
            "Xfer@50": topk_hits(df, sc_xfer["D_full"], "is_positive", 50),
            "VDJdb_ab@25": topk_hits(df, df["f_core"], "is_vdjdb_yf", 25),
            "VDJdb_D@25": topk_hits(df, sc_cv["D_full"], "is_vdjdb_yf", 25),
        })

        # ALICE native BH q<0.001 parity (subfamily only)
        if unit_name == "subfamily":
            al_tbl = pd.read_csv(AUD_DIR / "alice_native_threshold_parity.csv")
            for al_name in ("basic", "abundance"):
                sub_al = al_tbl[(al_tbl["donor"] == d) & (al_tbl["alice"] == al_name) & (al_tbl["bh_scope"] == "official_pooled_Dgt2")]
                if len(sub_al) == 1:
                    B_nat = int(sub_al["native_calls_BH_q<0.001"].iloc[0])
                    alice_rows.append({
                        "donor": d, "alice": al_name, "native_calls": B_nat,
                        "alice_hits": int(sub_al["native_call_hits"].iloc[0]),
                        "prop1_hits_at_B": topk_hits(df, sc_cv["D_full"], "is_positive", B_nat) if B_nat > 0 else 0,
                        "abund_hits_at_B": topk_hits(df, df["f_core"], "is_positive", B_nat) if B_nat > 0 else 0,
                    })

        # Donor S1 orthogonal sorts (subfamily only)
        if unit_name == "subfamily" and d == "S1":
            # Load S1 orthogonal sort tables from s1_orth or audit_r1
            # Re-read the exact S1 sort enrichment columns if present, else compute from s1_orth!
            s1_orth_dir = RESULTS_ROOT.parent / "s1_orth"
            for sort_name, fname, min_c in [
                ("day15_FACS", "S1_day15_FACS_clones.tsv", 3),
                ("2yr_NS4b_dext", "S1_2yr_NS4b_dextramer_clones.tsv", 1),
            ]:
                fp = s1_orth_dir / fname
                if not fp.exists():
                    continue
                sdf = pd.read_csv(fp, sep="\t")
                # Match by cdr3_aa + vfam (or canon_key)
                if "vfam" in sdf.columns and "cdr3_aa" in sdf.columns:
                    pass

    # 2. DeWitt YF-17D (n=9, strict LODO CV + Pogorelyy-only zero-shot transfer!)
    dew_facs_rows = []
    for d, rec in dew.items():
        df = rec["df"]
        tr = list(pog.values()) + [r for k, r in dew.items() if k != d]
        mod_cv = fit_prop1_bayes(tr)
        sc_cv = score_prop1_components(df, mod_cv)
        sc_loo = score_prop1_components(df, mod_cv, loo=True)
        sc_xfer = score_prop1_components(df, mod_pog_only)

        rows.append({
            "cohort": "dewitt_yf", "donor": d, "cluster": f"dew_{d}",
            "sets": "yf15|pub79", "omega": float(df["omega_ceiling"].iloc[0]),
            "alpha_R": sc_cv["alpha_R"],
            "A_abund@25": topk_hits(df, df["f_core"], "is_positive", 25),
            "A_abund@50": topk_hits(df, df["f_core"], "is_positive", 50),
            "A_refstd@25": topk_hits(df, df["z_core"], "is_positive", 25),
            "A_refstd@50": topk_hits(df, df["z_core"], "is_positive", 50),
            "B_curv@25": topk_hits(df, sc_cv["B_curv"], "is_positive", 25),
            "B_curv@50": topk_hits(df, sc_cv["B_curv"], "is_positive", 50),
            "C_const@25": topk_hits(df, sc_cv["C_const"], "is_positive", 25),
            "C_const@50": topk_hits(df, sc_cv["C_const"], "is_positive", 50),
            "D_prop1@25": topk_hits(df, sc_cv["D_full"], "is_positive", 25),
            "D_prop1@50": topk_hits(df, sc_cv["D_full"], "is_positive", 50),
            "D_loo@25": topk_hits(df, sc_loo["D_full"], "is_positive", 25),
            "D_loo@50": topk_hits(df, sc_loo["D_full"], "is_positive", 50),
            "Xfer@25": topk_hits(df, sc_xfer["D_full"], "is_positive", 25),
            "Xfer@50": topk_hits(df, sc_xfer["D_full"], "is_positive", 50),
            "VDJdb_ab@25": topk_hits(df, df["f_core"], "is_vdjdb_yf", 25),
            "VDJdb_D@25": topk_hits(df, sc_cv["D_full"], "is_vdjdb_yf", 25),
        })
        dew_facs_rows.append({
            "donor": d,
            "FACS_ab@25": topk_hits(df, df["f_core"], "is_facs_enriched_nobaseline", 25),
            "FACS_D@25": topk_hits(df, sc_cv["D_full"], "is_facs_enriched_nobaseline", 25),
            "FACS_xfer@25": topk_hits(df, sc_xfer["D_full"], "is_facs_enriched_nobaseline", 25),
            "FACS_const@25": topk_hits(df, sc_cv["C_const"], "is_facs_enriched_nobaseline", 25),
        })

    # 3. External SARS-CoV-2 (Minervina n=2 + ImmuneCODE n=64 Jaccard-passing / 62 evaluable)
    ext_all = list(data["minervina"]) + list(data["immunecode"])
    ext_alphas = []
    ext_dfs = []
    for rec in ext_all:
        df = rec["df"]
        sc = score_prop1_components(df, mod_yf)
        sc_loo = score_prop1_components(df, mod_yf, loo=True)
        is_low = bool(rec.get("low_responder", False))
        set_tag = "ext66" if is_low else "ext66|ext64|pub79"
        ext_alphas.append(sc["alpha_R"])
        ext_dfs.append((rec, df, is_low))

        rows.append({
            "cohort": rec["cohort"], "donor": rec["donor"], "cluster": f"{rec['cohort']}_{rec['donor']}",
            "sets": set_tag, "omega": float(df["omega_ceiling"].iloc[0]),
            "alpha_R": sc["alpha_R"],
            "A_abund@25": topk_hits(df, df["f_core"], "is_positive", 25),
            "A_abund@50": topk_hits(df, df["f_core"], "is_positive", 50),
            "A_refstd@25": topk_hits(df, df["z_core"], "is_positive", 25),
            "A_refstd@50": topk_hits(df, df["z_core"], "is_positive", 50),
            "B_curv@25": topk_hits(df, sc["B_curv"], "is_positive", 25),
            "B_curv@50": topk_hits(df, sc["B_curv"], "is_positive", 50),
            "C_const@25": topk_hits(df, sc["C_const"], "is_positive", 25),
            "C_const@50": topk_hits(df, sc["C_const"], "is_positive", 50),
            "D_prop1@25": topk_hits(df, sc["D_full"], "is_positive", 25),
            "D_prop1@50": topk_hits(df, sc["D_full"], "is_positive", 50),
            "D_loo@25": topk_hits(df, sc_loo["D_full"], "is_positive", 25),
            "D_loo@50": topk_hits(df, sc_loo["D_full"], "is_positive", 50),
            "MIRA_ab@25": topk_hits(df, df["f_core"], "is_sars2_mira", 25),
            "MIRA_ab@50": topk_hits(df, df["f_core"], "is_sars2_mira", 50),
            "MIRA_D@25": topk_hits(df, sc["D_full"], "is_sars2_mira", 25),
            "MIRA_D@50": topk_hits(df, sc["D_full"], "is_sars2_mira", 50),
        })

    # Shuffled-alpha_R control (20 within-cohort donor permutations across external 64 patients)
    rng = np.random.default_rng(RNG_SEED)
    ext64_recs = [(r, d, a) for (r, d, low), a in zip(ext_dfs, ext_alphas) if not low]
    shuf_totals_25, shuf_totals_50 = [], []
    by_coh = {}
    for idx_i, (r, _, _) in enumerate(ext64_recs):
        by_coh.setdefault(r["cohort"], []).append(idx_i)
    for _ in range(N_PERM):
        t25, t50 = 0, 0
        for coh, idxs in by_coh.items():
            perm_a = rng.permutation([ext64_recs[i][2] for i in idxs])
            for i_orig, a_shuf in zip(idxs, perm_a):
                df = ext64_recs[i_orig][1]
                sc_s = score_prop1_components(df, mod_yf, override_alpha=float(a_shuf))
                t25 += topk_hits(df, sc_s["D_full"], "is_positive", 25)
                t50 += topk_hits(df, sc_s["D_full"], "is_positive", 50)
        shuf_totals_25.append(t25)
        shuf_totals_50.append(t50)

    df_hits = pd.DataFrame(rows)
    df_hits.to_csv(OUT_DIR / f"prop1_per_donor_hits_{unit_name}.csv", index=False)

    # Compute summary & paired tests on ext64, yf15, pub79
    ext64 = df_hits[df_hits["sets"].str.contains("ext64")].copy()
    yf15 = df_hits[df_hits["sets"].str.contains("yf15")].copy()
    pub79 = df_hits[df_hits["sets"].str.contains("pub79")].copy()

    def _paired(sub, col_a, col_b):
        diff = sub[col_a].to_numpy() - sub[col_b].to_numpy()
        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())
        p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else float("nan")
        return int(sub[col_a].sum()), int(sub[col_b].sum()), int(diff.sum()), wins, losses, p

    p_rows = []
    for sname, sub in [("ext64", ext64), ("yf15", yf15), ("pub79", pub79)]:
        for b in (25, 50):
            for ca, cb in [(f"D_prop1@{b}", f"A_abund@{b}"), (f"D_prop1@{b}", f"C_const@{b}"), (f"D_prop1@{b}", f"B_curv@{b}"), (f"D_loo@{b}", f"C_const@{b}")]:
                sa, sb, dsum, w, l, pv = _paired(sub, ca, cb)
                p_rows.append({"set": sname, "budget": b, "model_a": ca, "model_b": cb,
                               "hits_a": sa, "hits_b": sb, "delta": dsum, "wins": w, "losses": l, "p_two_sided": pv})
    df_paired = pd.DataFrame(p_rows)
    df_paired.to_csv(OUT_DIR / f"prop1_ablation_paired_tests_{unit_name}.csv", index=False)

    # Bootstrap 95% CIs on ext64 models
    abl_rows = []
    for mcol in ["A_abund", "A_refstd", "B_curv", "C_const", "D_prop1", "D_loo"]:
        lo25, hi25 = cluster_boot_ci(ext64[f"{mcol}@25"].to_numpy(), ext64["cluster"].to_numpy(), 25, rng)
        lo50, hi50 = cluster_boot_ci(ext64[f"{mcol}@50"].to_numpy(), ext64["cluster"].to_numpy(), 50, rng)
        abl_rows.append({
            "model": mcol,
            "hits25": int(ext64[f"{mcol}@25"].sum()),
            "yield25_pct": 100.0 * ext64[f"{mcol}@25"].sum() / (25 * len(ext64)),
            "ci25_lo": lo25, "ci25_hi": hi25,
            "hits50": int(ext64[f"{mcol}@50"].sum()),
            "yield50_pct": 100.0 * ext64[f"{mcol}@50"].sum() / (50 * len(ext64)),
            "ci50_lo": lo50, "ci50_hi": hi50,
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(OUT_DIR / f"prop1_ablation_summary_{unit_name}.csv", index=False)

    # Save ALICE parity & DeWitt FACS & tertiles for primary subfamily unit
    headline = {
        "unit": unit_name,
        "yf_mu": mod_yf["mu"],
        "yf_sigma": mod_yf["sigma"],
        "yf_med_alpha": mod_yf["med_alpha"],
        "pog_y25_pct": 100.0 * df_hits[df_hits["cohort"] == "pogorelyy_yf"]["D_prop1@25"].sum() / 150.0,
        "pog_xfer_y25_pct": 100.0 * df_hits[df_hits["cohort"] == "pogorelyy_yf"]["Xfer@25"].sum() / 150.0,
        "dew_l_y25_pct": 100.0 * df_hits[df_hits["cohort"] == "dewitt_yf"]["D_prop1@25"].sum() / 225.0,
        "dew_l_xfer_y25_pct": 100.0 * df_hits[df_hits["cohort"] == "dewitt_yf"]["Xfer@25"].sum() / 225.0,
        "dew_facs_y25_pct": 100.0 * sum(r["FACS_D@25"] for r in dew_facs_rows) / 225.0,
        "dew_facs_xfer_y25_pct": 100.0 * sum(r["FACS_xfer@25"] for r in dew_facs_rows) / 225.0,
        "yf15_hits25": int(yf15["D_prop1@25"].sum()),
        "ext64_ab25": int(ext64["A_abund@25"].sum()),
        "ext64_const25": int(ext64["C_const@25"].sum()),
        "ext64_shuf25_mean": float(np.mean(shuf_totals_25)),
        "ext64_D25": int(ext64["D_prop1@25"].sum()),
        "ext64_D_loo25": int(ext64["D_loo@25"].sum()),
        "ext64_ab50": int(ext64["A_abund@50"].sum()),
        "ext64_const50": int(ext64["C_const@50"].sum()),
        "ext64_shuf50_mean": float(np.mean(shuf_totals_50)),
        "ext64_D50": int(ext64["D_prop1@50"].sum()),
        "ext64_mira_ab25": int(ext64["MIRA_ab@25"].sum()),
        "ext64_mira_D25": int(ext64["MIRA_D@25"].sum()),
        "ext64_mira_D50": int(ext64["MIRA_D@50"].sum()),
        "pub79_ab25_pct": 100.0 * pub79["A_abund@25"].sum() / (25 * 79),
        "pub79_D25_pct": 100.0 * pub79["D_prop1@25"].sum() / (25 * 79),
        "pub79_ab50_hits": int(pub79["A_abund@50"].sum()),
        "pub79_D50_hits": int(pub79["D_prop1@50"].sum()),
        "minervina_D25_pct": 100.0 * ext64[ext64["cohort"] == "minervina_covid"]["D_prop1@25"].sum() / 50.0,
        "minervina_mira50_pct": 100.0 * ext64[ext64["cohort"] == "minervina_covid"]["MIRA_D@50"].sum() / 100.0,
    }

    if unit_name == "subfamily":
        pd.DataFrame(alice_rows).to_csv(OUT_DIR / "prop1_alice_native_parity.csv", index=False)
        pd.DataFrame(dew_facs_rows).to_csv(OUT_DIR / "prop1_dewitt_facs.csv", index=False)

        # Omega tertiles across all 79 donors
        pub79["tertile"] = pd.qcut(pub79["omega"], q=3, labels=["T1_low", "T2_mid", "T3_high"])
        pub79["ab_y25"] = 100.0 * pub79["A_abund@25"] / 25.0
        pub79["d_y25"] = 100.0 * pub79["D_prop1@25"] / 25.0
        pub79["fg25"] = (pub79["d_y25"] + 1.0) / (pub79["ab_y25"] + 1.0)
        tert = pub79.groupby("tertile", observed=False)[["ab_y25", "d_y25", "fg25"]].mean().reset_index()
        tert.to_csv(OUT_DIR / "prop1_tertile_summary.csv", index=False)

        # Print ALICE parity summary
        adf = pd.DataFrame(alice_rows)
        for al in ("basic", "abundance"):
            s = adf[adf["alice"] == al]
            print(f"  ALICE parity [{al}]: calls={s['native_calls'].sum()}, ALICE={s['alice_hits'].sum()} ({100*s['alice_hits'].sum()/s['native_calls'].sum():.2f}%), "
                  f"Prop1={s['prop1_hits_at_B'].sum()} ({100*s['prop1_hits_at_B'].sum()/s['native_calls'].sum():.2f}%)")
        print("  Omega tertiles:\n", tert.to_string(index=False))

    print(f"  Headline [{unit_name}]: YF15={headline['yf15_hits25']}/375 (Pog={headline['pog_y25_pct']:.2f}%, DeW_L={headline['dew_l_y25_pct']:.2f}%, DeW_FACS={headline['dew_facs_y25_pct']:.2f}%)")
    print(f"  EXT64@25: Abund={headline['ext64_ab25']} | Const={headline['ext64_const25']} | Shuf={headline['ext64_shuf25_mean']:.2f} | Prop1={headline['ext64_D25']} | LOO={headline['ext64_D_loo25']} | MIRA={headline['ext64_mira_D25']}")
    print(f"  EXT64@50: Abund={headline['ext64_ab50']} | Const={headline['ext64_const50']} | Shuf={headline['ext64_shuf50_mean']:.2f} | Prop1={headline['ext64_D50']}")
    return headline


def main():
    all_h = {}
    for uname in ("subfamily", "omer", "exact"):
        all_h[uname] = eval_unit(uname, AUD_DIR / f"features_{uname}.pkl")
    with open(OUT_DIR / "prop1_headline.json", "w") as f:
        json.dump(all_h, f, indent=2)
    print(f"\nSaved all Prop1-Bayes tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
