"""Core paralog-canonical, singleton-invariant Bystander Ceiling & CeilingDeconv engine.

Implements:
  1. Strict nucleotide + IMGT V-subfamily canonicalization before feature extraction
     (eliminating paralog self-collisions in synonymous V(D)J convergence).
  2. Singleton-truncation-invariant Core Top-K normalization (`tilde_f_i` and `Omega(R)`),
     invariant to inconsistent `count == 1` filtering across public deposits.
  3. Unstimulated-reference null calibration of synonymous and 1-mismatch neighbor waves
     against clone abundance, healthy sharing propensity, and non-singleton depth.
  4. Competing-risks bounded logistic model with endogenous Bystander Ceiling interaction
     `Omega(R)` and repertoire-level Empirical-Bayes wave-activity abstention gate.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

MODEL_COLS: List[str] = [
    "z_core",
    "apex_z_sq",
    "ceiling_solitary_apex",
    "syn_excess",
    "nbr_excess",
    "log_naive_share",
    "healthy_chronic_hits",
    "noncanonical_outlier",
]

NO_CEILING_COLS: List[str] = [
    "z_core",
    "syn_excess",
    "nbr_excess",
    "log_naive_share",
    "healthy_chronic_hits",
    "noncanonical_outlier",
]

_MODEL_BOUNDS = [
    (None, None),   # intercept
    (0.0, None),    # z_core >= 0
    (None, 0.0),    # apex_z_sq <= 0
    (None, 0.0),    # ceiling_solitary_apex <= 0
    (0.0, None),    # syn_excess >= 0
    (0.0, None),    # nbr_excess >= 0
    (None, None),   # log_naive_share
    (None, 0.0),    # healthy_chronic_hits <= 0
    (None, 0.0),    # noncanonical_outlier <= 0
]

_NO_CEILING_BOUNDS = [
    (None, None),   # intercept
    (0.0, None),    # z_core >= 0
    (0.0, None),    # syn_excess >= 0
    (0.0, None),    # nbr_excess >= 0
    (None, None),   # log_naive_share
    (None, 0.0),    # healthy_chronic_hits <= 0
    (None, 0.0),    # noncanonical_outlier <= 0
]


def strip_gene(g: object) -> str:
    """Strip IMGT allele suffixes and multi-gene delimiter ambiguity."""
    if g is None or (isinstance(g, float) and math.isnan(g)):
        return "UNK"
    s = str(g).strip()
    if not s:
        return "UNK"
    return re.split(r"[,;/\s]", s)[0].split("*")[0].strip() or "UNK"


OMER_INDISTINGUISHABLE = {
    "TRBV6-3": "TRBV6-2/6-3", "TRBV6-2": "TRBV6-2/6-3",
    "TRBV12-3": "TRBV12-3/12-4", "TRBV12-4": "TRBV12-3/12-4",
    "TRBV3-1": "TRBV3-1/3-2", "TRBV3-2": "TRBV3-1/3-2",
    "TRBV6-5": "TRBV6-5/6-6", "TRBV6-6": "TRBV6-5/6-6",
}


def _normalize_gene_name(v0: str) -> str:
    m = re.match(r"^TCRBV0?(\d+)(?:-0?(\d+))?$", v0)
    if m:
        return f"TRBV{int(m.group(1))}" + (f"-{int(m.group(2))}" if m.group(2) else "")
    return v0


def v_subfamily(v: object, mode: Optional[str] = None) -> str:
    """Return canonical V key (`subfamily` default, or `exact` / `omer` via CEILING_V_MODE)."""
    import os as _os
    if mode is None:
        mode = _os.environ.get("CEILING_V_MODE", "subfamily")
    if mode == "exact":
        return _normalize_gene_name(strip_gene(v))
    if mode == "omer":
        v0 = _normalize_gene_name(strip_gene(v))
        return OMER_INDISTINGUISHABLE.get(v0, v0)
    return strip_gene(v).split("-")[0]


def canonicalize_repertoire(
    df_raw: pd.DataFrame,
    nt_col: str = "cdr3_nt",
    aa_col: str = "cdr3_aa",
    v_col: str = "v_gene",
    j_col: str = "j_gene",
    count_col: str = "count",
    productive_col: Optional[str] = None,
    *,
    unit: Optional[str] = None,
) -> pd.DataFrame:
    """Filter strictly to productive rearrangements and collapse counts by `(cdr3_nt, cdr3_aa, vfam, j_clean)`.

    Guarantees zero non-productive / stop-codon leakage and merges identical CDR3 nucleotide
    rearrangements split across TRBV paralogs prior to any downstream computation.
    """
    df = df_raw.copy()
    if productive_col is not None and productive_col in df.columns:
        prod_mask = np.isin(df[productive_col].astype(str).to_numpy(), ["True", "true", "T", "1"])
        df = df[prod_mask].copy()

    df["cdr3_nt"] = df[nt_col].fillna("").astype(str).str.strip().str.upper()
    df["cdr3_aa"] = df[aa_col].fillna("").astype(str).str.strip().str.upper()
    df["count"] = pd.to_numeric(df[count_col], errors="coerce").fillna(0).astype(np.int64)

    valid = (
        (df["count"] > 0)
        & (df["cdr3_aa"].str.len() >= 6)
        & (~df["cdr3_aa"].str.contains(r"[\*_X]", regex=True))
        & ((df["cdr3_nt"] == "") | ((df["cdr3_nt"].str.len() % 3 == 0) & (~df["cdr3_nt"].str.contains(r"[^ACGT]", regex=True))))
    )
    df = df[valid].copy()
    if df.empty:
        return pd.DataFrame(columns=["canon_key", "cdr3_nt", "cdr3_aa", "vfam", "j_clean", "aa_len", "count"])

    df["vfam"] = df[v_col].map(lambda v: v_subfamily(v, unit))
    df["j_clean"] = df[j_col].map(strip_gene)
    seq_id = np.where(df["cdr3_nt"] != "", df["cdr3_nt"], df["cdr3_aa"])
    df["canon_key"] = seq_id + "|" + df["vfam"] + "|" + df["j_clean"]

    agg = (
        df.groupby(["canon_key", "cdr3_nt", "cdr3_aa", "vfam", "j_clean"], as_index=False, sort=False)["count"]
        .sum()
        .sort_values(["count", "canon_key"], ascending=[False, True])
        .reset_index(drop=True)
    )
    agg["aa_len"] = agg["cdr3_aa"].str.len()
    return agg


def compute_core_ceiling_metrics(df_canon: pd.DataFrame, k_core: int = 1000) -> Dict[str, float]:
    """Compute singleton-truncation-invariant Core Bystander Ceiling metrics over `c >= 2` clonotypes."""
    ns = df_canon[df_canon["count"] >= 2].sort_values(["count", "canon_key"], ascending=[False, True])
    if len(ns) == 0:
        return {
            "n_nonsingleton_clones": 0,
            "n_nonsingleton_molecules": 0,
            "core_denom": 0.0,
            "omega_ceiling": float("nan"),
            "n_core": 0,
            "apex25_share": 0.0,
            "apex10_share": 0.0,
            "pareto_alpha_top250": 2.5,
        }
    counts = ns["count"].to_numpy(dtype=np.float64)
    top_core = counts[: min(k_core, len(counts))]
    core_denom = float(top_core.sum())
    f_core = top_core / core_denom

    omega = float(np.log10(np.maximum(np.sum(f_core ** 2), 1e-6)))
    apex25 = float(np.sum(f_core[: min(25, len(f_core))]))
    apex10 = float(np.sum(f_core[: min(10, len(f_core))]))

    m_hill = min(250, len(counts))
    if m_hill >= 20 and counts[m_hill - 1] > 0:
        logs = np.log(counts[:m_hill] / counts[m_hill - 1])
        mean_log = float(np.mean(logs[:-1])) if m_hill > 1 else 0.5
        alpha_hat = 1.0 / max(mean_log, 0.15)
    else:
        alpha_hat = 2.5

    return {
        "n_nonsingleton_clones": int(len(ns)),
        "n_nonsingleton_molecules": int(counts.sum()),
        "core_denom": core_denom,
        "omega_ceiling": omega,
        "n_core": int(len(top_core)),
        "apex25_share": apex25,
        "apex10_share": apex10,
        "pareto_alpha_top250": float(alpha_hat),
    }


def _nt_hamming(nt1: str, nt2: str) -> int:
    if len(nt1) != len(nt2):
        return 99
    return sum(a != b for a, b in zip(nt1, nt2))


def compute_raw_clonal_waves(df_ns: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Compute error-filtered synonymous V(D)J convergence and 1-mismatch AA neighbor wave on `c >= 2` clones."""
    n = len(df_ns)
    syn_nt = np.zeros(n, dtype=np.float64)
    nbr_mass = np.zeros(n, dtype=np.float64)
    if n == 0:
        return syn_nt, nbr_mass

    nts = df_ns["cdr3_nt"].tolist()
    cnts = df_ns["count"].to_numpy(dtype=np.float64)
    has_nt = all(len(x) > 0 for x in nts)

    if has_nt:
        for (_, _), idxs in df_ns.groupby(["cdr3_aa", "vfam"], sort=False).indices.items():
            if len(idxs) <= 1:
                continue
            nt_totals: Dict[str, float] = defaultdict(float)
            for ix in idxs:
                nt_totals[nts[ix]] += cnts[ix]
            if len(nt_totals) <= 1:
                continue
            dom_nt = max(nt_totals.items(), key=lambda kv: (kv[1], kv[0]))[0]
            dom_cnt = nt_totals[dom_nt]
            indep_lineages = 0
            for cand_nt, cand_cnt in nt_totals.items():
                if cand_nt == dom_nt:
                    continue
                dh = _nt_hamming(cand_nt, dom_nt)
                if (dh >= 2 and cand_cnt >= 2) or (dh == 1 and cand_cnt >= max(5.0, 0.05 * dom_cnt)):
                    indep_lineages += 1
            if indep_lineages > 0:
                val = math.log1p(indep_lineages)
                for ix in idxs:
                    syn_nt[ix] = val

    aa_agg = df_ns.groupby(["cdr3_aa", "vfam", "aa_len"], as_index=False, sort=False)["count"].sum()
    bucket: Dict[Tuple[str, int, int, str], List[Tuple[str, float]]] = defaultdict(list)
    for aa, vf, ln, c in zip(aa_agg["cdr3_aa"], aa_agg["vfam"], aa_agg["aa_len"], aa_agg["count"]):
        if ln < 8 or ln > 24:
            continue
        wt = math.log10(1.0 + float(c))
        for pos in range(1, ln - 1):
            bucket[(vf, int(ln), pos, aa[:pos] + "*" + aa[pos + 1 :])].append((aa, wt))

    nbr_map: Dict[Tuple[str, str], float] = {}
    for aa, vf, ln in zip(aa_agg["cdr3_aa"], aa_agg["vfam"], aa_agg["aa_len"]):
        if ln < 8 or ln > 24:
            continue
        seen: Dict[str, float] = {}
        for pos in range(1, ln - 1):
            for nb_aa, nb_wt in bucket.get((vf, int(ln), pos, aa[:pos] + "*" + aa[pos + 1 :]), ()):
                if nb_aa != aa and nb_aa not in seen:
                    seen[nb_aa] = nb_wt
        if seen:
            nbr_map[(aa, vf)] = math.log1p(sum(seen.values()))

    for idx, (aa, vf) in enumerate(zip(df_ns["cdr3_aa"], df_ns["vfam"])):
        nbr_mass[idx] = nbr_map.get((aa, vf), 0.0)

    return syn_nt, nbr_mass


def _design_wave_matrix(df: pd.DataFrame, log10_ns_clones: np.ndarray | float) -> np.ndarray:
    """Assemble background wave OLS design matrix `[1, log_naive_share, is_mid_len, log10_ns_clones, log10_f_core]`."""
    n = len(df)
    depth_col = np.full(n, float(log10_ns_clones)) if np.isscalar(log10_ns_clones) else np.asarray(log10_ns_clones)
    return np.column_stack([
        np.ones(n),
        df["log_naive_share"].to_numpy(),
        df["is_mid_len"].to_numpy(),
        depth_col,
        df["log10_f_core"].to_numpy(),
    ])


def _lookup_healthy_sharing(
    aas: Iterable[str],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    n_h, ntop_h = [], []
    for aa in aas:
        rec = healthy_idx.get(aa)
        if rec is None:
            n_h.append(0.0)
            ntop_h.append(0.0)
        else:
            n_h.append(float(rec[0]))
            ntop_h.append(float(rec[4]))
    return np.array(n_h, dtype=np.float64), np.array(ntop_h, dtype=np.float64)


def build_reference_calibration(
    ref_canon_dfs: Iterable[pd.DataFrame],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
    k_core: int = 1000,
) -> Dict[str, object]:
    """Build unstimulated reference calibration (VJL abundance strata, background wave null, resting wave baseline)."""
    ns_parts = []
    resting_wave_summaries = []

    for rdf in ref_canon_dfs:
        ceil = compute_core_ceiling_metrics(rdf, k_core=k_core)
        if ceil["core_denom"] <= 0 or ceil["n_nonsingleton_clones"] < 100:
            continue
        sub = rdf[rdf["count"] >= 2].copy().reset_index(drop=True)
        sub["f_core"] = sub["count"] / ceil["core_denom"]
        sub["log10_f_core"] = np.log10(np.maximum(sub["f_core"], 1e-8))
        syn_nt, nbr_mass = compute_raw_clonal_waves(sub)
        sub["syn_nt"] = syn_nt
        sub["nbr_mass"] = nbr_mass
        sub["log10_ns_clones"] = math.log10(max(len(sub), 10))

        n_h, ntop_h = _lookup_healthy_sharing(sub["cdr3_aa"], healthy_idx)
        sub["log_naive_share"] = np.log1p(np.maximum(0.0, n_h - ntop_h))
        sub["is_mid_len"] = sub["aa_len"].between(12, 15).astype(np.float64)
        ns_parts.append(sub)

    cat = pd.concat(ns_parts, ignore_index=True)
    g_mu = float(cat["log10_f_core"].mean())
    g_sd = max(float(cat["log10_f_core"].std()), 0.20)

    vjl_stats = {}
    for k, grp in cat.groupby(["vfam", "j_clean", "aa_len"], sort=False):
        if len(grp) >= 30:
            vjl_stats[k] = (float(grp["log10_f_core"].mean()), max(float(grp["log10_f_core"].std()), 0.18))
    vl_stats = {}
    for k, grp in cat.groupby(["vfam", "aa_len"], sort=False):
        if len(grp) >= 30:
            vl_stats[k] = (float(grp["log10_f_core"].mean()), max(float(grp["log10_f_core"].std()), 0.18))

    Xw = _design_wave_matrix(cat, cat["log10_ns_clones"].to_numpy())
    reg_eye = 1e-3 * np.eye(Xw.shape[1])
    reg_eye[0, 0] = 0.0
    xtx_inv = np.linalg.inv(Xw.T @ Xw + reg_eye)
    beta_syn_null = xtx_inv @ (Xw.T @ cat["syn_nt"].to_numpy())
    beta_nbr_null = xtx_inv @ (Xw.T @ cat["nbr_mass"].to_numpy())

    for sub in ns_parts:
        Xs = _design_wave_matrix(sub, sub["log10_ns_clones"].to_numpy())
        syn_ex = np.maximum(0.0, sub["syn_nt"].to_numpy() - np.maximum(0.0, Xs @ beta_syn_null))
        nbr_ex = np.maximum(0.0, sub["nbr_mass"].to_numpy() - np.maximum(0.0, Xs @ beta_nbr_null))
        top250 = sub.assign(_w=syn_ex + 0.7 * nbr_ex).sort_values("f_core", ascending=False).head(250)
        resting_wave_summaries.append(float(top250["_w"].mean()))

    rest_mu = float(np.mean(resting_wave_summaries)) if resting_wave_summaries else 0.15
    rest_sd = max(float(np.std(resting_wave_summaries)), 0.04) if len(resting_wave_summaries) >= 2 else 0.05

    return {
        "k_core": k_core,
        "global": (g_mu, g_sd),
        "vjl": vjl_stats,
        "vl": vl_stats,
        "beta_syn_null": beta_syn_null,
        "beta_nbr_null": beta_nbr_null,
        "resting_wave_mu": rest_mu,
        "resting_wave_sd": rest_sd,
    }


def extract_prop1_features(
    df_canon: pd.DataFrame,
    ref_cal: Optional[Dict[str, object]],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
    k_core: int = 1000,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute Proposition-1 inputs on all non-singletons, before shortlisting.

    With no reference, estimate the abundance mean, sample SD and ridge wave
    regressions on this repertoire. The intercept is unpenalized.
    """
    ceil = compute_core_ceiling_metrics(df_canon, k_core=k_core)
    ns = df_canon[df_canon["count"] >= 2].copy().reset_index(drop=True)
    if ns.empty or ceil["core_denom"] <= 0:
        return ns, ceil

    ns["freq_raw"] = ns["count"] / float(df_canon["count"].sum())
    ns["f_core"] = ns["count"] / ceil["core_denom"]
    ns["log10_f_core"] = np.log10(np.maximum(ns["f_core"], 1e-8))

    if ref_cal is None:
        logs = ns["log10_f_core"]
        mu_arr = logs.mean()
        sd_arr = max(0.20, logs.std())
    else:
        g_mu, g_sd = ref_cal["global"]
        vjl_map = ref_cal["vjl"]
        vl_map = ref_cal["vl"]
        mu_arr = np.full(len(ns), g_mu, dtype=np.float64)
        sd_arr = np.full(len(ns), g_sd, dtype=np.float64)
        for idx, (vf, jc, ln) in enumerate(zip(ns["vfam"], ns["j_clean"], ns["aa_len"])):
            st = vjl_map.get((vf, jc, int(ln))) or vl_map.get((vf, int(ln)))
            if st is not None:
                mu_arr[idx], sd_arr[idx] = st
    ns["z_core"] = (ns["log10_f_core"] - mu_arr) / sd_arr

    syn_nt, nbr_mass = compute_raw_clonal_waves(ns)
    ns["syn_nt_raw_clean"] = syn_nt
    ns["nbr_mass_raw"] = nbr_mass

    n_h, ntop_h = _lookup_healthy_sharing(ns["cdr3_aa"], healthy_idx)
    ns["log_naive_share"] = np.log1p(np.maximum(0.0, n_h - ntop_h))
    ns["healthy_chronic_hits"] = np.log1p(ntop_h)
    ns["is_mid_len"] = ns["aa_len"].between(12, 15).astype(np.float64)

    Xw = _design_wave_matrix(ns, math.log10(max(len(ns), 10)))
    if ref_cal is None:
        penalty = np.diag([0.0] + [1e-3] * (Xw.shape[1] - 1))
        responses = np.column_stack([syn_nt, nbr_mass])
        beta_syn, beta_nbr = np.linalg.solve(Xw.T @ Xw + penalty, Xw.T @ responses).T
    else:
        beta_syn, beta_nbr = ref_cal["beta_syn_null"], ref_cal["beta_nbr_null"]
    syn_null = np.maximum(0.0, Xw @ beta_syn)
    nbr_null = np.maximum(0.0, Xw @ beta_nbr)

    ns["syn_excess"] = np.maximum(0.0, syn_nt - syn_null)
    ns["nbr_excess"] = np.maximum(0.0, nbr_mass - nbr_null)
    canonical_arch = (
        ns["cdr3_aa"].str.startswith("C")
        & (ns["cdr3_aa"].str.endswith("F") | ns["cdr3_aa"].str.endswith("W"))
        & ns["aa_len"].between(11, 16)
    ).astype(np.float64)
    ns["noncanonical_outlier"] = 1.0 - canonical_arch
    return ns, ceil


def extract_ceiling_features(
    df_canon: pd.DataFrame,
    ref_cal: Dict[str, object],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
    chronic_vdjdb: Optional[set] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Extract singleton-invariant, null-calibrated features for all `c >= 2` canonical clonotypes."""
    k_core = int(ref_cal["k_core"])
    ns, ceil = extract_prop1_features(df_canon, ref_cal, healthy_idx, k_core)
    if ns.empty or ceil["core_denom"] <= 0:
        return ns, ceil

    ns["wave_excess"] = ns["syn_excess"] + 0.7 * ns["nbr_excess"]

    omega = ceil["omega_ceiling"]
    omega_shift = max(0.0, omega - (-2.35)) if math.isfinite(omega) else 0.0
    ns["omega_ceiling"] = omega
    ns["omega_shift"] = omega_shift

    apex_z = np.maximum(0.0, ns["z_core"].to_numpy() - 2.0)
    ns["apex_z_sq"] = apex_z ** 2
    solitary_factor = np.exp(-1.5 * ns["wave_excess"].to_numpy())
    ns["ceiling_solitary_apex"] = (apex_z ** 2) * omega_shift * solitary_factor

    # Keep the historical feature table column order for existing callers.
    ns["noncanonical_outlier"] = ns.pop("noncanonical_outlier")
    ns["is_vdjdb_chronic"] = ns["cdr3_aa"].isin(chronic_vdjdb).astype(np.float64) if chronic_vdjdb is not None else 0.0

    ns["score_abundance"] = ns["f_core"]
    ns["score_m1_ref"] = ns["z_core"]
    ns["score_wave_only"] = ns["z_core"] + 1.1 * ns["syn_excess"] + 0.7 * ns["nbr_excess"] - 0.8 * ns["healthy_chronic_hits"]
    ns["score_m2_pure_wave"] = 1.2 * ns["syn_excess"] + 0.75 * ns["nbr_excess"]
    ns["score_ceiling_prior"] = (
        ns["z_core"]
        - 0.35 * ns["ceiling_solitary_apex"]
        + 1.2 * ns["syn_excess"]
        + 0.75 * ns["nbr_excess"]
        + 0.15 * ns["log_naive_share"]
        - 0.9 * ns["healthy_chronic_hits"]
        - 0.4 * ns["noncanonical_outlier"]
    )

    top250_wave = float(ns.sort_values("f_core", ascending=False).head(250)["wave_excess"].mean())
    wave_activity_z = (top250_wave - float(ref_cal["resting_wave_mu"])) / float(ref_cal["resting_wave_sd"])
    ceil["top250_wave_excess"] = top250_wave
    ceil["wave_activity_z"] = wave_activity_z
    ceil["repertoire_active_prob"] = float(1.0 / (1.0 + math.exp(-1.3 * (wave_activity_z - 1.5))))

    return ns, ceil


def _fit_bounded_ipw_logistic(
    train_dfs: List[pd.DataFrame],
    feature_cols: Sequence[str],
    bounds: Sequence[Tuple[Optional[float], Optional[float]]],
    l2: float = 5.0,
) -> Dict[str, object]:
    """Fit sign-constrained L2-regularized IPW logistic model strictly on non-NaN labels."""
    X_list, y_list, w_list = [], [], []
    rng = np.random.default_rng(20261118)
    cols = list(feature_cols)

    for df in train_dfs:
        labeled = df[df["label"].notna()].sort_values("f_core", ascending=False).reset_index(drop=True)
        if len(labeled) < 20 or labeled["label"].sum() < 1:
            continue
        top_part = labeled.iloc[:1500].copy()
        top_part["_ipw"] = 1.0
        rest = labeled.iloc[1500:]
        if len(rest) > 3500:
            idx = rng.choice(len(rest), size=3500, replace=False)
            tail_part = rest.iloc[idx].copy()
            tail_part["_ipw"] = len(rest) / 3500.0
        else:
            tail_part = rest.copy()
            tail_part["_ipw"] = 1.0
        comb = pd.concat([top_part, tail_part], ignore_index=True)
        y = comb["label"].to_numpy(dtype=np.float64)
        X = comb[cols].to_numpy(dtype=np.float64)
        w = comb["_ipw"].to_numpy(dtype=np.float64)
        w = w / w.sum()
        X_list.append(X)
        y_list.append(y)
        w_list.append(w)

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    w = np.concatenate(w_list)
    w = w * (2000.0 / w.sum())

    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-5)
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    def loss_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xs @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))))
        reg = 0.5 * l2 * float(np.sum(beta[1:] ** 2))
        grad = Xs.T @ (w * (p - y))
        grad[1:] += l2 * beta[1:]
        return nll + reg, grad

    res = minimize(loss_grad, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", bounds=list(bounds))
    return {
        "beta": res.x,
        "mu": mu,
        "sd": sd,
        "cols": cols,
        "raw_slopes": {col: float(res.x[i + 1] / sd[i]) for i, col in enumerate(cols)},
    }


def fit_competing_risks_model(train_dfs: List[pd.DataFrame], l2: float = 5.0) -> Dict[str, object]:
    """Fit full CeilingDeconv bounded competing-risks model on confidently labeled (`label in {0, 1}`) clones."""
    return _fit_bounded_ipw_logistic(train_dfs, MODEL_COLS, _MODEL_BOUNDS, l2=l2)


def fit_no_ceiling_ablation(train_dfs: List[pd.DataFrame], l2: float = 5.0) -> Dict[str, object]:
    """Fit identical IPW logistic model omitting only `apex_z_sq` and `ceiling_solitary_apex`."""
    return _fit_bounded_ipw_logistic(train_dfs, NO_CEILING_COLS, _NO_CEILING_BOUNDS, l2=l2)


def predict_ceiling_deconv(
    df: pd.DataFrame,
    model: Dict[str, object],
    ceil_meta: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(log_odds_score, active_gated_posterior_probability)`."""
    if df.empty:
        return np.array([]), np.array([])
    X = df[model["cols"]].to_numpy(dtype=np.float64)
    Xs = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    logit = np.clip(Xs @ model["beta"], -30.0, 30.0)
    cond_prob = 1.0 / (1.0 + np.exp(-logit))
    active_gate = float(ceil_meta.get("repertoire_active_prob", 1.0))
    return logit, active_gate * cond_prob


def predict_no_ceiling(df: pd.DataFrame, model: Dict[str, object]) -> np.ndarray:
    """Return log-odds score from the no-ceiling ablation model."""
    logit, _ = predict_ceiling_deconv(df, model, {"repertoire_active_prob": 1.0})
    return logit
