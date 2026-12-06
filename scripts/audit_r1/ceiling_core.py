#!/usr/bin/env python3
"""Core paralog-canonical, singleton-invariant Bystander Ceiling & CeilingDeconv engine.

Implements all mathematical and engineering safeguards from the GPT-6.2-Astra (xhigh) audit:
  1. Strict nucleotide + IMGT V-subfamily canonicalization BEFORE feature extraction
     (eliminating paralog self-collisions in synonymous V(D)J convergence).
  2. Singleton-truncation-invariant Core Top-K normalization (tilde_f_i and Omega(R)),
     immune to inconsistent count==1 filtering across public deposits.
  3. Unstimulated-reference null calibration of synonymous and 1-mismatch neighbor waves
     against clone abundance, healthy sharing propensity, and sample non-singleton depth.
  4. Generative competing-risks log-odds with endogenous Bystander Ceiling interaction
     Omega(R) and repertoire-level wave-activity empirical-Bayes abstention prior.
"""
from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PAPER_ROOT = next((p for p in Path(__file__).resolve().parents if (p/"src"/"bystander_ceiling").is_dir()),
                  Path(__file__).resolve().parents[1])
DATA_DIR = Path(os.environ.get("DATA_DIR", PAPER_ROOT/"data"))
RESULTS_DIR = Path(os.environ.get("RAW_RESULTS_DIR", PAPER_ROOT/"results"))


def strip_gene(g: object) -> str:
    if g is None or (isinstance(g, float) and math.isnan(g)):
        return "UNK"
    s = str(g).strip()
    if not s:
        return "UNK"
    return re.split(r"[,;/\s]", s)[0].split("*")[0].strip() or "UNK"


# Clone-unit V representation (Audit R1 sensitivity). Selected by env var CEILING_V_MODE:
#   "subfamily" (default, historical): whole IMGT subfamily (TRBV6-2 -> TRBV6);
#   "exact": allele-stripped gene (TRBV6-2);
#   "omer": exact gene, merging only the protocol-indistinguishable sets of Omer et al.
#           Genome Med 2022 (TRBV6-2/6-3, TRBV12-3/12-4, TRBV3-1/3-2, TRBV6-5/6-6).
OMER_INDISTINGUISHABLE = {
    "TRBV6-3": "TRBV6-2/6-3", "TRBV6-2": "TRBV6-2/6-3",
    "TRBV12-3": "TRBV12-3/12-4", "TRBV12-4": "TRBV12-3/12-4",
    "TRBV3-1": "TRBV3-1/3-2", "TRBV3-2": "TRBV3-1/3-2",
    "TRBV6-5": "TRBV6-5/6-6", "TRBV6-6": "TRBV6-5/6-6",
}


def _normalize_gene_name(v0: str) -> str:
    # Adaptive-style names (TCRBV06-02) -> IMGT (TRBV6-2)
    m = re.match(r"^TCRBV0?(\d+)(?:-0?(\d+))?$", v0)
    if m:
        return f"TRBV{int(m.group(1))}" + (f"-{int(m.group(2))}" if m.group(2) else "")
    return v0


def v_subfamily(v: object) -> str:
    """Return the V key used in the canonical clone unit (mode set by CEILING_V_MODE)."""
    import os as _os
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
) -> pd.DataFrame:
    """Filter strictly to productive rearrangements and collapse counts by (cdr3_nt, cdr3_aa, vfam, j_clean).

    Guarantees:
      - Zero non-productive / out-of-frame / stop-codon leakage.
      - Identical CDR3 nucleotide sequences split across TRBV paralogs (e.g. TRBV6-1 vs TRBV6-5)
        are merged into a single canonical clonotype BEFORE any downstream feature or label calculation.
    """
    df = df_raw.copy()
    if productive_col is not None and productive_col in df.columns:
        prod_mask = df[productive_col].astype(str).isin(["True", "true", "T", "1"])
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

    df["vfam"] = df[v_col].map(v_subfamily)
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
    """Compute singleton-truncation-invariant Core Bystander Ceiling metrics over c >= 2 clonotypes.

    Because public repositories inconsistently strip count==1 singletons, all core metrics
    operate strictly on count >= 2 clonotypes normalized by the top-k_core count sum.
    """
    ns = df_canon[df_canon["count"] >= 2].sort_values(["count", "canon_key"], ascending=[False, True])
    if len(ns) == 0:
        return {
            "n_nonsingleton_clones": 0,
            "n_nonsingleton_molecules": 0,
            "core_denom": 0.0,
            # Empty eligible core: Omega is undefined (NaN), never a sentinel value.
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

    # Hill estimator for Pareto tail index alpha on top 250 clones: smaller alpha = heavier bystander ceiling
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
    """Compute error-filtered synonymous V(D)J convergence and 1-mismatch AA neighbor wave on c>=2 canonical clones.

    Strict invariant:
      - Synonymous V(D)J convergence compares ONLY strictly distinct nucleotide sequences (`nt != dom_nt`)
        within `(cdr3_aa, vfam)`. A single nucleotide sequence NEVER produces positive `syn_nt`.
    """
    n = len(df_ns)
    syn_nt = np.zeros(n, dtype=np.float64)
    nbr_mass = np.zeros(n, dtype=np.float64)
    if n == 0:
        return syn_nt, nbr_mass

    nts = df_ns["cdr3_nt"].tolist()
    cnts = df_ns["count"].to_numpy(dtype=np.float64)
    has_nt = all(len(x) > 0 for x in nts)

    if has_nt:
        # Collapse further by exact (cdr3_nt, cdr3_aa, vfam) in case same NT+vfam had minor J-call ambiguity!
        for (_, _), idxs in df_ns.groupby(["cdr3_aa", "vfam"], sort=False).indices.items():
            if len(idxs) <= 1:
                continue
            nt_totals: Dict[str, float] = defaultdict(float)
            for ix in idxs:
                nt_totals[nts[ix]] += cnts[ix]
            if len(nt_totals) <= 1:
                # Strictly 1 unique nucleotide sequence -> 0 synonymous convergence guaranteed!
                continue
            dom_nt = max(nt_totals.items(), key=lambda kv: (kv[1], kv[0]))[0]
            dom_cnt = nt_totals[dom_nt]
            indep_lineages = 0
            for cand_nt, cand_cnt in nt_totals.items():
                if cand_nt == dom_nt:
                    continue
                dh = _nt_hamming(cand_nt, dom_nt)
                # Require >=2 nt differences (cannot arise from single PCR/sequencing substitution)
                # OR 1 synonymous wobble difference at >=5% of dominant clone & >=5 molecules
                if (dh >= 2 and cand_cnt >= 2) or (dh == 1 and cand_cnt >= max(5.0, 0.05 * dom_cnt)):
                    indep_lineages += 1
            if indep_lineages > 0:
                val = math.log1p(indep_lineages)
                for ix in idxs:
                    syn_nt[ix] = val

    # 1-mismatch interior AA neighbor mass within (vfam, aa_len) over c>=2 canonical clones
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


def build_reference_calibration(
    ref_canon_dfs: Iterable[pd.DataFrame],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
    k_core: int = 1000,
) -> Dict[str, object]:
    """Build unstimulated reference calibration (core abundance strata + background wave null + resting wave baseline).

    Uses ONLY unstimulated pre-exposure / healthy reference repertoires (zero target labels).
    """
    parts = [reference_part(r, healthy_idx, k_core) for r in ref_canon_dfs]
    return calibration_from_parts([p for p in parts if p is not None], k_core)


def reference_part(rdf, healthy_idx, k_core=1000):
    """Library-level quantities independent of the other reference donors."""
    ceil = compute_core_ceiling_metrics(rdf, k_core=k_core)
    if ceil["core_denom"] <= 0 or ceil["n_nonsingleton_clones"] < 100:
        return None
    sub = rdf[rdf["count"] >= 2].copy().reset_index(drop=True)
    sub["f_core"] = sub["count"] / ceil["core_denom"]
    sub["log10_f_core"] = np.log10(np.maximum(sub["f_core"], 1e-8))
    syn_nt, nbr_mass = compute_raw_clonal_waves(sub)
    sub["syn_nt"] = syn_nt
    sub["nbr_mass"] = nbr_mass
    sub["log10_ns_clones"] = math.log10(max(len(sub), 10))

    n_h = np.zeros(len(sub), dtype=np.float64)
    ntop_h = np.zeros(len(sub), dtype=np.float64)
    for i, aa in enumerate(sub["cdr3_aa"]):
        rec = healthy_idx.get(aa)
        if rec is not None:
            n_h[i] = rec[0]
            ntop_h[i] = rec[4]
    sub["log_naive_share"] = np.log1p(np.maximum(0.0, n_h - ntop_h))
    sub["is_mid_len"] = sub["aa_len"].between(12, 15).astype(np.float64)
    return sub[["vfam", "j_clean", "aa_len", "f_core", "log10_f_core", "syn_nt", "nbr_mass",
                "log10_ns_clones", "log_naive_share", "is_mid_len"]]


def calibration_from_parts(ns_parts, k_core=1000):
    resting_wave_summaries = []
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

    # Fit OLS background null for synonymous & neighbor wave on unstimulated reference clones!
    # Covariates: [1, log_naive_share, is_mid_len, log10_ns_clones, log10_f_core]
    Xw = np.column_stack([
        np.ones(len(cat)),
        cat["log_naive_share"].to_numpy(),
        cat["is_mid_len"].to_numpy(),
        cat["log10_ns_clones"].to_numpy(),
        cat["log10_f_core"].to_numpy(),
    ])
    reg_eye = 1e-3 * np.eye(Xw.shape[1])
    reg_eye[0, 0] = 0.0
    xtx_inv = np.linalg.inv(Xw.T @ Xw + reg_eye)
    beta_syn_null = xtx_inv @ (Xw.T @ cat["syn_nt"].to_numpy())
    beta_nbr_null = xtx_inv @ (Xw.T @ cat["nbr_mass"].to_numpy())

    # Compute resting repertoire-level top-250 wave excess distribution for Empirical-Bayes abstention prior
    for sub in ns_parts:
        Xs = np.column_stack([
            np.ones(len(sub)),
            sub["log_naive_share"].to_numpy(),
            sub["is_mid_len"].to_numpy(),
            sub["log10_ns_clones"].to_numpy(),
            sub["log10_f_core"].to_numpy(),
        ])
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


def extract_ceiling_features(
    df_canon: pd.DataFrame,
    ref_cal: Dict[str, object],
    healthy_idx: Dict[str, Tuple[int, float, float, int, int]],
    chronic_vdjdb: Optional[set] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Extract singleton-invariant, null-calibrated features for all non-singleton (c >= 2) canonical clonotypes."""
    k_core = int(ref_cal["k_core"])
    ceil = compute_core_ceiling_metrics(df_canon, k_core=k_core)
    ns = df_canon[df_canon["count"] >= 2].copy().reset_index(drop=True)
    if ns.empty or ceil["core_denom"] <= 0:
        return ns, ceil

    ns["freq_raw"] = ns["count"] / float(df_canon["count"].sum())
    ns["f_core"] = ns["count"] / ceil["core_denom"]
    ns["log10_f_core"] = np.log10(np.maximum(ns["f_core"], 1e-8))

    g_mu, g_sd = ref_cal["global"]
    vjl_map = ref_cal["vjl"]
    vl_map = ref_cal["vl"]
    mu_arr = np.full(len(ns), g_mu, dtype=np.float64)
    sd_arr = np.full(len(ns), g_sd, dtype=np.float64)
    for idx, (vf, jc, ln) in enumerate(zip(ns["vfam"], ns["j_clean"], ns["aa_len"])):
        st = vjl_map.get((vf, jc, int(ln)))
        if st is None:
            st = vl_map.get((vf, int(ln)))
        if st is not None:
            mu_arr[idx], sd_arr[idx] = st

    ns["z_core"] = (ns["log10_f_core"] - mu_arr) / sd_arr

    # Raw waves + unstimulated reference null subtraction
    syn_nt, nbr_mass = compute_raw_clonal_waves(ns)
    ns["syn_nt_raw_clean"] = syn_nt
    ns["nbr_mass_raw"] = nbr_mass

    n_h = np.zeros(len(ns), dtype=np.float64)
    ntop_h = np.zeros(len(ns), dtype=np.float64)
    for idx, aa in enumerate(ns["cdr3_aa"]):
        rec = healthy_idx.get(aa)
        if rec is not None:
            n_h[idx] = rec[0]
            ntop_h[idx] = rec[4]

    ns["log_naive_share"] = np.log1p(np.maximum(0.0, n_h - ntop_h))
    ns["healthy_chronic_hits"] = np.log1p(ntop_h)
    ns["is_mid_len"] = ns["aa_len"].between(12, 15).astype(np.float64)
    log10_ns_clones = math.log10(max(len(ns), 10))

    Xw = np.column_stack([
        np.ones(len(ns)),
        ns["log_naive_share"].to_numpy(),
        ns["is_mid_len"].to_numpy(),
        np.full(len(ns), log10_ns_clones),
        ns["log10_f_core"].to_numpy(),
    ])
    syn_null = np.maximum(0.0, Xw @ ref_cal["beta_syn_null"])
    nbr_null = np.maximum(0.0, Xw @ ref_cal["beta_nbr_null"])

    ns["syn_excess"] = np.maximum(0.0, syn_nt - syn_null)
    ns["nbr_excess"] = np.maximum(0.0, nbr_mass - nbr_null)
    ns["wave_excess"] = ns["syn_excess"] + 0.7 * ns["nbr_excess"]

    # Endogenous Bystander Ceiling features (100% metadata-free, singleton-invariant):
    # omega_shift >= 0 measures how inflated the repertoire's Bystander Ceiling is above a young uninflated baseline (-2.35)
    omega = ceil["omega_ceiling"]
    omega_shift = max(0.0, omega - (-2.35)) if math.isfinite(omega) else 0.0
    ns["omega_ceiling"] = omega
    ns["omega_shift"] = omega_shift

    # Upper-apex excess: clones above z_core = 2.0 (roughly top ~100 abundant clones)
    apex_z = np.maximum(0.0, ns["z_core"].to_numpy() - 2.0)
    ns["apex_z_sq"] = apex_z ** 2
    # Crucial interaction: upper-apex concavity modulated by repertoire Bystander Ceiling thickness omega_shift,
    # and relieved when the clone sits inside a genuine polyclonal wave!
    solitary_factor = np.exp(-1.5 * ns["wave_excess"].to_numpy())
    ns["ceiling_solitary_apex"] = (apex_z ** 2) * omega_shift * solitary_factor

    canonical_arch = (
        ns["cdr3_aa"].str.startswith("C")
        & (ns["cdr3_aa"].str.endswith("F") | ns["cdr3_aa"].str.endswith("W"))
        & ns["aa_len"].between(11, 16)
    ).astype(np.float64)
    ns["noncanonical_outlier"] = 1.0 - canonical_arch

    if chronic_vdjdb is not None:
        ns["is_vdjdb_chronic"] = ns["cdr3_aa"].isin(chronic_vdjdb).astype(np.float64)
    else:
        ns["is_vdjdb_chronic"] = 0.0

    # Zero-parameter mechanistic score (CeilingDeconv_Prior):
    # Rewards z_core + null-calibrated wave_excess; penalizes solitary apex clones ONLY proportionally to omega_shift,
    # plus population chronic top-200 memory hits.
    ns["score_abundance"] = ns["f_core"]
    ns["score_m1_ref"] = ns["z_core"]
    ns["score_wave_only"] = ns["z_core"] + 1.1 * ns["syn_excess"] + 0.7 * ns["nbr_excess"] - 0.8 * ns["healthy_chronic_hits"]
    ns["score_ceiling_prior"] = (
        ns["z_core"]
        - 0.35 * ns["ceiling_solitary_apex"]
        + 1.2 * ns["syn_excess"]
        + 0.75 * ns["nbr_excess"]
        + 0.15 * ns["log_naive_share"]
        - 0.9 * ns["healthy_chronic_hits"]
        - 0.4 * ns["noncanonical_outlier"]
    )

    # Repertoire-level Acute Wave Excess Z-score (for negative-control abstention!)
    top250_wave = float(ns.sort_values("f_core", ascending=False).head(250)["wave_excess"].mean())
    wave_activity_z = (top250_wave - float(ref_cal["resting_wave_mu"])) / float(ref_cal["resting_wave_sd"])
    ceil["top250_wave_excess"] = top250_wave
    ceil["wave_activity_z"] = wave_activity_z
    # Smooth Empirical-Bayes repertoire activity gate in (0, 1): ~0.05 on resting blood (Z<=0), ~0.95 on acute burst (Z>=3)
    ceil["repertoire_active_prob"] = float(1.0 / (1.0 + math.exp(-1.3 * (wave_activity_z - 1.5))))

    return ns, ceil


MODEL_COLS = [
    "z_core",
    "apex_z_sq",
    "ceiling_solitary_apex",
    "syn_excess",
    "nbr_excess",
    "log_naive_share",
    "healthy_chronic_hits",
    "noncanonical_outlier",
]


def fit_competing_risks_model(train_dfs: List[pd.DataFrame], l2: float = 5.0) -> Dict[str, object]:
    """Fit smooth threshold-free competing-risks logistic model strictly on CONFIDENTLY LABELED clones (`label in {0, 1}`).

     Safeguards:
       - `label == NaN` clones are NEVER coerced to negative (`0`).
       - Inverse-probability weighting over top-1500 + stratified tail preserves full repertoire support
         with zero `pool_k` cliff!
    """
    X_list, y_list, w_list = [], [], []
    rng = np.random.default_rng(20261118)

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
        X = comb[MODEL_COLS].to_numpy(dtype=np.float64)
        # Equal total weight per donor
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

    # Sign constraints reflecting biophysical generative structure:
    # z_core >= 0, apex_z_sq <= 0, ceiling_solitary_apex <= 0, syn_excess >= 0, nbr_excess >= 0, healthy_chronic_hits <= 0
    bounds = [
        (None, None),   # intercept
        (0.0, None),    # z_core
        (None, 0.0),    # apex_z_sq
        (None, 0.0),    # ceiling_solitary_apex
        (0.0, None),    # syn_excess
        (0.0, None),    # nbr_excess
        (None, None),   # log_naive_share
        (None, 0.0),    # healthy_chronic_hits
        (None, 0.0),    # noncanonical_outlier
    ]

    def loss_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xs @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -float(np.sum(w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))))
        reg = 0.5 * l2 * float(np.sum(beta[1:] ** 2))
        grad = Xs.T @ (w * (p - y))
        grad[1:] += l2 * beta[1:]
        return nll + reg, grad

    res = minimize(loss_grad, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    return {
        "beta": res.x,
        "mu": mu,
        "sd": sd,
        "cols": MODEL_COLS,
        "raw_slopes": {col: float(res.x[i + 1] / sd[i]) for i, col in enumerate(MODEL_COLS)},
    }


def predict_ceiling_deconv(
    df: pd.DataFrame,
    model: Dict[str, object],
    ceil_meta: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (log_odds_score, calibrated_posterior_prob_with_repertoire_abstention)."""
    if df.empty:
        return np.array([]), np.array([])
    X = df[MODEL_COLS].to_numpy(dtype=np.float64)
    Xs = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    logit = np.clip(Xs @ model["beta"], -30.0, 30.0)
    cond_prob = 1.0 / (1.0 + np.exp(-logit))
    active_gate = float(ceil_meta.get("repertoire_active_prob", 1.0))
    post_prob = active_gate * cond_prob
    return logit, post_prob
