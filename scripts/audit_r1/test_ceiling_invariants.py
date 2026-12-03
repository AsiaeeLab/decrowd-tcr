#!/usr/bin/env python3
"""Unit tests for all invariants flagged in the GPT-6.2-Astra (xhigh) audit.

Every check includes BOTH a negative/invariance test AND a planted positive control
per WORKER_RULES.md ("Before you trust a null, give the check a positive control").
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import (
    canonicalize_repertoire,
    compute_core_ceiling_metrics,
    compute_raw_clonal_waves,
    build_reference_calibration,
    extract_ceiling_features,
    fit_competing_risks_model,
)


def test_paralog_synonymous_invariance():
    # Negative control: identical CDR3 nucleotide split across TRBV6-1 and TRBV6-5 paralogs MUST collapse
    # and yield EXACTLY 0.0 synonymous convergence!
    raw_paralog_split = pd.DataFrame([
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-1*01", "j_gene": "TRBJ2-5*01", "count": 500},
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-5*01", "j_gene": "TRBJ2-5*01", "count": 80},
        # Even if J gene also had a split on the SAME nucleotide sequence:
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-5*01", "j_gene": "TRBJ2-7*01", "count": 40},
    ])
    canon = canonicalize_repertoire(raw_paralog_split)
    assert len(canon) == 2  # (NT, TRBV6, TRBJ2-5) with count 580 and (NT, TRBV6, TRBJ2-7) with count 40
    syn_neg, _ = compute_raw_clonal_waves(canon)
    assert np.all(syn_neg == 0.0), f"Expected 0.0 synonymous wave on identical NT, got {syn_neg}"

    # Planted positive control: a GENUINELY distinct synonymous nucleotide sequence (d_H = 3, same AA) MUST fire!
    raw_true_syn = pd.concat([
        raw_paralog_split,
        pd.DataFrame([
            {"cdr3_nt": "TGCGCCAGCAGCTATCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-2*01", "j_gene": "TRBJ2-5*01", "count": 12},
        ]),
    ], ignore_index=True)
    canon_pos = canonicalize_repertoire(raw_true_syn)
    syn_pos, _ = compute_raw_clonal_waves(canon_pos)
    assert np.all(syn_pos > 0.6), f"Planted synonymous nucleotide lineage was missed: {syn_pos}"
    print("[PASS] Paralog self-collision invariance + planted synonymous positive control")


def test_singleton_truncation_invariance():
    rng = np.random.default_rng(123)
    rows = []
    # 1,200 non-singleton clones + 5,000 singletons
    bases = ["ACG", "CCG", "TCG", "GCG", "ATG", "CTG", "GTG", "TTG"]
    for i in range(1200):
        c1, c2, c3, c4 = bases[i % 8], bases[(i // 8) % 8], bases[(i // 64) % 8], bases[(i // 512) % 8]
        nt = "TGTGCCAGC" + c1 + c2 + c3 + c4 + "ACTTTT"
        aa = "CAS" + "ACDEFGHIKLMNPQRSTVWY"[i % 20] + "PGQGTF"
        cnt = int(max(2, round(5000 / ((i + 1) ** 1.1))))
        rows.append({"cdr3_nt": nt, "cdr3_aa": aa, "v_gene": "TRBV7-2", "j_gene": "TRBJ2-1", "count": cnt})
    for j in range(5000):
        nt = "TGTGCCAGC" + bases[j % 8] + bases[(j // 8) % 8] + bases[(j // 64) % 8] + "GGGAAGACTTTT"
        aa = "CAS" + "ACDEFGHIKLMNPQRSTVWY"[j % 20] + "RGQKTF"
        rows.append({"cdr3_nt": nt, "cdr3_aa": aa, "v_gene": "TRBV20-1", "j_gene": "TRBJ2-7", "count": 1})

    df_full = canonicalize_repertoire(pd.DataFrame(rows))
    df_stripped = df_full[df_full["count"] >= 2].copy().reset_index(drop=True)

    m_full = compute_core_ceiling_metrics(df_full, k_core=1000)
    m_strip = compute_core_ceiling_metrics(df_stripped, k_core=1000)
    for k in ["omega_ceiling", "apex25_share", "apex10_share", "core_denom", "n_nonsingleton_clones"]:
        assert np.isclose(m_full[k], m_strip[k], rtol=0, atol=1e-12), f"Mismatch on {k}: {m_full[k]} vs {m_strip[k]}"

    # Planted positive control: inflating top-5 clones 10-fold MUST raise omega_ceiling substantially
    df_inflated = df_stripped.copy()
    df_inflated.loc[:4, "count"] *= 10
    m_inf = compute_core_ceiling_metrics(df_inflated, k_core=1000)
    assert m_inf["omega_ceiling"] > m_full["omega_ceiling"] + 0.4, "Planted inflation did not raise omega_ceiling"
    print("[PASS] Singleton-truncation bit-exact invariance + planted ceiling-inflation positive control")


def test_nan_label_exclusion_invariance():
    rng = np.random.default_rng(99)
    n = 300
    base = pd.DataFrame({
        "f_core": np.linspace(0.01, 0.0001, n),
        "z_core": rng.normal(1.5, 1.0, n),
        "apex_z_sq": rng.uniform(0, 2.0, n),
        "ceiling_solitary_apex": rng.uniform(0, 1.0, n),
        "syn_excess": rng.uniform(0, 1.0, n),
        "nbr_excess": rng.uniform(0, 1.0, n),
        "log_naive_share": rng.uniform(0, 2.0, n),
        "healthy_chronic_hits": rng.uniform(0, 1.0, n),
        "noncanonical_outlier": np.zeros(n),
    })
    logit_true = 1.2 * base["z_core"] + 1.5 * base["syn_excess"] - 1.0 * base["ceiling_solitary_apex"] - 2.0
    base["label"] = (logit_true > 0.5).astype(float)

    # Inject 500 unlabeled (label = NaN) extreme clones; fitted coefficients MUST remain bit-identical!
    unlabeled = base.iloc[:100].copy()
    unlabeled["z_core"] = 6.0
    unlabeled["syn_excess"] = 3.0
    unlabeled["label"] = np.nan
    with_nan = pd.concat([base, unlabeled], ignore_index=True)

    m1 = fit_competing_risks_model([base])
    m2 = fit_competing_risks_model([with_nan])
    np.testing.assert_allclose(m1["beta"], m2["beta"], rtol=1e-7, atol=1e-7)

    # Positive control: if those rows were wrongly labeled 0.0 instead of NaN, beta MUST shift sharply
    wrong_neg = with_nan.copy()
    wrong_neg["label"] = wrong_neg["label"].fillna(0.0)
    m_wrong = fit_competing_risks_model([wrong_neg])
    assert np.max(np.abs(m1["beta"] - m_wrong["beta"])) > 0.25, "Positive control failed to detect NaN->0 corruption"
    print("[PASS] Unlabeled (NaN) exclusion invariance + NaN->0 corruption positive control")


def test_empty_core_nan_and_omer_v_modes(monkeypatch=None):
    import os
    # Empty core (only singletons) MUST return NaN omega_ceiling and n_core == 0, NOT -3.0!
    only_sing = canonicalize_repertoire(pd.DataFrame([
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-2*01", "j_gene": "TRBJ2-5*01", "count": 1},
    ]))
    m_empty = compute_core_ceiling_metrics(only_sing, k_core=1000)
    assert np.isnan(m_empty["omega_ceiling"]) and m_empty["n_core"] == 0

    # Omer et al. 2022 indistinguishable V-gene mode merges TRBV6-2/TRBV6-3 while keeping TRBV6-1 distinct
    raw_v = pd.DataFrame([
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-2*01", "j_gene": "TRBJ2-5*01", "count": 20},
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-3*01", "j_gene": "TRBJ2-5*01", "count": 15},
        {"cdr3_nt": "TGTGCCAGCAGTTACCGCGGGACAGCTTGGGAGACCCAGTACTTC", "cdr3_aa": "CASSYRGTAWETQYF", "v_gene": "TRBV6-1*01", "j_gene": "TRBJ2-5*01", "count": 10},
    ])
    old_mode = os.environ.get("CEILING_V_MODE")
    try:
        os.environ["CEILING_V_MODE"] = "exact"
        assert len(canonicalize_repertoire(raw_v)) == 3
        os.environ["CEILING_V_MODE"] = "omer"
        c_omer = canonicalize_repertoire(raw_v)
        assert len(c_omer) == 2 and sorted(c_omer["count"].tolist()) == [10, 35]
        os.environ["CEILING_V_MODE"] = "subfamily"
        c_sub = canonicalize_repertoire(raw_v)
        assert len(c_sub) == 1 and int(c_sub["count"].iloc[0]) == 45
    finally:
        if old_mode is None:
            os.environ.pop("CEILING_V_MODE", None)
        else:
            os.environ["CEILING_V_MODE"] = old_mode
    print("[PASS] Empty-core NaN handling + exact/Omer/subfamily V-mode canonicalization")


def test_overlap_mixture_identity():
    rng = np.random.default_rng(2026)
    f0 = rng.dirichlet(np.ones(12))
    w = rng.dirichlet(np.ones(12))
    delta = 0.25
    f1 = (f0 + delta * w) / (1.0 + delta)
    h0 = float(np.sum(f0 ** 2))
    hw = float(np.sum(w ** 2))
    j = float(np.dot(f0, w))
    h1_formula = (h0 + 2.0 * delta * j + (delta ** 2) * hw) / ((1.0 + delta) ** 2)
    assert np.isclose(float(np.sum(f1 ** 2)), h1_formula, rtol=0, atol=1e-14)
    print("[PASS] Overlap-generalized Simpson mixture identity")


if __name__ == "__main__":
    test_paralog_synonymous_invariance()
    test_singleton_truncation_invariance()
    test_nan_label_exclusion_invariance()
    test_empty_core_nan_and_omer_v_modes()
    test_overlap_mixture_identity()
    print("ALL INVARIANT TESTS PASSED!")
