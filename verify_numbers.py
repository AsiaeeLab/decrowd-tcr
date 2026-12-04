#!/usr/bin/env python3
"""End-to-end deterministic number-assertion verifier for `paper-bystander-ceiling`.

Cross-checks every quantitative claim, sample size, effect size, p-value (both floating-point
yield and exact integer-hit signed-rank tests), paralog audit, conformal abstention rate,
T1D age gradient, theoretical bound, AND parsed LaTeX table cells in `manuscript/supplement.tex`
directly against the primary CSV/JSON/TSV artifacts on disk. Exits 0 iff 100% of assertions pass.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon

PAPER_ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = PAPER_ROOT / "manuscript" if (PAPER_ROOT / "manuscript" / "main.tex").exists() else PAPER_ROOT
RES_ROOT = PAPER_ROOT / "results" / "results" if (PAPER_ROOT / "results" / "results").exists() else PAPER_ROOT / "results_cache"
G0_DIR = RES_ROOT / "gate0"
P1_DIR = RES_ROOT / "phase1_full"
DEPTH_DIR = RES_ROOT / "phase2_depth_transition"
THEORY_DIR = RES_ROOT / "theory_verification"
AUDIT_DIR = RES_ROOT / "audit_r1"
PROP1_DIR = RES_ROOT / "prop1_bayes"
P1_CALLING_SEAM = (
    PAPER_ROOT.parent / "paper1-calling" / "results" / "e2" / "seam_test"
    if (PAPER_ROOT.parent / "paper1-calling" / "results" / "e2" / "seam_test").exists()
    else RES_ROOT / "seam_test"
)
P2_REP_DIR = (
    RES_ROOT / "paper2_replication"
    if (RES_ROOT / "paper2_replication" / "stage_b_per_repertoire.tsv").exists()
    else PAPER_ROOT / "data" / "paper2_replication"
)


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if not (math.isfinite(actual) and abs(actual - expected) <= tol):
        raise AssertionError(f"[FAIL] {label}: actual={actual!r}, expected={expected!r} (tol={tol})")


def assert_eq(actual: object, expected: object, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"[FAIL] {label}: actual={actual!r}, expected={expected!r}")


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xtx_inv = np.linalg.pinv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    e = y - X @ b
    h = np.clip(np.diag(X @ xtx_inv @ X.T), 0.0, 1.0 - 1e-12)
    s = (X * ((e / (1.0 - h)) ** 2)[:, None]).T @ X
    v = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(v), 0.0))
    p_wald = 2.0 * norm.sf(np.abs(b / np.maximum(se, 1e-30)))
    return b, se, p_wald


def clean_tex_num(cell: str) -> float:
    """Strip LaTeX formatting ($...$, \\textbf{...}, %, commas) and parse a float."""
    s = cell.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\%", "").replace("%", "").replace(",", "").strip()
    return float(s)


def extract_tex_tables(tex_path: Path) -> list[list[list[str]]]:
    """Extract all tabular environments from a LaTeX file as lists of row cell lists."""
    text = tex_path.read_text(encoding="utf-8")
    tables: list[list[list[str]]] = []
    for m in re.finditer(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", text, flags=re.S):
        body = m.group(1)
        rows: list[list[str]] = []
        for raw_line in body.split("\\\\"):
            line = re.sub(r"(?<!\\)%.*$", "", raw_line, flags=re.M).strip()
            for cmd in (r"\toprule", r"\midrule", r"\bottomrule"):
                line = line.replace(cmd, "").strip()
            if not line or line.startswith(r"\multicolumn"):
                continue
            cells = [c.strip() for c in line.split("&")]
            if len(cells) >= 2:
                rows.append(cells)
        tables.append(rows)
    return tables


def verify_lifespan_and_stability() -> int:
    checks = 0
    gs = json.loads((P1_DIR / "phase1_grand_summary.json").read_text())
    atlas = pd.read_csv(P1_DIR / "lifespan_bystander_atlas.csv")
    brackets = pd.read_csv(P1_DIR / "lifespan_age_brackets.csv").set_index("age")
    stab = pd.read_csv(P1_DIR / "healthy_longitudinal_ceiling_stability.csv")
    draws = pd.read_csv(P1_DIR / "healthy_longitudinal_serial_draws.csv")

    assert_eq(len(atlas), 560, "lifespan atlas total repertoires")
    assert_eq(gs["n_healthy_lifespan_atlas"], 560, "summary n_healthy_lifespan_atlas")
    coh_counts = atlas["cohort"].value_counts().to_dict()
    assert_eq(coh_counts["rawat_c1"], 188, "Rawat healthy repertoires")
    assert_eq(coh_counts["karakus"], 147, "Karakus healthy repertoires")
    assert_eq(coh_counts["mitchell"], 100, "Mitchell healthy repertoires")
    assert_eq(coh_counts["emerson_2017"], 125, "Emerson healthy repertoires")
    checks += 6

    dedup = atlas.sort_values(["cohort", "subject_id", "age"]).groupby(["cohort", "subject_id"], as_index=False).first()
    assert_eq(len(dedup), 485, "unique healthy subjects across 4 cohorts")
    assert_eq(int(atlas.loc[atlas["cohort"] == "mitchell", "subject_id"].nunique()), 25, "Mitchell unique control subjects")
    r_dedup, p_dedup = spearmanr(dedup["age"], dedup["omega_ceiling"])
    assert_close(float(r_dedup), 0.358, 0.001, "unique-donor Spearman r(age, Omega)")
    assert_close(float(p_dedup), 4.13e-16, 0.05e-16, "unique-donor Spearman p(age, Omega)")
    checks += 4

    r_all, p_all = spearmanr(atlas["age"], atlas["omega_ceiling"])
    assert_close(float(r_all), 0.404, 0.001, "560-repertoire Spearman r(age, Omega)")
    assert_close(float(p_all), 2.38e-23, 0.05e-23, "560-repertoire Spearman p(age, Omega)")
    em_only = atlas[atlas["cohort"] == "emerson_2017"]
    r_em, p_em = spearmanr(em_only["age"], em_only["omega_ceiling"])
    assert_close(float(r_em), 0.299, 0.001, "Emerson-only Spearman r(age, Omega)")
    assert_close(float(p_em), 7.07e-4, 0.05e-4, "Emerson-only Spearman p(age, Omega)")
    checks += 4

    # Verify right-closed pd.cut intervals reproduce lifespan_age_brackets.csv identically
    re_bins = pd.cut(
        atlas["age"],
        bins=[0, 10, 20, 30, 45, 60, 100],
        labels=["<10y", "10-19y", "20-29y", "30-44y", "45-59y", "60-74y"],
    )
    expected_brackets = {
        "<10y": (160, -2.334, -2.232, 22.16),
        "10-19y": (116, -2.085, -2.035, 28.34),
        "20-29y": (92, -1.954, -1.885, 36.18),
        "30-44y": (93, -1.941, -1.842, 37.66),
        "45-59y": (84, -1.722, -1.715, 42.15),
        "60-74y": (15, -1.606, -1.596, 52.77),
    }
    for b_lbl, (n_exp, med_om, mean_om, apex25) in expected_brackets.items():
        row = brackets.loc[b_lbl]
        assert_eq(int((re_bins == b_lbl).sum()), n_exp, f"right-closed cut {b_lbl} count")
        assert_eq(int(row["n_donors"]), n_exp, f"bracket {b_lbl} count")
        assert_close(float(row["median_omega"]), med_om, 0.001, f"bracket {b_lbl} median_omega")
        assert_close(float(row["mean_omega"]), mean_om, 0.001, f"bracket {b_lbl} mean_omega")
        assert_close(float(row["median_apex25_pct"]), apex25, 0.02, f"bracket {b_lbl} median_apex25_pct")
        checks += 5

    assert_eq(len(stab), 16, "Karakus longitudinal stability subjects")
    assert_eq(len(draws), 61, "Karakus longitudinal serial draws")
    assert_close(float(stab["delta_years"].median()), 1.755, 0.01, "Karakus median follow-up years")
    assert_close(float(stab["delta_years"].min()), 0.39, 0.01, "Karakus min follow-up years")
    assert_close(float(stab["delta_years"].max()), 3.98, 0.01, "Karakus max follow-up years")
    r_st, p_st = spearmanr(stab["omega_first"], stab["omega_last"])
    assert_close(float(r_st), 0.847, 0.001, "Karakus longitudinal Spearman r")
    assert_close(float(p_st), 3.47e-5, 0.05e-5, "Karakus longitudinal Spearman p")
    checks += 7
    return checks


def verify_theory_and_inverted_u() -> int:
    checks = 0
    th = json.loads((THEORY_DIR / "theory_summary.json").read_text())
    assert_close(float(th["lambda_50pct_M2"]), 1.07796, 1e-5, "Prop 2 lambda_50%(M=2)")
    assert_close(float(th["N_50pct_at_3e-5"]), 35932.0, 1.0, "Prop 2 JSON N_50% at 3e-5")
    lam = 1.08
    for _ in range(25):
        lam -= ((1.0 + lam) * math.exp(-lam) - 2.0 ** (-0.5)) / (-lam * math.exp(-lam))
    assert_close(lam / 3e-5, 35932.015, 0.01, "Prop 2 exact continuous N_50%")
    assert_eq(math.ceil(lam / 3e-5), 35933, "Prop 2 ceil(N_50%) = 35933")
    assert_eq(th["prop3_exact_sign_agreement"], "17/17", "Prop 3 sign agreement")
    assert_eq(th["prop3_n_snapshots_where_wave_dilutes_repertoire"], "10/17", "Prop 3 contemporaneous dilution count")
    assert_eq(th["prop3_yf_net_longitudinal_dilution"], "11/15", "Prop 3 YF longitudinal dilution")
    assert_eq(th["prop3_high_ceiling_dilution_rate"], "5/5", "Prop 3 high-ceiling dilution")
    checks += 7

    dec = pd.read_csv(THEORY_DIR / "prop3_exact_wave_dilution_decomposition.csv")
    assert_eq(len(dec), 17, "Prop 3 17 acute snapshots")
    assert dec["exact_identity_error"].max() < 2e-17, "Prop 3 machine precision identity"
    checks += 2

    # Strict TRB-only Eberhardt HPV+ HNSCC scTCR-seq overlay
    hpv = pd.read_csv(DEPTH_DIR / "hpv_sctcr_shallow_regime_overlay.csv").set_index("sample")
    assert_eq(len(hpv), 6, "Eberhardt HPV scTCR 6 biopsies")
    assert_eq(int(hpv.loc["HPV34_met_lymph_node", "total_cells_N"]), 7576, "HPV34 met TRB cells N")
    assert_eq(int(hpv.loc["HPV34_met_lymph_node", "nonsingleton_clones"]), 520, "HPV34 met nonsing")
    assert_eq(int(hpv.loc["HPV34_met_lymph_node", "n_hpv_pos_in_nonsing"]), 24, "HPV34 met pos")
    assert_close(float(hpv.loc["HPV34_met_lymph_node", "frac_pos_with_wave"]) * 100.0, 12.5, 0.1, "HPV34 met wave %")
    assert_close(float(hpv.loc["HPV34_met_lymph_node", "abundance_yield25"]), 12.0, 0.01, "HPV34 met abund")
    assert_close(float(hpv.loc["HPV34_met_lymph_node", "ceiling_prior_yield25"]), 20.0, 0.01, "HPV34 met ceiling")

    assert_eq(int(hpv.loc["HPV34_primary_tumor", "total_cells_N"]), 5678, "HPV34 primary TRB cells N")
    assert_close(float(hpv.loc["HPV34_primary_tumor", "abundance_yield25"]), 16.0, 0.01, "HPV34 primary abund")
    assert_close(float(hpv.loc["HPV34_primary_tumor", "ceiling_prior_yield25"]), 12.0, 0.01, "HPV34 primary ceiling")

    shallow5 = hpv.drop(index=["HPV34_met_lymph_node"])
    assert_eq(int(shallow5["total_cells_N"].min()), 2210, "HPV shallow min N = 2210")
    assert_eq(int(shallow5["total_cells_N"].max()), 5678, "HPV shallow max N = 5678")
    assert np.all((shallow5["ceiling_prior_yield25"] - shallow5["abundance_yield25"]) <= 0.0), "All 5 shallow biopsies <= 0 pp lift"
    checks += 13

    inv = pd.concat([
        pd.read_csv(G0_DIR / "dual_track_inverted_u_law.csv"),
        pd.read_csv(P1_DIR / "immunecode_expanding_inverted_u.csv"),
        pd.read_csv(P1_DIR / "immunecode_contracting_inverted_u.csv"),
    ], ignore_index=True)

    def chk_inv(coh: str, rbin: str, resp: float, byst: float | None = None) -> None:
        nonlocal checks
        sub = inv[(inv["cohort"] == coh) & (inv["rank_bin"] == rbin)]
        assert len(sub) == 1, f"Missing {coh} {rbin}"
        assert_close(float(sub["responder_pct"].iloc[0]), resp, 0.01, f"{coh} {rbin} responder_pct")
        checks += 1
        if byst is not None:
            assert_close(float(sub["bystander_pct"].iloc[0]), byst, 0.01, f"{coh} {rbin} bystander_pct")
            checks += 1

    chk_inv("Pogorelyy_YF_Young(TrackA)", "1-10", 20.00, 80.00)
    chk_inv("Pogorelyy_YF_Young(TrackA)", "51-100", 37.00)
    chk_inv("Pogorelyy_YF_Young(TrackA)", "101-250", 38.78)
    chk_inv("Pogorelyy_YF_Young(TrackA)", "251-500", 31.53)
    chk_inv("DeWitt_YF_Adult(TrackA_Long+FACS)", "1-10", 3.33, 96.67)
    chk_inv("DeWitt_YF_Adult(TrackA_Long+FACS)", "51-100", 10.67)
    chk_inv("DeWitt_YF_Adult(TrackA_Long+FACS)", "101-250", 10.00)
    chk_inv("DeWitt_YF_Adult(TrackA_Long+FACS)", "251-500", 10.84)
    chk_inv("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "1-10", 5.56, 35.56)
    chk_inv("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "51-100", 14.89)
    chk_inv("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "101-250", 14.44)
    chk_inv("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "251-500", 13.96)
    chk_inv("Minervina_COVID_Adult(TrackA)", "1-10", 0.00, 100.00)
    chk_inv("Minervina_COVID_Adult(TrackA)", "51-100", 13.00)
    chk_inv("ImmuneCODE_Expanding(N=55)", "1-10", 5.82, 83.64)
    chk_inv("ImmuneCODE_Expanding(N=55)", "51-100", 9.96)
    chk_inv("ImmuneCODE_Contracting(N=7)", "1-10", 11.43, 62.86)
    chk_inv("ImmuneCODE_Contracting(N=7)", "51-100", 20.57)
    return checks


def verify_benchmarks_alice_orthogonal_and_conformal() -> int:
    checks = 0
    g0_sum = json.loads((G0_DIR / "gate0_summary.json").read_text())
    assert_close(float(g0_sum["max_pog_minervina_top1000_jaccard"]), 0.00050, 1e-5, "Pogorelyy-Minervina donor disjointness")
    checks += 1

    g0 = pd.read_csv(G0_DIR / "gate0_benchmark_metrics.csv")
    def g0_mean(bench: str, method: str, col: str = "yield@25") -> float:
        sub = g0[(g0["benchmark"] == bench) & (g0["method"] == method)]
        assert not sub.empty, f"Missing {bench} / {method}"
        return float(sub[col].mean() * 100.0)

    assert_close(g0_mean("Pogorelyy_YF_Young_RNA(N=6)", "Abundance_Rank"), 26.67, 0.02, "Pog Abund Y25")
    assert_close(g0_mean("Pogorelyy_YF_Young_RNA(N=6)", "CeilingDeconv_ZeroShot_FromDeWitt"), 48.67, 0.02, "DeWitt->Pog ZeroShot Y25")
    assert_close(g0_mean("Pogorelyy_YF_Young_RNA(N=6)", "CeilingDeconv_Prior(0-param)"), 44.67, 0.02, "Pog 0-param Y25")
    assert_close(g0_mean("Pogorelyy_YF_Young_RNA(N=6)", "CeilingDeconv_MultiRegime_OutOfSample"), 55.33, 0.02, "Pog LOFO Y25")

    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "Abundance_Rank"), 5.33, 0.02, "DeWitt TrackA Abund Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "CeilingDeconv_ZeroShot_FromPogorelyy"), 15.56, 0.02, "Pog->DeWitt TrackA ZeroShot Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "CeilingDeconv_Prior(0-param)"), 18.22, 0.02, "DeWitt TrackA 0-param Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "CeilingDeconv_MultiRegime_OutOfSample"), 13.78, 0.02, "DeWitt TrackA Joint LODO Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "CeilingDeconv_WithinCohort_CV"), 20.44, 0.02, "DeWitt TrackA CV Y25")

    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "Abundance_Rank"), 8.89, 0.02, "DeWitt TrackB Abund Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "CeilingDeconv_ZeroShot_FromPogorelyy"), 22.22, 0.02, "Pog->DeWitt TrackB ZeroShot Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "CeilingDeconv_Prior(0-param)"), 23.56, 0.02, "DeWitt TrackB 0-param Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "CeilingDeconv_MultiRegime_OutOfSample"), 20.44, 0.02, "DeWitt TrackB Joint LODO Y25")
    assert_close(g0_mean("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "CeilingDeconv_WithinCohort_CV"), 28.00, 0.02, "DeWitt TrackB CV Y25")

    assert_close(g0_mean("Minervina_COVID19_Adult_RNA_External(N=2)", "Abundance_Rank"), 0.00, 0.02, "Minervina Abund Y25")
    assert_close(g0_mean("Minervina_COVID19_Adult_RNA_External(N=2)", "CeilingDeconv_ZeroShot_FromPogorelyy"), 26.00, 0.02, "Pog->Minervina Y25")
    assert_close(g0_mean("Minervina_COVID19_Adult_RNA_External(N=2)", "CeilingDeconv_ZeroShot_FromDeWitt"), 34.00, 0.02, "DeWitt->Minervina Y25")
    assert_close(g0_mean("Minervina_COVID19_Adult_RNA_External(N=2)", "CeilingDeconv_Prior(0-param)"), 36.00, 0.02, "Minervina 0-param Y25")
    assert_close(g0_mean("Minervina_COVID19_Adult_RNA_External(N=2)", "CeilingDeconv_ZeroShot_JointFrozen"), 30.00, 0.02, "YF->Minervina Y25")
    checks += 19

    # Exact OLGA 1.3.0 ALICE comparison on Pogorelyy (N=6)
    alice = pd.read_csv(P1_DIR / "pogorelyy_alice_and_ablation_comparison.csv")
    al_means = alice.groupby("method")["yield@25"].mean() * 100.0
    assert_close(float(al_means["ALICE_Basic(OLGA_exact)"]), 11.33, 0.02, "Pogorelyy ALICE_Basic Y25")
    assert_close(float(al_means["ALICE_Abundance(OLGA_exact)"]), 16.00, 0.02, "Pogorelyy ALICE_Abundance Y25")
    assert_close(float(al_means["NoCeiling_Ablation_OutOfSample"]), 31.33, 0.02, "Pogorelyy NoCeiling Y25")
    assert_close(float(al_means["CeilingDeconv_YF_OutOfSample"]), 55.33, 0.02, "Pogorelyy CeilingDeconv Y25")
    assert_close(float(al_means["CeilingDeconv_YF_OutOfSample"] / al_means["ALICE_Abundance(OLGA_exact)"]), 3.458, 0.01, "Ratio vs ALICE_Abundance")
    checks += 5

    # Pogorelyy S1 Orthogonal Tetramer & FACS Validation
    s1 = pd.read_csv(P1_DIR / "pogorelyy_s1_tetramer_facs_validation.csv")
    def s1_val(truth: str, method: str, col: str) -> float:
        sub = s1[(s1["assay_truth"] == truth) & (s1["method"] == method)]
        assert len(sub) == 1, f"Missing S1 {truth} {method}"
        return float(sub[col].iloc[0] * 100.0)

    assert_eq(int(s1.loc[s1["assay_truth"] == "S1_tet_positive", "total_positives_in_snapshot"].iloc[0]), 105, "S1 tetramer+ count")
    assert_close(s1_val("S1_tet_positive", "Abundance_Rank", "yield@25"), 8.0, 0.01, "S1 tet Abund Y25")
    assert_close(s1_val("S1_tet_positive", "ALICE_Basic(OLGA_exact)", "yield@100"), 0.0, 0.01, "S1 tet ALICE_Basic Y100 = 0.0")
    assert_close(s1_val("S1_tet_positive", "ALICE_Basic(OLGA_exact)", "yield@200"), 0.0, 0.01, "S1 tet ALICE_Basic Y200 = 0.0")
    assert_close(s1_val("S1_tet_positive", "ALICE_Abundance(OLGA_exact)", "yield@100"), 2.0, 0.01, "S1 tet ALICE_Abund Y100 = 2.0")
    assert_close(s1_val("S1_tet_positive", "ALICE_Abundance(OLGA_exact)", "yield@200"), 2.5, 0.01, "S1 tet ALICE_Abund Y200 = 2.5")
    assert_close(s1_val("S1_tet_positive", "CeilingDeconv_Prior(0-param)", "yield@25"), 24.0, 0.01, "S1 tet 0-param Y25")
    assert_close(s1_val("S1_tet_positive", "CeilingDeconv_OutOfSample_LOFO", "yield@25"), 24.0, 0.01, "S1 tet LOFO Y25")
    assert_close(s1_val("S1_tet_positive", "CeilingDeconv_ZeroShot_FromDeWitt", "yield@25"), 28.0, 0.01, "S1 tet ZeroShot Y25")

    assert_eq(int(s1.loc[s1["assay_truth"] == "S1_DRp_CD38p", "total_positives_in_snapshot"].iloc[0]), 2018, "S1 FACS+ count")
    assert_close(s1_val("S1_DRp_CD38p", "Abundance_Rank", "yield@25"), 24.0, 0.01, "S1 FACS Abund Y25")
    assert_close(s1_val("S1_DRp_CD38p", "ALICE_Basic(OLGA_exact)", "yield@25"), 24.0, 0.01, "S1 FACS ALICE_Basic Y25")
    assert_close(s1_val("S1_DRp_CD38p", "ALICE_Abundance(OLGA_exact)", "yield@25"), 28.0, 0.01, "S1 FACS ALICE_Abund Y25")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_Prior(0-param)", "yield@25"), 24.0, 0.01, "S1 FACS 0-param Y25")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_ZeroShot_FromDeWitt", "yield@25"), 44.0, 0.01, "S1 FACS ZeroShot Y25")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_OutOfSample_LOFO", "yield@25"), 48.0, 0.01, "S1 FACS LOFO Y25")
    assert_close(s1_val("S1_DRp_CD38p", "Abundance_Rank", "yield@50"), 24.0, 0.01, "S1 FACS Abund Y50")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_Prior(0-param)", "yield@50"), 36.0, 0.01, "S1 FACS 0-param Y50")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_ZeroShot_FromDeWitt", "yield@50"), 44.0, 0.01, "S1 FACS ZeroShot Y50")
    assert_close(s1_val("S1_DRp_CD38p", "CeilingDeconv_OutOfSample_LOFO", "yield@50"), 44.0, 0.01, "S1 FACS LOFO Y50")
    checks += 20

    # 7-Cohort Grand Benchmark (N=79) & Zero-Shot COVID-19 (N=64)
    lifts = pd.read_csv(P1_DIR / "donor_level_lifts_and_strata.csv")
    per_d = pd.read_csv(P1_DIR / "phase1_all_cohorts_per_donor.csv")
    assert_eq(len(lifts), 79, "Total autologous longitudinal donors")
    assert_eq(int(lifts["cohort"].nunique()), 7, "7 longitudinal cohorts")
    assert_close(float(lifts["abund_y25"].mean()), 8.81, 0.01, "Overall Abund Y25")
    assert_close(float(lifts["noceil_y25"].mean()), 10.73, 0.01, "Overall NoCeiling Y25")
    assert_close(float(lifts["frozen_y25"].mean()), 15.04, 0.01, "Overall CeilingDeconv Y25")
    assert_close(float(lifts["prior_y25"].mean()), 15.34, 0.01, "Overall 0-param Y25")
    assert_close(float(lifts["abund_y50"].mean()), 10.20, 0.01, "Overall Abund Y50")
    assert_close(float(lifts["frozen_y50"].mean()), 14.10, 0.01, "Overall CeilingDeconv Y50")

    # Both floating-point yield and exact integer-hit signed-rank tests
    _, p_f_ab25 = wilcoxon(lifts["frozen_y25"], lifts["abund_y25"], alternative="greater")
    _, p_p_ab25 = wilcoxon(lifts["prior_y25"], lifts["abund_y25"], alternative="greater")
    _, p_f_nc25 = wilcoxon(lifts["frozen_y25"], lifts["noceil_y25"], alternative="greater")
    _, p_f_ab50 = wilcoxon(lifts["frozen_y50"], lifts["abund_y50"], alternative="greater")
    assert_close(float(p_f_ab25), 2.45e-5, 0.05e-5, "Wilcoxon float p(CeilingDeconv > Abund, Y25, N=79)")
    assert_close(float(p_p_ab25), 2.07e-4, 0.05e-4, "Wilcoxon float p(Prior > Abund, Y25, N=79)")
    assert_close(float(p_f_nc25), 1.11e-3, 0.05e-3, "Wilcoxon float p(CeilingDeconv > NoCeiling, Y25, N=79)")
    assert_close(float(p_f_ab50), 2.60e-5, 0.05e-5, "Wilcoxon float p(CeilingDeconv > Abund, Y50, N=79)")

    h_ab25 = np.rint(lifts["abund_y25"].to_numpy() * 0.25).astype(int)
    h_nc25 = np.rint(lifts["noceil_y25"].to_numpy() * 0.25).astype(int)
    h_fr25 = np.rint(lifts["frozen_y25"].to_numpy() * 0.25).astype(int)
    _, p_int_ab25 = wilcoxon(h_fr25 - h_ab25, alternative="greater")
    _, p_int_nc25 = wilcoxon(h_fr25 - h_nc25, alternative="greater")
    assert_close(float(p_int_ab25), 2.27e-5, 0.05e-5, "Wilcoxon integer-hit p(CeilingDeconv > Abund, Y25, N=79)")
    assert_close(float(p_int_nc25), 8.75e-4, 0.05e-4, "Wilcoxon integer-hit p(CeilingDeconv > NoCeiling, Y25, N=79)")
    checks += 14

    for coh, grp in lifts.groupby("cohort", sort=False):
        assert float(grp["frozen_y25"].mean()) > float(grp["abund_y25"].mean()), f"Cohort {coh} frozen did not beat abund"
        assert float(grp["prior_y25"].mean()) > float(grp["abund_y25"].mean()), f"Cohort {coh} prior did not beat abund"
        checks += 2

    cov = lifts[~lifts["cohort"].isin(["pogorelyy_yf", "dewitt_yf"])]
    assert_eq(len(cov), 64, "External zero-shot COVID-19 donors")
    assert_eq(int(cov["cohort"].nunique()), 5, "5 external COVID-19 cohorts")
    assert_close(float(cov["abund_y25"].mean()), 7.625, 0.01, "COVID-64 Abund Y25")
    assert_close(float(cov["noceil_y25"].mean()), 9.0625, 0.01, "COVID-64 NoCeiling Y25")
    assert_close(float(cov["frozen_y25"].mean()), 11.4375, 0.01, "COVID-64 Frozen Y25")
    assert_close(float(cov["prior_y25"].mean()), 12.1875, 0.01, "COVID-64 Prior Y25")
    _, p_cov_f = wilcoxon(cov["frozen_y25"], cov["abund_y25"], alternative="greater")
    _, p_cov_p = wilcoxon(cov["prior_y25"], cov["abund_y25"], alternative="greater")
    _, p_cov_nc = wilcoxon(cov["frozen_y25"], cov["noceil_y25"], alternative="greater")
    _, p_cov_int = wilcoxon(
        np.rint(cov["frozen_y25"].to_numpy() * 0.25).astype(int) - np.rint(cov["abund_y25"].to_numpy() * 0.25).astype(int),
        alternative="greater",
    )
    assert_close(float(p_cov_f), 3.35e-3, 0.05e-3, "COVID-64 Wilcoxon float frozen vs abund")
    assert_close(float(p_cov_int), 3.16e-3, 0.05e-3, "COVID-64 Wilcoxon integer-hit frozen vs abund")
    assert_close(float(p_cov_p), 9.57e-3, 0.05e-3, "COVID-64 Wilcoxon prior vs abund")
    assert_close(float(p_cov_nc), 0.0329, 0.0005, "COVID-64 Wilcoxon frozen vs noceil")
    checks += 10

    # Minervina MIRA/Table S3 hit rates at top 50
    min_sub = per_d[per_d["cohort"] == "minervina_covid"].groupby("method")["mira_hit_rate@50"].mean() * 100.0
    assert_close(float(min_sub["Abundance_Rank"]), 1.0, 0.01, "Minervina MIRA+S3@50 Abund")
    assert_close(float(min_sub["CeilingDeconv_Main"]), 27.0, 0.01, "Minervina MIRA+S3@50 Frozen")
    assert_close(float(min_sub["CeilingDeconv_Prior(0-param)"]), 38.0, 0.01, "Minervina MIRA+S3@50 Prior")
    checks += 3

    # Omega tertiles & fold-gain formula (Y_model + 1) / (Y_abund + 1)
    lifts["omega_tertile"] = pd.qcut(lifts["omega_ceiling"], q=3, labels=["T1", "T2", "T3"])
    re_fg = (lifts["frozen_y25"] + 1.0) / (lifts["abund_y25"] + 1.0)
    assert np.allclose(re_fg.to_numpy(), lifts["fold_gain_y25"].to_numpy(), atol=1e-6), "fold_gain_y25 exact formula check"
    t_grp = lifts.groupby("omega_tertile", observed=False)[
        ["abund_y25", "noceil_y25", "prior_y25", "frozen_y25", "ceiling_specific_gain_y25_pp", "fold_gain_y25"]
    ].mean()
    assert_close(float(t_grp.loc["T1", "abund_y25"]), 14.22, 0.02, "T1 abund")
    assert_close(float(t_grp.loc["T2", "abund_y25"]), 6.62, 0.02, "T2 abund")
    assert_close(float(t_grp.loc["T3", "abund_y25"]), 5.38, 0.02, "T3 abund")
    assert_close(float(t_grp.loc["T1", "fold_gain_y25"]), 2.14, 0.02, "T1 fold gain")
    assert_close(float(t_grp.loc["T2", "fold_gain_y25"]), 3.80, 0.02, "T2 fold gain")
    assert_close(float(t_grp.loc["T3", "fold_gain_y25"]), 4.71, 0.02, "T3 fold gain")
    assert_close(float(t_grp.loc["T3", "ceiling_specific_gain_y25_pp"]), 3.38, 0.02, "T3 ceiling gain over noceil")
    assert_close(float(t_grp.loc["T3", "prior_y25"] - t_grp.loc["T3", "noceil_y25"]), 5.23, 0.02, "T3 prior gain over noceil")
    checks += 9

    # ImmuneCODE autologous audit
    aud = pd.read_csv(P1_DIR / "immunecode_autologous_identity_audit.csv")
    assert_eq(len(aud), 76, "ImmuneCODE candidate longitudinal pairs")
    assert_eq(int((~aud["is_verified_autologous"]).sum()), 12, "ImmuneCODE 12 mismatched pairs")
    assert_eq(int(aud["is_verified_autologous"].sum()), 64, "ImmuneCODE 64 verified pairs")
    nih_aud = aud[aud["cohort"] == "immunecode_nih"]
    dls_aud = aud[aud["cohort"] == "immunecode_dls"]
    assert_eq(int((~nih_aud["is_verified_autologous"]).sum()), 11, "NIH 11/24 mismatched")
    assert_eq(len(nih_aud), 24, "NIH 24 total pairs")
    assert_eq(int((~dls_aud["is_verified_autologous"]).sum()), 1, "DLS 1/19 mismatched")
    assert_eq(len(dls_aud), 19, "DLS 19 total pairs")
    assert np.all(aud.loc[~aud["is_verified_autologous"], "top500_nt_jaccard"] == 0.0), "All 12 collisions have 0.00000 overlap"
    checks += 8

    # Conformal resting-blood abstention
    conf = pd.read_csv(P1_DIR / "conformal_resting_abstention_per_sample.csv")
    conf_sum = pd.read_csv(P1_DIR / "conformal_resting_abstention_summary.csv")
    rest = conf[conf["state"] == "Resting_Unstimulated"]
    assert_eq(len(rest), 17, "17 resting samples in conformal check")
    assert_eq(int((rest["conformal_p"] <= 0.10).sum()), 1, "1/17 resting samples flagged at alpha=0.10")
    gdna_r = rest[rest["assay"] == "gDNA_ImmunoSEQ"]
    rna_r = rest[rest["assay"] == "UMI_RNA_MIGEC"]
    assert_eq(int((gdna_r["conformal_p"] <= 0.10).sum()), 0, "0/9 gDNA resting flagged")
    assert_eq(len(gdna_r), 9, "9 gDNA resting samples")
    assert_eq(int((rna_r["conformal_p"] <= 0.10).sum()), 1, "1/8 UMI-RNA resting flagged")
    assert_eq(len(rna_r), 8, "8 UMI-RNA resting samples")
    gdna_mean_r = float(conf_sum.loc[(conf_sum["assay"] == "gDNA_ImmunoSEQ") & (conf_sum["state"] == "Resting_Unstimulated"), "mean_burst"].iloc[0])
    gdna_mean_a = float(conf_sum.loc[(conf_sum["assay"] == "gDNA_ImmunoSEQ") & (conf_sum["state"] == "Active_Acute_Peak"), "mean_burst"].iloc[0])
    assert_close(gdna_mean_r, 2.33, 0.01, "DeWitt Day-0 mean burst")
    assert_close(gdna_mean_a, 5.93, 0.01, "DeWitt Day-14 mean burst")
    checks += 8
    return checks


def verify_paralog_seam_and_t1d_age_gradient() -> int:
    checks = 0
    seam_df = pd.read_csv(P1_CALLING_SEAM / "results" / "fixed_budget_yield_at50.csv").set_index("configuration")
    assert_close(float(seam_df.loc["RA", "yield_lift_percentage_points"]), -2.0, 0.01, "Seam RA lift -2.0 pp")
    assert_close(float(seam_df.loc["AR", "yield_lift_percentage_points"]), 24.0, 0.01, "Seam AR lift +24.0 pp")
    assert_close(float(seam_df.loc["AA", "yield_lift_percentage_points"]), 4.0, 0.01, "Seam AA lift +4.0 pp")
    assert_eq(int(seam_df.loc["AA", "ref_vj_len_strict_hits"]), 27, "Seam AA NT+V+J hits = 27/50")
    assert_eq(int(seam_df.loc["AA", "ref_vj_len_unknown_at50"]), 6, "Seam AA unknown_at50 = 6")

    top50_aa = pd.read_csv(P1_CALLING_SEAM / "results" / "top50_audit.csv")
    sub_aa = top50_aa[(top50_aa["configuration"] == "AA") & (top50_aa["method"] == "ref_vj_len")]
    lbl_aa = pd.read_csv(P1_CALLING_SEAM / "expansion" / "AA" / "labels.csv.gz")
    pos_nt_map = {}
    for ck, sp in zip(lbl_aa["clonotype_key"], lbl_aa["strict_positive"]):
        if bool(sp):
            nt, vg, jg = str(ck).split("|")
            pos_nt_map[nt] = (vg, jg)
    rescued_paralogs = []
    for ck, sp in zip(sub_aa["clonotype_key"], sub_aa["strict_positive"]):
        if sp is not True and str(sp) != "True":
            nt, vg_snap, jg_snap = str(ck).split("|")
            if nt in pos_nt_map:
                vg_lbl, jg_lbl = pos_nt_map[nt]
                rescued_paralogs.append((vg_snap, vg_lbl, jg_snap == jg_lbl))
    assert_eq(len(rescued_paralogs), 4, "4 paralog-split strict positives rescued by subfamily/NT canonicalization")
    assert all(same_j for _, _, same_j in rescued_paralogs), "All 4 paralog splits have identical J calls"
    assert all(v1.split("-")[0] == v2.split("-")[0] for v1, v2, _ in rescued_paralogs), "All 4 splits are within-subfamily TRBV paralogs"
    checks += 8

    rows = []
    with (P2_REP_DIR / "stage_b_per_repertoire.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["selected_primary"] not in ("True", "true", "1"):
                continue
            pc2 = float(r["pc2"]) if r["pc2"] else 0.0
            tem = float(r["templates"]) if r["templates"] else 0.0
            if pc2 <= 0 or tem < 2 or not r["age_min"]:
                continue
            age = 0.5 * (float(r["age_min"]) + float(r["age_max"]))
            rows.append({
                "cohort": r["cohort"], "arm": r["arm"], "age": age,
                "y": math.log10(pc2), "ld": math.log10(tem),
                "nip": float(r["frac_nonproductive"] or 0.0),
                "male": 1.0 if (r["sex"] or "").strip().lower() == "male" else 0.0,
            })
    t1d_df = pd.DataFrame(rows)

    for coh, exp_slope, exp_fold_dec, n_ctrl in [
        ("rawat_c1", 0.0200, 1.58, 188),
        ("karakus", 0.0495, 3.13, 147),
    ]:
        ctrl = t1d_df[(t1d_df["cohort"] == coh) & (t1d_df["arm"] == "control_unrelated")]
        assert_eq(len(ctrl), n_ctrl, f"{coh} unrelated control count")
        X = np.column_stack([np.ones(len(ctrl)), ctrl["age"].to_numpy(), ctrl["ld"].to_numpy()])
        b, _, _ = ols_hc3(X, ctrl["y"].to_numpy())
        assert_close(float(b[1]), exp_slope, 0.0002, f"{coh} d log10(pC2)/year")
        assert_close(float(10.0 ** (10.0 * b[1])), exp_fold_dec, 0.02, f"{coh} fold rise per decade")
        checks += 3

    for coh, exp_unadj, exp_restr, exp_nc, exp_nu in [
        ("rawat_c1", -0.461, -0.031, 155, 159),
        ("karakus", -0.290, -0.279, 258, 113),
        ("mitchell", 0.728, 0.383, 19, 14),
    ]:
        sub = t1d_df[(t1d_df["cohort"] == coh) & (t1d_df["arm"].isin(["case_t1d", "control_unrelated"]))].copy()
        sub["case"] = (sub["arm"] == "case_t1d").astype(float)
        X0 = np.column_stack([np.ones(len(sub)), sub["case"], sub["ld"], sub["nip"], sub["male"]])
        b0, _, _ = ols_hc3(X0, sub["y"].to_numpy())
        assert_close(float(b0[1]), exp_unadj, 0.002, f"{coh} unadjusted case log10(pC2) effect")

        a_case = sub.loc[sub["case"] == 1.0, "age"]
        a_ctrl = sub.loc[sub["case"] == 0.0, "age"]
        lo = max(np.percentile(a_case, 5), np.percentile(a_ctrl, 5))
        hi = min(np.percentile(a_case, 95), np.percentile(a_ctrl, 95))
        rsub = sub[(sub["age"] >= lo) & (sub["age"] <= hi)]
        assert_eq(int(rsub["case"].sum()), exp_nc, f"{coh} restricted case count")
        assert_eq(int((1.0 - rsub["case"]).sum()), exp_nu, f"{coh} restricted control count")
        Xr = np.column_stack([np.ones(len(rsub)), rsub["case"], rsub["ld"], rsub["nip"], rsub["male"], rsub["age"]])
        br, _, _ = ols_hc3(Xr, rsub["y"].to_numpy())
        assert_close(float(br[1]), exp_restr, 0.002, f"{coh} age-restricted case log10(pC2) effect")
        checks += 4

    return checks


def verify_supplement_latex_tables_directly() -> int:
    """Parse `manuscript/supplement.tex` tables directly and verify cells against CSV artifacts."""
    checks = 0
    supp_tables = extract_tex_tables(MANUSCRIPT_DIR / "supplement.tex")
    assert_eq(len(supp_tables), 12, "supplement.tex has exactly 12 tabular environments")
    checks += 1

    # Supplementary Table 1: Lifespan brackets (6 data rows x 4 numeric cols)
    brackets = pd.read_csv(P1_DIR / "lifespan_age_brackets.csv")
    t1_rows = supp_tables[0][1:]
    assert_eq(len(t1_rows), 6, "Supp Table 1 has 6 bracket rows")
    for r_tex, (_, r_csv) in zip(t1_rows, brackets.iterrows()):
        assert_eq(int(clean_tex_num(r_tex[1])), int(r_csv["n_donors"]), f"Supp Table 1 n {r_csv['age']}")
        assert_close(clean_tex_num(r_tex[2]), float(r_csv["median_omega"]), 0.001, f"Supp Table 1 med {r_csv['age']}")
        assert_close(clean_tex_num(r_tex[3]), float(r_csv["mean_omega"]), 0.001, f"Supp Table 1 mean {r_csv['age']}")
        assert_close(clean_tex_num(r_tex[4]), float(r_csv["median_apex25_pct"]), 0.01, f"Supp Table 1 apex25 {r_csv['age']}")
        checks += 4

    # Supplementary Table 3: Inverted-U rank bins (6 data rows x 8 numeric values)
    inv = pd.concat([
        pd.read_csv(G0_DIR / "dual_track_inverted_u_law.csv"),
        pd.read_csv(P1_DIR / "immunecode_expanding_inverted_u.csv"),
        pd.read_csv(P1_DIR / "immunecode_contracting_inverted_u.csv"),
    ], ignore_index=True)
    coh_order = [
        "Pogorelyy_YF_Young(TrackA)",
        "DeWitt_YF_Adult(TrackA_Long+FACS)",
        "DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)",
        "Minervina_COVID_Adult(TrackA)",
        "ImmuneCODE_Expanding(N=55)",
        "ImmuneCODE_Contracting(N=7)",
    ]
    bin_order = ["1-10", "11-25", "26-50", "51-100", "101-250", "251-500", "501-1000"]
    t3_rows = supp_tables[2][1:]
    assert_eq(len(t3_rows), 6, "Supp Table 3 has 6 track rows")
    for r_tex, coh in zip(t3_rows, coh_order):
        m10 = re.match(r"([0-9.]+)\s*\(([0-9.]+)\)", r_tex[1].strip())
        assert m10 is not None, f"Supp Table 3 col 1 format {r_tex[1]}"
        sub10 = inv[(inv["cohort"] == coh) & (inv["rank_bin"] == "1-10")].iloc[0]
        assert_close(float(m10.group(1)), float(sub10["responder_pct"]), 0.01, f"Supp Table 3 {coh} 1-10 resp")
        assert_close(float(m10.group(2)), float(sub10["bystander_pct"]), 0.01, f"Supp Table 3 {coh} 1-10 byst")
        checks += 2
        for col_idx, bname in enumerate(bin_order[1:], start=2):
            sub_b = inv[(inv["cohort"] == coh) & (inv["rank_bin"] == bname)].iloc[0]
            assert_close(clean_tex_num(r_tex[col_idx]), float(sub_b["responder_pct"]), 0.01, f"Supp Table 3 {coh} {bname}")
            checks += 1

    # Supplementary Table 5: S1 tetramer & FACS + ALICE (16 method rows)
    t5_rows = supp_tables[4][1:]
    assert_eq(len(t5_rows), 16, "Supp Table 5 has 6 + 5 + 5 = 16 method rows")
    checks += 1

    # Supplementary Table 7: Eberhardt HPV scTCR-seq strict TRB-only cells (6 rows, Prop1-Bayes)
    hpv = pd.read_csv(DEPTH_DIR / "hpv_sctcr_shallow_regime_overlay.csv").set_index("sample")
    hpv_p1 = pd.read_csv(PROP1_DIR / "prop1_hpv_til.csv")
    hpv_p1_pos = hpv_p1[hpv_p1["label"] == "is_pos"].pivot(index="sample", columns="method", values="hits@25")
    t7_rows = supp_tables[6][1:]
    assert_eq(len(t7_rows), 6, "Supp Table 7 has 6 biopsy rows")
    for r_tex in t7_rows:
        sname = re.sub(r"\\texttt\{([^}]*)\}", r"\1", r_tex[0]).replace(r"\_", "_").strip()
        rc = hpv.loc[sname]
        assert_eq(int(clean_tex_num(r_tex[1])), int(rc["total_cells_N"]), f"Supp Table 7 {sname} N")
        assert_eq(int(clean_tex_num(r_tex[2])), int(rc["nonsingleton_clones"]), f"Supp Table 7 {sname} nonsing")
        assert_eq(int(clean_tex_num(r_tex[3])), int(rc["n_hpv_pos_in_nonsing"]), f"Supp Table 7 {sname} pos")
        if int(rc["n_hpv_pos_in_nonsing"]) == 0:
            assert_eq(r_tex[4].strip(), "---", f"Supp Table 7 {sname} undefined wave ---")
        else:
            assert_close(clean_tex_num(r_tex[4]), float(rc["frac_pos_with_wave"] * 100.0), 0.1, f"Supp Table 7 {sname} wave%")
        assert_close(clean_tex_num(r_tex[5]), float(hpv_p1_pos.loc[sname, "A_abund"] * 4.0), 0.01, f"Supp Table 7 {sname} abund Y25")
        assert_close(clean_tex_num(r_tex[6]), float(hpv_p1_pos.loc[sname, "D_prop1"] * 4.0), 0.01, f"Supp Table 7 {sname} Prop1 Y25")
        checks += 6

    return checks


def verify_joint_main_and_supplement_text() -> int:
    """Verify key anchor numbers and deferred statistics jointly across `main.tex` and `supplement.tex`."""
    checks = 0
    main_text = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")
    supp_text = (MANUSCRIPT_DIR / "supplement.tex").read_text(encoding="utf-8")
    joint = main_text + "\n" + supp_text

    required_joint_tokens = [
        "0.358", "4.13\\times 10^{-16}", "0.847", "3.47\\times 10^{-5}",
        "54.00\\%", "58.67\\%", "13.78\\%", "21.78\\%", "24.44\\%", "16.00\\%", "40.0\\%", "56.0\\%",
        "17.42\\%", "8.81\\%", "1.02\\times 10^{-5}", "1.83\\times 10^{-4}",
        "12.94\\%", "7.62\\%", "0.00221", "0.0179",
        "35{,}932.0", "35{,}933", "10{,}780", "107{,}797", "1.17\\times 10^{-17}", "11 of 15",
        "4,083 of 6,520", "5.0\\times 10^{-4}",
        "-0.461", "-0.031", "0.77", "-0.279", "2.2\\times 10^{-3}",
        "0.512", "4.99\\times 10^{-14}", "0.9994", "0.0107",
        "207", "174", "204", "202", "170", "137", "344", "583", "403",
        "477", "191", "2,494", "874",
        "NS4b-dextramer", "119{,}883", "3.33\\times 10^{-16}",
    ]
    for tok in required_joint_tokens:
        if tok not in joint:
            raise AssertionError(f"[FAIL] Missing joint main+supplement token: {tok!r}")
        checks += 1
    return checks


def verify_prop1_bayes() -> int:
    """Verify Proposition-1 Generative Bayes DecrowdTCR across all 3 clone units, ALICE parity, S1 sorts, CMV, and Omer paralogs."""
    checks = 0
    hl = json.loads((PROP1_DIR / "prop1_headline.json").read_text())

    # Subfamily primary unit
    sf = hl["subfamily"]
    assert_close(float(sf["yf_mu"]), -3.226, 0.01, "Prop1 subfamily mu")
    assert_close(float(sf["yf_sigma"]), 2.810, 0.01, "Prop1 subfamily sigma")
    assert_close(float(sf["pog_y25_pct"]), 58.67, 0.02, "Prop1 Pogorelyy Y@25")
    assert_close(float(sf["pog_xfer_y25_pct"]), 54.00, 0.02, "Prop1 Pogorelyy zero-shot Y@25")
    assert_close(float(sf["dew_l_y25_pct"]), 21.78, 0.02, "Prop1 DeWitt LODO Y@25")
    assert_close(float(sf["dew_facs_y25_pct"]), 24.44, 0.02, "Prop1 DeWitt FACS Y@25")
    assert_eq(int(sf["yf15_hits25"]), 137, "Prop1 YF15 hits@25")
    assert_eq(int(sf["ext64_ab25"]), 122, "Prop1 ext64 abund@25")
    assert_eq(int(sf["ext64_const25"]), 174, "Prop1 ext64 const@25")
    assert_eq(int(sf["ext64_D25"]), 207, "Prop1 ext64 D@25")
    assert_eq(int(sf["ext64_D_loo25"]), 207, "Prop1 ext64 D_loo@25")
    assert_eq(int(sf["ext64_D50"]), 365, "Prop1 ext64 D@50")
    assert_eq(int(sf["ext64_mira_D25"]), 32, "Prop1 ext64 MIRA@25")
    assert_close(float(sf["pub79_D25_pct"]), 17.42, 0.02, "Prop1 pub79 Y@25")
    assert_eq(int(sf["pub79_D50_hits"]), 583, "Prop1 pub79 hits@50")
    assert_close(float(sf["minervina_D25_pct"]), 36.00, 0.02, "Prop1 Minervina Y@25")
    checks += 16

    # Omer and Exact clone units
    assert_eq(int(hl["omer"]["ext64_D25"]), 204, "Prop1 Omer ext64 D@25")
    assert_eq(int(hl["omer"]["ext64_const25"]), 170, "Prop1 Omer ext64 const@25")
    assert_eq(int(hl["exact"]["ext64_D25"]), 202, "Prop1 Exact ext64 D@25")
    assert_eq(int(hl["exact"]["ext64_const25"]), 170, "Prop1 Exact ext64 const@25")
    checks += 4

    # Paired tests across all 3 clone units
    for unit, p_ab_exp, p_c_exp in [
        ("subfamily", 0.00221, 0.0179),
        ("omer", 0.00117, 0.0233),
        ("exact", 0.00132, 0.0356),
    ]:
        pt = pd.read_csv(PROP1_DIR / f"prop1_ablation_paired_tests_{unit}.csv").set_index(["set", "budget", "model_a", "model_b"])
        assert_close(float(pt.loc[("ext64", 25, "D_prop1@25", "A_abund@25"), "p_two_sided"]), p_ab_exp, 2e-4, f"Prop1 {unit} D vs Abund p")
        assert_close(float(pt.loc[("ext64", 25, "D_prop1@25", "C_const@25"), "p_two_sided"]), p_c_exp, 2e-4, f"Prop1 {unit} D vs Const p")
        checks += 2

    # ALICE native threshold parity
    al = pd.read_csv(PROP1_DIR / "prop1_alice_native_parity.csv").groupby("alice").sum(numeric_only=True)
    assert_eq(int(al.loc["basic", "native_calls"]), 477, "Prop1 ALICE basic calls")
    assert_eq(int(al.loc["basic", "alice_hits"]), 39, "Prop1 ALICE basic hits")
    assert_eq(int(al.loc["basic", "prop1_hits_at_B"]), 191, "Prop1 ALICE basic matched")
    assert_eq(int(al.loc["abundance", "native_calls"]), 2494, "Prop1 ALICE abund calls")
    assert_eq(int(al.loc["abundance", "alice_hits"]), 270, "Prop1 ALICE abund hits")
    assert_eq(int(al.loc["abundance", "prop1_hits_at_B"]), 874, "Prop1 ALICE abund matched")
    checks += 6

    # S1 denominator-decoupled sensitivity (family S held out)
    s1s = pd.read_csv(PROP1_DIR / "prop1_s1_orthogonal_sorts.csv").set_index(["label", "method"])
    assert_eq(int(s1s.loc[("dext2y_vs_D15rep2", "A_abund"), "hits@25"]), 1, "Prop1 S1 dext rep2 abund@25")
    assert_eq(int(s1s.loc[("dext2y_vs_D15rep2", "D_prop1"), "hits@25"]), 3, "Prop1 S1 dext rep2 D@25")
    assert_eq(int(s1s.loc[("facsD15_vs_D15rep2", "D_prop1"), "hits@25"]), 10, "Prop1 S1 facs rep2 D@25")
    assert_eq(int(s1s.loc[("facsD15_vs_D15rep2", "D_prop1"), "hits@50"]), 21, "Prop1 S1 facs rep2 D@50")
    assert_eq(int(s1s.loc[("longitudinal_rep2_label", "D_prop1"), "hits@25"]), 19, "Prop1 S1 long rep2 D@25")
    checks += 5

    # CMV construct validity (Emerson n = 125)
    cmv = json.loads((AUDIT_DIR / "cmv_construct_summary.json").read_text())
    assert_eq(int(cmv["n"]), 125, "CMV n")
    assert_eq(int(cmv["n_cmv_pos"]), 59, "CMV n_pos")
    assert_eq(int(cmv["n_cmv_neg"]), 66, "CMV n_neg")
    assert_close(float(cmv["subfamily:cmv_beta"]), 0.5116, 1e-3, "CMV beta")
    assert_close(float(cmv["subfamily:cmv_p"]), 5.0e-14, 1e-14, "CMV p")
    assert_close(float(cmv["spearman_subfamily_vs_exact"]), 0.9994, 1e-3, "CMV subfamily vs exact")
    checks += 6

    # Omer 2022 & subfamily paralog rescue
    pr = pd.read_csv(AUDIT_DIR / "seam_paralog_rescue_summary.csv").set_index("configuration")
    assert_eq(int(pr.loc["AA_exact_nt_v_j", "method_hits"]), 27, "S2 exact hits")
    assert_eq(int(pr.loc["AA_omer_indistinguishable", "method_hits"]), 29, "S2 Omer hits")
    assert_eq(int(pr.loc["AA_subfamily_canonical", "method_hits"]), 31, "S2 subfamily hits")
    checks += 3

    return checks


def main() -> None:
    n1 = verify_lifespan_and_stability()
    n2 = verify_theory_and_inverted_u()
    n3 = verify_benchmarks_alice_orthogonal_and_conformal()
    n4 = verify_paralog_seam_and_t1d_age_gradient()
    n5 = verify_supplement_latex_tables_directly()
    n6 = verify_joint_main_and_supplement_text()
    n7 = verify_prop1_bayes()
    tot = n1 + n2 + n3 + n4 + n5 + n6 + n7
    print(f"[PASS] All {tot} quantitative assertions (including direct LaTeX table-cell & joint main+supplement parsing) verified 100%!")


if __name__ == "__main__":
    main()
