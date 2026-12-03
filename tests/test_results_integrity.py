"""Verification tests for generated manuscript summary metrics under `RESULTS_DIR` or `../results_cache`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bystander_ceiling.paths import resolve_paths


def _results_root() -> Path:
    rp = resolve_paths()
    candidates = [
        rp.results_dir / "results",
        rp.results_dir,
        rp.repo_root.parent / "results_cache",
    ]
    for c in candidates:
        if (c / "phase1_full" / "phase1_grand_summary.json").exists():
            return c
    return rp.results_dir / "results"


@pytest.mark.skipif(
    not (_results_root() / "phase1_full" / "phase1_grand_summary.json").exists(),
    reason="Precomputed Phase 1 outputs not present under RESULTS_DIR.",
)
def test_phase1_benchmark_invariants() -> None:
    res = _results_root()
    p1 = res / "phase1_full"
    gs = json.loads((p1 / "phase1_grand_summary.json").read_text())
    atlas = pd.read_csv(p1 / "lifespan_bystander_atlas.csv")
    assert len(atlas) == 560
    assert gs["n_healthy_lifespan_atlas"] == 560

    dedup = atlas.sort_values(["cohort", "subject_id", "age"]).groupby(["cohort", "subject_id"], as_index=False).first()
    assert len(dedup) == 485
    r_dedup, _ = spearmanr(dedup["age"], dedup["omega_ceiling"])
    assert abs(float(r_dedup) - 0.358) < 0.002

    lifts = pd.read_csv(p1 / "donor_level_lifts_and_strata.csv")
    assert len(lifts) == 79
    assert lifts["frozen_y25"].mean() > lifts["abund_y25"].mean()
    _, p_w25 = wilcoxon(lifts["frozen_y25"], lifts["abund_y25"], alternative="greater")
    assert p_w25 < 1e-4

    aud = pd.read_csv(p1 / "immunecode_autologous_identity_audit.csv")
    assert len(aud) == 76
    assert int((~aud["is_verified_autologous"]).sum()) == 12
    assert np.all(aud.loc[~aud["is_verified_autologous"], "top500_nt_jaccard"] == 0.0)


@pytest.mark.skipif(
    not (_results_root() / "theory_verification" / "theory_summary.json").exists(),
    reason="Theory verification outputs not present under RESULTS_DIR.",
)
def test_theory_propositions_invariants() -> None:
    res = _results_root()
    th = json.loads((res / "theory_verification" / "theory_summary.json").read_text())
    assert abs(float(th["lambda_50pct_M2"]) - 1.07796) < 1e-4
    assert th["prop3_exact_sign_agreement"] == "17/17"
    assert th["prop3_n_snapshots_where_wave_dilutes_repertoire"] == "10/17"
    assert th["prop3_yf_net_longitudinal_dilution"] == "11/15"
    dec = pd.read_csv(res / "theory_verification" / "prop3_exact_wave_dilution_decomposition.csv")
    assert dec["exact_identity_error"].max() < 1e-11


@pytest.mark.skipif(
    not (_results_root() / "audit_r1" / "audit_r1_headline.json").exists(),
    reason="Audit R1 outputs not present under RESULTS_DIR.",
)
def test_audit_r1_nested_ablation_and_cmv_invariants() -> None:
    aud = _results_root() / "audit_r1"
    hl = json.loads((aud / "audit_r1_headline.json").read_text())
    assert hl["ext64:A_abundance@25"] == 122.0
    assert hl["ext64:L_D@25"] == 183.0
    assert hl["ext64:fw_D@25"] == 195.0
    assert hl["ext64:fw_D_LOO@25"] == 196.0
    assert hl["pub79:L_D@50"] == 557.0
    assert hl["pub79:A_abundance@50"] == 403.0
    cmv = json.loads((aud / "cmv_construct_summary.json").read_text())
    assert cmv["n"] == 125 and cmv["n_cmv_pos"] == 59 and cmv["n_cmv_neg"] == 66
    assert abs(cmv["subfamily:cmv_beta"] - 0.5116) < 0.002
    assert cmv["subfamily:cmv_p"] < 1e-12
