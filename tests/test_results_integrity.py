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
    return rp.repo_root / "results"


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


def test_current_ablation_and_cmv():
    root = resolve_paths().results_dir
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import verify_numbers
    verify_numbers.verify_prop1_bayes()
    cmv = pd.read_csv(root/"prop1_bayes"/"prop1_cmv_endpoints.csv").set_index("endpoint")
    assert np.isclose(cmv.loc["Simpson core concentration","fold"], 3.24776715)
    assert np.isclose(cmv.loc["top-25 core share","fold"], 1.57945723)


def test_summary_and_both_pogorelyy_cells_reject_wrong_values():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import verify_numbers as v
    h = pd.read_csv(resolve_paths().results_dir/"prop1_bayes"/"prop1_per_donor_hits_subfamily.csv")
    ext = h[h.sets.str.contains("ext64")]
    summary = r"\section*{Summary} D finds 206 top-25 hits versus 122 for abundance and 183 for a constant-tail control.\section{Results} 206"
    v.check_summary(summary,ext)
    with pytest.raises(AssertionError, match="Summary external"):
        v.check_summary(summary.replace("206 top-25","999 top-25"),ext)
    expected = pd.read_csv(resolve_paths().results_dir/"prop1_bayes"/"prop1_manuscript_yield_cells.csv").set_index(["table","track","method","budget"])
    tables = [[],[],[]]+[[[],["Pogorelyy",r"\texttt{C\_const}","60.67","53.00","---","---"]] for _ in range(2)]
    assert v.check_yield_tables(tables,expected)==4
    for i in (3,4):
        tables[i][1][3] = "41.00"
        with pytest.raises(AssertionError,match=f"S{i+1} pogorelyy_yf C_const @50"):
            v.check_yield_tables(tables,expected)
        tables[i][1][3] = "53.00"


def test_external_reference_requires_epitope_and_omits_table_s3(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
    from bystander_ceiling.io_loaders import load_sars2_references
    from types import SimpleNamespace
    mira_dir=tmp_path/"bystander_ceiling"
    dex_dir=tmp_path/"minervina_covid_2021"
    mira_dir.mkdir()
    dex_dir.mkdir()
    pd.DataFrame({"amino_acid":["AAAAAAAA"]}).to_csv(mira_dir/"Adaptive2020_MIRA.tsv",sep="\t",index=False)
    pd.DataFrame({"cdr3b":["BBBBBBBB","CCCCCCCC","DDDDDDDD"],"epitope":["assigned",None," "]}
                 ).to_csv(dex_dir/"cd8_only_dextr_rev_clean.tsv",sep="\t",index=False)
    pd.DataFrame({"CDR3.amino.acid.sequence":["EEEEEEEE"]}).to_csv(dex_dir/"Table_S3.tsv",sep="\t",index=False)
    assert load_sars2_references(SimpleNamespace(data_dir=tmp_path))==({"AAAAAAAA"},{"BBBBBBBB"})
