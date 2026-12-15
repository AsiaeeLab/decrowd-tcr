"""Public API, native benchmark parity and installed console entry point."""
import gzip
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bystander_ceiling.core import canonicalize_repertoire, compute_core_ceiling_metrics
from decrowdtcr import compute_omega, estimate_alpha, load_frozen_model, plot_decrowd, score_repertoire

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prop1_bayes import run_prop1_bayes_full as benchmark


def test_frozen_parameters():
    model = load_frozen_model()
    assert (model["mu"], model["sigma"], model["med_alpha"], model["top_k_cand"]) == (
        -3.225985012187523, 2.8104171743924193, 0.9997026319992213, 1500)
    assert model["beta"] == [-1.3147893620973086, 0.0, 0.14702985147986386, 0.0,
                             0.1351424941174159, 0.0, -0.24815839280186652, 0.0,
                             -0.08520752374775001]
    for unit in ("subfamily", "omer", "exact"):
        source = ROOT / "results" / "prop1_bayes" / f"prop1_checkpoints_{unit}.json"
        for split, expected in json.loads(source.read_text()).items():
            assert load_frozen_model(unit, split) == expected
    model["beta"][0] = 99
    assert load_frozen_model()["beta"][0] != 99
    with pytest.raises(ValueError, match="Available splits"):
        load_frozen_model(split="unknown")


@pytest.fixture
def raw():
    # A paralog duplicate, a synonymous lineage, an amino-acid neighbor, one
    # singleton and three invalid high-count records.
    return pd.DataFrame({
        "cdr3_nt": ["TGTGCCGCC", "TGTGCCGCC", "TGCGCAGCT", "TGTAAAGCC",
                    "TTTAAAGCC", "AGTC", "TGTGCTGCT", "AAAGCTGCT"],
        "cdr3_aa": ["CASSAAAAAAF"] * 3 + ["CASSAAATAAF", "CASSGGGAAAF",
                  "CASSAAAAAAF", "CASSXAAAAAF", "CASTTTTTTTF"],
        "v_gene": ["TRBV6-2*01", "TRBV6-3*02", "TRBV6-3*02"] + ["TRBV6-2"] * 5,
        "j_gene": ["TRBJ2-1*01"] * 8,
        "count": [9, 1, 5, 3, 1, 100, 200, 300],
        "productive": [True] * 7 + [False],
    })


def test_omega(raw):
    counts = np.maximum(2, (4000 / np.arange(1, 400)).astype(int))
    canon = pd.DataFrame({"count": counts, "canon_key": np.arange(len(counts))})
    expected = compute_core_ceiling_metrics(canon, 53)
    assert compute_omega(counts, 53) == expected == compute_omega([*counts, 1, 1], 53)
    assert np.isnan(compute_omega([1, 1])["omega_ceiling"])
    canonical = canonicalize_repertoire(raw, productive_col="productive", unit="subfamily")
    assert compute_omega(raw) == compute_omega(canonical) == compute_core_ceiling_metrics(canonical)
    assert compute_omega(raw, unit="exact")["core_denom"] == 17


def test_omega_low_clonotype_warning():
    import warnings

    counts = np.array([20, 10, 5, 3, 2, 1, 1])
    with pytest.warns(UserWarning, match=r"only 5 non-singleton clonotypes.*k_core=10.*saturates toward 0"):
        res = compute_omega(counts, k_core=10)
    expected_keys = {
        "n_nonsingleton_clones", "n_nonsingleton_molecules", "core_denom",
        "omega_ceiling", "n_core", "apex25_share", "apex10_share", "pareto_alpha_top250",
    }
    assert set(res) == expected_keys
    assert res["n_nonsingleton_clones"] == 5
    assert res["n_core"] == 5

    with pytest.warns(UserWarning, match=r"only 0 non-singleton clonotypes.*k_core=10.*saturates toward 0"):
        res_empty = compute_omega([1, 1], k_core=10)
    assert np.isnan(res_empty["omega_ceiling"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_omega(np.full(10, 2), k_core=10)
    assert len(caught) == 0


@pytest.mark.parametrize("k", [3, 6, 1500])
def test_pareto_rate(k):
    z = np.array([2.25, -1, 14, 2.25, 0, 8.0])
    top = np.sort(z)[::-1][:k] if k < len(z) else z
    assert estimate_alpha(z, k) == benchmark.donor_tail_alpha(top)
    np.testing.assert_array_equal(estimate_alpha(z, k, loo=True), benchmark.donor_tail_alpha_loo(top))
    assert estimate_alpha([5]) == 1e6
    assert estimate_alpha([5], loo=True).tolist() == [0.0]


def synthetic_features():
    rng = np.random.default_rng(47)
    n = 80
    return pd.DataFrame({
        "z_core": rng.normal(size=n), "syn_excess": rng.normal(size=n),
        "nbr_excess": rng.normal(size=n), "healthy_chronic_hits": rng.integers(0, 3, n),
        "log_naive_share": rng.random(n), "noncanonical_outlier": rng.random(n),
        "f_core": rng.random(n),
    })


def check_components(df, model, k, **kwargs):
    expected = benchmark.score_prop1_components(df, dict(model, top_k_cand=k), **kwargs)
    actual = score_repertoire(df, model=model, top_k_cand=k, **kwargs)
    keys = [np.arange(len(df))]
    if "f_core" in df:
        keys.append(-df.f_core.to_numpy())
    keys.append(-expected["D_full"])
    order = np.lexsort(tuple(keys))
    np.testing.assert_array_equal(actual.index, df.index[order])
    for key in ("A_const", "B_donor", "C_const", "D_full"):
        assert np.max(np.abs(actual[key].to_numpy() - expected[key][order])) < 1e-12
    assert np.max(np.abs(actual.alpha_R - expected["alpha_R"])) < 1e-12
    np.testing.assert_array_equal(actual.decrowdtcr_score, actual.D_full)
    np.testing.assert_array_equal(actual["rank"], np.arange(1, len(df) + 1))


@pytest.mark.parametrize("kwargs", [{}, {"override_alpha": 1.4}, {"loo": True, "override_alpha": 4.0}])
def test_synthetic_component_parity(kwargs):
    df = synthetic_features()
    df.loc[:45, "z_core"] = 0.25  # tie spans the candidate cutoff
    check_components(df, load_frozen_model(), 37, **kwargs)
    df = df.drop(columns="f_core")
    df["eligible_37"] = np.arange(len(df)) < 37
    check_components(df, load_frozen_model(), 37, **kwargs)


@pytest.mark.parametrize("unit", ["subfamily", "omer", "exact"])
def test_deposited_donor_component_parity(unit):
    with gzip.open(ROOT / "inputs" / "prop1" / f"evaluation_{unit}.pkl.gz", "rb") as f:
        donor = next(iter(pickle.load(f)["pog"].values()))
    df = donor["df"]
    assert "eligible_1500" in df and len(df) > 1500
    check_components(df, load_frozen_model(unit, "from_dew"), 1500, loo=True)


@pytest.mark.parametrize("columns,suffix", [
    (["junction", "junction_aa", "v_call", "j_call", "duplicate_count"], ".tsv"),
    (["nucleotide", "aminoAcid", "vMaxResolved", "jMaxResolved", "count (templates/reads)"], ".tsv"),
    (["nucleotide", "aminoAcid", "vMaxResolved", "jMaxResolved", "templates"], ".csv.gz"),
    (["cdr3nt", "cdr3aa", "v", "j", "molecule_count"], ".tsv"),
    (["nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", "cloneCount"], ".tsv.gz"),
])
def test_raw_files(tmp_path, raw, columns, suffix):
    table = raw.rename(columns=dict(zip(raw.columns, columns)))
    path = tmp_path / ("clones" + suffix)
    table.to_csv(path, index=False, sep="," if ".csv" in suffix else "\t")
    scores = score_repertoire(path, k_core=2, top_k_cand=2, assay="rna")
    assert scores.attrs == {"assay": "rna", "calibration_mode": "self_calibrated"}
    assert set(scores.assay) == {"rna"}
    assert set(scores.calibration_mode) == {"self_calibrated"}
    np.testing.assert_array_equal(scores["count"].sort_values(), [3, 5, 10])
    np.testing.assert_allclose(scores.f_core, scores["count"] / 15, rtol=0, atol=1e-15)
    logs = np.log10(scores.f_core)
    np.testing.assert_allclose(scores.z_core, (logs - logs.mean()) / max(0.20, logs.std()))
    assert (scores.syn_nt_raw_clean > 0).sum() == 2
    assert (scores.nbr_mass_raw > 0).all()
    assert (scores.log_naive_share == 0).all()
    assert (scores.healthy_chronic_hits == 0).all()
    assert (scores.D_full < -999999).sum() == 1
    assert compute_omega(path, 2) == compute_omega(raw, 2)
    pd.testing.assert_frame_equal(scores, score_repertoire(table, k_core=2, top_k_cand=2, assay="rna"))


def test_self_calibrated_wave_background(raw):
    healthy = {"CASSAAAAAAF": (8, 0, 0, 0, 3)}
    scored = score_repertoire(raw, k_core=2, top_k_cand=1, healthy_idx=healthy)
    n = len(scored)
    design = np.column_stack([np.ones(n), scored.log_naive_share, scored.aa_len.between(12, 15),
                              np.full(n, np.log10(max(n, 10))), scored.log10_f_core])
    waves = scored[["syn_nt_raw_clean", "nbr_mass_raw"]].to_numpy()
    # Independent augmented least-squares fit on all clones, including those
    # outside the candidate shortlist. Only non-intercept weights are penalized.
    penalty = np.diag([0] + [np.sqrt(1e-3)] * 4)
    beta = np.linalg.lstsq(np.vstack([design, penalty]), np.vstack([waves, np.zeros((5, 2))]),
                           rcond=None)[0]
    expected = np.maximum(0, waves - np.maximum(0, design @ beta))
    np.testing.assert_allclose(scored[["syn_excess", "nbr_excess"]], expected, rtol=0, atol=1e-12)


def test_reference_calibration(raw):
    healthy = {"CASSAAAAAAF": (7, 0, 0, 0, 2)}
    ref = dict(k_core=3, vjl={("TRBV6", "TRBJ2-1", 11): (-0.75, 0.25)}, vl={},
               beta_syn_null=[0.2, 0, 0, 0, 0], beta_nbr_null=[0.1, 0, 0, 0, 0])
    ref["global"] = (-1, 0.5)
    scored = score_repertoire(raw, ref_cal=ref, healthy_idx=healthy, k_core=3)
    assert scored.attrs["calibration_mode"] == "reference"
    np.testing.assert_allclose(scored.z_core, (scored.log10_f_core + 0.75) / 0.25)
    seen = scored.cdr3_aa == "CASSAAAAAAF"
    np.testing.assert_allclose(scored.log_naive_share, np.log1p(5 * seen))
    np.testing.assert_allclose(scored.healthy_chronic_hits, np.log1p(2 * seen))
    np.testing.assert_allclose(scored.nbr_excess, np.maximum(0, scored.nbr_mass_raw - .1))
    np.testing.assert_allclose(scored.syn_excess, np.maximum(0, scored.syn_nt_raw_clean - .2))
    with pytest.raises(ValueError, match="k_core"):
        score_repertoire(raw, ref_cal=ref, k_core=2)


def test_ties_and_empty(raw):
    df = pd.concat([synthetic_features().iloc[:1]] * 4, ignore_index=True)
    df["id"] = list("abcd")
    df.index = [20, 2, 2, 1]
    df["f_core"] = [0.1, 0.3, 0.3, 0.2]
    assert score_repertoire(df)["id"].tolist() == list("bcda")
    empty = score_repertoire(raw.iloc[4:5])
    assert empty.empty and "decrowdtcr_score" in empty
    small = score_repertoire(raw.iloc[:1])
    assert small.z_core.iloc[0] == 0.0
    assert small.alpha_R.iloc[0] == 1e6


def test_cli(tmp_path, raw):
    path = tmp_path / "clones.tsv"
    out = tmp_path / "ranked.tsv"
    raw.to_csv(path, sep="\t", index=False)
    proc = subprocess.run(["decrowdtcr", "omega", path, "--k-core", "2", "--json"],
                          cwd=tmp_path, check=True, text=True, capture_output=True)
    assert json.loads(proc.stdout) == compute_omega(raw, 2)
    diagnostic = tmp_path / "diagnostic.svg"
    subprocess.run(["decrowdtcr", "score", path, "--assay", "rna", "--out", out,
                    "--top-k", "2", "--k-core", "2", "--unit", "exact", "--plot", diagnostic,
                    "--top-n", "1"], cwd=tmp_path, check=True)
    assert "<svg" in diagnostic.read_text()
    observed = pd.read_csv(out, sep="\t", float_precision="round_trip")
    expected = score_repertoire(raw, "rna", unit="exact", k_core=2, top_k_cand=2)
    np.testing.assert_array_equal(observed.D_full, expected.D_full)
    assert list(observed.canon_key) == list(expected.canon_key)


@pytest.fixture
def scored_profile():
    # Unsorted, with duplicate index labels, a tied score, and an off-shortlist apex.
    return pd.DataFrame({
        "f_core": [.05, .2, .1, .3, .01], "z_core": [2, 4, 3, 5, 1],
        "decrowdtcr_score": [6, 4, 4, -1e5, 0], "B_donor": [2, 0, 3, -1e6, -1],
        "syn_excess": [1, 0, 0, 0, 0], "nbr_excess": [0, 0, .5, 0, 0],
        "alpha_R": .85, "omega_ceiling": [np.nan, -1.7, -1.7, -1.7, -1.7],
    }, index=[2, 2, 4, 1, 3])


@pytest.mark.parametrize("suffix,header", [("png", b"\x89PNG"), ("pdf", b"%PDF")])
def test_plot_decrowd(scored_profile, tmp_path, suffix, header):
    from matplotlib import pyplot as plt

    path = tmp_path / f"diagnostic.{suffix}"
    original = scored_profile.copy()
    fig, axes = plot_decrowd(scored_profile, 2, out_path=path, title="One repertoire")
    a, b = axes
    assert fig.axes == [a, b]
    assert a.get_xscale() == "log"
    # DecrowdTCR only, both, raw only, other. Sentinel scores never enter either ranking.
    for dots, rank, freq in zip(a.collections, [3, 1, 2, 4], [.05, .2, .1, .01]):
        np.testing.assert_allclose(dots.get_offsets(), [[rank, np.log10(freq)]])
    assert "-1.7" in a.texts[0].get_text()
    np.testing.assert_array_equal(b.lines[0].get_xdata(), [1, 2, 3, 4])
    np.testing.assert_array_equal(b.lines[0].get_ydata(), [-1, 2, 3, 0])
    np.testing.assert_array_equal(b.collections[1].get_offsets(), [[2, 6], [3, 4]])
    np.testing.assert_array_equal(b.collections[2].get_offsets(), [[2, 6], [4, 4]])
    assert path.read_bytes().startswith(header)
    pd.testing.assert_frame_equal(scored_profile, original)
    plt.close(fig)


def test_plot_missing_frequency_and_empty_shortlist(scored_profile):
    from matplotlib import pyplot as plt

    df = scored_profile.drop(columns="f_core").iloc[:1]
    fig, (a, b) = plot_decrowd(df, omega=-2.25)
    assert "Standardized abundance" in a.get_ylabel()
    assert a.get_xlabel() == "Standardized abundance rank"
    assert "-2.25" in a.texts[0].get_text()
    np.testing.assert_array_equal(a.collections[1].get_offsets(), [[1, 2]])
    np.testing.assert_array_equal(b.lines[0].get_ydata(), [2])
    plt.close(fig)

    df = df.assign(count=10, decrowdtcr_score=-1e6).drop(columns="alpha_R")
    fig, (a, b) = plot_decrowd(df)
    assert a.get_xlabel() == "Abundance rank"
    np.testing.assert_array_equal(a.collections[2].get_offsets(), [[1, 2]])
    assert not a.texts[0].get_text()
    assert not b.lines and not b.collections
    assert b.texts[0].get_text() == "No scored candidates"
    plt.close(fig)


def test_plot_validation(scored_profile):
    for bad in [0, -1, 1.5, True, "2"]:
        with pytest.raises(ValueError, match="top_n"):
            plot_decrowd(scored_profile, bad)
    with pytest.raises(ValueError, match="empty"):
        plot_decrowd(scored_profile.iloc[:0])
    with pytest.raises(ValueError, match="B_donor"):
        plot_decrowd(scored_profile.drop(columns="B_donor"))
    with pytest.raises(ValueError, match="positive"):
        plot_decrowd(scored_profile.assign(f_core=0))
    with pytest.raises(ValueError, match="finite"):
        plot_decrowd(scored_profile.assign(z_core=np.inf))
