"""Build compact, fold-specific training shortlists from disjoint baseline libraries."""

import argparse
import gzip
import json
import os
import pickle
from pathlib import Path

import sys

raw_scripts = Path(__file__).resolve().parents[1] / "audit_r1"
if raw_scripts.is_dir():
    sys.path.append(str(raw_scripts))

import numpy as np
import pandas as pd

from audit_r1_extract import _dewitt_paths, _inventory
from ceiling_core import compute_raw_clonal_waves, reference_part
from gate0_evaluate import load_healthy335_index, read_dewitt_canon, read_migec_canon


def summarize_library(part):
    x = part["log10_f_core"].to_numpy()
    design = np.column_stack([np.ones(len(x)), part[["log_naive_share", "is_mid_len", "log10_ns_clones"]], x])
    ys = part[["syn_nt", "nbr_mass"]].to_numpy()
    moments = part[["vfam", "j_clean", "aa_len"]].assign(n=1, total=x, squares=x * x)
    return moments.groupby(["vfam", "j_clean", "aa_len"]).sum(), design.T @ design, design.T @ ys


def combine(summaries):
    tables, xx, xy = zip(*summaries)
    cells = pd.concat(tables).groupby(level=[0, 1, 2]).sum()

    def mean_sd(m, floor):
        mean = m.total / m.n
        return mean, np.maximum(floor, np.sqrt((m.squares - m.total * mean) / (m.n - 1)))

    def strata(frame):
        frame = frame[frame.n >= 30]
        return pd.DataFrame(dict(zip(["mu", "sd"], mean_sd(frame, 0.18))))

    ridge = np.diag([0, 0.001, 0.001, 0.001, 0.001])
    return (
        mean_sd(cells.sum(), 0.20),
        strata(cells),
        strata(cells.groupby(level=[0, 2]).sum()),
        np.linalg.solve(sum(xx) + ridge, sum(xy)),
    )


def calibrate(df, raw_nbr, cal, k):
    global_ms, vjl, vl, beta = cal
    keys = df[["vfam", "j_clean", "aa_len"]]
    ms = keys.join(vjl, on=list(keys)).loc[:, ["mu", "sd"]]
    ms = ms.fillna(keys.join(vl, on=["vfam", "aa_len"])[["mu", "sd"]]).fillna(
        dict(zip(["mu", "sd"], global_ms))
    )
    x = np.log10(np.maximum(df.f_core.to_numpy(), 1e-8))
    z = (x - ms.mu.to_numpy()) / ms.sd.to_numpy()
    take = np.argpartition(-z, min(len(z), k) - 1)[:k]
    sub = df.iloc[take][
        ["is_positive", "label", "healthy_chronic_hits", "log_naive_share", "noncanonical_outlier"]
    ].copy()
    X = np.column_stack(
        [
            np.ones(len(take)),
            sub.log_naive_share,
            df.aa_len.iloc[take].between(12, 15),
            np.full(len(take), np.log10(max(len(df), 10))),
            x[take],
        ]
    )
    null = np.maximum(0.0, X @ beta)
    sub["z_core"] = z[take]
    sub["syn_excess"] = np.maximum(0.0, df.syn_nt_raw_clean.to_numpy()[take] - null[:, 0])
    sub["nbr_excess"] = np.maximum(0.0, raw_nbr[take] - null[:, 1])
    return sub


def build(unit, feature_dir, out):
    os.environ["CEILING_V_MODE"] = unit
    healthy = load_healthy335_index()
    with open(feature_dir / f"features_{unit}.pkl", "rb") as f:
        data = pickle.load(f)
    from prop1_labels import repair_exact_yf

    if unit == "exact":
        repair_exact_yf(data)
    inv = _inventory()
    paths = _dewitt_paths()
    folds, manifest = {}, []
    for cohort in ("pog", "dew"):
        records = data[cohort]
        libraries, raw = {}, {}
        for donor, rec in records.items():
            print(unit, cohort, donor, flush=True)
            aliases = (
                [f"{donor}_{tp}_rep{rep}" for tp in ["pre0", "0"] for rep in (1, 2)]
                if cohort == "pog"
                else [donor + "_pbmc_0"]
            )
            for library in aliases:
                canon = (
                    read_migec_canon(inv[library])
                    if cohort == "pog"
                    else read_dewitt_canon(paths[donor]["pbmc_0"])
                )
                libraries[library] = (rec["family"], summarize_library(reference_part(canon, healthy)))
            df = rec["df"]
            raw[donor] = compute_raw_clonal_waves(df)[1]
        families = sorted({rec["family"] for rec in records.values()})
        cals = {}
        for outer in families:
            training = {}
            for donor, rec in records.items():
                inner = rec["family"]
                if inner == outer:
                    continue
                excluded = frozenset((outer, inner))
                refs = [lib for lib, (fam, _) in libraries.items() if fam not in excluded]
                if excluded not in cals:
                    cals[excluded] = combine([libraries[lib][1] for lib in refs])
                training[donor] = {
                    "donor": donor,
                    "df": calibrate(rec["df"], raw[donor], cals[excluded], 1500),
                }
                manifest.append(
                    dict(
                        unit=unit,
                        cohort=cohort,
                        outer=outer,
                        training_donor=donor,
                        training_family=inner,
                        reference_libraries=refs,
                    )
                )
            folds[outer] = training
        # Test the pooled sufficient statistics against the original calibration on each query.
        for donor, rec in records.items():
            cal = combine([stat for fam, stat in libraries.values() if fam != rec["family"]])
            original = rec["df"]
            got = calibrate(original, raw[donor], cal, 1500)
            cols = ["z_core", "syn_excess", "nbr_excess"]
            np.testing.assert_allclose(got[cols], original.loc[got.index, cols], atol=2e-9, rtol=1e-9)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / f"training_{unit}.pkl.gz", "wb", compresslevel=3) as f:
        pickle.dump(folds, f, protocol=4)
    (out / f"baseline_manifest_{unit}.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    from ceiling_core import RESULTS_DIR as raw_results
    from run_prop1_bayes_full import INPUT_DIR

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("unit", choices=("subfamily", "omer", "exact"))
    ap.add_argument("--feature-dir", type=Path, default=raw_results / "results" / "audit_r1")
    ap.add_argument("--out", type=Path, default=INPUT_DIR)
    args = ap.parse_args()
    build(args.unit, args.feature_dir, args.out)
