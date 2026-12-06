"""Replicated, without-replacement thinning of the scored snapshot with fixed full-depth reference calibration."""

import argparse
import gzip
import pickle

from pathlib import Path
import sys

raw_scripts = Path(__file__).resolve().parents[1] / "audit_r1"
if raw_scripts.is_dir():
    sys.path.append(str(raw_scripts))

import numpy as np
import pandas as pd

from run_prop1_bayes_full import (
    INPUT_DIR,
    OUT_DIR,
    load_inputs,
    fit_models,
    score_prop1_components,
    topk_hits,
)


def prepare(draws):
    from audit_r1_extract import _inventory, POG_DONORS
    from ceiling_core import DATA_DIR, reference_part, calibration_from_parts, extract_ceiling_features
    from gate0_evaluate import read_migec_canon, read_covid_canon, load_healthy335_index, P1_RES
    from phase2_depth_transition import DEPTH_GRID, hypergeometric_subsample
    from prop1_prepare import compact

    healthy = load_healthy335_index()
    inv = _inventory()
    snapshots, positives, parts = {}, {}, {}
    for d in POG_DONORS:
        snapshots[d] = read_migec_canon(inv[d + "_15_rep1"])
        truth = pd.read_csv(P1_RES / "e3_innovation" / "migec_labels" / d / "RR_nt_labels.csv.gz")
        positives[d] = set(truth.loc[truth.strict_positive, "clonotype_key"])
        for tp in ("pre0", "0"):
            for rp in (1, 2):
                lib = f"{d}_{tp}_rep{rp}"
                parts[lib] = reference_part(read_migec_canon(inv[lib]), healthy)
    cal = {
        fam: calibration_from_parts([v for key, v in parts.items() if key[0] != fam])
        for fam in ("P", "Q", "S", "pooled")
    }
    del parts
    for d in ("M", "W"):
        cov = DATA_DIR / "minervina_covid_2021" / "beta" / "PBMC"
        snapshots[d] = read_covid_canon(cov / f"{d}_15_F1_beta.txt.gz")
        tabs = [
            read_covid_canon(cov / f"{d}_{suffix}_beta.txt.gz") for suffix in ("15_F2", "F1_2018", "F1_2019")
        ]
        counts = [t.groupby("cdr3_nt")["count"].sum() for t in tabs]
        c = counts[0]
        f = c / c.sum()
        base = np.maximum(
            counts[1].reindex(c.index, fill_value=0) / counts[1].sum(),
            counts[2].reindex(c.index, fill_value=0) / counts[2].sum(),
        )
        positives[d] = set(c.index[(c >= 8) & (f / np.maximum(base, 0.5 / counts[2].sum()) >= 16)])
    fixed = []
    for rep in range(draws):
        rng = np.random.default_rng(np.random.SeedSequence([2026, rep]))
        for n in DEPTH_GRID:
            for d, snapshot in snapshots.items():
                sample = hypergeometric_subsample(snapshot, n, rng)
                num = int((sample["count"] >= 2).sum())
                fold = d[0] if d in POG_DONORS else "pooled"
                rec = dict(
                    cohort="Pogorelyy_YF" if d in POG_DONORS else "Minervina_COVID",
                    donor=d,
                    fold=fold,
                    depth_N=n,
                    realized_N=int(sample["count"].sum()),
                    replicate=rep + 1,
                    nonsing_clones=num,
                )
                if num >= 25:
                    feat, _ = extract_ceiling_features(sample, cal[fold], healthy)
                    feat["is_positive"] = feat.cdr3_nt.isin(positives[d])
                    rec["df"] = compact({"df": feat}, [])["df"]
                fixed.append(rec)
        print(f"Prepared thinning replicate {rep + 1}/{draws}", flush=True)
    with gzip.open(INPUT_DIR / "depth.pkl.gz", "wb", compresslevel=3) as f:
        pickle.dump(fixed, f, protocol=4)


def evaluate_depth():
    data, folds = load_inputs("subfamily")
    models = fit_models(data, folds)
    with gzip.open(INPUT_DIR / "depth.pkl.gz", "rb") as f:
        cases = pickle.load(f)
    rows = []
    for case in cases:
        feat = case.get("df")
        row = {k: v for k, v in case.items() if k != "df"}
        a = d = np.nan
        if feat is not None:
            score = score_prop1_components(feat, models[case["fold"]])["D_full"]
            a = 4 * topk_hits(feat, feat.f_core)
            d = 4 * topk_hits(feat, score)
        rows.append(
            dict(
                **row, eligible=feat is not None, abundance_yield25=a, prop1_yield25=d, lift_yield25_pp=d - a
            )
        )
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT_DIR / "prop1_downsampling_draws.csv", index=False)
    keys = ["cohort", "donor", "depth_N"]
    result = raw.groupby(keys, as_index=False).agg(
        n_draws=("replicate", "size"),
        n_eligible=("eligible", "sum"),
        **{
            name: (name, "mean")
            for name in [
                "realized_N",
                "nonsing_clones",
                "abundance_yield25",
                "prop1_yield25",
                "lift_yield25_pp",
            ]
        },
    )
    result.to_csv(OUT_DIR / "prop1_downsampling_curve.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Build numeric thinning inputs from raw archives."
    )
    parser.add_argument("--draws", type=int, default=5)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.draws)
    else:
        evaluate_depth()
