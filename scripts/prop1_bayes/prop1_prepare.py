"""Export the numeric candidate rows needed to refit and replay the frozen benchmarks offline."""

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

from audit_r1_extract import hpv_worker, minervina_worker
from ceiling_core import compute_core_ceiling_metrics
from gate0_evaluate import P1_RES
from phase1_full_benchmark import discover_immunecode_tasks, load_sars2_references, read_vdj_dc2_canon
from prop1_labels import repair_exact_yf

CUTOFFS = (750, 1000, 1500, 2000, 3000)


def compact(rec, fields):
    df = rec["df"]
    z = df.z_core.to_numpy()
    keep = np.zeros(len(df), bool)
    masks = {}
    for k in CUTOFFS:
        mask = np.zeros(len(df), bool)
        m = min(k, len(df))
        mask[np.argpartition(-z, m - 1)[:m]] = True
        masks[f"eligible_{k}"] = mask
        keep |= mask
    # Top raw abundance through the largest matched donor budget; global ALICE through @200.
    for score, budget in (("f_core", 600), ("score_alice_basic", 200), ("score_alice_abundance", 200)):
        if score in df:
            idx = np.lexsort((df.canon_key, -df.f_core, -df[score]))
            keep[idx[:budget]] = True
    columns = [
        "f_core",
        "z_core",
        "omega_ceiling",
        "syn_excess",
        "nbr_excess",
        "log_naive_share",
        "healthy_chronic_hits",
        "noncanonical_outlier",
        "label",
        "is_positive",
        "is_vdjdb_yf",
    ]
    columns += fields + [c for c in df if c.startswith("score_alice_")]
    selected = df.loc[keep, list(dict.fromkeys(c for c in columns if c in df))].copy()
    # Integer ranks preserve canonical-key tie breaking without distributing receptor sequences.
    selected["canon_key"] = pd.factorize(df.loc[keep, "canon_key"], sort=True)[0]
    for name, mask in masks.items():
        selected[name] = mask[keep]
    result = {k: v for k, v in rec.items() if k not in ("df", "alice_tests", "meta")}
    result.update(
        df=selected.reset_index(drop=True),
        n_full=len(df),
        counts={k: int(df[k].sum()) for k in set(fields + ["is_positive"]) if k in df},
    )
    return result


def alice_coverage(out):
    folder = P1_RES / "e1"
    support = json.loads((folder / "results" / "alice_supported_genes.json").read_text())
    rows = []
    for path in sorted((folder / "alice_exact").glob("*/tasks.json")):
        donor = path.parent.name
        tasks = json.loads(path.read_text())
        pairs = pd.read_csv(
            folder / "scores" / (donor + ".csv.gz"), usecols=["v_gene", "j_gene"]
        ).drop_duplicates()
        supported = pairs[pairs.v_gene.isin(support["v_genes"]) & pairs.j_gene.isin(support["j_genes"])]
        rows.append(dict(donor=donor, processed_strata=len(tasks), available_supported=len(supported)))
    pd.DataFrame(rows).to_csv(out / "alice_stratum_coverage.csv", index=False)


def prepare(unit, features, out):
    os.environ["CEILING_V_MODE"] = unit
    import audit_r1_extract

    audit_r1_extract.MODE = unit
    out.mkdir(parents=True, exist_ok=True)
    with open(features / f"features_{unit}.pkl", "rb") as f:
        source = pickle.load(f)
    result = {"pog": {}, "dew": {}, "external": [], "hpv": []}
    mira, dex = load_sars2_references()
    result["reference_sizes"] = dict(
        mira=len(mira), annotated_dextramer=len(dex), overlap=len(mira & dex), union=len(mira | dex)
    )
    changes = []
    if unit == "exact":
        old = {
            r["donor"]: r["df"].is_positive.to_numpy(copy=True)
            for r in [
                *source["pog"].values(),
                *source["dew"].values(),
                *source["minervina"],
                *source["immunecode"],
            ]
        }
        repair_exact_yf(source)
        source["minervina"] = minervina_worker()
    if unit in ("subfamily", "exact"):
        tasks, audit = discover_immunecode_tasks()
        if unit == "subfamily":
            alice_coverage(out)
            audit.to_csv(out / "immunecode_pair_provenance.csv", index=False)
        others = {f"{c}_{sid}": ref for c, sid, ref, snap, mode in tasks}
    for cohort in ("pog", "dew"):
        for d, r in source[cohort].items():
            df = r["df"]
            fields = []
            if unit == "subfamily" and cohort == "pog":
                truth = pd.read_csv(P1_RES / "e3_innovation" / "migec_labels" / d / "RR_nt_labels.csv.gz")
                p16 = (
                    (truth.posterior_no_expansion < 0.05)
                    & (truth.median_log_fold_change > np.log(16))
                    & (truth.label_molecule_count >= 8)
                )
                df["positive16"] = df.cdr3_nt.isin(truth.loc[p16, "clonotype_key"])
                np.testing.assert_array_equal(
                    truth.strict_positive,
                    (truth.posterior_no_expansion < 0.05) & (truth.median_log_fold_change > np.log(32)),
                )
                assert truth.loc[truth.strict_positive, "label_molecule_count"].min() >= 8
                r.update(source16=int(p16.sum()), source32=int(truth.strict_positive.sum()), native={})
                fields.append("positive16")
                for kind in ("basic", "abundance"):
                    tests = r["alice_tests"]
                    col = "alice_" + kind
                    ev = tests[
                        tests[col + "_evaluable"].astype(str).isin(["True", "true", "1"]) & tests[col].gt(0)
                    ]
                    p = np.exp(-ev[col].to_numpy())
                    order = np.argsort(p)
                    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
                    keys = ev.aa_vj_key.iloc[order[q < 0.001]]
                    mask = df.alice_aa_vj_key.isin(keys)
                    r["native"][kind] = dict(
                        native_calls=int(mask.sum()),
                        significant_aa_vj_keys=len(keys),
                        alice_hits=int(df.is_positive[mask].sum()),
                        unmapped=int(df.alice_aa_vj_key.isna().sum()),
                    )
            if unit == "subfamily" and d == "S1":
                labels = {}
                for assay, tag, minimum in (("dext", "dext2y", 1), ("facs", "facsD15", 3)):
                    for name, freq in (("archived_vs_scoredD15", df.freq_raw), ("vs_D15rep2", df.freq_rep2)):
                        labels[f"{tag}_{name}"] = (df[assay + "_count"] >= minimum) & (
                            df[assay + "_freq"] >= 5 * freq
                        )
                    for count in range(1, 4) if assay == "dext" else [3]:
                        labels[f"{tag}_presence_c{count}"] = df[assay + "_count"] >= count
                labels.update(vdjdb_yf_public_match=df.is_vdjdb_yf, longitudinal_rep2_label=df.is_positive)
                for name, lab in labels.items():
                    df[name] = lab
                r["sort_labels"] = list(labels)
                fields += list(labels)
            if unit == "subfamily" and cohort == "dew":
                r["sort_labels"] = [
                    "is_positive",
                    "is_facs_enriched_nobaseline",
                    "is_facs_presence3",
                    "is_vdjdb_yf",
                ]
                fields += r["sort_labels"]
            result[cohort][d] = compact(r, fields)
    for r in [*source["minervina"], *source["immunecode"]]:
        df = r["df"]
        if unit == "exact" and r["donor"] in others:
            other = read_vdj_dc2_canon(Path(others[r["donor"]]["tsv_path"]))
            denom = compute_core_ceiling_metrics(other)["core_denom"]
            count = df.canon_key.map(other.groupby("canon_key")["count"].sum()).fillna(0)
            ratio = df.f_core / np.maximum(count / denom, 1.5 / denom)
            pos = df["count"].ge(8) & ratio.ge(8 if r["mode"] == "expanding" else 6)
            byst = (count / denom >= 2e-4) & (df.f_core / np.maximum(count / denom, 1e-9) < 2)
            df["is_positive"] = pos
            df["label"] = np.where(pos, 1.0, np.where(byst, 0.0, np.nan))
            r.update(n_positives=int(pos.sum()), low_responder=bool(pos.sum() < 3))
        df["is_sars2_mira"] = df.cdr3_aa.isin(mira)
        df["is_sars2_mira_dextramer"] = df.cdr3_aa.isin(mira | dex)
        result["external"].append(compact(r, ["is_sars2_mira", "is_sars2_mira_dextramer"]))
    if unit == "exact":
        for rec in [
            *source["pog"].values(),
            *source["dew"].values(),
            *source["minervina"],
            *source["immunecode"],
        ]:
            a = old[rec["donor"]]
            b = rec["df"].is_positive.to_numpy()
            changes.append(
                dict(
                    donor=rec["donor"],
                    old=int(a.sum()),
                    new=int(b.sum()),
                    added=int((b & ~a).sum()),
                    removed=int((a & ~b).sum()),
                )
            )
        pd.DataFrame(changes).to_csv(out / "exact_truth_changes.csv", index=False)
    if unit == "subfamily":
        for drop_multi in (False, True):
            for r in hpv_worker(exclude_multichain=drop_multi):
                r["barcode_rule"] = "exclude_multiple_TRB" if drop_multi else "first_valid_TRB"
                result["hpv"].append(compact(r, ["is_pos", "is_tet_presence2"]))
    with gzip.open(out / f"evaluation_{unit}.pkl.gz", "wb", compresslevel=3) as f:
        pickle.dump(result, f, protocol=4)
    print(unit, result["reference_sizes"], flush=True)


if __name__ == "__main__":
    from ceiling_core import RESULTS_DIR as raw_results
    from run_prop1_bayes_full import INPUT_DIR

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("unit", choices=("subfamily", "exact", "omer"))
    ap.add_argument("--feature-dir", type=Path, default=raw_results / "results" / "audit_r1")
    ap.add_argument("--out", type=Path, default=INPUT_DIR)
    args = ap.parse_args()
    prepare(args.unit, args.feature_dir, args.out)
