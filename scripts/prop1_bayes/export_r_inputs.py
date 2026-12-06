"""Export real numeric subfamily shortlists for independent native R refits."""

import argparse
import pandas as pd
from run_prop1_bayes_full import load_inputs, shortlist

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--unit", choices=["subfamily", "omer", "exact"], default="subfamily")
    args = parser.parse_args()
    data, folds = load_inputs(args.unit)
    columns = [
        "z_core",
        "syn_excess",
        "nbr_excess",
        "healthy_chronic_hits",
        "log_naive_share",
        "noncanonical_outlier",
        "is_positive",
        "label",
        "f_core",
        "canon_key",
    ]
    rows = []
    for outer, records in [
        ("query", [*data["pog"].values(), *data["dew"].values(), *data["external"]]),
        *((name, group.values()) for name, group in folds.items()),
    ]:
        for rec in records:
            d = rec["df"]
            sub = d.iloc[shortlist(d, 1500)].reindex(columns=columns).copy()
            sub["is_positive"] = sub.is_positive.astype(int)
            rows.append(sub.assign(donor=rec["donor"], outer=outer, family=rec.get("family", "external")))
    pd.concat(rows).to_csv(args.output, index=False)
