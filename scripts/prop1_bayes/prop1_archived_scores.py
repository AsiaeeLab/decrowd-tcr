"""Re-evaluate the published, unconstrained rankings with the independently corrected endpoint definitions."""

import json
import pandas as pd
from run_prop1_bayes_full import INPUT_DIR, OUT_DIR, load_inputs, score_prop1_components, topk_hits


def main():
    data, _ = load_inputs("subfamily")
    models = json.loads((INPUT_DIR / "historical_subfamily_fits.json").read_text())
    rows = []
    for cohort in ("pog", "dew", "external"):
        records = data[cohort] if cohort == "external" else data[cohort].values()
        for record in records:
            if record.get("low_responder", False):
                continue
            df = record["df"]
            model = models[record.get("family", "external")]
            comp = score_prop1_components(df, model)
            scores = {
                "A_abund": df.f_core,
                "A_const": comp["A_const"],
                "B_donor": comp["B_donor"],
                "C_const": comp["C_const"],
                "D_prop1": comp["D_full"],
            }
            labels = dict.fromkeys(
                [
                    "is_positive",
                    "positive16",
                    "is_sars2_mira",
                    "is_sars2_mira_dextramer",
                    *record.get("sort_labels", []),
                ]
            )
            for method, score in scores.items():
                for label in labels:
                    if label in df:
                        rows.append(
                            dict(
                                donor=record["donor"],
                                cohort=record.get("cohort", cohort),
                                cluster=record.get("family", record["donor"]),
                                method=method,
                                label=label,
                                **{f"hits@{k}": topk_hits(df, score, label, k) for k in (25, 50)},
                            )
                        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "prop1_archived_ranking_checks.csv", index=False)


if __name__ == "__main__":
    main()
