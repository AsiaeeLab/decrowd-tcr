"""Recover the fixed-budget cells in Supplementary Tables 4 and 5 from donor hit counts."""

import pandas as pd
from run_prop1_bayes_full import OUT_DIR


def yield_cells():
    h = pd.read_csv(OUT_DIR / "prop1_per_donor_hits_subfamily.csv")
    dw = pd.read_csv(OUT_DIR / "prop1_dewitt_denominator_sensitivity.csv")
    s1 = pd.read_csv(OUT_DIR / "prop1_s1_orthogonal_sorts.csv")
    alice = pd.read_csv(OUT_DIR / "prop1_alice_comparison.csv")
    rows = []

    def add(table, track, method, k, hits, n):
        rows.append(
            dict(
                table=table,
                track=track,
                method=method,
                budget=k,
                hits=int(hits),
                slots=n * k,
                yield_pct=100 * hits / (n * k),
            )
        )

    for cohort in ("pogorelyy_yf", "dewitt_yf", "minervina_covid"):
        sub = h[h.cohort == cohort]
        for m in ("A_abund", "A_refstd", "A_const", "B_donor", "C_const", "Xfer", "D_prop1"):
            if sub[f"{m}@25"].isna().all():
                continue
            for k in (25, 50):
                add(4, cohort, m, k, sub[f"{m}@{k}"].sum(), len(sub))
                if cohort == "pogorelyy_yf":
                    add(5, cohort, m, k, sub[f"{m}@{k}"].sum(), len(sub))
    for r in dw[dw.label == "is_facs_enriched_nobaseline"].to_dict("records"):
        for k in (25, 50):
            add(4, "dewitt_track_b", r["method"], k, r[f"hits@{k}"], 9)
    for (eligible, m, k), sub in alice.groupby(["eligibility", "method", "budget"]):
        add(5, "pogorelyy_yf", m + "_" + eligible, k, sub.hits.sum(), len(sub))
    for r in s1.to_dict("records"):
        for k in (25, 50):
            add(5, r["label"], r["method"], k, r[f"hits@{k}"], 1)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    yield_cells().to_csv(OUT_DIR / "prop1_manuscript_yield_cells.csv", index=False)
