#!/usr/bin/env python3
"""Audit R1: construct validation of Omega against measured CMV serostatus (Emerson et al. 2017).

For the 125 locally held Emerson HIP repertoires (age-stratified healthy adults, ImmunoSEQ gDNA),
CMV serostatus is read from the VDJServer AIRR repertoire record (sample.disease_state_sample).
Omega is recomputed under three clone units (whole-V-subfamily [published], exact nucleotide+V+J,
amino-acid CDR3 only) and regressed on CMV serostatus adjusting for age, sex and log10 templates
(HC3 standard errors). A sequence-level anchor counts VDJdb CMV-specific CDR3beta among the
top-ranked core clonotypes.
Outputs: results/results/audit_r1/cmv_construct_*.csv/json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ceiling_core import DATA_DIR, RESULTS_DIR  # noqa: E402

EM_DIR = DATA_DIR / "bystander_ceiling" / "emerson_2017"
META_CACHE = DATA_DIR / "bystander_ceiling" / "_metadata" / "emerson_vdjserver_cmv_hla.json"
OUT = RESULTS_DIR / "results" / "audit_r1"


def fetch_meta() -> dict:
    if META_CACHE.exists():
        return json.loads(META_CACHE.read_text())
    req = urllib.request.Request(
        "https://vdjserver.org/airr/v1/repertoire",
        data=json.dumps({"filters": {"op": "=", "content": {"field": "study.study_id", "value": "emerson-2017-natgen"}}}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "CeilingDeconv-AuditR1/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        reps = json.loads(r.read().decode())["Repertoire"]
    out = {}
    for rp in reps:
        s0 = (rp.get("sample") or [{}])[0]
        subj = rp.get("subject") or {}
        out[rp["repertoire_id"]] = {"subject_id": subj.get("subject_id"), "cmv": s0.get("disease_state_sample"),
                                    "mhc": subj.get("mhc"), "cohort": ((subj.get("diagnosis") or [{}])[0]).get("study_group_description")}
    META_CACHE.write_text(json.dumps(out, indent=1))
    return out


def _cmv_vdjdb() -> set:
    d = pd.read_csv(DATA_DIR / "_manifests" / "pogorelyy2018_SI_sd01_vdjdb_export.txt", sep="\t")
    return set(d.loc[(d["gene"] == "TRB") & (d["antigen.species"] == "CMV"), "cdr3"].astype(str))


def omega_from_counts(counts: np.ndarray, k=1000):
    c = np.sort(counts[counts >= 2])[::-1].astype(float)
    if len(c) == 0:
        return np.nan, 0, np.nan
    top = c[:min(k, len(c))]
    f = top / top.sum()
    return float(np.log10(np.sum(f ** 2))), int(len(top)), float(f[:25].sum())


def worker(tsv: str) -> dict:
    from ceiling_core import strip_gene, _normalize_gene_name, OMER_INDISTINGUISHABLE
    raw = pd.read_csv(tsv, sep="\t")
    raw = raw[raw["junction_aa"].notna() & raw["junction"].notna()].copy()
    raw = raw[(raw["duplicate_count"] > 0) & (raw["junction_aa"].str.len() >= 6)
              & ~raw["junction_aa"].str.contains(r"[\*_X]", regex=True, na=True)]
    raw = raw[raw["junction"].fillna("").str.len() % 3 == 0]
    vgene = raw["v_call"].map(lambda v: _normalize_gene_name(strip_gene(v)))
    vomer = vgene.map(lambda v: OMER_INDISTINGUISHABLE.get(v, v))
    jgene = raw["j_call"].map(strip_gene)
    res = {}
    units = {
        "subfamily": raw["junction"].str.upper() + "|" + vgene.str.split("-").str[0] + "|" + jgene,
        "omer_nt_v_j": raw["junction"].str.upper() + "|" + vomer + "|" + jgene,
        "exact_nt_v_j": raw["junction"].str.upper() + "|" + vgene + "|" + jgene,
        "aa_only": raw["junction_aa"].str.upper(),
    }
    for u, key in units.items():
        cnt = raw.groupby(key.values)["duplicate_count"].sum().to_numpy()
        om, m, a25 = omega_from_counts(cnt)
        res[f"omega_{u}"], res[f"ncore_{u}"], res[f"apex25_{u}"] = om, m, a25
    # sequence anchor: VDJdb CMV CDR3beta among top-100 core clonotypes (exact NT+V+J unit)
    cmv_aa = _cmv_vdjdb()
    agg = raw.assign(_k=units["exact_nt_v_j"].values).groupby("_k").agg(c=("duplicate_count", "sum"), aa=("junction_aa", "first"))
    agg = agg[agg["c"] >= 2].sort_values("c", ascending=False)
    top100 = agg.head(100)
    core = agg.head(1000)
    res["vdjdb_cmv_in_top100"] = int(top100["aa"].isin(cmv_aa).sum())
    res["vdjdb_cmv_core_mass_share"] = float(core.loc[core["aa"].isin(cmv_aa), "c"].sum() / core["c"].sum())
    return res


def ols_hc3(X, y, names):
    xtx = np.linalg.pinv(X.T @ X)
    b = xtx @ X.T @ y
    e = y - X @ b
    h = np.clip(np.einsum("ij,jk,ik->i", X, xtx, X), 0, 1 - 1e-12)
    v = xtx @ ((X * ((e / (1 - h)) ** 2)[:, None]).T @ X) @ xtx
    se = np.sqrt(np.diag(v))
    p = 2 * norm.sf(np.abs(b / se))
    r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
    return pd.DataFrame({"term": names, "beta": b, "se_hc3": se, "ci95_lo": b - 1.96 * se, "ci95_hi": b + 1.96 * se, "p": p}), float(r2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = fetch_meta()
    rows = []
    for mp in sorted(EM_DIR.glob("*.meta.json")):
        m = json.loads(mp.read_text())
        rid = m["repertoire_id"]
        rows.append({"repertoire_id": rid, "subject_id": m["subject_id"], "age": m["age"], "sex": m["sex"],
                     "templates_ge2": m["sum_ge2_templates"], "rows_ge2": m["n_ge2_rows"],
                     "cmv_raw": (meta.get(rid) or {}).get("cmv"), "tsv": str(mp.with_name(mp.name.replace(".meta.json", ".tsv.gz")))})
    df = pd.DataFrame(rows)
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(worker, df["tsv"], chunksize=4))
    df = pd.concat([df, pd.DataFrame(res)], axis=1)
    df["cmv_pos"] = df["cmv_raw"].map({"Cytomegalovirus +": 1.0, "Cytomegalovirus -": 0.0})
    df = df[df["cmv_pos"].notna()].reset_index(drop=True)
    df["male"] = (df["sex"].str.lower() == "male").astype(float)
    df["log10_templates"] = np.log10(df["templates_ge2"].astype(float))
    df.drop(columns=["tsv"]).to_csv(OUT / "cmv_construct_per_donor.csv", index=False)

    reg_rows, summary = [], {"n": int(len(df)), "n_cmv_pos": int(df["cmv_pos"].sum()), "n_cmv_neg": int((1 - df["cmv_pos"]).sum()),
                            "age_mean_pos": float(df.loc[df.cmv_pos == 1, "age"].mean()), "age_mean_neg": float(df.loc[df.cmv_pos == 0, "age"].mean())}
    specs = {
        "main": ["cmv_pos", "age", "male", "log10_templates"],
        "age_quadratic": ["cmv_pos", "age", "age2", "male", "log10_templates"],
        "age_only": ["age", "male", "log10_templates"],
    }
    df["age2"] = (df["age"] - df["age"].mean()) ** 2
    for unit in ("subfamily", "omer_nt_v_j", "exact_nt_v_j", "aa_only"):
        y = df[f"omega_{unit}"].to_numpy()
        for sname, cols in specs.items():
            for subset_name, mask in (("all", np.ones(len(df), bool)), ("age_20_70", ((df["age"] >= 20) & (df["age"] <= 70)).to_numpy())):
                X = np.column_stack([np.ones(mask.sum())] + [df.loc[mask, c].to_numpy(dtype=float) for c in cols])
                tab, r2 = ols_hc3(X, y[mask], ["intercept"] + cols)
                tab["unit"], tab["spec"], tab["subset"], tab["n"], tab["r2"] = unit, sname, subset_name, int(mask.sum()), r2
                reg_rows.append(tab)
        pos, neg = y[df["cmv_pos"] == 1], y[df["cmv_pos"] == 0]
        summary[f"{unit}:median_pos"] = float(np.median(pos))
        summary[f"{unit}:median_neg"] = float(np.median(neg))
        summary[f"{unit}:mannwhitney_p"] = float(mannwhitneyu(pos, neg).pvalue)
    reg = pd.concat(reg_rows, ignore_index=True)
    reg.to_csv(OUT / "cmv_construct_regressions.csv", index=False)
    for unit in ("subfamily", "omer_nt_v_j", "exact_nt_v_j", "aa_only"):
        r = reg[(reg.unit == unit) & (reg.spec == "main") & (reg.subset == "all") & (reg.term == "cmv_pos")].iloc[0]
        a = reg[(reg.unit == unit) & (reg.spec == "main") & (reg.subset == "all") & (reg.term == "age")].iloc[0]
        a0 = reg[(reg.unit == unit) & (reg.spec == "age_only") & (reg.subset == "all") & (reg.term == "age")].iloc[0]
        summary[f"{unit}:cmv_beta"], summary[f"{unit}:cmv_se"], summary[f"{unit}:cmv_p"] = float(r.beta), float(r.se_hc3), float(r.p)
        summary[f"{unit}:cmv_ci"] = [float(r.ci95_lo), float(r.ci95_hi)]
        summary[f"{unit}:age_beta_adj_cmv"], summary[f"{unit}:age_p_adj_cmv"] = float(a.beta), float(a.p)
        summary[f"{unit}:age_beta_without_cmv"], summary[f"{unit}:age_p_without_cmv"] = float(a0.beta), float(a0.p)
        summary[f"{unit}:r2_main"] = float(r.r2)
    rho, p = spearmanr(df["omega_subfamily"], df["omega_exact_nt_v_j"])
    summary["spearman_subfamily_vs_exact"] = float(rho)
    summary["vdjdb_cmv_top100_mean_pos"] = float(df.loc[df.cmv_pos == 1, "vdjdb_cmv_in_top100"].mean())
    summary["vdjdb_cmv_top100_mean_neg"] = float(df.loc[df.cmv_pos == 0, "vdjdb_cmv_in_top100"].mean())
    summary["vdjdb_cmv_core_share_median_pos"] = float(df.loc[df.cmv_pos == 1, "vdjdb_cmv_core_mass_share"].median())
    summary["vdjdb_cmv_core_share_median_neg"] = float(df.loc[df.cmv_pos == 0, "vdjdb_cmv_core_mass_share"].median())
    summary["vdjdb_cmv_core_share_mw_p"] = float(mannwhitneyu(df.loc[df.cmv_pos == 1, "vdjdb_cmv_core_mass_share"],
                                                             df.loc[df.cmv_pos == 0, "vdjdb_cmv_core_mass_share"]).pvalue)
    (OUT / "cmv_construct_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(reg[(reg.term == "cmv_pos")].to_string(index=False))


if __name__ == "__main__":
    main()
