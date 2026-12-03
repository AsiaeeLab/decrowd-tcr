#!/usr/bin/env python3
"""Download or verify all public TCR-beta cohorts used in `04-tcr-ceiling`.

Sources:
  - iReceptor ADC: Rawat (`IR-T1D-000004`), Karakus (`IR-T1D-000005`), Mitchell (`DOI:10.21417/AMM2022JCII`)
  - VDJServer ADC: Emerson (`emerson-2017-natgen`), DeWitt (`dewitt-2015-jvi`),
    ImmuneCODE (`ImmuneCODE-COVID-Release-002: COVID-19-{ISB,NIH/NIAID,DLS,HUniv12Oct}`),
    Eberhardt HPV+ HNSCC (`PRJNA747292`)
  - Zenodo & GitHub: Minervina COVID-19 (`zenodo:4065547`, `pogorely/Minervina_COVID`, `pogorely/COVID_vax_CD8`)
  - AWS SRA Open Data & Pogorelyy SI: `PRJNA493983` (YF-17D twin longitudinal + S1 tetramer/FACS runs)

All downloads respect `DATA_DIR` / `--data-dir` and keep HTTP concurrency capped at 4 workers.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bystander_ceiling.paths import resolve_paths

VDJ_REP_URL = "https://vdjserver.org/airr/v1/repertoire"
VDJ_ARR_URL = "https://vdjserver.org/airr/v1/rearrangement"

IMMUNECODE_STUDIES = [
    ("immunecode_isb", "ImmuneCODE-COVID-Release-002: COVID-19-ISB"),
    ("immunecode_nih", "ImmuneCODE-COVID-Release-002: COVID-19-NIH/NIAID"),
    ("immunecode_dls", "ImmuneCODE-COVID-Release-002: COVID-19-DLS"),
    ("immunecode_huniv", "ImmuneCODE-COVID-Release-002: COVID-19-HUniv12Oct"),
]

T1D_STUDIES = {
    "rawat": ("t1d-3.ireceptor.org", "IR-T1D-000004"),
    "karakus": ("t1d-2.ireceptor.org", "IR-T1D-000005"),
    "mitchell": ("t1d-1.ireceptor.org", "DOI:10.21417/AMM2022JCII"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def post_airr(url: str, payload: dict, retries: int = 5, timeout: int = 60, raw: bool = False):
    body = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "CeilingDeconv-Repro/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                return raw_bytes if raw else json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(min((2.0 ** attempt) + random.uniform(0.2, 1.0), 20.0))
    raise RuntimeError(f"AIRR POST failed for {url}: {last_err}")


def download_minervina_covid(data_dir: Path) -> None:
    cov_dir = data_dir / "minervina_covid_2021"
    cov_dir.mkdir(parents=True, exist_ok=True)
    for name in ["Table_S1.tsv", "Table_S2.tsv", "Table_S3.tsv", "Table_S5.tsv"]:
        dest = cov_dir / name
        if not dest.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/pogorely/Minervina_COVID/master/{name}", dest)
    dextr = cov_dir / "cd8_only_dextr_rev_clean.tsv"
    if not dextr.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/pogorely/COVID_vax_CD8/master/cd8_only_dextr_rev_clean.tsv",
            dextr,
        )
    pbmc_dir = cov_dir / "beta" / "PBMC"
    if not pbmc_dir.exists() or len(list(pbmc_dir.glob("*.txt.gz"))) < 8:
        zip_path = cov_dir / "beta.zip"
        urllib.request.urlretrieve("https://zenodo.org/api/records/4065547/files/beta.zip/content", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cov_dir)
        zip_path.unlink(missing_ok=True)


def download_dewitt(data_dir: Path, max_workers: int = 4) -> None:
    dw_dir = data_dir / "adc" / "dewitt_2015"
    dw_dir.mkdir(parents=True, exist_ok=True)
    d = post_airr(VDJ_REP_URL, {"filters": {"op": "=", "content": {"field": "study.study_id", "value": "dewitt-2015-jvi"}}})
    items = []
    for rep in d.get("Repertoire", []):
        s = rep.get("sample", [{}])[0]
        tp = int(s.get("collection_time_point_relative"))
        items.append({
            "repertoire_id": rep["repertoire_id"],
            "subject_id": rep.get("subject", {}).get("subject_id", "Subj"),
            "sample_id": s.get("sample_id", "Sample"),
            "time_point": tp,
        })
    (dw_dir / "manifest.json").write_text(json.dumps(items, indent=2))

    def _pull(it: dict) -> None:
        out_p = dw_dir / f"{it['subject_id'].replace(' ', '')}_day{it['time_point']}_{it['sample_id'].replace(' ', '_')}_{it['repertoire_id'][:12]}.tsv.gz"
        if out_p.exists() and out_p.stat().st_size > 100:
            return
        frm, hdr, rows = 0, None, []
        while True:
            raw = post_airr(
                VDJ_ARR_URL,
                {
                    "filters": {"op": "and", "content": [{"op": "=", "content": {"field": "repertoire_id", "value": it["repertoire_id"]}}, {"op": "=", "content": {"field": "productive", "value": True}}]},
                    "fields": ["junction", "junction_aa", "v_call", "j_call", "duplicate_count"],
                    "from": frm,
                    "size": 1000,
                    "format": "tsv",
                },
                raw=True,
            )
            lines = raw.splitlines()
            if not lines:
                break
            if hdr is None:
                hdr = lines[0]
            rows.extend(lines[1:])
            if len(lines) - 1 < 1000:
                break
            frm += 1000
        tmp = out_p.with_suffix(".tsv.gz.part")
        with gzip.open(tmp, "wb") as gz:
            if hdr:
                gz.write(hdr + b"\n")
            for ln in rows:
                gz.write(ln + b"\n")
        os.replace(tmp, out_p)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_pull, items))


def download_hpv_hnscc(data_dir: Path, max_workers: int = 4) -> None:
    hpv_dir = data_dir / "adc" / "hpv_hnscc_2021"
    hpv_dir.mkdir(parents=True, exist_ok=True)
    ena_url = "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA747292&result=read_run&fields=run_accession,sample_accession,sample_title&format=json"
    ena_rows = json.loads(urllib.request.urlopen(ena_url, timeout=20).read().decode())
    by_samn = {r["sample_accession"]: r["sample_title"] for r in ena_rows}
    by_srr = {r["run_accession"]: r["sample_title"] for r in ena_rows}
    reps = post_airr(VDJ_REP_URL, {"filters": {"op": "=", "content": {"field": "study.study_id", "value": "PRJNA747292"}}}).get("Repertoire", [])
    meta = []
    for rep in reps:
        s = rep["sample"][0]
        samn, srr = s.get("sample_id"), s.get("sequencing_run_id")
        meta.append({
            "repertoire_id": rep["repertoire_id"],
            "subject_id": rep["subject"]["subject_id"],
            "samn": samn,
            "srr": srr,
            "ena_title": by_srr.get(srr) or by_samn.get(samn) or "UNKNOWN",
        })
    (hpv_dir / "manifest.json").write_text(json.dumps(meta, indent=2))

    def _pull(rep: dict) -> None:
        rid = rep["repertoire_id"]
        out_p = hpv_dir / f"{rid[:16]}.tsv.gz"
        if out_p.exists() and out_p.stat().st_size > 50:
            return
        frm, hdr, rows = 0, None, []
        while True:
            raw = post_airr(
                VDJ_ARR_URL,
                {
                    "filters": {"op": "and", "content": [{"op": "=", "content": {"field": "repertoire_id", "value": rid}}, {"op": "=", "content": {"field": "productive", "value": True}}]},
                    "fields": ["sequence_id", "cell_id", "junction", "junction_aa", "v_call", "j_call", "duplicate_count", "consensus_count"],
                    "from": frm,
                    "size": 1000,
                    "format": "tsv",
                },
                raw=True,
            )
            lines = raw.splitlines()
            if not lines:
                break
            if hdr is None:
                hdr = lines[0]
            rows.extend(lines[1:])
            if len(lines) - 1 < 1000:
                break
            frm += 1000
        tmp = out_p.with_suffix(".part")
        with gzip.open(tmp, "wb") as gz:
            if hdr:
                gz.write(hdr + b"\n")
            for ln in rows:
                gz.write(ln + b"\n")
        os.replace(tmp, out_p)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_pull, reps))


def verify_dataset_presence(data_dir: Path, migec_cache_dir: Path | None) -> dict:
    """Verify local dataset directories and report file counts cleanly."""
    checks = {
        "dewitt_2015_tsvs": len(list((data_dir / "adc" / "dewitt_2015").glob("Subject*.tsv.gz"))) if (data_dir / "adc" / "dewitt_2015").exists() else 0,
        "minervina_covid_pbmc": len(list((data_dir / "minervina_covid_2021" / "beta" / "PBMC").glob("*.txt.gz"))) if (data_dir / "minervina_covid_2021" / "beta" / "PBMC").exists() else 0,
        "emerson_2017_tsvs": len(list((data_dir / "bystander_ceiling" / "emerson_2017").glob("*.tsv.gz"))) if (data_dir / "bystander_ceiling" / "emerson_2017").exists() else 0,
        "immunecode_tsvs": sum(
            len(list((data_dir / "bystander_ceiling" / c).glob("*.tsv.gz")))
            for c, _ in IMMUNECODE_STUDIES
            if (data_dir / "bystander_ceiling" / c).exists()
        ),
        "hpv_hnscc_tsvs": len(list((data_dir / "adc" / "hpv_hnscc_2021").glob("*.tsv.gz"))) if (data_dir / "adc" / "hpv_hnscc_2021").exists() else 0,
        "stage_b_manifest_exists": (data_dir / "adc" / "stage_b" / "manifest.json").exists(),
        "mira_table_exists": (data_dir / "bystander_ceiling" / "Adaptive2020_MIRA.tsv").exists(),
        "vdjdb_export_exists": (data_dir / "_manifests" / "pogorelyy2018_SI_sd01_vdjdb_export.txt").exists(),
        "migec_cache_exists": migec_cache_dir is not None and migec_cache_dir.exists(),
    }
    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description="Download or verify public datasets for 04-tcr-ceiling.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Root directory for dataset storage (default: DATA_DIR or ./data).")
    ap.add_argument("--check-only", action="store_true", help="Only inspect and print dataset availability without downloading.")
    ap.add_argument("--workers", type=int, default=2, help="HTTP download worker threads (max 4 recommended).")
    args = ap.parse_args()

    paths = resolve_paths(data_dir=args.data_dir)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    status = verify_dataset_presence(paths.data_dir, paths.migec_cache_dir)
    if args.check_only:
        print(json.dumps(status, indent=2))
        return

    workers = max(1, min(4, args.workers))
    if status["minervina_covid_pbmc"] < 8:
        download_minervina_covid(paths.data_dir)
    if status["dewitt_2015_tsvs"] < 36:
        download_dewitt(paths.data_dir, max_workers=workers)
    if status["hpv_hnscc_tsvs"] < 51:
        download_hpv_hnscc(paths.data_dir, max_workers=workers)
    print(json.dumps(verify_dataset_presence(paths.data_dir, paths.migec_cache_dir), indent=2))


if __name__ == "__main__":
    main()
