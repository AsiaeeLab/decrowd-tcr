"""Endpoint definitions for the Proposition 1 benchmark."""

from pathlib import Path
import sys

raw_scripts = Path(__file__).resolve().parents[1] / "audit_r1"
if raw_scripts.is_dir():
    sys.path.append(str(raw_scripts))

import numpy as np
import pandas as pd

from audit_r1_extract import _dewitt_paths
from gate0_evaluate import P1_RES, read_dewitt_canon


def repair_exact_yf(data):
    for donor, rec in data["pog"].items():
        df = rec["df"]
        truth = pd.read_csv(
            P1_RES / "e3_innovation" / "migec_labels" / donor / "RR_nt_vj_labels.csv.gz"
        ).set_index("clonotype_key")
        aligned = truth.reindex(df.canon_key)
        pos = aligned.strict_positive.eq(True).to_numpy()
        df["is_positive"] = pos
        df["label"] = np.where(pos, 1.0, np.where(aligned.posterior_no_expansion.ge(0.95), 0.0, np.nan))
    for donor, paths in _dewitt_paths().items():
        df = data["dew"][donor]["df"]
        maps = {}
        for sample in ("act_14", "pbmc_0", "mem_0"):
            canon = read_dewitt_canon(paths[sample])
            counts = canon.groupby("canon_key")["count"].sum()
            c = df.canon_key.map(counts).fillna(0)
            maps[sample] = c, c / counts.sum()
        count, freq = maps["act_14"]
        baseline = np.maximum(maps["pbmc_0"][1], maps["mem_0"][1])
        pos = (count >= 3) & (freq >= 5e-5) & (freq >= 8 * baseline)
        df["is_positive"] = pos
        df["label"] = np.where(pos, 1.0, np.where(baseline > 0, 0.0, np.nan))
        df["act_count"] = count
        df["is_facs_presence3"] = count >= 3
        df["is_facs_enriched_nobaseline"] = (count >= 3) & (freq >= 5 * df.freq_raw)
