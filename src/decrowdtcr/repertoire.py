"""Read single-snapshot clone tables and compute the non-singleton core."""

from __future__ import annotations

import operator
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bystander_ceiling.core import canonicalize_repertoire, compute_core_ceiling_metrics

UNITS = ("subfamily", "omer", "exact")
# In order: nucleotide, amino acid, V, J, and count (ImmunoSEQ has two count headers).
SCHEMAS = (
    ("cdr3_nt", "cdr3_aa", "v_gene", "j_gene", ("count",)),
    ("junction", "junction_aa", "v_call", "j_call", ("duplicate_count",)),
    ("nucleotide", "aminoAcid", "vMaxResolved", "jMaxResolved", ("count (templates/reads)", "templates")),
    ("cdr3nt", "cdr3aa", "v", "j", ("molecule_count",)),
    ("nSeqCDR3", "aaSeqCDR3", "bestVGene", "bestJGene", ("cloneCount",)),
)


def positive_int(k, name):
    if isinstance(k, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        k = operator.index(k)
    except TypeError as err:
        raise ValueError(f"{name} must be a positive integer") from err
    if k < 1:
        raise ValueError(f"{name} must be a positive integer")
    return k


def read_table(data):
    if isinstance(data, (str, os.PathLike)):
        path = Path(data)
        sep = "," if ".csv" in [s.lower() for s in path.suffixes] else "\t"
        return pd.read_csv(path, sep=sep, float_precision="round_trip")
    return data


def canonical_table(df, unit, allow_counts=False):
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    if not isinstance(df, pd.DataFrame):
        if not allow_counts or np.ndim(df) != 1:
            raise ValueError("Expected a repertoire table or a one-dimensional count vector for omega")
        df = pd.DataFrame({"count": df})

    # Core output has already been collapsed to its chosen V unit.
    if {"canon_key", "cdr3_nt", "cdr3_aa", "vfam", "j_clean", "aa_len", "count"}.issubset(df):
        return df

    for nt, aa, v, j, counts in SCHEMAS:
        if aa in df:
            count = next((c for c in counts if c in df), None)
            if count is None or v not in df or j not in df:
                raise ValueError(f"Expected {v}, {j} and a count column ({', '.join(counts)}) with {aa}")
            if nt not in df:
                df = df.assign(**{nt: ""})
            return canonicalize_repertoire(df, nt, aa, v, j, count, "productive", unit=unit)
    if allow_counts and not any(nt in df for nt, *_ in SCHEMAS):
        for *_, counts in SCHEMAS:
            for col in counts:
                if col in df:
                    values = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
                    return pd.DataFrame({"count": values, "canon_key": np.arange(len(df))})
    raise ValueError("Expected canonical, AIRR, ImmunoSEQ, MIGEC or MiXCR clone columns")


def compute_omega(data, k_core=1000, *, unit="subfamily") -> dict:
    """Compute all eight core metrics, including omega_ceiling and core_denom.

    Supply a 1D count vector, a DataFrame, or a CSV/TSV path (optionally
    gzipped). Sequence tables are filtered to productive clones and collapsed
    by sequence, V unit and J gene before excluding singleton counts. Count
    vectors, count-only tables and canonicalize_repertoire output represent
    already aggregated clones.
    Omega is NaN when there are no non-singletons.
    """
    k_core = positive_int(k_core, "k_core")
    canon = canonical_table(read_table(data), unit, allow_counts=True)
    result = compute_core_ceiling_metrics(canon, k_core)
    n_ns = result["n_nonsingleton_clones"]
    if n_ns < k_core:
        warnings.warn(
            f"Repertoire has only {n_ns} non-singleton clonotypes (c >= 2), "
            f"fewer than k_core={k_core}; Omega(R) saturates toward 0 in "
            "ultra-shallow or small-panel repertoires (e.g., sorted subsets or "
            "TCRdb entries with few clonotypes).",
            UserWarning,
            stacklevel=2,
        )
    return result
