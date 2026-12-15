"""Frozen yellow-fever Proposition-1 inference."""

from __future__ import annotations

import json
from importlib.resources import files

import numpy as np
import pandas as pd

from bystander_ceiling.core import extract_prop1_features

from .repertoire import UNITS, canonical_table, positive_int, read_table

FEATURES = ("z_core", "syn_excess", "nbr_excess", "healthy_chronic_hits",
            "log_naive_share", "noncanonical_outlier")


def load_frozen_model(unit="subfamily", split="pooled") -> dict:
    """Load a fresh copy of a bundled yellow-fever checkpoint.

    Units are subfamily, omer and exact. Splits are pooled, from_dew, from_pog,
    P, Q, S and Subject01 through Subject09. Each dict includes burst
    parameters, training median alpha, standardized mark weights and moments,
    the candidate budget and convergence metadata.
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    path = files("decrowdtcr").joinpath("checkpoints", f"prop1_checkpoints_{unit}.json")
    checkpoints = json.loads(path.read_text(encoding="utf-8"))
    if split not in checkpoints:
        raise ValueError(f"Unknown split {split!r}. Available splits: {', '.join(checkpoints)}")
    return checkpoints[split]


def _tail_rate(excess, loo):
    total = float(excess.sum())
    if loo:
        return (len(excess) - 1.0) / np.maximum(total - excess, 1e-6)
    return float(len(excess) / max(total, 1e-6))


def estimate_alpha(z_core, k=1500, loo=False) -> float | np.ndarray:
    """Fit the exponential rate of exceedances on the largest k z_core values.

    LOO keeps the original shortlist minimum fixed. Returned rates follow the
    input order if all values fit, or descending z_core if truncation is needed.
    An empty vector has no scalar estimate (NaN) and an empty LOO result.
    """
    k = positive_int(k, "k")
    z = np.asarray(z_core, dtype=np.float64)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("z_core must be a finite one-dimensional vector")
    if len(z) == 0:
        return z.copy() if loo else float("nan")
    if len(z) > k:
        z = np.sort(z)[-k:][::-1]
    return _tail_rate(z - z.min(), loo)


def _mark_matrix(df):
    s = np.maximum(0.0, df["syn_excess"].to_numpy(dtype=float))
    n = np.maximum(0.0, df["nbr_excess"].to_numpy(dtype=float))
    return np.column_stack([
        s > 0, s, n > 0, n, (s > 0) & (n > 0),
        df["healthy_chronic_hits"].to_numpy(dtype=float),
        df["log_naive_share"].to_numpy(dtype=float),
        df["noncanonical_outlier"].to_numpy(dtype=float) > 0.5,
    ])


def _score_features(df, model, k, override_alpha, loo):
    z = df["z_core"].to_numpy(dtype=float)
    if not np.isfinite(df.loc[:, FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Scoring features must all be finite")
    mask = f"eligible_{k}"
    if mask in df:
        eligible = df[mask].to_numpy()
        if eligible.dtype.kind not in "bifu":
            eligible = np.char.lower(eligible.astype(str))
            if not np.isin(eligible, ["true", "false", "1", "0"]).all():
                raise ValueError(f"{mask} must contain boolean or 0/1 values")
            eligible = np.isin(eligible, ["true", "1"])
        elif not np.isin(eligible, [0, 1]).all():
            raise ValueError(f"{mask} must contain boolean or 0/1 values")
        idx = np.flatnonzero(eligible)
    elif len(z):
        n = min(k, len(z))
        idx = np.argpartition(-z, n - 1)[:n]
    else:
        idx = np.empty(0, dtype=int)

    ut = z[idx]
    excess = ut - ut.min() if len(ut) else ut
    alpha = _tail_rate(excess, False) if len(ut) else float("nan")
    alpha_used = _tail_rate(excess, True) if loo else (alpha if override_alpha is None else float(override_alpha))
    quad = -0.5 * ((ut - model["mu"]) / model["sigma"]) ** 2
    fixed = quad + model["med_alpha"] * excess
    marks = (_mark_matrix(df.iloc[idx]) - model["m_mu"]) / model["m_sd"]
    mark_lr = np.column_stack([np.ones(len(idx)), marks]) @ model["beta"]

    out = df.copy()
    for name, values in (("A_const", fixed), ("B_donor", quad + alpha * excess),
                         ("C_const", fixed + mark_lr), ("D_full", quad + alpha_used * excess + mark_lr)):
        full = -1e6 + 0.01 * z
        full[idx] = values
        out[name] = full
    out["decrowdtcr_score"] = out["D_full"]
    out["alpha_R"] = alpha
    # np.lexsort uses input position as the last tie breaker, even with duplicate index labels.
    keys = [np.arange(len(z))]
    if "f_core" in df:
        keys.append(-df["f_core"].to_numpy(dtype=float))
    keys.append(-out["D_full"].to_numpy())
    out = out.iloc[np.lexsort(tuple(keys))].copy()
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def score_repertoire(data, assay="gdna", model=None, unit="subfamily", split="pooled",
                     k_core=1000, top_k_cand=1500, ref_cal=None, healthy_idx=None,
                     override_alpha=None, loo=False) -> pd.DataFrame:
    """Rank clones in one gdna or rna snapshot by the frozen D_full score.

    Input is a DataFrame or a CSV/TSV path (optionally gzipped). A feature
    table supplies z_core, syn_excess, nbr_excess, healthy_chronic_hits,
    log_naive_share and noncanonical_outlier. An eligible_K mask, if present,
    specifies the shortlist. Otherwise the largest top_k_cand z_core values
    enter the model. Remaining clones retain the benchmark's -1e6 + 0.01*z_core.

    Raw AIRR, ImmunoSEQ, MIGEC, MiXCR and canonical tables are aggregated at
    the requested V unit. ref_cal accepts the dict from build_reference_calibration
    with the same k_core. Without it, the abundance mean and sample SD (floor
    0.20) and ridge wave null are fitted on all non-singletons. healthy_idx
    maps CDR3 amino acid to the core sharing record (donor count at index 0,
    top-clone donor count at index 4). Missing entries contribute zero.

    model can replace the named checkpoint. top_k_cand sets the scoring budget
    for both bundled and supplied models. override_alpha changes D_full
    only. loo takes precedence and uses the conditional leave-one-out rate.
    alpha_R always reports the ordinary donor MLE. Output preserves input
    feature columns, adds A_const, B_donor, C_const, D_full, decrowdtcr_score,
    alpha_R and rank, and sorts by score, f_core (if available), then input
    position. assay and calibration_mode are recorded as columns and attrs.
    """
    if assay not in ("gdna", "rna"):
        raise ValueError("assay must be gdna or rna")
    k = positive_int(top_k_cand, "top_k_cand")
    k_core = positive_int(k_core, "k_core")
    if model is None:
        model = load_frozen_model(unit, split)
    df = read_table(data)
    if isinstance(df, pd.DataFrame) and set(FEATURES).issubset(df):
        mode = df.attrs.get("calibration_mode", "precomputed")
        if "calibration_mode" in df and len(df):
            if df["calibration_mode"].nunique(dropna=False) != 1:
                raise ValueError("Expected one calibration_mode per repertoire")
            mode = df["calibration_mode"].iloc[0]
    else:
        canon = canonical_table(df, unit)
        mode = "self_calibrated" if ref_cal is None else "reference"
        if ref_cal is not None and ref_cal.get("k_core", k_core) != k_core:
            raise ValueError("k_core must match the reference calibration")
        df, metrics = extract_prop1_features(canon, ref_cal, healthy_idx or {}, k_core)
        df["omega_ceiling"] = metrics["omega_ceiling"]
        if df.empty:
            for col in (*FEATURES, "freq_raw", "f_core", "log10_f_core", "syn_nt_raw_clean",
                        "nbr_mass_raw", "is_mid_len"):
                df[col] = pd.Series(dtype=float)

    out = _score_features(df, model, k, override_alpha, loo)
    for key, value in (("assay", assay), ("calibration_mode", mode)):
        out[key] = value
        out.attrs[key] = value
    return out
