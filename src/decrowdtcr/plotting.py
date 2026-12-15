"""Single-repertoire diagnostics for the frozen DecrowdTCR score."""

from numbers import Real

import numpy as np
import pandas as pd

from .repertoire import positive_int

TEAL = "#0F766E"
SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
GOLD = "#B7791F"
NAVY = "#1E3A5F"


def _donor_value(df, column):
    if column in df:
        values = pd.to_numeric(df[column], errors="coerce").dropna().to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            return finite[0]
    return None


def plot_decrowd(scored_df, top_n=25, omega=None, out_path=None, title=None):
    """Plot shortlist abundance ranks and the donor abundance curve with full scores.

    Supply one score_repertoire result. Rank abundance by f_core, freq_raw or
    count when available, otherwise by z_core. Ties retain scored table order.
    With no scores above -1e5, show the whole abundance profile and an empty
    score panel. Return (figure, axes) and optionally save PNG, PDF or SVG.
    """
    from matplotlib import pyplot as plt

    top_n = positive_int(top_n, "top_n")
    required = ("z_core", "decrowdtcr_score", "B_donor", "syn_excess", "nbr_excess")
    if not isinstance(scored_df, pd.DataFrame):
        raise ValueError("scored_df must be a data frame for one repertoire")
    missing = [col for col in required if col not in scored_df]
    if missing:
        raise ValueError(f"Missing scored columns: {', '.join(missing)}")
    if scored_df.empty:
        raise ValueError("Cannot plot an empty repertoire")
    scores = scored_df["decrowdtcr_score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("decrowdtcr_score must be finite")
    eligible = scores > -1e5
    df = scored_df.loc[eligible] if eligible.any() else scored_df
    abundance = next(c for c in ("f_core", "freq_raw", "count", "z_core") if c in df)
    features = df.loc[:, required].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Shortlist scores and features must be finite")
    z, score, curve, syn, nbr = features.T
    raw = df[abundance].to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{abundance} must be finite")
    if abundance == "f_core":
        if (raw <= 0).any():
            raise ValueError("f_core must be positive for log10 frequency")
        profile = np.log10(raw)
        profile_label = r"Core frequency, $\log_{10}(f_{\rm core})$"
    else:
        profile = z
        profile_label = r"Standardized abundance, $z_{\rm core}$"

    # Positional ranks also work for data frames with repeated index labels.
    raw_rank = np.argsort(np.argsort(-raw, kind="stable")) + 1
    picked = np.zeros(len(df), dtype=bool)
    if eligible.any():
        tie_key = -raw if abundance == "f_core" else np.zeros(len(df))
        picked[np.lexsort((tie_key, -score))[:top_n]] = True
    raw_top = raw_rank <= top_n
    raw_label = "Standardized" if abundance == "z_core" else "Raw abundance"
    labels = [f"DecrowdTCR top-{top_n} only", f"Both top-{top_n}",
              f"{raw_label} top-{top_n} only", "Other shortlist" if eligible.any() else "Other clones"]

    alpha = _donor_value(scored_df, "alpha_R")
    if omega is None:
        omega = _donor_value(scored_df, "omega_ceiling")
    elif isinstance(omega, bool) or not isinstance(omega, Real):
        raise ValueError("omega must be a numeric scalar")
    summary = []
    if alpha is not None:
        summary.append(rf"$\alpha_R = {alpha:.3g}$")
    if omega is not None and np.isfinite(omega):
        summary.append(rf"$\Omega(R) = {omega:.3g}$")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    a, b = axes
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax, heading in zip(axes, ("A.  Rank–Abundance Profile", "B.  Crowding-Adjusted Score")):
        ax.set_title(heading, loc="left", fontsize=12, fontweight="bold", pad=20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(LIGHT_SLATE)
        ax.tick_params(colors=SLATE, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.6)
    a.text(0, 1.02, "     ".join(summary), transform=a.transAxes, fontsize=9, color=SLATE)
    a.set(xscale="log", xlabel="Standardized abundance rank" if abundance == "z_core" else "Abundance rank",
          ylabel=profile_label)
    ticks = np.arange(1, len(df) + 1) if len(df) < 10 else 10 ** np.arange(int(np.log10(len(df))) + 1)
    a.set_xticks(ticks, labels=ticks)
    a.minorticks_off()
    groups = [(picked & ~raw_top, TEAL, "o", 24, 3), (picked & raw_top, TEAL, "D", 28, 4),
              (~picked & raw_top, GOLD, "^", 32, 2), (~picked & ~raw_top, LIGHT_SLATE, "o", 8, 1)]
    for i, (mask, color, marker, size, layer) in enumerate(groups):
        a.scatter(raw_rank[mask], profile[mask], s=size, c=color, marker=marker, label=labels[i],
                  edgecolors=NAVY if i == 1 else "none", linewidths=0.8,
                  alpha=0.65 if i == 3 else 1, zorder=layer)
    legend = dict(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False,
                  fontsize=8, columnspacing=1.1, handletextpad=0.4)
    a.legend(**legend)
    b.set(xlabel=r"Standardized abundance, $z_{\rm core}$", ylabel="DecrowdTCR score")
    if eligible.any():
        marked = (syn > 0) | (nbr > 0)
        for mask, color, label in [(~marked, LIGHT_SLATE, "Solitary"), (marked, TEAL, "Excess convergence")]:
            b.scatter(z[mask], score[mask], c=color, s=13, alpha=0.72, linewidths=0, label=label)
        b.scatter(z[picked], score[picked], s=38, facecolors="none", edgecolors=NAVY,
                  linewidths=0.95, label=f"DecrowdTCR top-{top_n}", zorder=4)
        order = np.argsort(z, kind="stable")
        b.plot(z[order], curve[order], "--", color=NAVY, linewidth=1.2,
               marker="_" if len(df) == 1 else None, label="Donor abundance curve")
        b.legend(**legend)
    else:
        b.text(0.5, 0.5, "No scored candidates", ha="center", va="center", transform=b.transAxes, color=SLATE)
        b.set(xticks=[], yticks=[])
    if out_path is not None:
        try:
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
        except Exception:
            plt.close(fig)
            raise
    return fig, axes
