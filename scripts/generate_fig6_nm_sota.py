#!/usr/bin/env python3
"""Render Figure 6 from the NM benchmark tables and check its placed font sizes.

Run with `python3 scripts/generate_fig6_nm_sota.py`. RESULTS_DIR can point to a
copy of the results directory containing nm_upgrade/. FIG_DIR overrides the
figure output directory, as in generate_publication_figures.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Import the manuscript's Agg backend, DejaVu Sans / mathtext settings,
# TrueType PDF configuration, palette and main-figure typography together.
from generate_publication_figures import (
    CRIMSON, FIG_DIR, MAIN_STYLE, NAVY, SLATE, TABLES, TEAL, donors_in_set, panel_label,
)
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import NullLocator

try:
    from check_figure_fonts import PT_PER, spans
except ImportError:  # Optional font-audit helper outside code-deposit
    PT_PER = spans = None

RESULTS = Path(os.environ.get("RESULTS_DIR", TABLES)) / "nm_upgrade"
STEM = "fig6_sota_benchmark_and_robustness"
WIDTH_IN = 7.0

BASE = "A_abund"
D = "D_prop1_nested"
V2 = "DecrowdTCR_v2"
SHORT = "ClusTCR_1aa_1500"
ALICE = "ALICE_abund_1500"
METHODS = {
    D: "DecrowdTCR (D)",
    V2: "DecrowdTCR v2 (OLGA)",
    "TCRdist_r18": "TCRdist (r=18)",
    "GIANA_blosum_1500": "GIANA (BLOSUM)",
    "A_refstd": "Ref. std. (A+)",
    SHORT: "ClusTCR (shortlist)",
    ALICE: "ALICE Abund. (shortlist)",
    BASE: "Abundance (A)",
    "ALICE_basic_1500": "ALICE Basic (shortlist)",
    "GLIPH2_1500": "GLIPH2 (shortlist)",
    "ClusTCR_1aa_full": "ClusTCR (full)",
}
METRICS = ["omega", "D_prop1", "D_EB_MM"]
# Keep grid lines out of small annotations without outlining the glyphs.
WHITE_BACKING = dict(facecolor="white", edgecolor="none", pad=.35)


def load_benchmark(root: Path):
    """Align the cohorts by donor and check the nested v1 against both tracks."""
    a, c = root / "track_a", root / "track_c"
    hits_a = pd.read_csv(a / "track_a_per_donor_hits.csv")
    hits_c = pd.read_csv(c / "track_c_per_donor.csv")
    summary = json.loads((c / "track_c_summary.json").read_text())
    runtime = json.loads((a / "track_a_runtime.json").read_text())
    tests = pd.read_csv(a / "track_a_paired_tests.csv")
    paired = tests.loc[
        tests.endpoint.eq("is_positive") & tests.model_a.eq(V2) & tests.model_b.eq("D_prop1")
    ].set_index(["set", "budget"], verify_integrity=True)

    bench = pd.DataFrame(index=list(METHODS), dtype=float)
    for cohort, k in [("ext64", 25), ("yf15", 25), ("yf15", 50)]:
        ca = hits_a.loc[hits_a["set"].eq(cohort)].set_index("donor", verify_integrity=True)
        cc = donors_in_set(hits_c, cohort).set_index("donor", verify_integrity=True)
        budget = summary["cohorts"][cohort]["budgets"][str(k)]
        if len(cc) * k != budget["n_slots"] or not ca.index.sort_values().equals(cc.index.sort_values()):
            raise ValueError(f"Inconsistent donor sets for {cohort} at top-{k}")

        # Track A calls the nested reference D_prop1. Track C's non-nested
        # D_prop1 is a different fit and must never supply v1 yields or timing.
        ca = ca.loc[cc.index]
        if not ca[f"D_prop1@{k}"].equals(cc[f"{D}@{k}"]):
            raise ValueError(f"Track A v1 differs from nested D for {cohort} at top-{k}")
        totals = {}
        for method in METHODS:
            values = (ca if method == V2 else cc)[f"{method}@{k}"]
            if not values.between(0, k).all():
                raise ValueError(f"Invalid {cohort} hits for {method} at top-{k}")
            totals[method] = values.sum()
            if method != V2 and totals[method] != budget["methods"][method]["hits"]:
                raise ValueError(f"Track C summary mismatch for {method} in {cohort} at top-{k}")
        test = paired.loc[(cohort, k)]
        if (test.hits_a, test.hits_b) != (totals[V2], totals[D]):
            raise ValueError(f"Paired test mismatch for {cohort} at top-{k}")
        bench[f"{cohort}@{k}"] = 100 * pd.Series(totals) / budget["n_slots"]

    comparisons = summary["cohorts"]["ext64"]["budgets"]["25"]["paired_wilcoxon"][D]
    for method in METHODS:
        if method != V2:
            bench.loc[method, "seconds"] = summary["runtime_ram"][method]["mean_seconds"]
        if method not in (D, V2):
            bench.loc[method, "p"] = comparisons[method]["p_two_sided"]
    bench.loc[V2, "p"] = paired.loc[("ext64", 25), "p_two_sided"]
    # Only donors with explicit uncached timings enter the OLGA mean.
    bench.loc[V2, "seconds"] = np.mean([
        t["uncached_olga_plus_scoring_seconds"] for t in runtime["donors"].values()
    ])
    if (not np.isfinite(bench.seconds).all() or not bench.seconds.gt(0).all()
            or not bench.drop(index=D).p.between(0, 1).all()):
        raise ValueError("Missing or invalid benchmark timings or paired tests")
    bench = bench.sort_values("ext64@25", ascending=False)

    sorts = pd.read_csv(a / "track_a_s1_orthogonal_sorts.csv")
    s1 = sorts.loc[sorts.donor.eq("S1")].pivot(index="label", columns="method", values="hits@25")
    s1 = s1.loc[["facsD15_vs_D15rep2", "dext2y_vs_D15rep2"], [BASE, "D_prop1", V2]]
    yf = bench.loc[[BASE, D, V2], ["yf15@25", "yf15@50"]].T
    benefits = np.vstack([yf.to_numpy(), 100 * s1.to_numpy() / 25])
    yf_p = [paired.loc[("yf15", k), "p_two_sided"] for k in (25, 50)]
    if not ((0 <= benefits) & (benefits <= 100)).all() or not all(0 <= p <= 1 for p in yf_p):
        raise ValueError("Missing or invalid OLGA benchmark yields or paired tests")
    return bench, benefits, yf_p, donors_in_set(hits_c, "pub79").donor


def load_jackpot(root: Path, donors: pd.Series):
    """Check the pooled donor distribution against the published pub79 medians."""
    b = root / "track_b"
    summary = pd.read_csv(b / "jackpot_estimates.csv")
    pooled = summary.loc[summary["set"].eq("pub79")].set_index("metric").loc[METRICS]
    raw = pd.read_csv(b / "jackpot_estimates_per_donor.csv")
    # Track B currently stores the two disjoint component sets, with pub79
    # materialized only in the summary. Prefer explicit pooled rows if present.
    sets = ["pub79"] if raw["set"].eq("pub79").any() else ["ext64", "yf15"]
    rows = raw.loc[raw["set"].isin(sets) & raw.metric.isin(METRICS)]
    shifts = rows.pivot(index="donor", columns="metric", values="abs_rel_pct")[METRICS]
    if (not shifts.index.equals(pd.Index(donors).sort_values())
            or not pooled.n.eq(len(shifts)).all() or not np.isfinite(shifts).all().all()):
        raise ValueError("Incomplete or inconsistent pub79 jackpot donor sets")
    medians = pooled.median_abs_rel_pct
    np.testing.assert_allclose(shifts.median(), medians, rtol=1e-10)
    return shifts, medians


def stars(p: float) -> str:
    return "*" * sum(p < cutoff for cutoff in (0.05, 0.01, 0.001))


def benchmark_panel(ax, bench):
    rows = np.arange(len(bench))
    d_row = bench.index.get_loc(D)
    tint = 1 - .065 * (1 - np.array(to_rgba(NAVY)[:3]))
    ax.axhspan(d_row - .49, d_row + .49, color=tint, lw=0, zorder=.8)
    for column, label, color, offset in [
        ("ext64@25", "External SARS-CoV-2", NAVY, -.23),
        ("yf15@25", "YF-15", TEAL, .23),
    ]:
        ax.barh(rows + offset, bench[column], height=.37, color=color, label=label)
        for y, (method, value) in enumerate(bench[column].items()):
            suffix = stars(bench.at[method, "p"]) if column == "ext64@25" and method != D else ""
            ax.annotate(f"{value:.1f}%{suffix}", (value, y + offset), (2, 0),
                        textcoords="offset points", va="center", color=color, fontsize=7,
                        bbox=None if method == D else WHITE_BACKING,
                        fontweight="bold" if method == D else "normal")
    ax.set(yticks=rows, yticklabels=[METHODS[m] for m in bench.index],
           ylim=(len(rows) - .47, -.53), xlim=(0, 48), xticks=np.arange(0, 41, 10),
           xlabel="Top-25 labeled-hit yield (%)")
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.2)
    ax.get_yticklabels()[d_row].set(fontweight="bold", color=NAVY)
    ax.grid(axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=2, borderaxespad=0)


def runtime_panel(ax, bench):
    """Offsets in points separate the close pairs around 0.01 s and 28 s."""
    x, y = bench.seconds, bench["ext64@25"]
    ax.set_xscale("log", base=10)
    ax.set(xlim=(.001, 100), ylim=(1.4, 14.5), yticks=np.arange(2, 15, 2),
           xlabel="Mean runtime per donor (s, log scale)",
           ylabel="External SARS-CoV-2 top-25 yield (%)")
    ax.set_xticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y")
    ax.plot(x[[SHORT, D]], y[[SHORT, D]], ls="--", color=NAVY, alpha=.55, lw=.85)
    others = bench.index.difference([D, V2])
    ax.scatter(x[others], y[others], s=25, color=SLATE, ec="white", lw=.55, zorder=3)
    ax.scatter(x[D], y[D], s=133, marker="*", color=NAVY, ec="white", lw=.65, zorder=4)
    ax.scatter(x[V2], y[V2], s=44, marker="D", color=TEAL, ec="white", lw=.7, zorder=4)

    def label(key, text, dx, dy, align="left", leader=False, color="black", bold=False):
        line = None
        if leader:
            anchor = {"left": (0, .5), "right": (1, .5), "center": (.5, 1)}
            line = dict(arrowstyle="-", color=SLATE, lw=.5, shrinkA=1.5,
                        shrinkB=3, relpos=anchor[align])
        ax.annotate(text, (x[key], y[key]), (dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=7.2 if bold else 7, color=color,
                    fontweight="bold" if bold else "normal", arrowprops=line,
                    linespacing=1.3, bbox=WHITE_BACKING)

    label(D, METHODS[D], 8, 5, color=NAVY, bold=True)
    label(D, f"{x[D]:.3f} s, {y[D]:.1f}%", 8, -5, color=NAVY)
    label(V2, METHODS[V2], 15, -12, "right", color=TEAL, bold=True)
    label("TCRdist_r18", METHODS["TCRdist_r18"], 6, 5)
    label("GIANA_blosum_1500", METHODS["GIANA_blosum_1500"], 11, 2, leader=True)
    label("A_refstd", METHODS["A_refstd"], 10, -6, leader=True)
    label(SHORT, "ClusTCR\n(shortlist)", 4, -23, "center", leader=True)
    label(BASE, "Abundance", 9, -7, leader=True)
    label("GLIPH2_1500", "GLIPH2", 0, -11, "center")
    label(ALICE, "ALICE Abund.", -8, 4, "right", leader=True)
    label("ALICE_basic_1500", "ALICE Basic", -8, -6, "right", leader=True)
    label("ClusTCR_1aa_full", METHODS["ClusTCR_1aa_full"], 6, 0)
    ax.text(.5, .24, f"D is ≈{x[ALICE] / x[D]:,.0f}× faster than ALICE Abund.",
            transform=ax.transAxes, ha="center", va="center", fontweight="bold", color=NAVY)


def olga_panel(ax, benefits, yf_p):
    groups = np.arange(len(benefits))
    spacing = .29
    for j, (name, color) in enumerate([
        ("Abundance (A)", SLATE), ("DecrowdTCR v1 (D)", NAVY), (METHODS[V2], TEAL),
    ]):
        bars = ax.bar(groups + (j - 1) * spacing, benefits[:, j], width=.26,
                      label=name, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=1.6, fontsize=7, color=color, bbox=WHITE_BACKING)
    for i, p in enumerate(yf_p):
        h = max(benefits[i, 1:]) + 5.8
        ax.plot([i, i, i + spacing, i + spacing], [h - 1.2, h, h, h - 1.2],
                color="black", lw=.65)
        ax.annotate(rf"$P = {p:.3f}$", (i + spacing / 2, h), (0, 1.6),
                    textcoords="offset points", ha="center", va="bottom", bbox=WHITE_BACKING)
    ax.set(xticks=groups, xticklabels=["YF-15\ntop-25", "YF-15\ntop-50",
                                       "S1 day-15\nFACS ≥5×", "S1 2-yr\nNS4b ≥5×"],
           ylabel="Labeled-hit yield (%)", xlim=(-.5, len(groups) - .5), ylim=(0, 51),
           yticks=np.arange(0, 51, 10))
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(.49, 1.035), ncol=3, fontsize=7,
              borderaxespad=0, handlelength=1.05, handletextpad=.35, columnspacing=.8)


def jackpot_panel(ax, shifts, medians):
    rng = np.random.default_rng(2026)
    for i, (metric, color) in enumerate(zip(METRICS, [CRIMSON, NAVY, TEAL])):
        values = shifts[metric].to_numpy()
        ax.scatter(i + rng.uniform(-.26, .26, len(values)), values, color=color,
                   alpha=.37, s=9, lw=0, zorder=2)
        ax.boxplot(values, positions=[i], widths=.36, patch_artist=True,
                   manage_ticks=False, showfliers=False, zorder=3,
                   boxprops=dict(facecolor=to_rgba(color, .62), edgecolor=color, lw=.65),
                   whiskerprops=dict(color=color, lw=.75), capprops=dict(color=color, lw=.75),
                   medianprops=dict(color="white", lw=.75, solid_capstyle="butt"))
        median = medians[metric]
        text = f"{median:.1f}%" if metric == "omega" else f"{median:.2f}%"
        ax.annotate(text, (i, median), (0, 12), textcoords="offset points", va="center",
                    ha="center", color=color, fontweight="bold")
    ratio = medians["omega"] / medians["D_prop1"]
    ax.text(1.23, 54, f"≈{ratio:.0f}× more robust", color=NAVY, ha="center", va="center",
            fontsize=8.5, fontweight="bold")
    ax.text(1.23, 46, rf"($n = {len(shifts)}$ donors)", ha="center", va="center", color=SLATE)
    ax.set(ylabel="Relative parameter shift (%)", ylim=(0, 110), yticks=np.arange(0, 101, 20),
           xlim=(-.5, 2.5))
    ax.set_xticks(range(3), [r"$\Omega(R)$", r"$\hat{\alpha}_R$" + "\n(DecrowdTCR)",
                            r"$\hat{\alpha}_R$" + "\n(EB-MM)"], fontsize=8.7, linespacing=1.35)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(axis="y")


def verify_fonts(pdf: Path):
    if spans is None or PT_PER is None:
        return
    width, text = spans(pdf)
    if not text or not np.isclose(width, WIDTH_IN * 72):
        raise ValueError(f"Unexpected PDF width ({width:g} pt) or no extractable text")
    scale = WIDTH_IN * PT_PER["in"] / width
    rendered = sorted((size * scale, label) for size, label in text)
    below = sum(size < 6.5 for size, _ in rendered)
    print(f"PDF width {width:g} pt, placed width {width * scale:.2f} pt, "
          f"{len(text)} spans, minimum {rendered[0][0]:.3f} pt, {below} below 6.5 pt")
    print("Five smallest spans:")
    for size, label in rendered[:5]:
        print(f"  {size:.3f} pt  {label!r}")
    if rendered[0][0] < 6.8:
        raise ValueError("A rendered span falls below the 6.8 pt design target")


@plt.rc_context(MAIN_STYLE)
def main():
    bench, benefits, yf_p, donors = load_benchmark(RESULTS)
    shifts, medians = load_jackpot(RESULTS, donors)
    fig = plt.figure(figsize=(WIDTH_IN, 6.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.20, 1], height_ratios=[1.37, 1],
                            left=.072, right=.979, top=.945, bottom=.075,
                            wspace=.21, hspace=.32)
    a, b, c, d = [fig.add_subplot(cell) for cell in grid]
    # Only A needs the long method names to the left of the plotting area.
    pos = a.get_position()
    a.set_position([.19, pos.y0, pos.x1 - .19, pos.height])
    benchmark_panel(a, bench)
    runtime_panel(b, bench)
    olga_panel(c, benefits, yf_p)
    jackpot_panel(d, shifts, medians)
    for ax, letter, left in [(a, "A", .012), (b, "B", .549), (c, "C", .012), (d, "D", .549)]:
        pos = ax.get_position()
        panel_label(ax, letter, x=(left - pos.x0) / pos.width, y=1 + .016 / pos.height)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf = FIG_DIR / f"{STEM}.pdf"
    fig.savefig(pdf, facecolor="white", metadata={"CreationDate": None})
    fig.savefig(pdf.with_suffix(".png"), facecolor="white", dpi=300)
    plt.close(fig)
    verify_fonts(pdf)


if __name__ == "__main__":
    main()
