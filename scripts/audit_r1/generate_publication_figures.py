import os
#!/usr/bin/env python3
"""Generate 5 multi-panel publication-grade figures (vector PDF + 300 DPI PNG).

Formatting rules enforced (`GEMINI.md` + Nature Methods `STYLE_GUIDE.md`):
  - Bold capital + period panel labels (`A.`, `B.`, `C.`) inside each panel;
  - Zero explanatory subtitles or multi-line titles baked into plots;
  - Sentence-case axis labels with proper LaTeX math glyphs (zero ASCII `->` or `>=`);
  - Donor-level uncertainty (s.e.m. error bars / interquartile bands) shown on summary panels.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    # Script-size glyphs (sub/superscripts) at 0.8x instead of 0.7x of the base size, so every
    # rendered glyph stays >= 6.5 pt at the placed width (checked by check_figure_fonts.py).
    import matplotlib._mathtext as _mathtext
    _mathtext.SHRINK_FACTOR = 0.8
except (ImportError, AttributeError):  # pragma: no cover
    pass
import pandas as pd

PAPER_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_ROOT / "results"
GATE0_DIR = RESULTS_DIR / "results" / "gate0"
P1_DIR = RESULTS_DIR / "results" / "phase1_full"
DEPTH_DIR = RESULTS_DIR / "results" / "phase2_depth_transition"
THEORY_DIR = RESULTS_DIR / "results" / "theory_verification"
AUDIT_DIR = RESULTS_DIR / "results" / "audit_r1"
FIG_DIR = RESULTS_DIR / "figures"
P1_CALLING_SEAM = PAPER_ROOT.parent / "paper1-calling" / "results" / "e2" / "seam_test"
P2_REP_TSV = Path(os.environ.get("T1D_REP_TSV", str(Path(os.environ.get("RESULTS_DIR", "./results")) / "t1d_per_repertoire.tsv")))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "crimson": "#B22222",
    "gold": "#E69F00",
    "slate": "#5C6B73",
    "sky": "#3B8EA5",
    "purple": "#6A4C93",
}


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(
        x, y, f"{letter}.",
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def sem_val(s: pd.Series) -> float:
    return float(s.std(ddof=1) / math.sqrt(len(s))) if len(s) > 1 else 0.0


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xtx_inv = np.linalg.pinv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    e = y - X @ b
    h = np.clip(np.diag(X @ xtx_inv @ X.T), 0.0, 1.0 - 1e-12)
    s = (X * ((e / (1.0 - h)) ** 2)[:, None]).T @ X
    v = xtx_inv @ s @ xtx_inv
    return b, np.sqrt(np.maximum(np.diag(v), 0.0))


LADDER = [
    # (rung label, learned-score key, fixed-weight key); rung A is shared by both families.
    ("A", "A_abundance", "A_abundance"),
    ("B", "L_B", "fw_B"),
    ("C", "L_C", "fw_C"),
    ("C +\nconst. Ω", "L_Cconst", "fw_Cconst"),
    ("D", "L_D", "fw_D"),
]
LADDER_NAMES = {
    "A": "Abundance",
    "B": "Abundance curvature",
    "C": "Curvature + convergence/sharing",
    "C +\nconst. Ω": "C + constant Ω",
    "D": "Repertoire-conditioned (Ω)",
}


def donors_in_set(per_donor: pd.DataFrame, set_key: str) -> pd.DataFrame:
    """Rows whose `sets` field (any of ; , | or whitespace separated) contains `set_key`."""
    tokens = per_donor["sets"].fillna("").astype(str).str.split(r"[;,|\s]+", regex=True)
    return per_donor[tokens.apply(lambda ts: set_key in ts)].copy()


def cluster_boot_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 4000,
                    seed: int = 2026) -> tuple[float, float]:
    """Percentile 95% CI of the donor-mean, resampling whole clusters (families / patients)."""
    rng = np.random.default_rng(seed)
    labels, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(labels))
    counts = np.bincount(inv, minlength=len(labels)).astype(float)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def ladder_panel(ax: plt.Axes, per_donor: pd.DataFrame, set_key: str, budget: int,
                 title: str, show_legend: bool) -> None:
    """Nested A -> B -> C -> C+const -> D ladder: learned and fixed-weight scores side by side."""
    sub = donors_in_set(per_donor, set_key)
    clusters = sub["cluster"].astype(str).to_numpy()
    xs = np.arange(len(LADDER))
    width = 0.38
    families = (("Learned score", 1, PALETTE["navy"]), ("Fixed-weight rule", 2, PALETTE["gold"]))
    top = 0.0
    for fam_label, col_idx, color in families:
        for i, rung in enumerate(LADDER):
            key = rung[col_idx]
            hits = sub[f"{key}@{budget}"].to_numpy(dtype=float)
            yld = hits / budget * 100.0
            lo, hi = cluster_boot_ci(yld, clusters)
            mean = float(yld.mean())
            shared = rung[1] == rung[2]
            if shared and col_idx == 2:
                continue  # rung A is one model
            xpos = xs[i] if shared else xs[i] + (-0.5 if col_idx == 1 else 0.5) * width
            ax.bar(xpos, mean, width=width, color=PALETTE["slate"] if shared else color,
                   label=fam_label if (i == 1) else None)
            ax.errorbar(xpos, mean, yerr=[[mean - lo], [hi - mean]], fmt="none",
                        ecolor="black", elinewidth=0.8, capsize=2.0, alpha=0.8)
            ax.text(xpos, hi + 0.6, f"{int(hits.sum())}", ha="center", va="bottom", fontsize=6.8)
            top = max(top, hi)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in LADDER], fontsize=7.6)
    ax.set_ylim(0, top * 1.42 + 2)
    n = len(sub)
    ax.set_xlabel(f"Nested model ({title}, n = {n})", fontsize=8.0)
    ax.set_ylabel(f"Labeled-hit yield@{budget} (%)", fontsize=8.0)
    if show_legend:
        ax.legend(loc="upper center", frameon=False, fontsize=7.2, ncol=2, columnspacing=1.0)
    ax.grid(axis="y", alpha=0.18)


def make_fig1() -> None:
    atlas = pd.read_csv(P1_DIR / "lifespan_bystander_atlas.csv")
    brackets = pd.read_csv(P1_DIR / "lifespan_age_brackets.csv")
    inv_u = pd.read_csv(GATE0_DIR / "dual_track_inverted_u_law.csv")
    ic_exp_p = P1_DIR / "immunecode_expanding_inverted_u.csv"
    if ic_exp_p.exists():
        inv_u = pd.concat([inv_u, pd.read_csv(ic_exp_p)], ignore_index=True)

    from matplotlib import patches
    from matplotlib.path import Path as VectorPath
    from matplotlib.transforms import Affine2D

    # Drawn at the placed width (7.0 in = \textwidth) so point sizes are rendered sizes. The
    # layout was designed on an 8.0-in canvas; fs() rescales those sizes by 7/8 with a 6.6-pt floor.
    def fs(size: float) -> float:
        return max(size * 7.0 / 8.0, 6.6)

    fig = plt.figure(figsize=(7.0, 6.05 * 7.0 / 8.0))
    grid = fig.add_gridspec(
        2, 3, height_ratios=[1.12, 1.0], left=0.08, right=0.985,
        bottom=0.115, top=0.975, hspace=0.46, wspace=0.35,
    )
    banner = fig.add_subplot(grid[0, :])
    row = banner.get_position()
    # Extend the illustration into the space used by the data panels' y labels.
    banner.set_position([0.012, row.y0, 0.976, row.height])
    banner.set(xlim=(0, 1000), ylim=(-4, 226), aspect="equal", anchor="W")
    banner.set_axis_off()
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]

    ink, slate, teal = (PALETTE[key] for key in ("navy", "slate", "teal"))
    muted, rule, crimson = "#526571", "#D7E1E5", PALETTE["crimson"]
    ochre = "#AE7C33"
    cell_colors = {
        # Membrane, cytoplasm, nucleus, nucleolus, second TCR chain.
        "memory": (slate, "#D9E2E7", "#8C9FAE", "#5E7485", "#9BAEBB"),
        "amber": (ochre, "#FBE8BC", "#D4A24E", "#A57938", "#D9AE6A"),
        "acute": (teal, "#C4EFE5", "#54ABAA", "#267F83", "#69BFB3"),
    }

    def label(x, y, value, size=7.6, color=ink, weight="normal", **kwargs):
        banner.text(x, y, value, fontsize=fs(size), color=color, weight=weight,
                    ha=kwargs.pop("ha", "left"), va="center", **kwargs)

    def stroke(points, color, width=0.9, **kwargs):
        xs, ys = zip(*points)
        banner.plot(xs, ys, color=color, lw=width, solid_capstyle="round",
                    solid_joinstyle="round", **kwargs)

    def shape(start, segments, fill, edge="none", width=0.8, *,
              closed=True, transform=None):
        # Each segment is a line endpoint or the two controls and end of a cubic.
        vertices, codes = [start], [VectorPath.MOVETO]
        for segment in segments:
            points = list(zip(segment[::2], segment[1::2]))
            vertices.extend(points)
            codes.extend([VectorPath.LINETO if len(points) == 1 else VectorPath.CURVE4] * len(points))
        if closed:
            vertices.append(start)
            codes.append(VectorPath.CLOSEPOLY)
        path = VectorPath(vertices, codes)
        banner.add_patch(patches.PathPatch(
            path, facecolor=fill, edgecolor=edge, lw=width, capstyle="round",
            joinstyle="round", transform=banner.transData if transform is None else transform,
        ))

    def ellipse(x, y, w, h, fill, edge="none", width=0.7, **kwargs):
        banner.add_patch(patches.Ellipse((x, y), w, h, facecolor=fill,
                                         edgecolor=edge, lw=width, **kwargs))

    def arrow(start, end, computational=False):
        banner.add_patch(patches.FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=7.5 * 7.0 / 8.0, color=muted,
            lw=1.1, linestyle=(0, (2.3, 2.4)) if computational else "-",
            shrinkA=0, shrinkB=0,
        ))

    def t_cell(x, y, radius, kind, angle=0, dividing=False):
        membrane, cytoplasm, nucleus, nucleolus, beta = cell_colors[kind]
        frame = Affine2D().scale(radius).rotate_deg(angle).translate(x, y) + banner.transData
        width = min(1.05, 0.08 * radius)
        if dividing:
            # A common membrane narrows at the cleavage furrow between daughter nuclei.
            shape((-1.75, 0), [(-1.76, .77, -1.06, 1.15, -.42, .73),
                  (-.10, .49, .11, .48, .42, .71), (1.08, 1.14, 1.78, .69, 1.74, -.05),
                  (1.72, -.83, 1.03, -1.14, .35, -.68), (.09, -.48, -.13, -.49, -.43, -.72),
                  (-1.05, -1.14, -1.76, -.77, -1.75, 0)], cytoplasm, membrane, width,
                  transform=frame)
            lobes = [(-.87, .80), (.87, .78)]
        else:
            ellipse(0, 0, 2, 1.93, cytoplasm, membrane, width, transform=frame)
            shape((-.76, .36), [(-.64, .72, -.19, .89, .17, .82)], "none", "white",
                  width*.72, closed=False, transform=frame)
            lobes = [(0, 1.0)]

        for center, scale in lobes:
            local = Affine2D().scale(scale).translate(center, 0) + frame
            shape((-.63, .26), [(-.54, .71, .18, .79, .45, .42),
                  (.60, .18, .20, .11, .37, -.16), (.72, -.49, .23, -.74, -.24, -.59),
                  (-.65, -.49, -.78, -.08, -.63, .26)], nucleus, transform=local)
            ellipse(-.20, .28, .29, .20, nucleolus, angle=18, transform=local)
            for gx, gy in ((.60, -.33), (.65, -.11), (-.46, -.58)):
                ellipse(gx, gy, .11, .11, beta, transform=local)
            # Paired alpha and beta chains share a base and have distinct distal domains.
            for theta in range(12, 360, 60):
                if dividing and ((center < 0 and (theta < 65 or theta > 300))
                                 or (center > 0 and 115 < theta < 245)):
                    continue
                receptor = Affine2D().rotate_deg(theta - 90).translate(center, 0) + frame
                surface = .88 if dividing else .95
                for side, color in ((-1, membrane), (1, beta)):
                    stroke([(side*.035, surface-.055), (side*.04, surface+.11),
                            (side*.16, surface+.28)], color, width*.80, transform=receptor)
                    ellipse(side*.16, surface+.28, .115, .19, color,
                            angle=-side*34, transform=receptor)

    # A. Single post-exposure draw. The magnified cells use the same glyphs as the picks.
    label(0, 213, "A.", 11.5, "black", "bold")
    label(24, 213, "Single blood snapshot", 9.0, weight="bold")
    label(24, 196, "Post-exposure TCRβ · No day-0", 7.6, muted)
    for divider in (279, 696):
        stroke([(divider, 14), (divider, 200)], rule, .65)
    ellipse(60, 123, 112, 101, "#F8FAFC", zorder=0)

    # Older adult in profile, with silver hair, glasses, and a visible shirt collar.
    skin, skin_edge = "#E5B49A", "#976D60"
    shape((5, 81), [(6, 94, 15, 102, 27, 106), (40, 110), (48, 106),
          (60, 104, 67, 98, 70, 83), (61, 76, 18, 76, 5, 81)],
          "#98B0BD", "#536E80", 1.0)
    shape((23, 106), [(31, 110, 30, 117, 29, 123), (46, 128), (46, 111),
          (49, 107), (44, 97, 33, 96, 23, 106)], skin, skin_edge)
    shape((18, 141), [(16, 154, 25, 167, 39, 165), (51, 164, 56, 157, 55, 149),
          (54, 145, 55, 141, 59, 137), (61, 135, 59, 133, 55, 133),
          (54, 131), (56, 129, 53, 129, 53, 127), (54, 123, 51, 119, 46, 118),
          (38, 116, 32, 119, 28, 123), (20, 125, 17, 134, 18, 141)], skin, skin_edge, .95)
    shape((17, 137), [(12, 143, 13, 153, 18, 158), (19, 165, 27, 169, 33, 169),
          (38, 173, 45, 169, 48, 168), (54, 168, 58, 163, 57, 159),
          (51, 157, 47, 161, 42, 160), (38, 160, 37, 156, 36, 153),
          (35, 149, 30, 146, 29, 139), (26, 141), (24, 136, 26, 130, 23, 127),
          (19, 128, 17, 133, 17, 137)], "#C3CDD1", "#71818B", 1.0)
    shape((18, 150), [(20, 158, 27, 164, 34, 163)], "none", "#EDF2F3", 1.15, closed=False)
    shape((19, 144), [(21, 152, 26, 157, 31, 158)], "none", "#98A9B1", .75, closed=False)
    ellipse(29.2, 138.6, 7.4, 10.2, skin, skin_edge, .65, angle=12)
    shape((27.7, 139.2), [(30, 143, 32, 138, 29.4, 136.7)], "none", skin_edge, .6, closed=False)
    stroke([(32.5, 142), (46.7, 145)], ink, .85)
    shape((46.3, 146), [(49, 147.3, 53.7, 147.3, 55.2, 145.8), (54.6, 142),
          (53.8, 139.5, 49.0, 139.8, 48.0, 141.8), (46.3, 146)],
          "#E1EAEB", ink, .85)
    shape((49.4, 143.7), [(50.7, 144.6, 52.3, 144.5, 53.4, 143.7)],
          "none", "#6A7376", .6, closed=False)
    ellipse(51.9, 143.4, 1.0, 1.4, "#556469")
    stroke([(55.0, 145.5), (56.3, 145.7)], ink, .8)
    stroke([(50.7, 130), (54, 130.1)], skin_edge, .65)
    shape((43.5, 135), [(46.1, 133.6, 48.4, 131.5, 48.5, 128.4)], "none", "#C48E78", .6, closed=False)
    shape((21, 105), [(26, 110), (34, 101), (39, 97), (33, 91), (21, 105)],
          "#DCE8EC", "#708A98", .7)
    shape((39, 97), [(46, 103), (49, 108), (54, 105), (45, 93), (39, 97)],
          "#DCE8EC", "#708A98", .7)
    stroke([(39, 96), (40, 80)], "#708A98", .7)
    label(33, 57, "Older adult", 7.1, ha="center")
    label(33, 43, "CMV⁺", 7.1, muted, ha="center")

    arrow((65, 113), (80, 113))
    # Glass tube, plasma meniscus and erythrocyte sediment.
    shape((86, 154), [(109, 154), (109, 85), (109, 70, 86, 70, 86, 85)],
          "#E9F3F5", "#597480", 1.1)
    shape((88.4, 137), [(93, 134.2, 101, 134.1, 106.6, 137), (106.6, 85),
          (106.4, 73.8, 88.6, 73.8, 88.4, 85)], "#F7DEE0")
    shape((88.4, 93), [(93.2, 91.7, 102, 91.4, 106.6, 93), (106.6, 85),
          (106.4, 73.8, 88.6, 73.8, 88.4, 85)], "#CA7880")
    ellipse(97.5, 136.6, 18.2, 3.1, "#F0C5CB", "#C48B95", .45)
    for rx, ry, tilt in ((93, 88, 18), (102, 86, -24), (96, 81, -10)):
        ellipse(rx, ry, 5.8, 2.4, "#AD5866", angle=tilt)
    for cx, cy, size, kind, angle in ((94, 126, 4.2, "memory", -12), (102, 118, 3.5, "amber", 16),
                                        (94, 107, 2.8, "acute", 42), (100, 103, 2.6, "acute", 2)):
        t_cell(cx, cy, size, kind, angle)
    stroke([(88.4, 141), (88.4, 151)], "white", 1.15)
    shape((84.4, 152), [(110.6, 152), (110.6, 160.6), (110.6, 163, 84.4, 163, 84.4, 160.6)],
          "#896078", "#64475B", .85)
    for rib in range(87, 110, 4):
        stroke([(rib, 153.2), (rib, 159.5)], "#BFA5B3", .67)
    label(98, 57, "Blood", 7.1, ha="center")
    # Two fine leaders indicate magnification of the populations in this tube.
    stroke([(110.5, 125), (121, 125), (138, 148)], "#9AA9B0", .65)
    stroke([(110.5, 106), (119, 106), (138, 81)], "#9AA9B0", .65)
    t_cell(154, 151, 13.0, "memory", 18)
    t_cell(188, 151, 10.5, "amber", -26)
    stroke([(198, 161), (206, 170), (214, 170)], muted, .55)
    label(217, 170, "TCRαβ", 7.3, muted)
    label(194, 126, "Chronic bystanders", 7.2, weight="bold", ha="center")
    label(194, 113, "CMV / EBV", 7.1, muted, ha="center")
    t_cell(158, 77, 10.0, "acute", -14, dividing=True)
    t_cell(189, 74, 7.6, "acute", 28)
    stroke([(191, 84), (195, 93)], teal, .55)
    label(198, 95, "CD38⁺ HLA-DR⁺", 7.1, teal, ha="center")
    label(195, 45, "Acute responder wave", 7.2, color=teal, weight="bold", ha="center")
    label(195, 32, "YF-17D / SARS-CoV-2", 7.1, muted, ha="center")

    # Conceptual skyline. Heights decrease with rank. Teal marks membership in
    # the interior responder wave, not an increase in sorted clone frequency.
    label(292, 213, "Clonal rank–abundance schematic", 9.0, weight="bold")
    origin, core_end, floor, ceiling = 315, 602, 58, 153

    def rank_x(rank):
        return origin + (core_end - origin) * math.log10(rank) / 3

    def bar_top(rank):
        return floor + (ceiling - floor) * rank ** (-.36)

    start, end = rank_x(25), rank_x(250)
    banner.add_patch(patches.Rectangle((start, floor), end-start, 74,
                                       facecolor="#EDF8F5", edgecolor="none", zorder=0))
    ranks = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 52, 63,
             76, 92, 111, 134, 162, 196, 237, 286, 346, 418, 505, 610, 737, 890, 1000)
    acute_ranks = {25, 36, 43, 52, 63, 76, 92, 111, 134, 196, 237}
    for rank in ranks:
        color = "#ACB9C1"
        if rank <= 10:
            color = "#C1914D" if rank in (2, 5, 8) else slate
        elif rank in acute_ranks:
            color = teal
        width = 5.4 if rank <= 10 else 3.9
        banner.add_patch(patches.Rectangle((rank_x(rank)-width/2, floor), width,
                                           bar_top(rank)-floor, facecolor=color, edgecolor="none"))
    stroke([(origin-7, floor), (origin-7, ceiling+4)], muted)
    stroke([(origin-7, floor), (core_end+4, floor)], muted)
    label(293, 106, "Clone freq. (f)", 7.3, muted, rotation=90, ha="center")
    # The dashed level symbolizes a repertoire-wide concentration index.
    stroke([(origin-6, ceiling), (core_end+3, ceiling)], crimson, 1.10, ls=(0, (4.2, 2.8)))
    label(450, 181, "Endogenous Bystander Ceiling", 7.4, crimson, "bold")
    label(450, 167, "Ω(R) · Core top-1,000 conc.", 7.1, muted)

    # Herpesvirus memory glyph beside the solitary apex.
    vx, vy = 319, 174
    for theta in np.linspace(0, 2*np.pi, 10, endpoint=False):
        dx, dy = np.cos(theta), np.sin(theta)
        stroke([(vx+5.0*dx, vy+5.0*dy), (vx+7.0*dx, vy+7.0*dy)], ochre, .75)
    ellipse(vx, vy, 10.9, 10.9, "#F6E7C8", ochre, .8)
    banner.add_patch(patches.RegularPolygon((vx, vy), 6, radius=3.25, orientation=.20,
                                            facecolor="#DCB877", edgecolor=ochre, lw=.6))
    label(332, 181, "Chronic", 7.2, slate, "bold")
    label(332, 168, "mega-clones", 7.2, slate, "bold")

    # Network attached to the actual selected bar tips by thin registration lines.
    neighbor_nodes = [(36, 103), (52, 118), (76, 109), (111, 124), (175, 103)]
    nodes = [(rank_x(rank), y) for rank, y in neighbor_nodes]
    for rank, node_y in neighbor_nodes:
        node_x = rank_x(rank)
        stroke([(node_x, bar_top(rank)+1), (node_x, node_y-2.8)], "#7BB7AD", .65, ls=(0, (1.5, 2)))
    for i, j in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)):
        stroke([nodes[i], nodes[j]], "#389A91", 1.05)
    for (nx, ny), diameter in zip(nodes, (5.5, 6.5, 7.5, 6.5, 5.5)):
        ellipse(nx, ny, diameter, diameter, teal, "white", .75, zorder=3)
    label(475, 141, "V(D)J convergence W", 7.5, teal, "bold", ha="center")
    label(540, 118, "CDR3β", 7.1, muted)
    label(540, 105, "neighbors", 7.1, muted)
    label(540, 92, "Syn. / 1-aa", 7.1, muted)
    stroke([(nodes[-1][0]+4, 103), (536, 103)], "#7BB7AD", .65)

    for rank, value in ((1, "1"), (10, "10"), (25, "25"), (250, "250"), (1000, "1,000")):
        px = rank_x(rank)
        stroke([(px, floor), (px, floor-3)], muted, .65)
        label(px, 46, value, 7.1, muted, ha="center")
    label(346, 26, "Clone rank", 7.4, ha="center")
    stroke([(start, 36), (start, 31), (end, 31), (end, 36)], teal, .85)
    label((start+end)/2, 16, "Interior burst x*(α)", 7.4, teal, "bold", ha="center")
    # The axis break separates the retained core from illustrative excluded clones.
    for sx in (613, 617):
        stroke([(sx-1, floor-2), (sx+1, floor+2)], muted, .7)
    stroke([(625, floor-2), (625, 98)], "#85969F", .8, ls=(0, (1.3, 2.5)))
    for sx in range(633, 677, 4):
        stroke([(sx, floor), (sx, floor+3.5)], "#B9C6CB", 1.5)
    label(658, 121, "Singletons", 7.1, muted, ha="center")
    label(658, 108, "Strip c = 1", 7.3, muted, ha="center")
    label(614, 26, "Retain c ≥ 2", 7.4, muted, ha="center")

    # Same snapshot, two rankings. Match the cell identities and colors to the sample.
    label(712, 213, "Single-snapshot top picks", 9.0, weight="bold")
    label(716, 174, "Raw abundance rank", 7.9, weight="bold")
    label(716, 90, "DecrowdTCR", 7.9, teal, "bold")
    label(838, 90, "Ceiling-conditioned", 7.3, muted)
    stroke([(714, 102), (994, 102)], rule, .65)

    def rank_icon(x, y, conditioned=False):
        heights = (22, 15, 10, 7, 5, 3.4)
        for i, height in enumerate(heights):
            color = ("#C6D2D6" if i < 2 else teal) if conditioned else (ochre if i == 1 else slate)
            banner.add_patch(patches.Rectangle((x+5*i, y), 3.3, height, fc=color, ec="none"))
        stroke([(x-2, y), (x+30, y)], muted, .7)
        if conditioned:
            shape((x-1, y+5), [(x+6, y+12, x+11, y+24, x+16, y+23),
                  (x+22, y+22, x+26, y+13, x+30, y+7)], "none", teal, 1.45, closed=False)
            stroke([(x-2, y+19), (x+7, y+19)], crimson, .95, ls=(0, (2, 1.4)))

    rank_icon(726, 130)
    rank_icon(726, 45, conditioned=True)
    label(742, 26, "Ω(R), W", 7.3, muted, ha="center")
    for cy in (141, 56):
        arrow((765, cy), (789, cy), computational=True)
    picks_x = (812, 854, 896, 938)
    for px, kind, angle in zip(picks_x, ("memory", "amber", "memory", "amber"), (18, -26, 65, 15)):
        t_cell(px, 141, 10.0, kind, angle)
    for px, angle in zip(picks_x, (-14, 28, 56, -40)):
        t_cell(px, 56, 10.0, "acute", angle)
    for cy, accent, msg in ((114, crimson, "Bystanders dominate apex"),
                            (26, teal, "Isolates acute responders")):
        ellipse(804, cy, 10, 10, "#FAECEB" if accent == crimson else "#DFF2ED")
        if accent == crimson:
            stroke([(802, cy-2), (806, cy+2)], accent, 1.1)
            stroke([(802, cy+2), (806, cy-2)], accent, 1.1)
        else:
            stroke([(801.3, cy), (803.3, cy-2), (806.7, cy+2)], accent, 1.2)
        label(815, cy, msg, 7.2, accent)

    # Panel B: Lifespan Bystander Ceiling Atlas
    ax = axes[0]
    cohort_colors = {
        "rawat_c1": PALETTE["sky"],
        "mitchell": PALETTE["purple"],
        "karakus": PALETTE["teal"],
        "emerson_2017": PALETTE["coral"],
    }
    cohort_labels = {
        "rawat_c1": "Rawat (188)",
        "karakus": "Karakus (147)",
        "mitchell": "Mitchell (100)",
        "emerson_2017": "Emerson (125)",
    }
    for coh in ["rawat_c1", "karakus", "mitchell", "emerson_2017"]:
        sub = atlas[atlas["cohort"] == coh]
        ax.scatter(
            sub["age"], sub["omega_ceiling"],
            s=17, alpha=0.50, color=cohort_colors[coh],
            label=cohort_labels[coh], edgecolors="none",
        )
    age_bins = pd.cut(atlas["age"], bins=[0, 10, 20, 30, 45, 60, 100])
    q25 = atlas.groupby(age_bins, observed=False)["omega_ceiling"].quantile(0.25).to_numpy()
    q75 = atlas.groupby(age_bins, observed=False)["omega_ceiling"].quantile(0.75).to_numpy()
    mids = np.array([5.0, 15.0, 25.0, 37.0, 52.0, 67.0][: len(brackets)])
    ax.fill_between(mids, q25, q75, color=PALETTE["navy"], alpha=0.13, label="Bracket IQR")
    ax.plot(mids, brackets["median_omega"], color=PALETTE["navy"], lw=2.3, marker="o", markersize=5.5 * 7.0 / 8.0, label="Median")
    ax.set_xlabel("Chronological age (years)", fontsize=fs(8.8))
    ax.set_ylabel(r"Core bystander ceiling $\Omega(R)$", fontsize=fs(8.8))
    ax.tick_params(labelsize=fs(8.0))
    legend_position = dict(loc="upper left", bbox_to_anchor=(0, 1.28),
                           borderaxespad=0, frameon=False)
    ax.legend(**legend_position, fontsize=fs(7.6), ncols=2, columnspacing=0.5, handletextpad=0.3)
    ax.grid(alpha=0.18)
    ax.text(-0.22, 1.25, "B.", transform=ax.transAxes, fontsize=fs(11.0), fontweight="bold", va="bottom", ha="left")

    # Panel C: Theoretical Pareto vs Log-Normal Log-Odds (Proposition 1)
    ax = axes[1]
    mu1, sd1 = -6.8, 0.85
    x_min = math.log(1e-5)
    x_grid = np.linspace(math.log(2e-5), math.log(5e-2), 300)
    log10_f = x_grid / math.log(10.0)
    for alpha, col, lbl in [
        (2.6, PALETTE["teal"], r"Young uninflated ($\alpha = 2.6$)"),
        (2.0, PALETTE["sky"], r"Mild ceiling ($\alpha = 2.0$)"),
        (1.5, PALETTE["gold"], r"Adult ceiling ($\alpha = 1.5$)"),
        (1.15, PALETTE["crimson"], r"Heavy ceiling ($\alpha = 1.15$)"),
    ]:
        lam = -((x_grid - mu1) ** 2) / (2 * sd1 ** 2) + alpha * (x_grid - x_min)
        lam = lam - lam.max()
        ax.plot(log10_f, lam, lw=2.1, color=col, label=lbl)
        x_star = (mu1 + alpha * (sd1 ** 2)) / math.log(10.0)
        ax.axvline(x_star, color=col, ls=":", lw=1.1, alpha=0.85)
    ax.set_ylim(-10.0, 0.8)
    ax.set_xlabel(r"Clone log-frequency $\log_{10} f$", fontsize=fs(9.4))
    ax.set_ylabel("Normalized responder log-odds", fontsize=fs(8.8))
    ax.tick_params(labelsize=fs(8.0))
    ax.legend(**legend_position, fontsize=fs(7.6), labelspacing=0.14)
    ax.grid(alpha=0.18)
    ax.text(-0.22, 1.25, "C.", transform=ax.transAxes, fontsize=fs(11.0), fontweight="bold", va="bottom", ha="left")

    # Panel D: Labeled responder density by abundance rank (apex bin 1-10 is depleted in every track)
    ax = axes[2]
    rank_labels = ["1–10", "11–25", "26–50", "51–100", "101–250", "251–500", "501–1,000"]
    raw_keys = ["1-10", "11-25", "26-50", "51-100", "101-250", "251-500", "501-1000"]
    xs = np.arange(len(raw_keys))
    curves = [
        ("Pogorelyy_YF_Young(TrackA)", "Young YF RNA (6)", PALETTE["teal"], "-"),
        ("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "Adult YF FACS (9)", PALETTE["navy"], "-"),
        ("Minervina_COVID_Adult(TrackA)", "Adult COVID RNA (2)", PALETTE["crimson"], "-"),
    ]
    ic_names = [c for c in inv_u["cohort"].unique() if c.startswith("ImmuneCODE_Expanding")]
    if ic_names:
        curves.append((ic_names[0], "COVID gDNA (55)", PALETTE["coral"], "--"))
    for cname, label_c, col, ls in curves:
        sub = inv_u[inv_u["cohort"] == cname].set_index("rank_bin").reindex(raw_keys)
        ax.plot(xs, sub["responder_pct"], marker="o", markersize=4.4 * 7.0 / 8.0, lw=1.9, ls=ls, color=col, label=label_c)
    ax.set_xticks(xs)
    ax.set_xticklabels(rank_labels, rotation=28, ha="right", fontsize=fs(7.8))
    ax.tick_params(axis="y", labelsize=fs(8.0))
    ax.set_ylim(-1.5, 52.0)
    ax.set_xlabel("Snapshot abundance rank bin", fontsize=fs(8.8))
    ax.set_ylabel("Labeled responder density (%)", fontsize=fs(8.8))
    ax.legend(**legend_position, fontsize=fs(7.6), labelspacing=0.14)
    ax.grid(alpha=0.18)
    ax.text(-0.22, 1.25, "D.", transform=ax.transAxes, fontsize=fs(11.0), fontweight="bold", va="bottom", ha="left")

    stem = FIG_DIR / "fig1_lifespan_bystander_ceiling"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        for extension in (".pdf", ".svg", ".png"):
            fig.savefig(stem.with_suffix(extension), dpi=300, facecolor="white")
    plt.close(fig)


def make_fig2() -> None:
    g0 = pd.read_csv(GATE0_DIR / "gate0_benchmark_metrics.csv")
    ab_pog = pd.read_csv(P1_DIR / "pogorelyy_alice_and_ablation_comparison.csv")
    s1_orth = pd.read_csv(P1_DIR / "pogorelyy_s1_tetramer_facs_validation.csv")

    fig = plt.figure(figsize=(7.0, 5.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.0, 1.12], hspace=0.45, wspace=0.46)

    # Panel A: Bidirectional Cross-Assay Zero-Shot & Out-of-Sample Yield@25 (full top row)
    ax = fig.add_subplot(gs[0, :])
    benches = [
        ("Pogorelyy_YF_Young_RNA(N=6)", "Young YF RNA\n(n = 6)"),
        ("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "Adult YF gDNA\n(n = 9)"),
        ("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "Adult YF FACS\n0-day-0 (n = 9)"),
        ("Minervina_COVID19_Adult_RNA_External(N=2)", "Adult COVID RNA\n(n = 2)"),
    ]
    x = np.arange(len(benches))
    w = 0.15
    series = [
        ("Abundance rank", ["Abundance_Rank"], PALETTE["slate"]),
        ("Ref. stratum", ["M1_Ref_Stratum_Only"], PALETTE["sky"]),
        ("Fixed-weight rule", ["CeilingDeconv_Prior(0-param)"], PALETTE["gold"]),
        ("Cross-assay zero-shot", ["CeilingDeconv_ZeroShot_FromDeWitt", "CeilingDeconv_ZeroShot_FromPogorelyy"], PALETTE["coral"]),
        ("DecrowdTCR (OOS)", ["CeilingDeconv_MultiRegime_OutOfSample", "CeilingDeconv_ZeroShot_JointFrozen"], PALETTE["navy"]),
    ]
    for i, (lbl, mnames, col) in enumerate(series):
        vals, errs = [], []
        for bkey, _ in benches:
            sub = g0[(g0["benchmark"] == bkey) & (g0["method"].isin(mnames))].groupby("donor")["yield@25"].mean() * 100.0
            vals.append(float(sub.mean()))
            errs.append(sem_val(sub))
        ax.bar(
            x + (i - 2) * w, vals, width=w, yerr=errs,
            capsize=2.0, error_kw={"lw": 0.8, "alpha": 0.75},
            color=col, label=lbl,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in benches], fontsize=8.2)
    ax.set_ylim(0, 76.0)
    ax.set_ylabel("Labeled-hit yield at top 25 (%)")
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8.0, columnspacing=0.9)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "A", x=-0.08, y=1.05)

    # Panel B: Head-to-head vs OLGA-Exact ALICE & Ablations on Pogorelyy (N=6)
    ax = fig.add_subplot(gs[1, 0])
    order_b = [
        ("Abundance_Rank", "Abundance rank", PALETTE["slate"]),
        ("M1_Ref_Stratum_Only", "Ref. stratum", PALETTE["sky"]),
        ("ALICE_Basic(OLGA_exact)", "ALICE basic", PALETTE["purple"]),
        ("ALICE_Abundance(OLGA_exact)", "ALICE abund.", "#8E6C8A"),
        ("M2_Pure_Wave_Only", "Pure wave", PALETTE["teal"]),
        ("NoCeiling_Ablation_OutOfSample", "No-ceiling", "#4F7CAC"),
        ("CeilingDeconv_Prior(0-param)", "Fixed-weight rule", PALETTE["gold"]),
        ("CeilingDeconv_ZeroShot_FromDeWitt", "Zero-shot (DeWitt)", PALETTE["coral"]),
        ("CeilingDeconv_YF_OutOfSample", "DecrowdTCR", PALETTE["navy"]),
    ]
    means_25, sems_25, means_50, labels_b, cols_b = [], [], [], [], []
    for key, lbl, col in order_b:
        sub = ab_pog[ab_pog["method"] == key]
        if not sub.empty:
            s25 = sub["yield@25"] * 100.0
            s50 = sub["yield@50"] * 100.0
            means_25.append(float(s25.mean()))
            sems_25.append(sem_val(s25))
            means_50.append(float(s50.mean()))
            labels_b.append(lbl)
            cols_b.append(col)
    yb = np.arange(len(labels_b))
    ax.barh(yb + 0.17, means_25, xerr=sems_25, capsize=1.8, error_kw={"lw": 0.75, "alpha": 0.75}, height=0.33, color=cols_b, label="Top 25")
    ax.barh(yb - 0.17, means_50, height=0.33, color=cols_b, alpha=0.50, hatch="//", label="Top 50")
    ax.set_yticks(yb)
    ax.set_yticklabels(labels_b, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 70.0)
    ax.set_xlabel("Labeled-hit yield (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax.grid(axis="x", alpha=0.18)
    panel_label(ax, "B", x=-0.42, y=1.04)

    # Panel C: S1 sorted-cell endpoints (denominator-decoupled rep2 vs archived, fixed-weight vs learned)
    ax = fig.add_subplot(gs[1, 1])
    s1_sens = pd.read_csv(AUDIT_DIR / "s1_endpoint_denominator_sensitivity.csv")
    m_s1 = [
        ("A_abundance", "Abundance rank", PALETTE["slate"]),
        ("alice_abundance", "ALICE abund.", PALETTE["purple"]),
        ("fw_D", "Fixed-weight rule", PALETTE["gold"]),
        ("L_D", "DecrowdTCR (learned)", PALETTE["navy"]),
    ]
    endpoints = [
        ("dext2y_vs_D15rep2", "hits@25", 25, "NS4b 2 yr\n(rep2, 25)"),
        ("dext2y_archived_vs_scoredD15", "hits@25", 25, "NS4b 2 yr\n(orig., 25)"),
        ("facsD15_vs_D15rep2", "hits@25", 25, "D15 FACS\n(rep2, 25)"),
        ("facsD15_vs_D15rep2", "hits@50", 50, "D15 FACS\n(rep2, 50)"),
    ]
    xc = np.arange(len(endpoints))
    wc = 0.19
    for idx, (mkey, mlbl, col) in enumerate(m_s1):
        vals, hits_txt = [], []
        for lkey, hcol, budget, _ in endpoints:
            row = s1_sens[(s1_sens["label"] == lkey) & (s1_sens["method"] == mkey)].iloc[0]
            h = int(row[hcol])
            vals.append(h / budget * 100.0)
            hits_txt.append(str(h))
        xpos = xc + (idx - 1.5) * wc
        ax.bar(xpos, vals, width=wc, color=col, label=mlbl)
        for xp, yv, ht in zip(xpos, vals, hits_txt):
            ax.text(xp, yv + 0.9, ht, ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([e[3] for e in endpoints], fontsize=7.4)
    ax.set_ylim(0, 64.0)
    ax.set_ylabel("Sorted-cell labeled-hit yield (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.3)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "C", x=-0.20, y=1.04)

    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.09)
    save_both(fig, "fig2_bidirectional_and_orthogonal_validation")


def make_fig3() -> None:
    per_d = pd.read_csv(P1_DIR / "phase1_all_cohorts_per_donor.csv")
    lifts = pd.read_csv(P1_DIR / "donor_level_lifts_and_strata.csv")
    conf = pd.read_csv(P1_DIR / "conformal_resting_abstention_per_sample.csv")
    per_donor = pd.read_csv(AUDIT_DIR / "per_donor_integer_hits.csv")

    fig = plt.figure(figsize=(7.0, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 1.0, 1.0], hspace=0.62, wspace=0.34)

    # Panel A: Multi-Cohort Yield@25 across all 7 cohorts (full top row)
    ax = fig.add_subplot(gs[0, :])
    cohort_order = [
        ("pogorelyy_yf", "Pogorelyy\nYF (6)"),
        ("dewitt_yf", "DeWitt\nYF (9)"),
        ("minervina_covid", "Minervina\nCOVID (2)"),
        ("immunecode_isb", "ISB\nCOVID (27)"),
        ("immunecode_nih", "NIH\nCOVID (12)"),
        ("immunecode_dls", "DLS\nCOVID (18)"),
        ("immunecode_huniv", "HUniv\nCOVID (5)"),
    ]
    present = [(c, lbl) for c, lbl in cohort_order if c in set(per_d["cohort"])]
    xa = np.arange(len(present))
    wa = 0.19
    for idx, (mkey, mlbl, col) in enumerate([
        ("Abundance_Rank", "Abundance rank", PALETTE["slate"]),
        ("NoCeiling_Ablation", "No-ceiling ablation", PALETTE["sky"]),
        ("CeilingDeconv_Prior(0-param)", "Fixed-weight rule", PALETTE["gold"]),
        ("CeilingDeconv_Main", "DecrowdTCR (learned)", PALETTE["navy"]),
    ]):
        vals, errs = [], []
        for c, _ in present:
            s = per_d[(per_d["cohort"] == c) & (per_d["method"] == mkey)]["yield@25"] * 100.0
            vals.append(float(s.mean()))
            errs.append(sem_val(s))
        ax.bar(
            xa + (idx - 1.5) * wa, vals, width=wa, yerr=errs,
            capsize=1.8, error_kw={"lw": 0.75, "alpha": 0.75},
            color=col, label=mlbl,
        )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=7.5)
    ax.set_ylim(0, 67.0)
    ax.set_ylabel("Labeled-hit yield@25 (%)")
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.2)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "A", x=-0.08, y=1.05)

    # Panels B-C: nested A -> B -> C -> C+const -> D ladder (learned vs fixed-weight), exact hit totals
    ax = fig.add_subplot(gs[1, 0])
    ladder_panel(ax, per_donor, "ext64", 25, "ext. COVID-19", show_legend=True)
    panel_label(ax, "B", x=-0.18, y=1.05)
    ax = fig.add_subplot(gs[1, 1])
    ladder_panel(ax, per_donor, "yf15", 25, "yellow fever", show_legend=False)
    panel_label(ax, "C", x=-0.18, y=1.05)

    # Panel D: Performance by Endogenous Bystander Ceiling Omega(R) Tertile
    ax = fig.add_subplot(gs[2, 0])
    lifts["omega_tertile"] = pd.qcut(
        lifts["omega_ceiling"], q=3,
        labels=["T1: low\n(n = 27)", "T2: mid\n(n = 26)", "T3: high\n(n = 26)"],
    )
    cols_b = ["abund_y25", "noceil_y25", "prior_y25", "frozen_y25"]
    grp_m = lifts.groupby("omega_tertile", observed=False)[cols_b].mean()
    grp_se = lifts.groupby("omega_tertile", observed=False)[cols_b].agg(sem_val)
    xb = np.arange(len(grp_m))
    wb = 0.19
    for i, (col_name, lbl, col) in enumerate([
        ("abund_y25", "Abundance rank", PALETTE["slate"]),
        ("noceil_y25", "No-ceiling", PALETTE["sky"]),
        ("prior_y25", "Fixed-weight rule", PALETTE["gold"]),
        ("frozen_y25", "DecrowdTCR", PALETTE["crimson"]),
    ]):
        ax.bar(
            xb + (i - 1.5) * wb, grp_m[col_name].values, width=wb,
            yerr=grp_se[col_name].values, capsize=2.0, error_kw={"lw": 0.8, "alpha": 0.75},
            color=col, label=lbl,
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(grp_m.index.tolist(), fontsize=7.4)
    ax.set_ylim(0, 32.0)
    ax.set_ylabel("Labeled-hit yield@25 (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "D", x=-0.18, y=1.05)

    # Panel E: Donor-Disjoint Assay-Matched Conformal Resting-Blood Abstention
    ax = fig.add_subplot(gs[2, 1])
    cats = [
        ("gDNA_ImmunoSEQ", "Resting_Unstimulated", "gDNA\nresting\n(day 0)"),
        ("gDNA_ImmunoSEQ", "Active_Acute_Peak", "gDNA\nactive\n(day 14)"),
        ("UMI_RNA_MIGEC", "Resting_Unstimulated", "UMI-RNA\nresting\n(pre-exp.)"),
        ("UMI_RNA_MIGEC", "Active_Acute_Peak", "UMI-RNA\nactive\n(day 15)"),
    ]
    data_p = [conf[(conf["assay"] == a) & (conf["state"] == s)]["conformal_p"].values for a, s, _ in cats]
    bp = ax.boxplot(data_p, patch_artist=True, widths=0.46, showfliers=False)
    box_cols = [PALETTE["slate"], PALETTE["crimson"], PALETTE["slate"], PALETTE["coral"]]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.62)
    for idx_c, vals in enumerate(data_p, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(np.full(len(vals), idx_c) + jitter, vals, s=22, color="black", alpha=0.72, zorder=4)
    ax.axhline(0.10, color=PALETTE["crimson"], ls="--", lw=1.2, label=r"Nominal $\alpha = 0.10$")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([c[2] for c in cats], fontsize=7.2)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Reference-tail $P$ value")
    ax.legend(loc="upper right", frameon=False, fontsize=7.1)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "E", x=-0.18, y=1.05)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.07)
    save_both(fig, "fig3_multicohort_covid_and_ceiling_strata")


def make_fig4() -> None:
    ana = pd.read_csv(DEPTH_DIR / "analytical_wave_phase_transition.csv")
    emp = pd.read_csv(DEPTH_DIR / "empirical_downsampling_curve.csv")
    hpv = pd.read_csv(DEPTH_DIR / "hpv_sctcr_shallow_regime_overlay.csv")
    p3_long = pd.read_csv(THEORY_DIR / "prop3_longitudinal_day0_to_acute_omega.csv")
    t_sum = json.loads((THEORY_DIR / "theory_summary.json").read_text())

    fig = plt.figure(figsize=(7.0, 5.55))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

    # Panel A: Proposition 2 Analytical Wave Collision Horizon
    ax = fig.add_subplot(gs[0, 0])
    for f_sec, col, lbl in [
        (1e-5, PALETTE["slate"], r"$f_{\mathrm{sec}} = 10^{-5}$"),
        (3e-5, PALETTE["navy"], r"$f_{\mathrm{sec}} = 3\times 10^{-5}$"),
        (5e-5, PALETTE["teal"], r"$f_{\mathrm{sec}} = 5\times 10^{-5}$"),
        (1e-4, PALETTE["coral"], r"$f_{\mathrm{sec}} = 10^{-4}$"),
    ]:
        sub = ana[np.isclose(ana["secondary_lineage_freq"], f_sec)].sort_values("depth_N")
        ax.plot(sub["depth_N"], sub["prob_detect_wave_ge2"] * 100.0, marker="o", markersize=3.8, lw=1.8, color=col, label=lbl)
    ax.axvspan(2000, 6500, color=PALETTE["slate"], alpha=0.14)
    ax.axvline(t_sum["N_50pct_at_3e-5"], color=PALETTE["crimson"], ls="--", lw=1.2)
    ax.text(3650, 96, "Shallow\nscTCR\n(2–6.5k)", fontsize=7.6, color=PALETTE["slate"], ha="center", va="top")
    ax.text(42000, 104.5, r"$N_{50\%} = 35{,}932$", fontsize=8.4, color=PALETTE["crimson"], ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1500, 750000)
    ax.set_ylim(-5, 118)
    ax.set_xlabel(r"Sequenced molecules or cells $N$", fontsize=9.0)
    ax.set_ylabel(r"Wave detection $P(C_{\mathrm{sec}} \geq 2)$ (%)", fontsize=9.0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", fontsize=8.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "A", x=-0.20, y=1.05)

    # Panel B: Empirical Hypergeometric Downsampling + HPV+ HNSCC Single-Cell TIL Overlay
    ax = fig.add_subplot(gs[0, 1])
    for coh, col, lbl in [
        ("Pogorelyy_YF", PALETTE["teal"], "Bulk YF (n = 6)"),
        ("Minervina_COVID", PALETTE["crimson"], "Bulk COVID (n = 2)"),
    ]:
        grp = emp[emp["cohort"] == coh].groupby("depth_N")["lift_yield25_pp"]
        m_v = grp.mean().reset_index()
        s_v = grp.agg(sem_val).to_numpy()
        ax.plot(m_v["depth_N"], m_v["lift_yield25_pp"], marker="o", markersize=4.0, lw=1.9, color=col, label=lbl)
        ax.fill_between(m_v["depth_N"], m_v["lift_yield25_pp"] - s_v, m_v["lift_yield25_pp"] + s_v, color=col, alpha=0.12)

    hpv["lift_pp"] = hpv["ceiling_prior_yield25"] - hpv["abundance_yield25"]
    ax.scatter(
        hpv["total_cells_N"], hpv["lift_pp"],
        s=55, marker="D", color=PALETTE["gold"], edgecolors="black", lw=0.8, zorder=5,
        label=r"HPV$^+$ scTCR (6 biopsies, 3 pts)",
    )
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"Sequenced molecules or cells $N$", fontsize=9.0)
    ax.set_ylabel("Yield@25 gain vs. abund. (pp)", fontsize=9.0)
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "B", x=-0.20, y=1.05)

    # Panel C: Proposition 3 Polyclonal Dilution Law (centered bottom)
    ax = fig.add_axes([0.24, 0.09, 0.56, 0.35])
    for coh, col, lbl in [
        ("Pogorelyy_YF", PALETTE["teal"], r"Pogorelyy YF (day $0 \rightarrow 15$)"),
        ("DeWitt_YF", PALETTE["navy"], r"DeWitt YF (day $0 \rightarrow 14$)"),
    ]:
        sub = p3_long[p3_long["cohort"] == coh]
        ax.scatter(sub["omega_day0"], sub["delta_omega"], s=45, color=col, alpha=0.85, edgecolors="black", lw=0.6, label=lbl)
    ax.axhline(0.0, color=PALETTE["crimson"], ls="--", lw=1.2, label=r"$\Delta\Omega = 0$")
    ax.axvline(-1.42, color=PALETTE["gold"], ls=":", lw=1.4, label=r"High ceiling ($\Omega_0 > -1.42$)")
    ax.set_xlabel(r"Pre-vaccination ceiling $\Omega(R_0)$", fontsize=9.0)
    ax.set_ylabel(r"Acute shift $\Delta\Omega = \Omega_{\mathrm{acute}} - \Omega_0$", fontsize=9.0)
    ax.legend(loc="lower left", frameon=False, fontsize=8.4)
    ax.grid(alpha=0.18)
    panel_label(ax, "C", x=-0.16, y=1.05)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.09)
    save_both(fig, "fig4_depth_phase_transition_and_dilution")


def make_fig5() -> None:
    """Figure 5: Public-repository measurement hazards & canonicalization invariants."""
    seam = pd.read_csv(P1_CALLING_SEAM / "results" / "fixed_budget_yield_at50.csv").set_index("configuration")
    aud = pd.read_csv(P1_DIR / "immunecode_autologous_identity_audit.csv")

    rows = []
    with P2_REP_TSV.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["selected_primary"] not in ("True", "true", "1"):
                continue
            pc2 = float(r["pc2"]) if r["pc2"] else 0.0
            tem = float(r["templates"]) if r["templates"] else 0.0
            if pc2 <= 0 or tem < 2 or not r["age_min"]:
                continue
            age = 0.5 * (float(r["age_min"]) + float(r["age_max"]))
            rows.append({
                "cohort": r["cohort"], "arm": r["arm"], "age": age,
                "y": math.log10(pc2), "ld": math.log10(tem),
                "nip": float(r["frac_nonproductive"] or 0.0),
                "male": 1.0 if (r["sex"] or "").strip().lower() == "male" else 0.0,
            })
    t1d_df = pd.DataFrame(rows)

    fig = plt.figure(figsize=(7.0, 5.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.44, wspace=0.48)

    # Panel A: V-caller & TRBV paralog label-matching seam on Donor S2 (budget = 50)
    ax = fig.add_subplot(gs[0, 0])
    paralog_res = pd.read_csv(AUDIT_DIR / "seam_paralog_rescue_summary.csv").set_index("configuration")
    cfg_labels = [
        "MIGEC / Pub.\n(NT+V+J)",
        "Pub. / Pub.\n(NT+V+J)",
        "Pub. / Pub.\n(Omer V-sets)",
        "Pub. / Pub.\n(V-subfamily)",
        "MIGEC / MIGEC\n(NT+V+J)",
        "Pub. / MIGEC\n(NT+V+J)",
    ]
    lifts_a = [
        float(seam.loc["RA", "yield_lift_percentage_points"]),
        float(paralog_res.loc["AA_exact_nt_v_j", "yield_lift_pp"]),
        float(paralog_res.loc["AA_omer_indistinguishable", "yield_lift_pp"]),
        float(paralog_res.loc["AA_subfamily_canonical", "yield_lift_pp"]),
        float(seam.loc["RR", "yield_lift_percentage_points"]),
        float(seam.loc["AR", "yield_lift_percentage_points"]),
    ]
    cols_a = [PALETTE["slate"], PALETTE["sky"], PALETTE["purple"], PALETTE["teal"], PALETTE["gold"], PALETTE["crimson"]]
    ya = np.arange(len(cfg_labels))
    ax.barh(ya, lifts_a, height=0.52, color=cols_a, edgecolor="black", lw=0.5)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_yticks(ya)
    ax.set_yticklabels(cfg_labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-6.0, 28.0)
    ax.set_xlabel("Yield@50 lift vs. abund. (pp)")
    ax.grid(axis="x", alpha=0.18)
    panel_label(ax, "A", x=-0.42, y=1.05)

    # Panel B: ImmuneCODE Autologous Top-500 Nucleotide Jaccard Audit (N=76 candidate pairs)
    ax = fig.add_subplot(gs[0, 1])
    coh_map = [
        ("immunecode_isb", "ISB\n(28/28)"),
        ("immunecode_nih", "NIH\n(13/24)"),
        ("immunecode_dls", "DLS\n(18/19)"),
        ("immunecode_huniv", "HUniv\n(5/5)"),
    ]
    rng = np.random.default_rng(2026)
    for idx_b, (ckey, clbl) in enumerate(coh_map):
        sub = aud[aud["cohort"] == ckey]
        ok = sub[sub["is_verified_autologous"]]
        bad = sub[~sub["is_verified_autologous"]]
        if len(ok) > 0:
            j_ok = rng.uniform(-0.14, 0.14, size=len(ok))
            ax.scatter(
                np.full(len(ok), idx_b) + j_ok, ok["top500_nt_jaccard"],
                s=24, color=PALETTE["teal"], alpha=0.80, edgecolors="none",
                label="Verified autologous" if idx_b == 0 else None,
            )
        if len(bad) > 0:
            j_bad = np.linspace(-0.16, 0.16, len(bad)) if len(bad) > 1 else [0.0]
            ax.scatter(
                np.full(len(bad), idx_b) + j_bad, bad["top500_nt_jaccard"],
                s=38, marker="X", color=PALETTE["crimson"], alpha=0.92,
                label="ID collision (0.00)" if idx_b == 1 else None,
            )
    ax.axhline(0.02, color=PALETTE["navy"], ls="--", lw=1.1, label="Threshold (0.02)")
    ax.set_xticks(range(len(coh_map)))
    ax.set_xticklabels([c[1] for c in coh_map], fontsize=8.0)
    ax.set_ylim(-0.04, 0.88)
    ax.set_ylabel("Top-500 nucleotide Jaccard")
    ax.legend(loc="upper right", frameon=False, fontsize=7.8)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "B", x=-0.20, y=1.05)

    # Panel C: Lifespan Age Confounding of Case-Control Concentration in T1D Cohorts (full bottom row)
    ax = fig.add_subplot(gs[1, :])
    specs = ["Age-unadjusted", "Linear age", "Quadratic age", "Overlap-restricted age"]
    xs_c = np.arange(len(specs))
    wc = 0.30
    for idx_c, (coh, clbl, col) in enumerate([
        ("rawat_c1", "Rawat T1D vs. control (n = 488)", PALETTE["sky"]),
        ("karakus", "Karakus new-onset vs. control (n = 447)", PALETTE["navy"]),
    ]):
        sub = t1d_df[(t1d_df["cohort"] == coh) & (t1d_df["arm"].isin(["case_t1d", "control_unrelated"]))].copy()
        sub["case"] = (sub["arm"] == "case_t1d").astype(float)
        a_case = sub.loc[sub["case"] == 1.0, "age"]
        a_ctrl = sub.loc[sub["case"] == 0.0, "age"]
        lo_a = max(np.percentile(a_case, 5), np.percentile(a_ctrl, 5))
        hi_a = min(np.percentile(a_case, 95), np.percentile(a_ctrl, 95))
        rsub = sub[(sub["age"] >= lo_a) & (sub["age"] <= hi_a)]

        mats = [
            (np.column_stack([np.ones(len(sub)), sub["case"], sub["ld"], sub["nip"], sub["male"]]), sub["y"].to_numpy()),
            (np.column_stack([np.ones(len(sub)), sub["case"], sub["ld"], sub["nip"], sub["male"], sub["age"]]), sub["y"].to_numpy()),
            (np.column_stack([np.ones(len(sub)), sub["case"], sub["ld"], sub["nip"], sub["male"], sub["age"], sub["age"] ** 2]), sub["y"].to_numpy()),
            (np.column_stack([np.ones(len(rsub)), rsub["case"], rsub["ld"], rsub["nip"], rsub["male"], rsub["age"]]), rsub["y"].to_numpy()),
        ]
        betas, ses = [], []
        for Xm, ym in mats:
            b, se = ols_hc3(Xm, ym)
            betas.append(float(b[1]))
            ses.append(1.96 * float(se[1]))
        ax.bar(
            xs_c + (idx_c - 0.5) * wc, betas, width=wc, yerr=ses,
            capsize=2.2, error_kw={"lw": 0.85, "alpha": 0.8},
            color=col, label=clbl,
        )
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_ylim(-0.74, 0.22)
    ax.set_xticks(xs_c)
    ax.set_xticklabels(specs, fontsize=8.4)
    ax.set_ylabel(r"Case-control $\Delta \log_{10} p_{C2}$ (95% CI)", fontsize=9.2)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "C", x=-0.10, y=1.05)

    fig.subplots_adjust(left=0.15, right=0.98, top=0.94, bottom=0.09)
    save_both(fig, "fig5_public_repository_measurement_hazards")


def make_figS_cmv() -> None:
    """Supplementary figure: Omega(R) against measured CMV serostatus in Emerson 2017 (n = 125)."""
    donors = pd.read_csv(AUDIT_DIR / "cmv_construct_per_donor.csv")
    regs = pd.read_csv(AUDIT_DIR / "cmv_construct_regressions.csv")
    donors = donors[donors["cmv_pos"].notna()].copy()

    fig = plt.figure(figsize=(7.0, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.85], wspace=0.62)

    # Panel A: Omega vs age by serostatus, with within-group least-squares lines
    ax = fig.add_subplot(gs[0, 0])
    for status, color, name in ((1.0, PALETTE["crimson"], "CMV⁺"), (0.0, PALETTE["slate"], "CMV⁻")):
        sub = donors[donors["cmv_pos"] == status]
        ax.scatter(sub["age"], sub["omega_subfamily"], s=16, color=color, alpha=0.75,
                   edgecolors="none", label=f"{name} (n = {len(sub)})")
        slope, intercept = np.polyfit(sub["age"], sub["omega_subfamily"], 1)
        grid = np.linspace(sub["age"].min(), sub["age"].max(), 50)
        ax.plot(grid, intercept + slope * grid, color=color, lw=1.6)
    ax.set_xlabel("Age (years)", fontsize=8.0)
    ax.set_ylabel(r"$\Omega(R)$", fontsize=8.0)
    ax.tick_params(labelsize=7.4)
    ax.legend(loc="upper left", frameon=False, fontsize=7.2, handletextpad=0.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "A", x=-0.30, y=1.04)

    # Panel B: adjusted CMV effect across clone units and specifications (HC3 95% CI)
    ax = fig.add_subplot(gs[0, 1])
    rows = [
        ("subfamily", "main", "all", "V subfamily"),
        ("omer_nt_v_j", "main", "all", "Omer V-sets"),
        ("exact_nt_v_j", "main", "all", "Exact nt + V + J"),
        ("aa_only", "main", "all", "CDR3 amino acid"),
        ("subfamily", "age_quadratic", "all", "Quadratic age"),
        ("subfamily", "main", "age_20_70", "Age 20–70 y"),
    ]
    for yi, (unit, spec, subset, lbl) in enumerate(rows):
        r = regs[(regs["term"] == "cmv_pos") & (regs["unit"] == unit) & (regs["spec"] == spec) & (regs["subset"] == subset)].iloc[0]
        ax.errorbar(r["beta"], yi, xerr=[[r["beta"] - r["ci95_lo"]], [r["ci95_hi"] - r["beta"]]],
                    fmt="o", color=PALETTE["crimson"], ecolor=PALETTE["crimson"], ms=4.5, capsize=2.0, lw=1.1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[3] for r in rows], fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlim(-0.05, 0.75)
    ax.set_xlabel(r"CMV⁺ effect on $\Omega(R)$", fontsize=8.0)
    ax.tick_params(axis="x", labelsize=7.4)
    ax.grid(axis="x", alpha=0.18)
    panel_label(ax, "B", x=-0.75, y=1.04)

    # Panel C: age slope without and with CMV adjustment (per decade)
    ax = fig.add_subplot(gs[0, 2])
    pairs = [("age_only", "Age only", PALETTE["slate"]), ("main", "Age + CMV", PALETTE["navy"])]
    for xi, (spec, lbl, color) in enumerate(pairs):
        r = regs[(regs["term"] == "age") & (regs["unit"] == "subfamily") & (regs["spec"] == spec) & (regs["subset"] == "all")].iloc[0]
        b, lo, hi = 10 * r["beta"], 10 * r["ci95_lo"], 10 * r["ci95_hi"]
        ax.bar(xi, b, width=0.6, color=color)
        ax.errorbar(xi, b, yerr=[[b - lo], [hi - b]], fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([p[1] for p in pairs], fontsize=7.2)
    ax.set_ylabel(r"Age slope ($\Omega$ per decade)", fontsize=8.0)
    ax.tick_params(axis="y", labelsize=7.4)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "C", x=-0.55, y=1.04)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.17)
    save_both(fig, "figS1_cmv_construct_validity")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    if (AUDIT_DIR / "cmv_construct_per_donor.csv").exists():
        make_figS_cmv()
    print(f"All 5 publication figures (PNG + PDF) saved cleanly to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
