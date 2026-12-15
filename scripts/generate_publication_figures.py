#!/usr/bin/env python3
"""Render the main and supplementary figures from the deposited results."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
DEPOSIT = PAPER_ROOT / "code-deposit" if (PAPER_ROOT/"code-deposit").is_dir() else PAPER_ROOT
TABLES = Path(os.environ.get("RESULTS_DIR", DEPOSIT/"results"))
GATE0_DIR = (TABLES if (TABLES / "gate0").is_dir() else DEPOSIT / "results") / "gate0"
P1_DIR = (TABLES if (TABLES / "phase1_full").is_dir() else DEPOSIT / "results") / "phase1_full"
DEPTH_DIR = (TABLES if (TABLES / "phase2_depth_transition").is_dir() else DEPOSIT / "results") / "phase2_depth_transition"
THEORY_DIR = (TABLES if (TABLES / "theory_verification").is_dir() else DEPOSIT / "results") / "theory_verification"
AUDIT_DIR = (TABLES if (TABLES / "audit_r1").is_dir() else DEPOSIT / "results") / "audit_r1"
PROP1_DIR = TABLES / "prop1_bayes"
FIG_DIR = Path(os.environ.get("FIG_DIR", (PAPER_ROOT/"manuscript" if (PAPER_ROOT/"manuscript").exists() else DEPOSIT) / "figures"))
P2_REP_TSV = DEPOSIT / "results" / "t1d_per_repertoire.tsv"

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


def save_both(fig: plt.Figure, stem: str, *, tight: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight" if tight else None, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight" if tight else None, facecolor="white")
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


# All five main figures are authored at their final placed width.
MAIN_STYLE = {
    "font.size": 7.5, "axes.labelsize": 8.5, "axes.labelpad": 3,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.linewidth": .65, "axes.axisbelow": True,
    "grid.color": "#E2E7E9", "grid.linewidth": .55,
    "legend.fontsize": 7.3, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.handletextpad": .45,
    "legend.columnspacing": .9, "legend.labelspacing": .3,
    "savefig.bbox": None,
}
SLATE, SKY, NAVY, TEAL, CORAL, CRIMSON, GOLD, PURPLE = (
    PALETTE[k] for k in ("slate", "sky", "navy", "teal", "coral", "crimson", "gold", "purple")
)
LADDER = [
    ("A: Abundance", "A_abund", SLATE),
    (r"$\mathrm{A}^{+}$: Ref. std.", "A_refstd", SKY),
    (r"$\mathrm{A}_{\mathrm{const}}$: Fixed tail", "A_const", "#9299AD"),
    ("B: Donor tail", "B_donor", "#4F7CAC"),
    ("C: Const. α + marks", "C_const", TEAL),
    ("D: DecrowdTCR", "D_prop1", NAVY),
]


def donors_in_set(per_donor: pd.DataFrame, set_key: str) -> pd.DataFrame:
    """Rows whose `sets` field (any of ; , | or whitespace separated) contains `set_key`."""
    tokens = per_donor["sets"].fillna("").astype(str).str.split(r"[;,|\s]+", regex=True)
    return per_donor[tokens.apply(lambda ts: set_key in ts)].copy()


def cluster_boot_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 4000,
                    seed: int = 20261203) -> tuple[float, float]:
    """Percentile 95% CI of the donor-mean, resampling whole clusters (families / patients)."""
    rng = np.random.default_rng(seed)
    labels, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(labels))
    counts = np.bincount(inv, minlength=len(labels)).astype(float)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def snapshot_schematic(banner: plt.Axes) -> None:
    from matplotlib import patches
    from matplotlib.path import Path as VectorPath
    from matplotlib.transforms import Affine2D

    banner.set(xlim=(-2, 1008), ylim=(0, 265), aspect="equal", anchor="C")
    banner.set_axis_off()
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
        banner.text(x, y, value, fontsize=max(7.12, size * .90), color=color, weight=weight,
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
    label(0, 247, "A.", 10.5 / .90, "black", "bold")
    label(32, 247, "Single blood snapshot", 9.0, weight="bold")
    label(4, 226, "Post-exposure TCRβ (TRB) · No day-0", 7.3, muted)
    for divider in (279, 696):
        stroke([(divider, 14), (divider, 232)], rule, .65)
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
    label(31, 57, "Older adult", 7.1, ha="center")
    label(31, 43, "CMV⁺", 7.1, ochre, ha="center")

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
    label(100, 57, "Blood", 7.1, ha="center")
    # Two color-coded bent arrows indicate magnification of the populations in this tube.
    stroke([(110.5, 126), (121, 126)], ochre, .95)
    banner.add_patch(patches.FancyArrowPatch(
        (120.5, 126), (141, 146), arrowstyle="-|>", mutation_scale=6.0,
        color=ochre, lw=.95, shrinkA=0, shrinkB=0,
    ))
    stroke([(110.5, 105), (121, 105)], teal, .95)
    banner.add_patch(patches.FancyArrowPatch(
        (120.5, 105), (140, 81), arrowstyle="-|>", mutation_scale=6.0,
        color=teal, lw=.95, shrinkA=0, shrinkB=0,
    ))
    label(192, 199, "Chronic bystanders", 7.2, weight="bold", ha="center")
    ellipse(148, 183, 5.8, 5.8, "#D4A24E", ochre, .75)
    label(154, 183, "CMV", 7.1, ochre, "bold")
    ellipse(200, 183, 5.8, 5.8, "#8C9FAE", slate, .75)
    label(206, 183, "EBV", 7.1, slate, "bold")
    t_cell(160, 149, 12.2, "amber", -20)
    t_cell(199, 149, 11.2, "memory", 18)
    t_cell(162, 76, 10.0, "acute", -14, dividing=True)
    t_cell(196, 73, 7.6, "acute", 28)
    stroke([(198, 83), (202, 92)], teal, .55)
    label(205, 98, "CD38⁺ HLA-DR⁺", 7.1, teal, ha="center")
    label(186, 40, "Acute responder wave", 7.2, color=teal, weight="bold", ha="center")
    label(186, 24, "YF-17D / SARS-CoV-2", 7.1, muted, ha="center")

    # Conceptual skyline. Heights decrease with rank. Teal marks membership in
    # the interior responder wave, not an increase in sorted clone frequency.
    label(292, 247, "Clonal rank–abundance schematic", 9.0, weight="bold")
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
    label(437, 207, "Dominant-clone concentration", 7.4, crimson, "bold")
    label(437, 192, "Ω(R) · Top-1,000 core", 7.1, muted)

    tail_ranks = np.geomspace(1, 25, 80)
    banner.plot([rank_x(r) for r in tail_ranks], [bar_top(r)+7 for r in tail_ranks],
                ls=(0, (2.3, 1.8)), color=ink, lw=.95)
    stroke([(320, 172), (340, 172)], ink, .95, ls=(0, (2.3, 1.8)))
    label(347, 172, r"Upper-tail decay $\hat{\alpha}_R$", 9.9, ink)

    # Herpesvirus memory glyphs (gold CMV + slate EBV) beside the solitary apex.
    vx = 319
    for vy, fill_c, core_c, edge_c in (
        (211, "#F6E7C8", "#DCB877", ochre),
        (194, "#DCE3E8", "#94A3B8", slate),
    ):
        for theta in np.linspace(0, 2*np.pi, 10, endpoint=False):
            dx, dy = np.cos(theta), np.sin(theta)
            stroke([(vx+4.2*dx, vy+4.2*dy), (vx+5.8*dx, vy+5.8*dy)], edge_c, .7)
        ellipse(vx, vy, 9.2, 9.2, fill_c, edge_c, .75)
        banner.add_patch(patches.RegularPolygon((vx, vy), 6, radius=2.7, orientation=.20,
                                                facecolor=core_c, edgecolor=edge_c, lw=.55))
    label(332, 211, "Chronic", 7.2, slate, "bold")
    label(332, 194, "mega-clones", 7.2, slate, "bold")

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
    label(516, 140, "Convergent wave", 7.8, teal, "bold", ha="center")
    label(544, 116, r"$W_{\mathrm{excess}}$", 9.9, muted)
    label(540, 92, "Syn. / 1-aa", 7.1, muted)
    stroke([(nodes[-1][0]+4, 103), (536, 103)], "#7BB7AD", .65)

    for rank, value in ((1, "1"), (10, "10"), (25, "25"), (250, "250"), (1000, "1,000")):
        px = rank_x(rank)
        stroke([(px, floor), (px, floor-3)], muted, .65)
        label(px, 46, value, 7.1, muted, ha="center")
    label(346, 26, "Clone rank", 7.4, ha="center")
    stroke([(start, 36), (start, 31), (end, 31), (end, 36)], teal, .85)
    label((start+end)/2, 16, "Interior window x*(α)", 7.4, teal, "bold", ha="center")
    # The axis break separates the retained core from illustrative excluded clones.
    for sx in (613, 617):
        stroke([(sx-1, floor-2), (sx+1, floor+2)], muted, .7)
    stroke([(625, floor-2), (625, 98)], "#85969F", .8, ls=(0, (1.3, 2.5)))
    for sx in range(633, 677, 4):
        stroke([(sx, floor), (sx, floor+3.5)], "#B9C6CB", 1.5)
    label(654, 121, "Singletons", 7.1, muted, ha="center")
    label(654, 105, "Strip c = 1", 7.3, muted, ha="center")
    label(638, 26, "Retain c ≥ 2", 7.4, muted, ha="center")

    # Same snapshot, two rankings. Match the cell identities and colors to the sample.
    label(712, 247, "Single-snapshot top picks", 9.0, weight="bold")
    label(716, 210, "Raw abundance rank", 7.9, weight="bold")
    label(716, 108, "DecrowdTCR", 7.9, ink, "bold")
    label(835, 108, "Upper-tail conditioned", 7.3, muted)
    stroke([(714, 126), (994, 126)], rule, .65)

    def rank_icon(x, y, conditioned=False):
        heights = (22, 15, 10, 7, 5, 3.4)
        for i, height in enumerate(heights):
            color = ("#C6D2D6" if i < 2 else teal) if conditioned else (ochre if i == 1 else slate)
            banner.add_patch(patches.Rectangle((x+5*i, y), 3.3, height, fc=color, ec="none"))
        stroke([(x-2, y), (x+30, y)], muted, .7)
        if conditioned:
            shape((x-1, y+5), [(x+6, y+12, x+11, y+24, x+16, y+23),
                  (x+22, y+22, x+26, y+13, x+30, y+7)], "none", ink, 1.45, closed=False)
            stroke([(x-2, y+19), (x+7, y+19)], crimson, .95, ls=(0, (2, 1.4)))

    rank_icon(726, 165)
    rank_icon(726, 61, conditioned=True)
    label(701, 38, r"$\hat{\alpha}_R, W_{\mathrm{excess}}$", 9.9, muted)
    for cy in (176, 72):
        arrow((765, cy), (789, cy), computational=True)
    picks_x = (812, 854, 896, 938)
    for px, kind, angle in zip(picks_x, ("memory", "amber", "memory", "amber"), (18, -26, 65, 15)):
        t_cell(px, 176, 10.0, kind, angle)
    for px, angle in zip(picks_x, (-14, 28, 56, -40)):
        t_cell(px, 72, 10.0, "acute", angle)
    for cy, accent, msg in ((144, crimson, "Memory clones dominate apex"),
                            (38, teal, "Isolates acute responders")):
        icon_x = 780 if accent == crimson else 817
        ellipse(icon_x, cy, 10, 10, "#FAECEB" if accent == crimson else "#DFF2ED")
        if accent == crimson:
            stroke([(778, cy-2), (782, cy+2)], accent, 1.1)
            stroke([(778, cy+2), (782, cy-2)], accent, 1.1)
        else:
            stroke([(icon_x-2.7, cy), (icon_x-.7, cy-2), (icon_x+2.7, cy+2)], accent, 1.2)
        label(icon_x+11, cy, msg, 7.2, accent)


@plt.rc_context(MAIN_STYLE)
def make_fig1() -> None:
    atlas = pd.read_csv(P1_DIR / "lifespan_bystander_atlas.csv")
    brackets = pd.read_csv(P1_DIR / "lifespan_age_brackets.csv")
    life = json.loads((AUDIT_DIR / "units_and_theory_addendum.json").read_text())["lifespan"]
    donors = pd.read_csv(AUDIT_DIR / "cmv_construct_per_donor.csv").dropna(subset=["cmv_pos"])
    regressions = pd.read_csv(AUDIT_DIR / "cmv_construct_regressions.csv")
    cmv = regressions.query("term == 'cmv_pos' and unit == 'subfamily' and spec == 'main' and subset == 'all'").iloc[0]
    inv_u = pd.concat([pd.read_csv(GATE0_DIR / "dual_track_inverted_u_law.csv"),
                       pd.read_csv(P1_DIR / "immunecode_expanding_inverted_u.csv")])
    peaks = pd.read_csv(THEORY_DIR / "prop1_pareto_lognormal_verification.csv")

    fig = plt.figure(figsize=(7.0, 7.10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.18, 1, 1], left=.088, right=.984,
                          bottom=.115, top=.996, hspace=.48)
    banner = fig.add_subplot(gs[0])
    pos = banner.get_position()
    banner.set_position([.011, pos.y0-.025, .981, pos.height+.032])
    snapshot_schematic(banner)
    mid = gs[1].subgridspec(1, 2, width_ratios=[1.42, 1], wspace=.24)
    bottom = gs[2].subgridspec(1, 2, width_ratios=[1, 1.38], wspace=.33)

    ax = fig.add_subplot(mid[0])
    for key, name, color in [("rawat_c1", "Rawat", SKY), ("karakus", "Karakus", "#2E8B57"),
                             ("mitchell", "Mitchell", PURPLE), ("emerson_2017", "Emerson", CORAL)]:
        sub = atlas[atlas.cohort == key]
        ax.scatter(sub.age, sub.omega_ceiling, s=11, alpha=.55, color=color,
                   edgecolors="none", label=f"{name} ({len(sub)})")
    bins = pd.cut(atlas.age, [0, 10, 20, 30, 45, 60, 100], labels=brackets.age)
    quartiles = atlas.groupby(bins, observed=False).omega_ceiling.quantile([.25, .75]).unstack()
    mids = [5, 15, 25, 37, 52, 67]
    ax.fill_between(mids, quartiles[.25].to_numpy(), quartiles[.75].to_numpy(), color=NAVY, alpha=.13)
    ax.plot(mids, brackets.median_omega, "-o", color=NAVY, lw=1.7, ms=3.8)
    ax.set(xlabel="Chronological age (years)", ylabel=r"Dominant-clone concentration $\Omega(R)$",
           xlim=(-2, 78), ylim=(-3.05, -.05), yticks=[-3, -2.5, -2, -1.5, -1, -.5])
    ax.legend(loc="upper left", ncol=2, handlelength=.65, borderpad=.05, borderaxespad=.12, labelspacing=.08)
    ax.text(.985, .045, f"$r = {life['spearman_unique_donor_rho']:.3f}$\n({life['n_unique_donors']} donors)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3)
    ax.grid(axis="y")
    panel_label(ax, "B", x=.005, y=1.065)

    cmv_ax = fig.add_subplot(mid[1], sharey=ax)
    rng = np.random.default_rng(2026)
    group_labels = []
    for i, (group, color) in enumerate([("CMV⁻", SLATE), ("CMV⁺", CRIMSON)]):
        omega = donors.loc[donors.cmv_pos == i, "omega_subfamily"]
        group_labels.append(f"{group}\n(n = {len(omega)})")
        cmv_ax.scatter(i + rng.uniform(-.19, .19, len(omega)), omega, color=color,
                       alpha=.65, s=11, edgecolors="none")
        lo, median, hi = omega.quantile([.25, .5, .75])
        cmv_ax.vlines(i, lo, hi, color="#202529", lw=2, zorder=3)
        cmv_ax.hlines(median, i-.17, i+.17, color="#202529", lw=2.6, zorder=4)
    cmv_ax.set(xticks=[0, 1], xticklabels=group_labels, xlim=(-.45, 1.45))
    cmv_ax.plot([0, 0, 1, 1], [-.41, -.34, -.34, -.41], color=SLATE, lw=.8)
    mantissa, exponent = f"{cmv.p:.1e}".split("e")
    effect = rf"${cmv.beta:+.3f}\ \log_{{10}}$ ({10**cmv.beta:.2f}×)"
    p_value = rf"$P = {mantissa}\times 10^{{{int(exponent)}}}$"
    cmv_ax.text(.5, -.29, effect + "\n" + p_value, ha="center", va="bottom",
                fontsize=8.9, linespacing=1.02)
    cmv_ax.grid(axis="y")
    panel_label(cmv_ax, "C", x=.005, y=1.065)

    ax = fig.add_subplot(bottom[0])
    mu, sigma = -6.8, .85  # log-normal burst used in the Proposition 1 verification
    x = np.linspace(np.log(2e-5), np.log(5e-2), 300)
    for row, color, name in zip(peaks.itertuples(), (TEAL, SKY, GOLD, CRIMSON),
                                ("low", "mild", "adult", "heavy")):
        alpha = row.pareto_alpha
        odds = -(x-mu)**2 / (2*sigma**2) + alpha*(x-np.log(1e-5))
        ax.plot(x / np.log(10), odds - odds.max(), lw=1.6, color=color,
                label=rf"$\alpha = {alpha}$ ({name})")
        ax.vlines((mu+alpha*sigma**2) / np.log(10), -10, 0, color=color, ls=":", lw=.8)
    peak_x = peaks.x_star_log_f / np.log(10)
    ax.annotate("", xy=(peak_x.min(), -1.2), xytext=(peak_x.max(), -1.2),
                arrowprops=dict(arrowstyle="-|>", lw=.8, color=SLATE, shrinkA=0, shrinkB=0))
    ax.text(peak_x.mean(), .57, "Heavier tail", ha="center", va="bottom", color=SLATE)
    ax.set(xlim=(-5.45, -1.20), ylim=(-10, 1.75),
           ylabel="Normalized responder log-odds")
    ax.set_xlabel(r"Clone log-frequency $\log_{10} f$", fontsize=8.9)
    ax.legend(loc="upper left", borderpad=.1, handlelength=1, labelspacing=.23)
    ax.grid(axis="y")
    panel_label(ax, "D", x=.005, y=1.035)

    ax = fig.add_subplot(bottom[1])
    rank_bins = ["1-10", "11-25", "26-50", "51-100", "101-250", "251-500", "501-1000"]
    xs = np.arange(len(rank_bins))
    ax.axvspan(-.48, .48, color="#EDF0F2", zorder=0)
    ax.axvspan(1.52, 4.48, color="#E6F4F1", zorder=0)
    for key, name, color, style in [
        ("Pogorelyy_YF_Young(TrackA)", "Young YF RNA (6)", TEAL, "-"),
        ("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "Adult YF FACS (9)", NAVY, "-"),
        ("Minervina_COVID_Adult(TrackA)", "Adult COVID RNA (2)", CRIMSON, "-"),
        ("ImmuneCODE_Expanding(N=55)", "COVID gDNA (55)", CORAL, "--"),
    ]:
        sub = inv_u[inv_u.cohort == key].set_index("rank_bin").loc[rank_bins]
        ax.plot(xs, sub.responder_pct, color=color, ls=style, marker="o", ms=3.5, lw=1.4, label=name)
    ax.text(0, 41, "Apex", color=SLATE, ha="center")
    ax.text(3, 41, "Interior window", color=TEAL, ha="center")
    ax.set(xlim=(-.53, 6.3), ylim=(-2, 54), ylabel="Labeled responder density (%)",
           xlabel="Snapshot abundance rank bin", xticks=xs)
    ax.set_xticklabels([s.replace("-", "–").replace("1000", "1,000") for s in rank_bins],
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.legend(loc="upper right", ncol=2, borderpad=0, labelspacing=.15,
              columnspacing=.65, handlelength=1.25)
    ax.grid(axis="y")
    panel_label(ax, "E", x=.005, y=1.035)
    stem = "fig1_lifespan_bystander_ceiling"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(FIG_DIR / f"{stem}.svg", facecolor="white")
    save_both(fig, stem, tight=False)

@plt.rc_context(MAIN_STYLE)
def make_fig2() -> None:
    p1 = pd.read_csv(PROP1_DIR / "prop1_per_donor_hits_subfamily.csv")
    facs = pd.read_csv(PROP1_DIR / "prop1_dewitt_facs.csv")
    alice = pd.read_csv(PROP1_DIR / "prop1_alice_comparison.csv")
    sorts = pd.read_csv(PROP1_DIR / "prop1_s1_orthogonal_sorts.csv").set_index(["label", "method"])
    pog = p1[p1.cohort == "pogorelyy_yf"]
    dew = p1[p1.cohort == "dewitt_yf"]
    covid = p1[p1.cohort == "minervina_covid"]
    methods = ["A_abund@25", "C_const@25", "Xfer@25", "D_prop1@25"]
    colors = [SLATE, TEAL, CORAL, NAVY]
    names = ["Abundance rank", "Const. tail (C)", "Cross-assay zero-shot", "DecrowdTCR"]
    facs_cols = ["FACS_ab@25", "FACS_const@25", "FACS_xfer@25", "FACS_D@25"]
    tracks = [
        ("Young YF RNA", pog, methods), ("Adult YF gDNA", dew, methods),
        ("Adult YF FACS\nday-14", facs.rename(columns=dict(zip(facs_cols, methods))), methods),
        ("Adult COVID RNA", covid, [methods[0], methods[1], methods[3]]),
    ]

    fig = plt.figure(figsize=(7.0, 6.20))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1], width_ratios=[1.12, 1],
                          left=.178, right=.985, top=.95, bottom=.085, hspace=.44, wspace=.40)
    ax = fig.add_subplot(gs[0, :])
    pos = ax.get_position()
    ax.set_position([.091, pos.y0, .885, pos.height])
    rng = np.random.default_rng(2026)
    labels = []
    for i, (name, frame, keys) in enumerate(tracks):
        sep = " " if "\n" in name else "\n"
        labels.append(f"{name}{sep}(n = {len(frame)})")
        for j, key in enumerate(keys):
            color = colors[methods.index(key)]
            x = i + (j - (len(keys)-1)/2) * .195
            vals = frame[key]*4
            pair = len(frame) == 2
            ax.bar(x, vals.mean(), width=.179, color=color, alpha=.82,
                   yerr=None if pair else sem_val(vals), capsize=2.0,
                   error_kw={"lw": .85, "zorder": 3})
            # Spread identical counts within their bar without moving any yield.
            jitter = rng.uniform(-.035, .035, len(vals))
            for value in vals.unique():
                tied = np.flatnonzero(vals.to_numpy() == value)
                if len(tied) > 1:
                    jitter[tied] = np.linspace(-.069, .069, len(tied))
            # Outline the white rim so both donors have the same silhouette on bar and paper.
            rim = [patheffects.withStroke(linewidth=1.6, foreground=color)] if pair else []
            ax.scatter(x+jitter, vals, s=15, marker="o", path_effects=rim, facecolor=color if pair else "white",
                       edgecolor="white" if pair else color, lw=.9, clip_on=False, zorder=4)
            if pair and key == "D_prop1@25":
                for y, donor in zip(vals, frame.donor):
                    ax.annotate(donor.split("_")[-1], (x+.095, y), (2.5, 0),
                                textcoords="offset points", va="center", color=NAVY,
                                fontweight="bold", zorder=5)
    ax.set(xticks=range(4), xticklabels=labels, ylim=(0, 88), xlim=(-.49, 3.50),
           ylabel="Labeled-hit yield at top 25 (%)")
    ax.legend(handles=[Patch(fc=c, alpha=.82, label=n) for c, n in zip(colors, names)],
              loc="upper right", ncol=2)
    ax.grid(axis="y")
    panel_label(ax, "A", x=-.083, y=1.03)

    ax = fig.add_subplot(gs[1, 0])
    rows = [
        ("Abundance", "A_abund", None, SLATE),
        ("ALICE Basic (full)", "alice_basic", "bundled", PURPLE),
        ("ALICE Abund. (full)", "alice_abundance", "bundled", PURPLE),
        ("Donor tail (B)", "B_donor", None, "#4F7CAC"),
        ("Const. tail (C)", "C_const", None, TEAL),
        ("DecrowdTCR", "D_prop1", None, NAVY),
        ("ALICE Basic (1,500)", "alice_basic", "shared1500", PURPLE),
        ("ALICE Abund. (1,500)", "alice_abundance", "shared1500", PURPLE),
    ]
    ax.axhspan(2.5, 7.6, fc="#F2F5F8", zorder=0)
    ax.axhline(2.5, ls="--", color="#9BA6AD", lw=.7)
    for y, (_, method, eligibility, color) in enumerate(rows):
        if eligibility:
            sub = alice[(alice.eligibility == eligibility) & (alice.method == method)]
            top25, top50 = [sub.loc[sub.budget == k, "hits"] * (100/k) for k in (25, 50)]
        else:
            top25, top50 = [pog[f"{method}@{k}"] * (100/k) for k in (25, 50)]
        ax.barh(y, top25.mean(), height=.56, color=color, xerr=sem_val(top25),
                capsize=1.9, error_kw={"lw": .85})
        ax.scatter(top50.mean(), y, marker="D", s=34, fc="white", ec=color, lw=1.3, zorder=3)
    for y, text in [(1, "Full repertoire"), (5, "Shared 1,500 shortlist")]:
        ax.text(86.6, y, text, ha="right", va="center", rotation=90, color=SLATE, fontsize=7.2)
    ax.set(xlim=(0, 88), ylim=(7.65, -.68), yticks=range(8),
           yticklabels=[r[0] for r in rows], xlabel="Labeled-hit yield (%)", xticks=[0, 20, 40, 60, 80])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(fc=SLATE, label="Top 25 (± s.e.m.)"),
                       Line2D([], [], ls="none", marker="D", mfc="white", mec=SLATE, ms=5, label="Top 50")],
              loc="lower right", bbox_to_anchor=(1, 1.015), ncol=2, borderaxespad=0)
    ax.grid(axis="x")
    panel_label(ax, "B", x=-.455)

    budgets = gs[1, 1].subgridspec(1, 2, wspace=.14)
    endpoints = [("dext2y_vs_D15rep2", "2-yr dex.\n(≥5× enr.)"),
                 ("facsD15_vs_D15rep2", "Day-15 FACS\n(≥5× enr.)"),
                 ("dext2y_presence_c1", "2-yr dex.\n(≥1 mol.)"),
                 ("facsD15_presence_c3", "Day-15 FACS\n(≥3 mol.)")]
    left = fig.add_subplot(budgets[0])
    right = fig.add_subplot(budgets[1], sharey=left)
    for ax, k in [(left, 25), (right, 50)]:
        for i, (endpoint, _) in enumerate(endpoints):
            for dy, method, color in [(-.18, "A_abund", SLATE), (.18, "D_prop1", NAVY)]:
                hits = int(sorts.loc[(endpoint, method), f"hits@{k}"])
                pct = 100 * hits/k
                ax.barh(i+dy, pct, height=.29, color=color)
                ax.text(pct+3.5, i+dy, f"{hits}/{k}", va="center", fontsize=6.9)
        ax.axhline(1.5, lw=.7, ls="--", color="#9BA6AD")
        ax.set(xlim=(0, 142), ylim=(3.52, -.52), xticks=[0, 50, 100],
               yticks=range(4), xlabel=f"Top {k} (%)")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    left.set_yticklabels([r[1] for r in endpoints])
    right.tick_params(labelleft=False)
    left.legend(handles=[Patch(fc=SLATE, label="Abundance"), Patch(fc=NAVY, label="DecrowdTCR")],
                loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, borderaxespad=0)
    panel_label(left, "C", x=-.66)
    save_both(fig, "fig2_bidirectional_and_orthogonal_validation", tight=False)

def ablation_panel(ax, per_donor, paired_tests, cohort_set, name):
    subset = donors_in_set(per_donor, cohort_set)
    tests = paired_tests[(paired_tests["set"] == cohort_set) & (paired_tests.budget == 25)
                         & (paired_tests.model_a == "D_prop1")].set_index("model_b")
    is_external = cohort_set == "ext64"
    xmax = 24 if is_external else 65
    for y, (_, method, color) in enumerate(LADDER):
        hits = subset[f"{method}@25"]
        pct = hits.to_numpy()*4
        lo, hi = cluster_boot_ci(pct, subset.cluster.to_numpy())
        mean = pct.mean()
        ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="o", ms=6, capsize=2,
                    lw=1.2, color=color, mec="white", mew=.65)
        ax.text(xmax*.987, y, str(int(hits.sum())), fontsize=7.4, ha="right", va="center")
    ax.text(xmax*.987, -.66, "Hits", fontweight="bold", ha="right", va="center")
    comparisons = ["A_abund", "B_donor", "C_const"] if is_external else ["A_abund"]
    p_text = [f"D vs. {key[0]}: $P$ = {tests.loc[key, 'p_two_sided']:.2g}" for key in comparisons]
    ax.text(.982, .018, "\n".join(p_text), transform=ax.transAxes, va="bottom", ha="right",
            fontsize=7.2, linespacing=1.04)
    ax.set(xlim=(0, xmax), ylim=(8.0, -1.05), yticks=range(6),
           yticklabels=[row[0] for row in LADDER],
           xticks=[0, 5, 10, 15, 20] if is_external else [0, 15, 30, 45, 60],
           xlabel=f"Mean yield@25 (%, {name}, n = {len(subset)})")
    ax.tick_params(axis="y", length=0)
    for tick in ax.get_yticklabels():
        if "$" in tick.get_text():
            tick.set_fontsize(8.3)  # Keep math subscripts and superscripts above 6.5 pt.
    ax.xaxis.set_label_coords(.40, -.155)
    ax.grid(axis="x")


@plt.rc_context(MAIN_STYLE)
def make_fig3() -> None:
    per_donor = pd.read_csv(PROP1_DIR / "prop1_per_donor_hits_subfamily.csv")
    tests = pd.read_csv(PROP1_DIR / "prop1_ablation_paired_tests_subfamily.csv")
    conf = pd.read_csv(P1_DIR / "conformal_resting_abstention_per_sample.csv")
    pub = donors_in_set(per_donor, "pub79")
    fig = plt.figure(figsize=(7.0, 7.35))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=.52, wspace=.38,
                          left=.088, right=.98, bottom=.083, top=.95)
    ax = fig.add_subplot(gs[0, :])
    pos = ax.get_position()
    ax.set_position([.207, pos.y0, .773, pos.height])
    groups = [("pogorelyy_yf", "Pogorelyy YF"), ("dewitt_yf", "DeWitt YF"),
              ("minervina_covid", "Minervina COVID"), ("immunecode_isb", "ISB COVID"),
              ("immunecode_nih", "NIH COVID"), ("immunecode_dls", "DLS COVID"),
              ("immunecode_huniv", "HUniv COVID")]
    tie_color = "#8A99A3"
    yrows = [0, .38, 1.03, 1.45, 1.96, 2.44, 2.88]
    ax.set_ylim(3.15, -.36)
    points_per_y = ax.get_position().height * fig.get_figheight() * 72 / abs(np.diff(ax.get_ylim())[0])
    labels = []
    ax.vlines([0, 0], [-.10, .88], [.58, 3.15], color=SLATE, lw=.85, ls="--")
    for (key, name), y in zip(groups, yrows):
        sub = pub[pub.cohort == key]
        labels.append(f"{name} (n = {len(sub)})")
        abundance, decrowd = sub["A_abund@25"]*4, sub["D_prop1@25"]*4
        gains = decrowd - abundance
        for gain, count in gains.value_counts().items():
            color = NAVY if gain > 0 else (CRIMSON if gain < 0 else tie_color)
            # Only the categorical coordinate moves. Give dense stacks wider
            # glyphs at the same exact gain to keep each donor visible in print.
            half_height = min(.18, .044*(count-1))
            offsets = np.linspace(-half_height, half_height, count)
            size = min(3.7, .79 * points_per_y * 2*half_height / (count-1)) if count > 1 else 3.7
            marker = matplotlib.markers.MarkerStyle("o").transformed(
                matplotlib.transforms.Affine2D().scale(max(1, 2.7/size), 1))
            ax.plot(np.full(count, gain), y+offsets, ls="none", marker=marker,
                    ms=size, mew=0, color=color)
            if gain == 0 and count >= 10:
                ax.text(-8.5, y, f"{count} ties", ha="right", va="center", color=SLATE, fontsize=7.2)
        if key == "minervina_covid":
            for donor, gain in zip(sub.donor, gains):
                left = gain == gains.max()
                ax.annotate(f"{donor.split('_')[-1]} {gain:+.0f}", (gain, y),
                            (-4 if left else 4, 0), textcoords="offset points",
                            ha="right" if left else "left", va="center", color=NAVY, fontsize=7.2)
        mean = gains.mean()
        ax.vlines(mean, y+.062, y+.200, color="#24282A", lw=1.1)
        ax.plot(mean, y+.13, "D", ms=4.3, mfc=GOLD, mec="#24282A", mew=.8)
        ax.text(92, y, f"{abundance.mean():.1f}→{decrowd.mean():.1f}%", ha="right", va="center")
    ax.axhline(.62, color="#9BA6AD", ls="--", lw=.7)
    ax.text(-42, -.22, "Development (YF)", va="center", color=SLATE, fontweight="bold")
    ax.text(-42, .76, "External SARS-CoV-2 (frozen weights)", va="center", color=SLATE,
            fontweight="bold")
    ax.text(92, -.22, "Mean A → D", ha="right", va="center", fontweight="bold")
    ax.set(xlim=(-44, 94), xticks=[-40, -20, 0, 20, 40, 60],
           yticks=yrows, yticklabels=labels, xlabel="Paired yield@25 gain, DecrowdTCR − abundance (pp)")
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_bounds(-40, 64)
    keys = [Line2D([], [], ls="none", marker="o", ms=4.3, color=c, label=l) for c, l in
            [(NAVY, "Gain (>0)"), (tie_color, "Tie (0)"), (CRIMSON, "Loss (<0)")]]
    keys.append(Line2D([], [], ls="none", marker="D", ms=4.5, mfc=GOLD, mec="#24282A", label="Cohort mean"))
    ax.legend(handles=keys, loc="lower right", bbox_to_anchor=(1, 1.02), ncol=4, borderaxespad=0)
    panel_label(ax, "A", x=-.25, y=1.02)

    for col, (key, name, letter) in enumerate([("ext64", "ext. COVID-19", "B"),
                                                ("yf15", "yellow fever", "C")]):
        ax = fig.add_subplot(gs[1, col])
        pos = ax.get_position()
        ax.set_position([pos.x0+.072, pos.y0, pos.width-.072, pos.height])
        ablation_panel(ax, per_donor, tests, key, name)
        ax.tick_params(axis="y", labelsize=9.0)
        panel_label(ax, letter, x=-.48, y=1.02)

    ax = fig.add_subplot(gs[2, 0])
    pub["tertile"] = pd.qcut(pub.omega, 3, labels=["T1: low", "T2: mid", "T3: high"])
    grouped = pub.groupby("tertile", observed=False)
    xs = np.arange(3)
    w = .235
    tops = []
    for i, (key, name, color) in enumerate([("A_abund", "Abundance rank", SLATE),
                                             ("C_const", "Const. tail (C)", TEAL),
                                             ("D_prop1", "DecrowdTCR", NAVY)]):
        yields = 4*grouped[key+"@25"].agg(["mean", "sem"])
        ax.bar(xs+(i-1)*w, yields["mean"], width=w*.94, yerr=yields["sem"], capsize=2,
               color=color, label=name, error_kw={"lw": .8})
        tops.append((yields["mean"]+yields["sem"]).to_numpy())
    ratios = grouped["D_prop1@25"].sum()/grouped["A_abund@25"].sum()
    for x, top, ratio in zip(xs, np.max(tops, axis=0), ratios):
        y = top + 1.15
        ax.plot([x-w, x-w, x+w, x+w], [y-.55, y, y, y-.55], color=SLATE, lw=.65)
        ax.text(x, y+.38, f"{ratio:.2f}×", ha="center", va="bottom", color=NAVY, fontweight="bold")
    ax.set(xticks=xs, xticklabels=[f"{label}\n(n = {n})" for label, n in grouped.size().items()],
           ylim=(0, 36), ylabel="Labeled-hit yield@25 (%)", xlabel="Crowding tertile, Ω(R)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", borderpad=0, labelspacing=.12)
    panel_label(ax, "D", x=-.195)

    ax = fig.add_subplot(gs[2, 1])
    states = ["Resting_Unstimulated", "Active_Acute_Peak"]
    xlabels = []
    for assay, start, color, label, times in [
        ("gDNA_ImmunoSEQ", 0., NAVY, "gDNA", ("day 0", "day 14")),
        ("UMI_RNA_MIGEC", 2.2, CORAL, "UMI-RNA", ("pre-exp.", "day 15")),
    ]:
        pairs = conf[conf.assay == assay].pivot(index=["cohort", "donor"], columns="state",
                                               values="conformal_p")[states]
        if pairs.isna().any().any():
            raise ValueError(f"Incomplete resting/acute pair in {assay}")
        offsets = np.linspace(-.05, .05, len(pairs))
        for offset, (rest, acute) in zip(offsets, pairs.to_numpy()):
            xx = np.array([start, start+1]) + offset
            ax.plot(xx, [rest, acute], color="#7F8C9B", lw=.9, alpha=.75)
            ax.scatter(xx, [rest, acute], s=22, edgecolor="white", lw=.4, zorder=3,
                       color=[CRIMSON if rest <= .1 else SLATE, CRIMSON if acute <= .1 else color])
        for x, median in zip([start, start+1], pairs.median()):
            ax.hlines(median, x-.16, x+.16, lw=2.1, color="#272C30", zorder=4)
        xlabels += [f"{label}\n{t}" for t in times]
    ax.axvline(1.6, ls="--", lw=.65, color="#B6C0C6")
    ax.axhline(.1, color=CRIMSON, lw=1.0, ls="--")
    ax.text(.50, .014, "Reference-tail $P$ = 0.10", transform=ax.transAxes,
            ha="center", va="bottom", color=CRIMSON)
    ax.set(xlim=(-.35, 3.55), ylim=(-.13, 1.08), yticks=[0, .25, .5, .75, 1],
           xticks=[0, 1, 2.2, 3.2], xticklabels=xlabels, ylabel="Reference-tail $P$ value")
    panel_label(ax, "E", x=-.19)
    save_both(fig, "fig3_multicohort_covid_and_ceiling_strata", tight=False)

@plt.rc_context(MAIN_STYLE)
def make_fig4() -> None:
    analytical = pd.read_csv(DEPTH_DIR / "analytical_wave_phase_transition.csv")
    emp = pd.read_csv(PROP1_DIR / "prop1_downsampling_curve.csv")
    hpv_raw = pd.read_csv(PROP1_DIR / "prop1_hpv_til.csv")
    hpv = hpv_raw.query("label == 'is_pos' and barcode_rule == 'first_valid_TRB'").pivot(
        index=["sample", "total_cells_N"], columns="method", values="hits@25").reset_index()
    longitudinal = pd.read_csv(THEORY_DIR / "prop3_longitudinal_day0_to_acute_omega.csv")
    wave = pd.read_csv(THEORY_DIR / "prop3_exact_wave_dilution_decomposition.csv")
    theory = json.loads((THEORY_DIR / "theory_summary.json").read_text())

    fig = plt.figure(figsize=(7.0, 5.95))
    gs = fig.add_gridspec(2, 2, left=.09, right=.976, bottom=.095, top=.868,
                          hspace=.46, wspace=.36)
    ax = fig.add_subplot(gs[0, 0])
    dmin, dmax = hpv.total_cells_N.agg(["min", "max"])
    ax.axvspan(dmin, dmax, fc="#E9ECEE", zorder=0)
    for freq, color, label in [(1e-5, SLATE, "10⁻⁵"), (3e-5, NAVY, "3 × 10⁻⁵"),
                               (5e-5, TEAL, "5 × 10⁻⁵"), (1e-4, CORAL, "10⁻⁴")]:
        curve = analytical[analytical.secondary_lineage_freq == freq].sort_values("depth_N")
        ax.plot(curve.depth_N, curve.prob_detect_wave_ge2*100, "-o", ms=3.4, lw=1.4,
                color=color, label=label)
    threshold = theory["N_50pct_min_integer"]
    ax.axvline(threshold, color=CRIMSON, ls="--", lw=1.05)
    ax.hlines(50, 1500, threshold, color=CRIMSON, ls=":", lw=.85)
    ax.text(np.sqrt(dmin*dmax), 98, f"HPV TILs\n({dmin/1000:.1f}–{dmax/1000:.1f}k)",
            va="top", ha="center", color=SLATE)
    ax.text(5.4e4, 12, rf"$N_{{50\%}}$ = {threshold:,}", color=CRIMSON, fontsize=8.35)
    ax.set(xscale="log", xlim=(1500, 750000), ylim=(-5, 114),
           xlabel=r"Sequenced molecules or cells $N$", ylabel=r"Wave detection $P_{\mathrm{wave}}(N)$ (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2,
              title=r"Secondary lineage frequency $f_{\mathrm{sec}}$", title_fontsize=8.35)
    ax.grid(axis="y")
    panel_label(ax, "A", x=-.19, y=1.22)

    ax = fig.add_subplot(gs[0, 1])
    for cohort, color, name in [("Pogorelyy_YF", TEAL, "Bulk YF"),
                                ("Minervina_COVID", CRIMSON, "Bulk COVID")]:
        sub = emp[emp.cohort == cohort].sort_values("depth_N")
        means = sub.groupby("depth_N").lift_yield25_pp.agg(["mean", "sem"])
        ax.plot(means.index, means["mean"], "-o", ms=3.8, lw=1.55, color=color,
                label=f"{name} (n = {sub.donor.nunique()})")
        if cohort == "Pogorelyy_YF":
            ax.fill_between(means.index, (means["mean"]-means["sem"]).to_numpy(),
                            (means["mean"]+means["sem"]).to_numpy(), color=color, alpha=.16)
        else:
            for donor, curve in sub.groupby("donor"):
                ax.plot(curve.depth_N, curve.lift_yield25_pp, ls="--", lw=1, color=color, alpha=.75)
                end = curve.iloc[-1]
                ax.annotate(donor, (end.depth_N, end.lift_yield25_pp), (3, 0),
                            textcoords="offset points", va="center", color=color, fontweight="bold")
    ax.scatter(hpv.total_cells_N, 4*(hpv.D_prop1-hpv.A_abund), marker="D", s=44,
               fc=GOLD, ec="black", lw=.7, label=f"HPV⁺ scTCR ({len(hpv)} biopsies)", zorder=5)
    ax.axhline(0, ls=":", lw=.75, color=SLATE)
    ax.set(xscale="log", xlim=(1500, 850000), ylim=(-16, 68), ylabel="Yield@25 gain vs. abundance (pp)",
           xlabel=r"Sequenced molecules or cells $N$")
    ax.grid(axis="y")
    ax.legend(loc="upper left", borderpad=.05)
    panel_label(ax, "B", x=-.18, y=1.22)

    # Use compact decimal depth ticks. This also avoids tiny log-axis exponents.
    for depth_ax in fig.axes[:2]:
        depth_ax.set_xticks([2000, 10000, 50000, 250000], ["2k", "10k", "50k", "250k"])
        depth_ax.tick_params(axis="x", which="minor", bottom=False)

    ax = fig.add_subplot(gs[1, 0])
    delta = wave.wave_influx_Delta
    baseline = (2+delta) * 10**wave.log10_pC2_bg
    influx = delta * wave.wave_Herfindahl_HW
    below = influx < baseline
    matches = below == wave.observed_dilutes_bg
    if not matches.all():
        raise ValueError("Wave phase plane disagrees with the observed dilution signs")
    limits = [1e-5, 3e-2]
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits,
           xlabel=r"Baseline term $(2+\Delta)\,p_{C2}^{(0)}$", ylabel=r"Wave term $\Delta\cdot H_{\mathcal{W}}$")
    ax.fill_between(limits, limits[0], limits, fc="#E7F4F1", zorder=0)
    ax.fill_between(limits, limits, limits[1], fc="#F4F1EE", zorder=0)
    ax.plot(limits, limits, ls="--", lw=1, color=CRIMSON)
    ax.text(.84, .90, "$y = x$", transform=ax.transAxes, color=CRIMSON, ha="right")
    handles = []
    for cohort, shape, color, label in [("Pogorelyy_YF", "o", TEAL, "Pogorelyy YF"),
                                         ("DeWitt_YF", "s", NAVY, "DeWitt YF"),
                                         ("Minervina_COVID", "D", CRIMSON, "Minervina COVID")]:
        group = wave.cohort == cohort
        ax.scatter(baseline[group], influx[group], marker=shape, s=22, edgecolors=color, lw=.95,
                   facecolors=np.where(wave.loc[group, "observed_dilutes_bg"], color, "white"), zorder=3)
        handles.append(Line2D([], [], ls="none", marker=shape, ms=4.2, color=color,
                              label=f"{label} ({group.sum()})"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, 1.01), ncol=2, handlelength=.7)
    ax.text(.035, .965, f"Concentration ({(~below).sum()}/{len(wave)})", transform=ax.transAxes,
            color=SLATE, va="top")
    ax.text(.965, .033, f"Dilution ({below.sum()}/{len(wave)})", transform=ax.transAxes,
            color=TEAL, ha="right")
    ax.text(.035, .852, f"{matches.sum()}/{len(wave)} exact match", transform=ax.transAxes, va="top")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([1e-5, 1e-4, 1e-3, 1e-2], labels=["10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²"])
    ax.minorticks_off()
    panel_label(ax, "C", x=-.19, y=1.14)

    ax = fig.add_subplot(gs[1, 1])
    legend = []
    for cohort, color, name in [("Pogorelyy_YF", TEAL, "Pogorelyy YF"), ("DeWitt_YF", NAVY, "DeWitt YF")]:
        sub = longitudinal[longitudinal.cohort == cohort]
        legend.append(Line2D([], [], color=color, marker="o", ms=3.5, label=f"{name} ({len(sub)})"))
        for row in sub.itertuples():
            ax.plot([0, 1], [row.omega_day0, row.omega_acute], ls="-" if row.net_diluted else "--",
                    marker="o", ms=3.4, lw=1.05, alpha=.85, color=color)
    cutoff = -1.42
    decline = longitudinal.net_diluted
    ax.axhline(cutoff, color=GOLD, ls=":", lw=1.15)
    ax.text(.98, .035, f"Ω₀ = −{abs(cutoff):.2f}",
            transform=ax.transAxes, ha="right", color="#805600")
    ax.text(.50, .965, f"{decline.sum()}/{len(decline)} ({100*decline.mean():.1f}%) decline",
            transform=ax.transAxes, ha="center", va="top")
    ax.set(xlim=(-.25, 1.25), ylim=(-3.15, -.46), xticks=[0, 1], xticklabels=["Day 0", "Acute\n(d14 / d15)"],
           ylabel=r"Dominant-clone concentration $\Omega(R)$")
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(.50, 1.012), ncol=2)
    ax.grid(axis="y")
    panel_label(ax, "D", x=-.19, y=1.14)
    save_both(fig, "fig4_depth_phase_transition_and_dilution", tight=False)

def t1d_contrasts():
    reps = pd.read_csv(P2_REP_TSV, sep="\t")
    sub = reps[reps.selected_primary & (reps.pc2 > 0) & (reps.templates >= 2)
               & reps.arm.isin(["case_t1d", "control_unrelated"])].dropna(subset=["age_min", "age_max"]).copy()
    sub["age"] = (sub.age_min + sub.age_max)/2
    sub["age_squared"] = sub.age**2
    sub["case"] = (sub.arm == "case_t1d").astype(float)
    sub["male"] = (sub.sex.str.strip().str.lower() == "male").astype(float)
    sub["log_depth"] = np.log10(sub.templates)
    sub["frac_nonproductive"] = sub.frac_nonproductive.fillna(0)
    covariates = ["case", "log_depth", "frac_nonproductive", "male"]
    for cohort in ["rawat_c1", "karakus"]:
        group = sub[sub.cohort == cohort]
        ages = group.groupby("arm").age.quantile([.05, .95]).unstack()
        overlap = group[group.age.between(ages[.05].max(), ages[.95].min())]
        estimates, errors = [], []
        for frame, age_terms in [(group, []), (group, ["age"]), (group, ["age", "age_squared"]),
                                 (overlap, ["age"])]:
            design = np.column_stack([np.ones(len(frame)), frame[covariates+age_terms]])
            beta, se = ols_hc3(design, np.log10(frame.pc2.to_numpy()))
            estimates.append(beta[1])
            errors.append(1.96*se[1])
        yield cohort, len(group), len(overlap), np.array(estimates), np.array(errors)


@plt.rc_context(MAIN_STYLE)
def make_fig5() -> None:
    rescue = pd.read_csv(AUDIT_DIR / "seam_paralog_rescue_summary.csv").set_index("configuration")
    audit = pd.read_csv(P1_DIR / "immunecode_autologous_identity_audit.csv")
    fig = plt.figure(figsize=(7.0, 5.55))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.08], height_ratios=[1, 1.18], wspace=.38,
                          hspace=.48, left=.166, right=.983, top=.916, bottom=.094)
    ax = fig.add_subplot(gs[0, 0])
    rules = [("AA_exact_nt_v_j", "Exact nt + V + J", SKY, ""),
             ("AA_omer_indistinguishable", "Omer et al. V-sets", PURPLE, "+TRBV3-1/3-2, 12-3/12-4"),
             ("AA_subfamily_canonical", "Whole V subfamily", TEAL, "+TRBV6-1/6-5")]
    baseline = rescue.loc[rules[0][0]]
    ax.axvline(baseline.abundance_hits, color=SLATE, lw=1, ls="--")
    ax.text(baseline.abundance_hits+.25, -.64, f"Abundance = {int(baseline.abundance_hits)}/{int(baseline.budget)}",
            color=SLATE, va="top")
    for i, (key, _, color, note) in enumerate(rules):
        row = rescue.loc[key]
        ax.hlines(i, row.abundance_hits, row.method_hits, color=color, lw=2)
        ax.scatter(row.method_hits, i, s=64, color=color, ec="white", lw=.7, zorder=3)
        ax.annotate(f"{int(row.method_hits)}/{int(row.budget)} (+{row.yield_lift_pp:.0f} pp)",
                    (row.method_hits, i), (5.5, 0), textcoords="offset points",
                    va="center", fontweight="bold", fontsize=7.3)
        if note:
            ax.text(25.45, i+.29, note, fontsize=7.2, color=SLATE, va="center")
    ax.set(xlim=(23.5, 36.5), ylim=(2.60, -.79), yticks=[0, 1, 2],
           yticklabels=[r[1] for r in rules], xticks=[25, 27, 29, 31, 33, 35],
           xlabel="Donor S2 top-50 labeled hits")
    ax.tick_params(axis="y", length=0)
    panel_label(ax, "A", x=-.44)

    ax = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(2026)
    centers = np.arange(4)*.59
    labels = []
    valid = audit.is_verified_autologous
    for x, key, name in zip(centers, ["immunecode_isb", "immunecode_nih", "immunecode_dls", "immunecode_huniv"],
                            ["ISB", "NIH", "DLS", "HUniv"]):
        sub = audit[audit.cohort == key]
        good, bad = sub[sub.is_verified_autologous], sub[~sub.is_verified_autologous]
        labels.append(f"{name}\n({len(good)}/{len(sub)})")
        ax.scatter(x+rng.uniform(-.12, .12, len(good)), good.top500_nt_jaccard, s=13, color=TEAL,
                   alpha=.72, ec="none")
        spread = np.linspace(-.22, .22, len(bad)) if len(bad) > 1 else np.zeros(len(bad))
        ax.scatter(x+spread, bad.top500_nt_jaccard, marker="X", s=5.6, lw=0, color=CRIMSON, zorder=4)
    median = audit.loc[valid, "top500_nt_jaccard"].median()
    ax.axhline(.02, color=NAVY, ls="--", lw=.9)
    ax.axhline(median, color=TEAL, ls=":", lw=.85)
    ax.text(2.09, median+.028, f"Median\n{median:.3f}", ha="center", color=TEAL, fontsize=7.2)
    handles = [Line2D([], [], ls="none", marker="o", ms=4.0, color=TEAL,
                      label=f"Verified autologous ({valid.sum()}/{len(audit)})"),
               Line2D([], [], ls="none", marker="x", ms=4, color=CRIMSON,
                      label=f"Zero-overlap swap ({(~valid).sum()}/{len(audit)})"),
               Line2D([], [], ls="--", lw=1, color=NAVY, label="Threshold (0.02)")]
    ax.legend(handles=handles, loc="upper right", borderpad=.05, labelspacing=.11)
    ax.set(xlim=(-.29, 2.36), ylim=(-.045, 1.05), xticks=centers, xticklabels=labels,
           yticks=[0, .2, .4, .6, .8, 1], ylabel="Top-500 nucleotide Jaccard")
    ax.grid(axis="y")
    panel_label(ax, "B", x=-.205)

    ax = fig.add_subplot(gs[1, :])
    pos = ax.get_position()
    ax.set_position([.20, pos.y0, .777, pos.height])
    rows = np.arange(4)
    ax.axvline(0, lw=1.1, color="#252525")
    for cohort, n, overlap_n, beta, err in t1d_contrasts():
        rawat = cohort == "rawat_c1"
        name, color, marker, dy = (("Rawat established T1D", SKY, "o", -.14) if rawat
                                   else ("Karakus new-onset T1D", NAVY, "s", .14))
        y = rows+dy
        if rawat:
            ax.plot(beta, y, ls=":", color=color, alpha=.55, lw=1)
        ax.errorbar(beta, y, xerr=err, fmt=marker, color=color, ms=5.3, capsize=2.7, lw=1.25,
                    label=f"{name} (n = {n}, overlap n = {overlap_n})")
        for b, yy in zip(beta, y):
            ax.text(.305, yy, f"{b:.3f}".replace("-", "−"), ha="right", va="center", color=color)
    ax.text(.305, -.64, "Estimate", ha="right", va="center", fontweight="bold")
    ax.set(yticks=rows, yticklabels=["Age-unadjusted", "Linear age", "Quadratic age",
                                    "Overlap-restricted age\n(5th–95th pct.)"],
           xlim=(-.70, .33), ylim=(3.55, -.85), xticks=[-.6, -.4, -.2, 0, .2],
           xlabel=r"Case-control $\Delta\log_{10} p_{C2}$ (95% CI)")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0, labelspacing=.16)
    ax.grid(axis="x")
    panel_label(ax, "C", x=-.232)
    save_both(fig, "fig5_public_repository_measurement_hazards", tight=False)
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
    share = pd.read_csv(PROP1_DIR/"prop1_cmv_endpoints.csv").set_index("endpoint").loc["top-25 core share"]
    ax.errorbar(share.beta,len(rows),xerr=[[share.beta-share.ci_lo],[share.ci_hi-share.beta]],
                fmt="s",color=PALETTE["navy"],capsize=2,ms=4.5)
    ax.set_yticks(range(len(rows)+1))
    ax.set_yticklabels([r[3] for r in rows]+["Top-25 share"], fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlim(-0.05, 0.75)
    ax.set_xlabel("CMV⁺ effect (log₁₀ units)", fontsize=8.0)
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
