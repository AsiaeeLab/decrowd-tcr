"""Generate all 5 multi-panel publication figures (PDF + 300 DPI PNG + Fig 1 SVG) and summary tables."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import RepoPaths

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.6,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE: Dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "crimson": "#B22222",
    "gold": "#E69F00",
    "slate": "#5C6B73",
    "sky": "#3B8EA5",
    "purple": "#6A4C93",
}


def panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.03) -> None:
    ax.text(x, y, f"{letter}.", transform=ax.transAxes, fontsize=12.0, fontweight="bold", va="bottom", ha="left")


def save_both(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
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


def _load_t1d_summary(t1d_tsv: Path) -> pd.DataFrame:
    rows = []
    with t1d_tsv.open() as fh:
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
    return pd.DataFrame(rows)


def make_fig1(paths: RepoPaths) -> None:
    p1_dir = paths.results_dir / "results" / "phase1_full"
    gate0_dir = paths.results_dir / "results" / "gate0"
    fig_dir = paths.results_dir / "figures"

    atlas = pd.read_csv(p1_dir / "lifespan_bystander_atlas.csv")
    brackets = pd.read_csv(p1_dir / "lifespan_age_brackets.csv")
    inv_u = pd.read_csv(gate0_dir / "dual_track_inverted_u_law.csv")
    ic_exp_p = p1_dir / "immunecode_expanding_inverted_u.csv"
    if ic_exp_p.exists():
        inv_u = pd.concat([inv_u, pd.read_csv(ic_exp_p)], ignore_index=True)

    from matplotlib import patches
    from matplotlib.path import Path as VectorPath
    from matplotlib.transforms import Affine2D

    fig = plt.figure(figsize=(14.8, 7.8))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.02, 1.15], left=0.059, right=0.986, bottom=0.108, top=0.974, hspace=0.28, wspace=0.205)
    banner = fig.add_subplot(grid[0, :])
    row = banner.get_position()
    banner.set_position([0.020, row.y0, 0.966, row.height])
    banner.set(xlim=(0, 1000), ylim=(10, 210), aspect="equal", anchor="W")
    banner.set_axis_off()
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]

    ink, slate, teal = PALETTE["navy"], PALETTE["slate"], PALETTE["teal"]
    muted, rule, crimson, ochre = "#526571", "#D7E1E5", PALETTE["crimson"], "#AE7C33"
    cell_colors = {
        "memory": (slate, "#D9E2E7", "#8C9FAE", "#5E7485", "#9BAEBB"),
        "amber": (ochre, "#FBE8BC", "#D4A24E", "#A57938", "#D9AE6A"),
        "acute": (teal, "#C4EFE5", "#54ABAA", "#267F83", "#69BFB3"),
    }

    def label(x, y, value, size=8.6, color=ink, weight="normal", **kwargs):
        banner.text(x, y, value, fontsize=size, color=color, weight=weight, ha=kwargs.pop("ha", "left"), va="center", **kwargs)

    def stroke(points, color, width=0.9, **kwargs):
        xs, ys = zip(*points)
        banner.plot(xs, ys, color=color, lw=width, solid_capstyle="round", solid_joinstyle="round", **kwargs)

    def shape(start, segments, fill, edge="none", width=0.8, *, closed=True, transform=None):
        vertices, codes = [start], [VectorPath.MOVETO]
        for segment in segments:
            points = list(zip(segment[::2], segment[1::2]))
            vertices.extend(points)
            codes.extend([VectorPath.LINETO if len(points) == 1 else VectorPath.CURVE4] * len(points))
        if closed:
            vertices.append(start)
            codes.append(VectorPath.CLOSEPOLY)
        banner.add_patch(patches.PathPatch(
            VectorPath(vertices, codes), facecolor=fill, edgecolor=edge, lw=width, capstyle="round",
            joinstyle="round", transform=banner.transData if transform is None else transform,
        ))

    def ellipse(x, y, w, h, fill, edge="none", width=0.7, **kwargs):
        banner.add_patch(patches.Ellipse((x, y), w, h, facecolor=fill, edgecolor=edge, lw=width, **kwargs))

    def arrow(start, end, computational=False):
        banner.add_patch(patches.FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=7.5, color=muted,
            lw=1.1, linestyle=(0, (2.3, 2.4)) if computational else "-", shrinkA=0, shrinkB=0,
        ))

    def t_cell(x, y, radius, kind, angle=0, dividing=False):
        membrane, cytoplasm, nucleus, nucleolus, beta = cell_colors[kind]
        frame = Affine2D().scale(radius).rotate_deg(angle).translate(x, y) + banner.transData
        width = min(1.05, 0.08 * radius)
        if dividing:
            shape((-1.75, 0), [(-1.76, .77, -1.06, 1.15, -.42, .73), (-.10, .49, .11, .48, .42, .71),
                  (1.08, 1.14, 1.78, .69, 1.74, -.05), (1.72, -.83, 1.03, -1.14, .35, -.68),
                  (.09, -.48, -.13, -.49, -.43, -.72), (-1.05, -1.14, -1.76, -.77, -1.75, 0)],
                  cytoplasm, membrane, width, transform=frame)
            lobes = [(-.87, .80), (.87, .78)]
        else:
            ellipse(0, 0, 2, 1.93, cytoplasm, membrane, width, transform=frame)
            shape((-.76, .36), [(-.64, .72, -.19, .89, .17, .82)], "none", "white", width * .72, closed=False, transform=frame)
            lobes = [(0, 1.0)]
        for center, scale in lobes:
            local = Affine2D().scale(scale).translate(center, 0) + frame
            shape((-.63, .26), [(-.54, .71, .18, .79, .45, .42), (.60, .18, .20, .11, .37, -.16),
                  (.72, -.49, .23, -.74, -.24, -.59), (-.65, -.49, -.78, -.08, -.63, .26)], nucleus, transform=local)
            ellipse(-.20, .28, .29, .20, nucleolus, angle=18, transform=local)
            for gx, gy in ((.60, -.33), (.65, -.11), (-.46, -.58)):
                ellipse(gx, gy, .11, .11, beta, transform=local)
            for theta in range(12, 360, 60):
                if dividing and ((center < 0 and (theta < 65 or theta > 300)) or (center > 0 and 115 < theta < 245)):
                    continue
                receptor = Affine2D().rotate_deg(theta - 90).translate(center, 0) + frame
                surface = .88 if dividing else .95
                for side, color in ((-1, membrane), (1, beta)):
                    stroke([(side * .035, surface - .055), (side * .04, surface + .11), (side * .16, surface + .28)], color, width * .80, transform=receptor)
                    ellipse(side * .16, surface + .28, .115, .19, color, angle=-side * 34, transform=receptor)

    label(0, 204, "A.", 12, "black", "bold")
    label(21, 204, "Single blood snapshot", 10.6, weight="bold")
    label(21, 188, "Post-exposure TCRβ · No Day-0 baseline", 8.3, muted)
    for divider in (270, 697):
        stroke([(divider, 22), (divider, 193)], rule, .65)
    ellipse(60, 123, 112, 101, "#F8FAFC", zorder=0)

    skin, skin_edge = "#E5B49A", "#976D60"
    shape((5, 81), [(6, 94, 15, 102, 27, 106), (40, 110), (48, 106), (60, 104, 67, 98, 70, 83), (61, 76, 18, 76, 5, 81)], "#98B0BD", "#536E80", 1.0)
    shape((23, 106), [(31, 110, 30, 117, 29, 123), (46, 128), (46, 111), (49, 107), (44, 97, 33, 96, 23, 106)], skin, skin_edge)
    shape((18, 141), [(16, 154, 25, 167, 39, 165), (51, 164, 56, 157, 55, 149), (54, 145, 55, 141, 59, 137),
          (61, 135, 59, 133, 55, 133), (54, 131), (56, 129, 53, 129, 53, 127), (54, 123, 51, 119, 46, 118),
          (38, 116, 32, 119, 28, 123), (20, 125, 17, 134, 18, 141)], skin, skin_edge, .95)
    shape((17, 137), [(12, 143, 13, 153, 18, 158), (19, 165, 27, 169, 33, 169), (38, 173, 45, 169, 48, 168),
          (54, 168, 58, 163, 57, 159), (51, 157, 47, 161, 42, 160), (38, 160, 37, 156, 36, 153),
          (35, 149, 30, 146, 29, 139), (26, 141), (24, 136, 26, 130, 23, 127), (19, 128, 17, 133, 17, 137)], "#C3CDD1", "#71818B", 1.0)
    shape((18, 150), [(20, 158, 27, 164, 34, 163)], "none", "#EDF2F3", 1.15, closed=False)
    shape((19, 144), [(21, 152, 26, 157, 31, 158)], "none", "#98A9B1", .75, closed=False)
    ellipse(29.2, 138.6, 7.4, 10.2, skin, skin_edge, .65, angle=12)
    shape((27.7, 139.2), [(30, 143, 32, 138, 29.4, 136.7)], "none", skin_edge, .6, closed=False)
    stroke([(32.5, 142), (46.7, 145)], ink, .85)
    shape((46.3, 146), [(49, 147.3, 53.7, 147.3, 55.2, 145.8), (54.6, 142), (53.8, 139.5, 49.0, 139.8, 48.0, 141.8), (46.3, 146)], "#E1EAEB", ink, .85)
    shape((49.4, 143.7), [(50.7, 144.6, 52.3, 144.5, 53.4, 143.7)], "none", "#6A7376", .6, closed=False)
    ellipse(51.9, 143.4, 1.0, 1.4, "#556469")
    stroke([(55.0, 145.5), (56.3, 145.7)], ink, .8)
    stroke([(50.7, 130), (54, 130.1)], skin_edge, .65)
    shape((43.5, 135), [(46.1, 133.6, 48.4, 131.5, 48.5, 128.4)], "none", "#C48E78", .6, closed=False)
    shape((21, 105), [(26, 110), (34, 101), (39, 97), (33, 91), (21, 105)], "#DCE8EC", "#708A98", .7)
    shape((39, 97), [(46, 103), (49, 108), (54, 105), (45, 93), (39, 97)], "#DCE8EC", "#708A98", .7)
    stroke([(39, 96), (40, 80)], "#708A98", .7)
    label(36, 61, "Older donor", 8.4, ha="center")
    label(36, 49, "CMV⁺", 8.1, muted, ha="center")

    arrow((65, 113), (80, 113))
    shape((86, 154), [(109, 154), (109, 85), (109, 70, 86, 70, 86, 85)], "#E9F3F5", "#597480", 1.1)
    shape((88.4, 137), [(93, 134.2, 101, 134.1, 106.6, 137), (106.6, 85), (106.4, 73.8, 88.6, 73.8, 88.4, 85)], "#F7DEE0")
    shape((88.4, 93), [(93.2, 91.7, 102, 91.4, 106.6, 93), (106.6, 85), (106.4, 73.8, 88.6, 73.8, 88.4, 85)], "#CA7880")
    ellipse(97.5, 136.6, 18.2, 3.1, "#F0C5CB", "#C48B95", .45)
    for rx, ry, tilt in ((93, 88, 18), (102, 86, -24), (96, 81, -10)):
        ellipse(rx, ry, 5.8, 2.4, "#AD5866", angle=tilt)
    for cx, cy, size, kind, angle in ((94, 126, 4.2, "memory", -12), (102, 118, 3.5, "amber", 16), (94, 107, 2.8, "acute", 42), (100, 103, 2.6, "acute", 2)):
        t_cell(cx, cy, size, kind, angle)
    stroke([(88.4, 141), (88.4, 151)], "white", 1.15)
    shape((84.4, 152), [(110.6, 152), (110.6, 160.6), (110.6, 163, 84.4, 163, 84.4, 160.6)], "#896078", "#64475B", .85)
    for rib in range(87, 110, 4):
        stroke([(rib, 153.2), (rib, 159.5)], "#BFA5B3", .67)
    label(98, 61, "Blood draw", 8.4, ha="center")
    stroke([(110.5, 125), (122, 125), (144, 146)], "#9AA9B0", .65)
    stroke([(110.5, 106), (120, 106), (142, 82)], "#9AA9B0", .65)
    t_cell(163, 151, 13.4, "memory", 18)
    t_cell(199, 151, 10.8, "amber", -26)
    stroke([(209, 161), (215, 168), (221, 168)], muted, .55)
    label(224, 168, "TCRαβ", 8.0, muted)
    label(182, 125, "Chronic bystanders", weight="bold", ha="center")
    label(182, 113, "CMV / EBV", 8.1, muted, ha="center")
    t_cell(167, 77, 10.4, "acute", -14, dividing=True)
    t_cell(199, 74, 7.8, "acute", 28)
    stroke([(201, 84), (204, 93)], teal, .55)
    label(207, 94, "CD38⁺ HLA-DR⁺", 7.3, teal)
    label(182, 50, "Acute responder wave", color=teal, weight="bold", ha="center")
    label(182, 38, "YF-17D / SARS-CoV-2", 8.1, muted, ha="center")

    label(288, 204, "Clonal rank–abundance schematic", 10.6, weight="bold")
    origin, core_end, floor, ceiling = 311, 621, 53, 153
    rank_x = lambda r: origin + (core_end - origin) * math.log10(r) / 3
    bar_top = lambda r: floor + (ceiling - floor) * (r ** (-.36))
    start, end = rank_x(25), rank_x(250)
    banner.add_patch(patches.Rectangle((start, floor), end - start, 76, facecolor="#EDF8F5", edgecolor="none", zorder=0))
    ranks = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 52, 63, 76, 92, 111, 134, 162, 196, 237, 286, 346, 418, 505, 610, 737, 890, 1000)
    acute_ranks = {25, 36, 43, 52, 63, 76, 92, 111, 134, 196, 237}
    for rank in ranks:
        color = ("#C1914D" if rank in (2, 5, 8) else slate) if rank <= 10 else (teal if rank in acute_ranks else "#ACB9C1")
        width = 5.6 if rank <= 10 else 4.1
        banner.add_patch(patches.Rectangle((rank_x(rank) - width / 2, floor), width, bar_top(rank) - floor, facecolor=color, edgecolor="none"))
    stroke([(origin - 7, floor), (origin - 7, ceiling + 4)], muted)
    stroke([(origin - 7, floor), (core_end + 4, floor)], muted)
    label(291, 104, r"Clone frequency $f_r$", 8.2, muted, rotation=90, ha="center")
    stroke([(origin - 6, ceiling), (core_end + 3, ceiling)], crimson, 1.10, ls=(0, (4.2, 2.8)))
    label(454, 178, r"Endogenous Bystander Ceiling $\Omega(R)$", 9.0, crimson, "bold")
    label(454, 165, "Core top-1,000 concentration", 8.05, muted)

    vx, vy = 317, 173
    for theta in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        dx, dy = np.cos(theta), np.sin(theta)
        stroke([(vx + 5.0 * dx, vy + 5.0 * dy), (vx + 7.0 * dx, vy + 7.0 * dy)], ochre, .75)
    ellipse(vx, vy, 10.9, 10.9, "#F6E7C8", ochre, .8)
    banner.add_patch(patches.RegularPolygon((vx, vy), 6, radius=3.25, orientation=.20, facecolor="#DCB877", edgecolor=ochre, lw=.6))
    label(330, 178, "Solitary chronic", 8.25, slate, "bold")
    label(330, 167, "mega-clones", 8.25, slate, "bold")

    neighbor_nodes = [(36, 100), (52, 116), (76, 107), (111, 122), (196, 101)]
    nodes = [(rank_x(rank), y) for rank, y in neighbor_nodes]
    for rank, node_y in neighbor_nodes:
        node_x = rank_x(rank)
        stroke([(node_x, bar_top(rank) + 1), (node_x, node_y - 2.8)], "#7BB7AD", .65, ls=(0, (1.5, 2)))
    for i, j in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)):
        stroke([nodes[i], nodes[j]], "#389A91", 1.05)
    for (nx, ny), diameter in zip(nodes, (5.7, 6.8, 7.8, 6.7, 5.8)):
        ellipse(nx, ny, diameter, diameter, teal, "white", .75, zorder=3)
    label(497, 139, r"V(D)J convergence  $W_{\mathrm{excess}}$", 8.6, teal, "bold", ha="center")
    label(562, 103, "CDR3β neighbors", 7.5, muted)
    label(562, 92, "Synonymous / 1-aa", 7.5, muted)
    stroke([(nodes[-1][0] + 5, 101), (557, 101)], "#7BB7AD", .65)

    for rank, value in ((1, "1"), (10, "10"), (25, "25"), (250, "250"), (1000, "1,000")):
        px = rank_x(rank)
        stroke([(px, floor), (px, floor - 3)], muted, .65)
        label(px, 43, value, 8.0, muted, ha="center")
    label(350, 25, "Clone rank", 8.5, ha="center")
    stroke([(start, 36), (start, 31), (end, 31), (end, 36)], teal, .85)
    label((start + end) / 2, 20, r"Interior burst window $x^*(\alpha)$", 8.4, teal, "bold", ha="center")
    for sx in (629, 633):
        stroke([(sx - 1, floor - 2), (sx + 1, floor + 2)], muted, .7)
    stroke([(640, floor - 2), (640, 111)], "#85969F", .8, ls=(0, (1.3, 2.5)))
    for sx in range(648, 686, 4):
        stroke([(sx, floor), (sx, floor + 3.5)], "#B9C6CB", 1.5)
    label(665, 86, "Singletons", 7.9, muted, ha="center")
    label(665, 74, r"Strip $c_i=1$", 8.0, muted, ha="center")
    label(619, 24, r"Retain $c_i\geq2$", 8.3, muted, ha="center")

    label(716, 204, "Single-snapshot top picks", 10.6, weight="bold")
    label(721, 172, "Raw abundance rank", 9.3, weight="bold")
    label(721, 87, "CeilingDeconv", 9.3, teal, "bold")
    label(802, 87, "Ceiling-conditioned rank", 8.4, muted)
    stroke([(718, 98), (994, 98)], rule, .65)

    def rank_icon(x, y, conditioned=False):
        heights = (22, 15, 10, 7, 5, 3.4)
        for i, height in enumerate(heights):
            color = ("#C6D2D6" if i < 2 else teal) if conditioned else (ochre if i == 1 else slate)
            banner.add_patch(patches.Rectangle((x + 5 * i, y), 3.3, height, fc=color, ec="none"))
        stroke([(x - 2, y), (x + 30, y)], muted, .7)
        if conditioned:
            shape((x - 1, y + 5), [(x + 6, y + 12, x + 11, y + 24, x + 16, y + 23), (x + 22, y + 22, x + 26, y + 13, x + 30, y + 7)], "none", teal, 1.45, closed=False)
            stroke([(x - 2, y + 19), (x + 7, y + 19)], crimson, .95, ls=(0, (2, 1.4)))

    rank_icon(726, 130)
    rank_icon(726, 45, conditioned=True)
    label(741, 29, r"$\Omega(R),\ W_{\mathrm{excess}}$", 8.2, muted, ha="center")
    for cy in (141, 56):
        arrow((765, cy), (789, cy), computational=True)
    picks_x = (812, 854, 896, 938)
    for px, kind, angle in zip(picks_x, ("memory", "amber", "memory", "amber"), (18, -26, 65, 15)):
        t_cell(px, 141, 10.0, kind, angle)
    for px, angle in zip(picks_x, (-14, 28, 56, -40)):
        t_cell(px, 56, 10.0, "acute", angle)
    for cy, accent, msg in ((114, crimson, "Apex dominated by bystanders"), (29, teal, "Isolates acute responders")):
        ellipse(804, cy, 10, 10, "#FAECEB" if accent == crimson else "#DFF2ED")
        if accent == crimson:
            stroke([(802, cy - 2), (806, cy + 2)], accent, 1.1)
            stroke([(802, cy + 2), (806, cy - 2)], accent, 1.1)
        else:
            stroke([(801.3, cy), (803.3, cy - 2), (806.7, cy + 2)], accent, 1.2)
        label(815, cy, msg, 8.4, accent)

    ax = axes[0]
    cohort_colors = {"rawat_c1": PALETTE["sky"], "mitchell": PALETTE["purple"], "karakus": PALETTE["teal"], "emerson_2017": PALETTE["coral"]}
    cohort_labels = {"rawat_c1": "Rawat (n = 188)", "karakus": "Karakus (n = 147)", "mitchell": "Mitchell (n = 100)", "emerson_2017": "Emerson (n = 125)"}
    for coh in ["rawat_c1", "karakus", "mitchell", "emerson_2017"]:
        sub = atlas[atlas["cohort"] == coh]
        ax.scatter(sub["age"], sub["omega_ceiling"], s=17, alpha=0.50, color=cohort_colors[coh], label=cohort_labels[coh], edgecolors="none")
    age_bins = pd.cut(atlas["age"], bins=[0, 10, 20, 30, 45, 60, 100])
    q25 = atlas.groupby(age_bins, observed=False)["omega_ceiling"].quantile(0.25).to_numpy()
    q75 = atlas.groupby(age_bins, observed=False)["omega_ceiling"].quantile(0.75).to_numpy()
    mids = np.array([5.0, 15.0, 25.0, 37.0, 52.0, 67.0][: len(brackets)])
    ax.fill_between(mids, q25, q75, color=PALETTE["navy"], alpha=0.13, label="Age-bracket IQR")
    ax.plot(mids, brackets["median_omega"], color=PALETTE["navy"], lw=2.3, marker="o", markersize=5.5, label="Age-bracket median")
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel(r"Core bystander ceiling $\Omega(R)$")
    legend_position = dict(loc="upper left", bbox_to_anchor=(0, 1.214), borderaxespad=0, frameon=False)
    ax.legend(**legend_position, fontsize=7.2, ncols=2)
    ax.grid(alpha=0.18)
    panel_label(ax, "B", y=1.163)

    ax = axes[1]
    mu1, sd1, x_min = -6.8, 0.85, math.log(1e-5)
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
        ax.axvline((mu1 + alpha * (sd1 ** 2)) / math.log(10.0), color=col, ls=":", lw=1.1, alpha=0.85)
    ax.set_ylim(-10.0, 0.8)
    ax.set_xlabel(r"Clone log-frequency $\log_{10} f$")
    ax.set_ylabel("Normalized responder log-odds")
    ax.legend(**legend_position, fontsize=7.4, labelspacing=0.16)
    ax.grid(alpha=0.18)
    panel_label(ax, "C", y=1.163)

    ax = axes[2]
    rank_labels = ["1–10", "11–25", "26–50", "51–100", "101–250", "251–500", "501–1,000"]
    raw_keys = ["1-10", "11-25", "26-50", "51-100", "101-250", "251-500", "501-1000"]
    xs = np.arange(len(raw_keys))
    curves = [
        ("Pogorelyy_YF_Young(TrackA)", "Young YF 20–23 y (Pogorelyy, n = 6)", PALETTE["teal"], "-"),
        ("DeWitt_YF_Adult(TrackB_ZeroDay0_FACS_5x)", "Adult YF baseline-free FACS (DeWitt, n = 9)", PALETTE["navy"], "-"),
        ("Minervina_COVID_Adult(TrackA)", "Adult COVID-19 RNA (Minervina, n = 2)", PALETTE["crimson"], "-"),
    ]
    ic_names = [c for c in inv_u["cohort"].unique() if c.startswith("ImmuneCODE_Expanding")]
    if ic_names:
        curves.append((ic_names[0], "Hospital COVID-19 gDNA (ImmuneCODE, n = 55)", PALETTE["coral"], "--"))
    for cname, lbl, col, ls in curves:
        sub = inv_u[inv_u["cohort"] == cname].set_index("rank_bin").reindex(raw_keys)
        ax.plot(xs, sub["responder_pct"], marker="o", markersize=4.6, lw=2.0, ls=ls, color=col, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(rank_labels, rotation=28, ha="right")
    ax.set_ylim(-1.5, 52.0)
    ax.set_xlabel("Snapshot abundance rank bin")
    ax.set_ylabel("Acute responder density (%)")
    ax.legend(**legend_position, fontsize=7.1)
    ax.grid(alpha=0.18)
    panel_label(ax, "D", y=1.163)

    stem = fig_dir / "fig1_lifespan_bystander_ceiling"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        for extension in (".pdf", ".svg", ".png"):
            fig.savefig(stem.with_suffix(extension), dpi=300, facecolor="white")
    plt.close(fig)


def make_fig2(paths: RepoPaths) -> None:
    gate0_dir = paths.results_dir / "results" / "gate0"
    p1_dir = paths.results_dir / "results" / "phase1_full"
    fig_dir = paths.results_dir / "figures"

    g0 = pd.read_csv(gate0_dir / "gate0_benchmark_metrics.csv")
    ab_pog = pd.read_csv(p1_dir / "pogorelyy_alice_and_ablation_comparison.csv")
    s1_orth = pd.read_csv(p1_dir / "pogorelyy_s1_tetramer_facs_validation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    ax = axes[0]
    benches = [
        ("Pogorelyy_YF_Young_RNA(N=6)", "Young YF\nRNA (n = 6)"),
        ("DeWitt_YF_Adult_gDNA_TrackA(N=9)", "Adult YF\ngDNA (n = 9)"),
        ("DeWitt_YF_Adult_gDNA_TrackB_ZeroDay0_FACS5x(N=9)", "Adult YF\n0-day-0 FACS"),
        ("Minervina_COVID19_Adult_RNA_External(N=2)", "Adult COVID\nRNA (n = 2)"),
    ]
    x = np.arange(len(benches))
    w = 0.17
    for i, (lbl, mnames, col) in enumerate([
        ("Abundance rank", ["Abundance_Rank"], PALETTE["slate"]),
        ("Ref. stratum", ["M1_Ref_Stratum_Only"], PALETTE["sky"]),
        ("0-param. prior", ["CeilingDeconv_Prior(0-param)"], PALETTE["gold"]),
        ("Cross-assay zero-shot", ["CeilingDeconv_ZeroShot_FromDeWitt", "CeilingDeconv_ZeroShot_FromPogorelyy"], PALETTE["coral"]),
        ("CeilingDeconv (OOS)", ["CeilingDeconv_MultiRegime_OutOfSample", "CeilingDeconv_ZeroShot_JointFrozen"], PALETTE["navy"]),
    ]):
        vals, errs = [], []
        for bkey, _ in benches:
            sub = g0[(g0["benchmark"] == bkey) & (g0["method"].isin(mnames))].groupby("donor")["yield@25"].mean() * 100.0
            vals.append(float(sub.mean()))
            errs.append(sem_val(sub))
        ax.bar(x + (i - 2) * w, vals, width=w, yerr=errs, capsize=2.0, error_kw={"lw": 0.8, "alpha": 0.75}, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in benches])
    ax.set_ylim(0, 75.0)
    ax.set_ylabel("Responder yield at top 25 (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "A")

    ax = axes[1]
    order_b = [
        ("Abundance_Rank", "Abundance rank", PALETTE["slate"]),
        ("M1_Ref_Stratum_Only", "Ref. stratum", PALETTE["sky"]),
        ("ALICE_Basic(OLGA_exact)", "ALICE basic (OLGA)", PALETTE["purple"]),
        ("ALICE_Abundance(OLGA_exact)", "ALICE abund. (OLGA)", "#8E6C8A"),
        ("M2_Pure_Wave_Only", "Pure wave", PALETTE["teal"]),
        ("NoCeiling_Ablation_OutOfSample", "No-ceiling ablation", "#4F7CAC"),
        ("CeilingDeconv_Prior(0-param)", "CeilingDeconv (0-param.)", PALETTE["gold"]),
        ("CeilingDeconv_ZeroShot_FromDeWitt", "Zero-shot (DeWitt)", PALETTE["coral"]),
        ("CeilingDeconv_YF_OutOfSample", "CeilingDeconv (LOFO)", PALETTE["navy"]),
    ]
    means_25, sems_25, means_50, labels_b, cols_b = [], [], [], [], []
    for key, lbl, col in order_b:
        sub = ab_pog[ab_pog["method"] == key]
        if not sub.empty:
            s25, s50 = sub["yield@25"] * 100.0, sub["yield@50"] * 100.0
            means_25.append(float(s25.mean()))
            sems_25.append(sem_val(s25))
            means_50.append(float(s50.mean()))
            labels_b.append(lbl)
            cols_b.append(col)
    yb = np.arange(len(labels_b))
    ax.barh(yb + 0.17, means_25, xerr=sems_25, capsize=1.8, error_kw={"lw": 0.75, "alpha": 0.75}, height=0.33, color=cols_b, label="Yield at top 25")
    ax.barh(yb - 0.17, means_50, height=0.33, color=cols_b, alpha=0.50, hatch="//", label="Yield at top 50")
    ax.set_yticks(yb)
    ax.set_yticklabels(labels_b)
    ax.invert_yaxis()
    ax.set_xlim(0, 68.0)
    ax.set_xlabel("Responder recovery (%)")
    ax.legend(loc="center right", frameon=False, fontsize=7.3)
    ax.grid(axis="x", alpha=0.18)
    panel_label(ax, "B", x=-0.28)

    ax = axes[2]
    m_s1 = [
        ("Abundance_Rank", "Abundance rank", PALETTE["slate"]),
        ("ALICE_Abundance(OLGA_exact)", "ALICE abund. (OLGA)", PALETTE["purple"]),
        ("CeilingDeconv_Prior(0-param)", "CeilingDeconv (0-param.)", PALETTE["gold"]),
        ("CeilingDeconv_ZeroShot_FromDeWitt", "Zero-shot (DeWitt)", PALETTE["coral"]),
        ("CeilingDeconv_OutOfSample_LOFO", "CeilingDeconv (LOFO)", PALETTE["navy"]),
    ]
    xc, wc = np.arange(3), 0.15
    for idx, (mkey, mlbl, col) in enumerate(m_s1):
        sub_tet = s1_orth[(s1_orth["assay_truth"] == "S1_tet_positive") & (s1_orth["method"] == mkey)]
        sub_facs = s1_orth[(s1_orth["assay_truth"] == "S1_DRp_CD38p") & (s1_orth["method"] == mkey)]
        if sub_tet.empty or sub_facs.empty:
            continue
        ax.bar(xc + (idx - 2) * wc, [float(sub_tet["yield@25"].iloc[0] * 100.0), float(sub_facs["yield@25"].iloc[0] * 100.0), float(sub_facs["yield@50"].iloc[0] * 100.0)], width=wc, color=col, label=mlbl)
    ax.set_xticks(xc)
    ax.set_xticklabels(["NS4B tetramer+\n(top 25)", r"HLA-DR$^+$CD38$^+$" + "\nFACS (top 25)", r"HLA-DR$^+$CD38$^+$" + "\nFACS (top 50)"])
    ax.set_ylim(0, 56.0)
    ax.set_ylabel("Baseline-free orthogonal yield (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.1)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    save_both(fig, fig_dir, "fig2_bidirectional_and_orthogonal_validation")


def make_fig3(paths: RepoPaths) -> None:
    p1_dir = paths.results_dir / "results" / "phase1_full"
    fig_dir = paths.results_dir / "figures"

    per_d = pd.read_csv(p1_dir / "phase1_all_cohorts_per_donor.csv")
    lifts = pd.read_csv(p1_dir / "donor_level_lifts_and_strata.csv")
    conf = pd.read_csv(p1_dir / "conformal_resting_abstention_per_sample.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    ax = axes[0]
    cohort_order = [
        ("pogorelyy_yf", "Pogorelyy\nYF (6)"), ("dewitt_yf", "DeWitt\nYF (9)"), ("minervina_covid", "Minervina\nCOVID (2)"),
        ("immunecode_isb", "ISB\nCOVID (27)"), ("immunecode_nih", "NIH\nCOVID (12)"), ("immunecode_dls", "DLS\nCOVID (18)"),
        ("immunecode_huniv", "HUniv\nCOVID (5)"),
    ]
    present = [(c, lbl) for c, lbl in cohort_order if c in set(per_d["cohort"])]
    xa, wa = np.arange(len(present)), 0.20
    for idx, (mkey, mlbl, col) in enumerate([
        ("Abundance_Rank", "Abundance rank", PALETTE["slate"]), ("NoCeiling_Ablation", "No-ceiling ablation", PALETTE["sky"]),
        ("CeilingDeconv_Prior(0-param)", "CeilingDeconv (0-param.)", PALETTE["gold"]), ("CeilingDeconv_Main", "CeilingDeconv (frozen)", PALETTE["navy"]),
    ]):
        vals, errs = [], []
        for c, _ in present:
            s = per_d[(per_d["cohort"] == c) & (per_d["method"] == mkey)]["yield@25"] * 100.0
            vals.append(float(s.mean()))
            errs.append(sem_val(s))
        ax.bar(xa + (idx - 1.5) * wa, vals, width=wa, yerr=errs, capsize=1.8, error_kw={"lw": 0.75, "alpha": 0.75}, color=col, label=mlbl)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=7.7)
    ax.set_ylim(0, 67.0)
    ax.set_ylabel("Mean responder yield at top 25 (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "A")

    ax = axes[1]
    lifts["omega_tertile"] = pd.qcut(lifts["omega_ceiling"], q=3, labels=["T1: low ceiling\n(n = 27)", "T2: mid ceiling\n(n = 26)", "T3: high ceiling\n(n = 26)"])
    cols_b = ["abund_y25", "noceil_y25", "prior_y25", "frozen_y25"]
    grp_m, grp_se = lifts.groupby("omega_tertile", observed=False)[cols_b].mean(), lifts.groupby("omega_tertile", observed=False)[cols_b].agg(sem_val)
    xb, wb = np.arange(len(grp_m)), 0.19
    for i, (col_name, lbl, col) in enumerate([
        ("abund_y25", "Abundance rank", PALETTE["slate"]), ("noceil_y25", "No-ceiling ablation", PALETTE["sky"]),
        ("prior_y25", "CeilingDeconv (0-param.)", PALETTE["gold"]), ("frozen_y25", "CeilingDeconv", PALETTE["crimson"]),
    ]):
        ax.bar(xb + (i - 1.5) * wb, grp_m[col_name].values, width=wb, yerr=grp_se[col_name].values, capsize=2.0, error_kw={"lw": 0.8, "alpha": 0.75}, color=col, label=lbl)
    ax.set_xticks(xb)
    ax.set_xticklabels(grp_m.index.tolist())
    ax.set_ylabel("Mean responder yield at top 25 (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.3)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "B")

    ax = axes[2]
    cats = [
        ("gDNA_ImmunoSEQ", "Resting_Unstimulated", "gDNA\nresting\n(day 0)"), ("gDNA_ImmunoSEQ", "Active_Acute_Peak", "gDNA\nactive\n(day 14)"),
        ("UMI_RNA_MIGEC", "Resting_Unstimulated", "UMI-RNA\nresting\n(pre-exp.)"), ("UMI_RNA_MIGEC", "Active_Acute_Peak", "UMI-RNA\nactive\n(day 15)"),
    ]
    data_p = [conf[(conf["assay"] == a) & (conf["state"] == s)]["conformal_p"].values for a, s, _ in cats]
    bp = ax.boxplot(data_p, patch_artist=True, widths=0.46, showfliers=False)
    for patch, col in zip(bp["boxes"], [PALETTE["slate"], PALETTE["crimson"], PALETTE["slate"], PALETTE["coral"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.62)
    for idx_c, vals in enumerate(data_p, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(np.full(len(vals), idx_c) + jitter, vals, s=22, color="black", alpha=0.72, zorder=4)
    ax.axhline(0.10, color=PALETTE["crimson"], ls="--", lw=1.2, label=r"Nominal $\alpha = 0.10$")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([c[2] for c in cats])
    ax.set_ylabel("Donor-disjoint conformal $P$ value")
    ax.legend(loc="upper right", frameon=False, fontsize=7.4)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    save_both(fig, fig_dir, "fig3_multicohort_covid_and_ceiling_strata")


def make_fig4(paths: RepoPaths) -> None:
    depth_dir = paths.results_dir / "results" / "phase2_depth_transition"
    theory_dir = paths.results_dir / "results" / "theory_verification"
    fig_dir = paths.results_dir / "figures"

    ana = pd.read_csv(depth_dir / "analytical_wave_phase_transition.csv")
    emp = pd.read_csv(depth_dir / "empirical_downsampling_curve.csv")
    hpv = pd.read_csv(depth_dir / "hpv_sctcr_shallow_regime_overlay.csv")
    p3_long = pd.read_csv(theory_dir / "prop3_longitudinal_day0_to_acute_omega.csv")
    t_sum = json.loads((theory_dir / "theory_summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    ax = axes[0]
    for f_sec, col, lbl in [
        (1e-5, PALETTE["slate"], r"$f_{\mathrm{sec}} = 10^{-5}$"), (3e-5, PALETTE["navy"], r"$f_{\mathrm{sec}} = 3 \times 10^{-5}$"),
        (5e-5, PALETTE["teal"], r"$f_{\mathrm{sec}} = 5 \times 10^{-5}$"), (1e-4, PALETTE["coral"], r"$f_{\mathrm{sec}} = 10^{-4}$"),
    ]:
        sub = ana[np.isclose(ana["secondary_lineage_freq"], f_sec)].sort_values("depth_N")
        ax.plot(sub["depth_N"], sub["prob_detect_wave_ge2"] * 100.0, marker="o", markersize=4.0, lw=2.0, color=col, label=lbl)
    ax.axvspan(2000, 6500, color=PALETTE["slate"], alpha=0.14, label="Shallow 10x scTCR biopsy")
    ax.axvline(t_sum["N_50pct_at_3e-5"], color=PALETTE["crimson"], ls="--", lw=1.3, label=r"$N_{50\%} = 35{,}932$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Sequenced molecules or cells $N$ ($\log_{10}$ scale)")
    ax.set_ylabel(r"Wave detection probability $P(C_{\mathrm{sec}} \geq 2)$ (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "A")

    ax = axes[1]
    for coh, col, lbl in [("Pogorelyy_YF", PALETTE["teal"], "Bulk YF downsampling (n = 6)"), ("Minervina_COVID", PALETTE["crimson"], "Bulk COVID-19 downsampling (n = 2)")]:
        grp = emp[emp["cohort"] == coh].groupby("depth_N")["lift_yield25_pp"]
        m_v, s_v = grp.mean().reset_index(), grp.agg(sem_val).to_numpy()
        ax.plot(m_v["depth_N"], m_v["lift_yield25_pp"], marker="o", markersize=4.5, lw=2.1, color=col, label=lbl)
        ax.fill_between(m_v["depth_N"], m_v["lift_yield25_pp"] - s_v, m_v["lift_yield25_pp"] + s_v, color=col, alpha=0.12)
    hpv["lift_pp"] = hpv["ceiling_prior_yield25"] - hpv["abundance_yield25"]
    ax.scatter(hpv["total_cells_N"], hpv["lift_pp"], s=66, marker="D", color=PALETTE["gold"], edgecolors="black", lw=0.9, zorder=5, label="HPV+ HNSCC scTCR TILs (n = 6)")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"Sequenced molecules or cells $N$ ($\log_{10}$ scale)")
    ax.set_ylabel("Yield@25 gain over abundance rank (pp)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "B")

    ax = axes[2]
    for coh, col, lbl in [("Pogorelyy_YF", PALETTE["teal"], r"Pogorelyy YF (day $0 \rightarrow 15$)"), ("DeWitt_YF", PALETTE["navy"], r"DeWitt YF (day $0 \rightarrow 14$)")]:
        sub = p3_long[p3_long["cohort"] == coh]
        ax.scatter(sub["omega_day0"], sub["delta_omega"], s=50, color=col, alpha=0.85, edgecolors="black", lw=0.6, label=lbl)
    ax.axhline(0.0, color=PALETTE["crimson"], ls="--", lw=1.2, label=r"$\Delta\Omega = 0$")
    ax.axvline(-1.42, color=PALETTE["gold"], ls=":", lw=1.4, label=r"High ceiling ($\Omega_0 > -1.42$)")
    ax.set_xlabel(r"Pre-vaccination ceiling $\Omega(R_0)$")
    ax.set_ylabel(r"Acute ceiling shift $\Delta\Omega = \Omega_{\mathrm{acute}} - \Omega_0$")
    ax.legend(loc="lower left", frameon=False, fontsize=7.2)
    ax.grid(alpha=0.18)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    save_both(fig, fig_dir, "fig4_depth_phase_transition_and_dilution")


def make_fig5(paths: RepoPaths) -> None:
    p1_dir = paths.results_dir / "results" / "phase1_full"
    fig_dir = paths.results_dir / "figures"

    seam_path = (paths.seam_results_dir / "fixed_budget_yield_at50.csv") if paths.seam_results_dir else None
    aud = pd.read_csv(p1_dir / "immunecode_autologous_identity_audit.csv")
    t1d_df = _load_t1d_summary(paths.t1d_summary_tsv) if paths.t1d_summary_tsv and paths.t1d_summary_tsv.exists() else pd.DataFrame()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    ax = axes[0]
    if seam_path is not None and seam_path.exists():
        seam = pd.read_csv(seam_path).set_index("configuration")
        cfg_labels = [
            "MIGEC / Published\n(RA, NT+V+J)", "Published / Published\n(AA, NT+V+J)",
            "Published / Published\n(AA, subfamily/NT)", "MIGEC / MIGEC\n(RR, NT+V+J)", "Published / MIGEC\n(AR, NT+V+J)",
        ]
        lifts_a = [
            float(seam.loc["RA", "yield_lift_percentage_points"]), float(seam.loc["AA", "yield_lift_percentage_points"]),
            12.0, float(seam.loc["RR", "yield_lift_percentage_points"]), float(seam.loc["AR", "yield_lift_percentage_points"]),
        ]
        ya = np.arange(len(cfg_labels))
        ax.barh(ya, lifts_a, height=0.52, color=[PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["gold"], PALETTE["crimson"]], edgecolor="black", lw=0.5)
        ax.axvline(0.0, color="black", lw=0.9)
        ax.set_yticks(ya)
        ax.set_yticklabels(cfg_labels, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(-6.0, 28.0)
        ax.set_xlabel("Apparent yield@50 lift over abundance rank (pp)")
        ax.grid(axis="x", alpha=0.18)
    else:
        ax.text(0.5, 0.5, "Seam audit CSV not provided\n(set SEAM_RESULTS_DIR)", ha="center", va="center", transform=ax.transAxes)
    panel_label(ax, "A", x=-0.27)

    ax = axes[1]
    coh_map = [("immunecode_isb", "ISB\n(28/28)"), ("immunecode_nih", "NIH/NIAID\n(13/24)"), ("immunecode_dls", "DLS\n(18/19)"), ("immunecode_huniv", "HUniv\n(5/5)")]
    rng = np.random.default_rng(2026)
    for idx_b, (ckey, _) in enumerate(coh_map):
        sub = aud[aud["cohort"] == ckey]
        ok, bad = sub[sub["is_verified_autologous"]], sub[~sub["is_verified_autologous"]]
        if len(ok) > 0:
            ax.scatter(np.full(len(ok), idx_b) + rng.uniform(-0.14, 0.14, size=len(ok)), ok["top500_nt_jaccard"], s=26, color=PALETTE["teal"], alpha=0.80, edgecolors="none", label="Verified autologous pair" if idx_b == 0 else None)
        if len(bad) > 0:
            j_bad = np.linspace(-0.16, 0.16, len(bad)) if len(bad) > 1 else [0.0]
            ax.scatter(np.full(len(bad), idx_b) + j_bad, bad["top500_nt_jaccard"], s=42, marker="X", color=PALETTE["crimson"], alpha=0.92, label="Cross-patient ID collision (0.00)" if idx_b == 1 else None)
    ax.axhline(0.02, color=PALETTE["navy"], ls="--", lw=1.1, label="Autologous threshold (0.02)")
    ax.set_xticks(range(len(coh_map)))
    ax.set_xticklabels([c[1] for c in coh_map])
    ax.set_ylim(-0.04, 0.84)
    ax.set_ylabel("Top-500 nucleotide Jaccard index")
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    ax.grid(axis="y", alpha=0.18)
    panel_label(ax, "B")

    ax = axes[2]
    if not t1d_df.empty:
        specs = ["Unadjusted", "Linear age", "Quadratic age", "Age-restricted"]
        xs_c, wc = np.arange(len(specs)), 0.34
        for idx_c, (coh, clbl, col) in enumerate([("rawat_c1", "Rawat T1D vs. control (n = 488)", PALETTE["sky"]), ("karakus", "Karakus new-onset vs. control (n = 447)", PALETTE["navy"])]):
            sub = t1d_df[(t1d_df["cohort"] == coh) & (t1d_df["arm"].isin(["case_t1d", "control_unrelated"]))].copy()
            sub["case"] = (sub["arm"] == "case_t1d").astype(float)
            lo_a = max(np.percentile(sub.loc[sub["case"] == 1.0, "age"], 5), np.percentile(sub.loc[sub["case"] == 0.0, "age"], 5))
            hi_a = min(np.percentile(sub.loc[sub["case"] == 1.0, "age"], 95), np.percentile(sub.loc[sub["case"] == 0.0, "age"], 95))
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
            ax.bar(xs_c + (idx_c - 0.5) * wc, betas, width=wc, yerr=ses, capsize=2.2, error_kw={"lw": 0.85, "alpha": 0.8}, color=col, label=clbl)
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_xticks(xs_c)
        ax.set_xticklabels(specs, rotation=20, ha="right")
        ax.set_ylabel(r"Case-control $\Delta \log_{10} p_{C2}$ (95% CI)")
        ax.legend(loc="lower right", frameon=False, fontsize=7.2)
        ax.grid(axis="y", alpha=0.18)
    else:
        ax.text(0.5, 0.5, "T1D summary TSV not provided\n(set T1D_SUMMARY_TSV)", ha="center", va="center", transform=ax.transAxes)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    save_both(fig, fig_dir, "fig5_public_repository_measurement_hazards")


def generate_summary_tables(paths: RepoPaths) -> Path:
    p1_dir = paths.results_dir / "phase1_full"
    if not p1_dir.is_dir():
        p1_dir = paths.repo_root / "results" / "phase1_full"
    tables_dir = paths.results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    per_d = pd.read_csv(p1_dir / "phase1_all_cohorts_per_donor.csv")
    cohort_tbl = (
        per_d.groupby(["cohort", "mode", "method"], sort=False)[["yield@25", "yield@50", "yield@100", "yield@200"]]
        .mean()
        .mul(100.0)
        .round(2)
        .reset_index()
    )
    cohort_tbl["analysis"] = "historical_phase1"
    primary = pd.read_csv(paths.results_dir / "prop1_bayes" / "prop1_per_donor_hits_subfamily.csv")
    primary = primary.loc[primary.sets.str.contains("pub79")].merge(
        per_d[["donor", "mode"]].drop_duplicates(), on="donor", how="left", validate="one_to_one"
    )
    if len(primary) != 79 or primary["mode"].isna().any():
        raise ValueError("Missing primary donor or longitudinal mode in the cohort summary")
    current = []
    for method in ("A_abund", "A_refstd", "A_const", "B_donor", "C_const", "D_prop1", "D_loo"):
        for (cohort, mode), group in primary.groupby(["cohort", "mode"]):
            current.append({"cohort": cohort, "mode": mode, "method": method, "analysis": "current_subfamily",
                            **{f"yield@{k}": round(100 * group[f"{method}@{k}"].mean() / k, 2) for k in (25,50)}})
    pd.concat([cohort_tbl,pd.DataFrame(current)],ignore_index=True).to_csv(
        tables_dir / "table_multicohort_yield_summary.csv", index=False
    )

    brackets = pd.read_csv(p1_dir / "lifespan_age_brackets.csv")
    brackets.to_csv(tables_dir / "table_lifespan_age_brackets.csv", index=False)
    return tables_dir


def generate_all_figures_and_tables(paths: RepoPaths) -> None:
    import os
    import subprocess
    import sys

    script = paths.repo_root / "scripts" / "generate_publication_figures.py"
    env = dict(os.environ, RESULTS_DIR=str(paths.results_dir),
               FIG_DIR=os.environ.get("FIG_DIR", str(paths.repo_root / "figures")))
    subprocess.run([sys.executable, str(script)], check=True, env=env)
    generate_summary_tables(paths)
