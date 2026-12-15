"""Command-line interface to DecrowdTCR."""

import argparse
import json
import math
from pathlib import Path

from . import compute_omega, plot_decrowd, score_repertoire
from .repertoire import UNITS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="decrowdtcr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Rank clones in a single repertoire")
    score.add_argument("input")
    score.add_argument("--assay", choices=("gdna", "rna"), default="gdna")
    score.add_argument("--out", required=True, help="Output TSV path")
    score.add_argument("--unit", choices=UNITS, default="subfamily")
    score.add_argument("--top-k", type=int, default=1500)
    score.add_argument("--k-core", type=int, default=1000)
    score.add_argument("--plot", help="Save the repertoire diagnostic as PNG, PDF or SVG")
    score.add_argument("--top-n", type=int, default=25, help="Picks to highlight in the diagnostic (default: 25)")
    omega = commands.add_parser("omega", help="Compute dominant-clone concentration")
    omega.add_argument("input")
    omega.add_argument("--k-core", type=int, default=1000)
    omega.add_argument("--json", action="store_true", help="Write all core metrics as JSON")
    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            if args.top_n < 1:
                raise ValueError("--top-n must be a positive integer")
            if args.plot and Path(args.plot).resolve() == Path(args.out).resolve():
                raise ValueError("--plot and --out require distinct paths")
            out = score_repertoire(args.input, assay=args.assay, unit=args.unit,
                                   k_core=args.k_core, top_k_cand=args.top_k)
            if args.plot:
                from matplotlib import pyplot as plt

                fig, _ = plot_decrowd(out, top_n=args.top_n, out_path=args.plot)
                plt.close(fig)
            out.to_csv(args.out, sep="\t", index=False)
        else:
            metrics = compute_omega(args.input, k_core=args.k_core)
            if args.json:
                print(json.dumps({k: v if math.isfinite(v) else None for k, v in metrics.items()},
                                 allow_nan=False))
            else:
                print(metrics["omega_ceiling"])
    except (ValueError, OSError) as err:
        parser.exit(2, f"decrowdtcr: {err}\n")


if __name__ == "__main__":
    main()
