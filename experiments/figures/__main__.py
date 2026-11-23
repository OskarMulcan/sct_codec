"""Co-authored with Claude Opus 5.5

    Draws the thesis figures from the newest result CSV of each experiment into results/figures/<ID>.pdf.

    python -m experiments.figures           every figure
    python -m experiments.figures D         the figures of one group
    python -m experiments.figures B1        one figure

The PDF names stay fixed so the thesis can include them by path; each PDF's metadata names the CSVs it was drawn from.
"""
import argparse

from experiments.figures import group_b, group_c, group_d, style
from experiments.run import select

FIGURES = {**group_b.FIGURES, **group_c.FIGURES, **group_d.FIGURES}


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the thesis figures")
    parser.add_argument("target", nargs="?", default="all", help="'all' (default), B, C, D, or a figure id such as D1")
    args = parser.parse_args()
    # a figure id also picks its variants: D1 draws D1 and D1_mdct
    variants = [name for name in FIGURES if name.startswith(args.target + "_")]
    try:
        chosen = ([args.target] if args.target in FIGURES else []) + variants if variants else select(args.target, list(FIGURES))
    except ValueError as error:
        parser.error(str(error))
    for name in chosen:
        try:
            fig, sources = FIGURES[name]()
        except FileNotFoundError as error:
            print(f"{name}: skipped, {error}")
            continue
        try:
            print(f"{name}: {style.save(fig, name, sources)}")
        except OSError as error:
            print(f"{name}: not saved, {error}")


if __name__ == "__main__":
    main()
