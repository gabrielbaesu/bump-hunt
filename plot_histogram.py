"""Displays one or more histograms of the Bump Hunt Challenge.

Usage:
    python plot_histogram.py download/training.csv train_001
    python plot_histogram.py download/black_box.csv blackbox_001 blackbox_002
    python plot_histogram.py download/training.csv --list
    python plot_histogram.py download/training.csv train_001 --save plot.png

If you give no hist_id, the first one in the file is shown.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_hist(ax, h, title=None):
    """Draws a histogram with variable-width bins, with sqrt(N) error bars."""
    h = h.sort_values("bin_low")
    low = h["bin_low"].to_numpy()
    high = h["bin_high"].to_numpy()
    counts = h["counts"].to_numpy()
    centers = 0.5 * (low + high)

    edges = np.append(low, high[-1])
    ax.stairs(counts, edges, color="steelblue", linewidth=1.2)
    ax.errorbar(centers, counts, yerr=np.sqrt(counts), fmt="none",
                ecolor="gray", elinewidth=0.8, capsize=0)

    ax.set_xlabel("Invariant mass [GeV]")
    ax.set_ylabel("Events per bin")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")

    if title is None:
        title = h["hist_id"].iloc[0]
        if "label" in h.columns:
            title += f"  (label = {h['label'].iloc[0]})"
    ax.set_title(f"{title}  |  {len(h)} bin")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", help="training.csv or black_box.csv")
    p.add_argument("hist_ids", nargs="*", help="one or more hist_id to draw")
    p.add_argument("--list", action="store_true", help="list the available hist_id")
    p.add_argument("--linear", action="store_true", help="linear y axis instead of logarithmic")
    p.add_argument("--save", metavar="FILE", help="save to file instead of showing the window")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    ids = list(df["hist_id"].unique())

    if args.list:
        print("\n".join(ids))
        return

    selected = args.hist_ids or ids[:1]
    missing = [i for i in selected if i not in ids]
    if missing:
        raise SystemExit(f"hist_id not found: {missing}. Use --list to see the available ones.")

    fig, axes = plt.subplots(len(selected), 1, figsize=(10, 4 * len(selected)), squeeze=False)
    for ax, hid in zip(axes[:, 0], selected):
        plot_hist(ax, df[df["hist_id"] == hid])
        if args.linear:
            ax.set_yscale("linear")
    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"Saved to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
