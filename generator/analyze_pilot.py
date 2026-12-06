"""
==========================================================================
 PILOT: DO THE GENERATED DATA RESEMBLE THE CHALLENGE?
==========================================================================

New file. Compares the distributions of Z_max (v1 and v2) on the generated
histograms with those of the real training set (results_lr/training_Zmax.csv),
separately for label 0 (background only) and label 1 (signal with Z 4-6).
It also prints: false positives at the training thresholds, AUC, loss
with respect to the "oracle" Z true_z, accuracy of the position and where
the false positives fall (relative position c / (n_bin - 1): 0 = start,
1 = end).

Usage (from the project folder):
  python generator/analyze_pilot.py --name pilot
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
THRESHOLDS = {"v1": 2.96, "v2": 3.31}   # thresholds chosen on the real training set


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="pilot")
    a = p.parse_args()
    base = PROJECT_FOLDER / "generated_data" / a.name

    d = pd.read_csv(base / "results_v1_v2.csv").merge(
        pd.read_csv(base / "truth.csv"), on=["hist_id", "label", "n_bin"])
    real = pd.read_csv(PROJECT_FOLDER / "results_lr" / "training_Zmax.csv")

    print(f"{len(d)} generated histograms, {int(d.label.sum())} with signal\n")
    print("Comparison of the Z_max distributions (generated vs real training set)")
    for lab in (0, 1):
        for m in ("v1", "v2"):
            g = d.loc[d.label == lab, f"Z_max_{m}"]
            r = real.loc[real.label == lab, f"Z_max_{m}"]
            print(f"  label {lab} {m}: median {g.median():.2f} vs {r.median():.2f}"
                  f"   90th perc. {g.quantile(.9):.2f} vs {r.quantile(.9):.2f}"
                  f"   above threshold {np.mean(g > THRESHOLDS[m]):.0%} vs {np.mean(r > THRESHOLDS[m]):.0%}"
                  f"   KS p = {ks_2samp(g, r).pvalue:.2f}")

    print("\nPerformance on the generated data (training thresholds)")
    s = d[d.label == 1]
    for m in ("v1", "v2"):
        prev = d[f"Z_max_{m}"] > THRESHOLDS[m]
        c = s[f"c_{m}"]
        print(f"  {m}: accuracy {np.mean(prev == d.label):.1%}  "
              f"AUC {roc_auc_score(d.label, d[f'Z_max_{m}']):.3f}  "
              f"false positives {prev[d.label == 0].mean():.1%}  "
              f"efficiency {prev[d.label == 1].mean():.1%}  "
              f"Z_max - true_z (median) {np.median(s[f'Z_max_{m}'] - s.injected_true_z):+.2f}  "
              f"peak within 2 bins {np.mean(abs(c - s.injected_bin) <= 2):.0%}")

    # where do the false positives fall?
    b = d[d.label == 0].copy()
    print("\nPosition of the false positives (fraction in the last 15% of the bins)")
    for m in ("v1", "v2"):
        pos = b[f"c_{m}"] / (b.n_bin - 1)
        fp = b[f"Z_max_{m}"] > THRESHOLDS[m]
        print(f"  {m}: {fp.sum()} false positives, {np.mean(pos[fp] > 0.85):.0%} "
              f"in the high-mass tail (for all backgrounds: {np.mean(pos > 0.85):.0%})")

    # ---------------- plot ----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    bins = np.linspace(1, 8, 29)
    for k, m in enumerate(("v1", "v2")):
        for lab, col in ((0, "tab:blue"), (1, "tab:orange")):
            ax[k].hist(d.loc[d.label == lab, f"Z_max_{m}"], bins, density=True,
                       histtype="stepfilled", alpha=.35, color=col,
                       label=f"generated, label {lab}")
            ax[k].hist(real.loc[real.label == lab, f"Z_max_{m}"], bins,
                       density=True, histtype="step", lw=2, color=col,
                       label=f"real training set, label {lab}")
        ax[k].axvline(THRESHOLDS[m], color="k", ls="--", label=f"threshold {THRESHOLDS[m]}")
        ax[k].set_xlabel(f"Z_max {m}")
        ax[k].set_title(f"{m}: generated vs real")
        ax[k].legend(fontsize=8)
    for m, col in (("v1", "tab:green"), ("v2", "tab:red")):
        fp = b[f"Z_max_{m}"] > THRESHOLDS[m]
        ax[2].hist(b.loc[fp, f"c_{m}"] / (b.loc[fp, "n_bin"] - 1),
                   np.linspace(0, 1, 11), histtype="step", lw=2, color=col,
                   label=f"false positives {m}")
    ax[2].set_xlabel("relative position of the peak found (0 = start, 1 = end)")
    ax[2].set_title("where the false positives fall (generated backgrounds)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(base / "pilot_comparison.png", dpi=130)
    print(f"\n> plot in {base / 'pilot_comparison.png'}")


if __name__ == "__main__":
    main()
