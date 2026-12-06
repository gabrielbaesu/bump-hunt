"""
TOY MONTE CARLO for bump_hunt_lr.py  -  GLOBAL p-value of the likelihood ratio
============================================================================

WHAT THIS SCRIPT DOES
---------------------
It is the same procedure as toy_montecarlo.py (version 1), applied to the
new test. bump_hunt_lr.py gives, for each histogram, Z_max = sqrt(q_max),
the LOCAL significance of the best position. Since it is the maximum over
all positions (and in addition mu and sigma are free), even background
alone produces Z_max of 2-3: this is the look-elsewhere effect. To know how
rare a given Z_max really is:

  for each histogram
    1. background model B_i: the smooth GP curve over the whole histogram
       (exactly as in toy_montecarlo.py);
    2. N_TOY times: toy n_i ~ Poisson(B_i) in each bin, then the SAME
       scan as bump_hunt_lr.py -> Z_max of the toy;
    3. p_glob = (#toys with Z_max >= observed Z_max) / N_TOY
       Z_glob = Phi^-1(1 - p_glob).

In addition, for each toy we store q at ONE fixed position (the central
bin): there is no look-elsewhere on the position there, and its
distribution is compared with the prediction of Wilks' theorem (see the
PDF).

On the training set (known labels) we also check the rule "p_glob <= 0.05"
and the fraction of false positives corresponding to the threshold chosen
on the training set by bump_hunt_lr.py.

It does not modify any existing file: it imports bump_hunt_gp.py and
bump_hunt_lr.py and uses their functions.

HOW TO USE IT
-------------
    python toy_montecarlo_lr.py
Time: about 50 minutes on 4 cores (it uses all available cores).
Results in results_toy_lr/.
"""

import os
# One linear algebra thread per process: the parallel processes are
# already one per core.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

import bump_hunt_gp as v1
import bump_hunt_lr as v2

warnings.filterwarnings("ignore")

N_TOY_BLACKBOX = 1000
N_TOY_TRAINING = 100
SEED = 54321
RESULTS_FOLDER = v2.FOLDER / "results_toy_lr"

# Threshold found by bump_hunt_lr.py on the training set (printed on screen
# and saved in results_lr/training_comparison.csv). If you rerun
# bump_hunt_lr.py with different parameters, update this number.
TRAINING_THRESHOLD = 3.31


def background_model(counts):
    """Smooth background curve (expected events per bin): mean of the GP
    conditioned on ALL bins. Identical to toy_montecarlo.py."""
    x, y, var_y, y_mean = v1.prepare_gp_data(counts)
    kernel = v1.learn_hyperparameters(x, y, var_y)
    all_bins = np.ones(len(counts), dtype=bool)
    mu, _ = v1.predict_background(x, y, var_y, kernel, all_bins, all_bins)
    return np.exp(mu + y_mean)


def one_toy(args):
    """Generates ONE background-only toy and runs the version 2 scan on
    it. Returns Z_max and q in the central bin."""
    B, seed = args
    rng = np.random.default_rng(seed)
    toy = rng.poisson(B).astype(float)
    # ln(0) does not exist (the GP works on ln N): an empty bin becomes 1 event.
    # With B_i >= ~10 this almost never happens.
    toy = np.maximum(toy, 1.0)
    Z_loc, _, _ = v2.scan(toy)
    center = len(toy) // 2
    return Z_loc.max(), Z_loc[center] ** 2


def global_p_value(z_toy, z_obs):
    """Fraction of toys with Z_max >= the observed one, with its binomial
    error sqrt(p(1-p)/n). If no toy reaches it, the 95% upper limit is
    given: p < 3/n."""
    n = len(z_toy)
    k = int(np.sum(z_toy >= z_obs))
    p = k / n
    error = np.sqrt(p * (1 - p) / n)
    p_lim = p if k > 0 else 3.0 / n
    return k, p, error, p_lim


def main():
    RESULTS_FOLDER.mkdir(exist_ok=True)
    with Pool() as pool:
        for name, file, n_toy in [("blackbox", v1.FILE_BLACKBOX, N_TOY_BLACKBOX),
                                  ("training", v1.FILE_TRAINING, N_TOY_TRAINING)]:
            print(f"\n{name.upper()}: {n_toy} toys per histogram", flush=True)
            histograms = v1.read_histograms(file)
            rows, all_z, all_q = [], {}, {}
            for j, histo in enumerate(histograms):
                Z_loc, _, _ = v2.scan(histo["counts"])
                z_obs = Z_loc.max()
                B = background_model(histo["counts"])
                seeds = [(B, SEED + 100000 * j + k) for k in range(n_toy)]
                res = np.array(pool.map(one_toy, seeds, chunksize=5))
                z_toy, q_center = res[:, 0], res[:, 1]
                all_z[histo["id"]] = z_toy
                all_q[histo["id"]] = q_center
                k, p, err, p_lim = global_p_value(z_toy, z_obs)
                rows.append({
                    "hist_id": histo["id"], "label": histo["label"],
                    "n_bin": len(histo["counts"]), "Z_max": round(z_obs, 3),
                    "p_loc": norm.sf(z_obs), "n_toy": n_toy, "toys_above": k,
                    "p_glob": p, "err_p_glob": err,
                    "Z_glob": round(norm.isf(p_lim), 3), "limit_only": k == 0,
                    # fraction of (background-only) toys above the training
                    # threshold = false positive probability for THIS background
                    "fraction_toys_above_threshold": np.mean(z_toy > TRAINING_THRESHOLD),
                    "Zmax_toy_median": round(np.median(z_toy), 3),
                    "Zmax_toy_95": round(np.quantile(z_toy, 0.95), 3),
                })
                print(f"  {histo['id']}: Z_max={z_obs:5.2f}  toys above={k:4d}/{n_toy}"
                      f"  p_glob={p:.4f}  Z_glob={norm.isf(p_lim):4.2f}"
                      f"{'(lim)' if k == 0 else ''}", flush=True)
            table = pd.DataFrame(rows)
            table.to_csv(RESULTS_FOLDER / f"toy_{name}.csv", index=False)
            np.savez(RESULTS_FOLDER / f"toy_{name}_zmax.npz", **all_z)
            np.savez(RESULTS_FOLDER / f"toy_{name}_q_center.npz", **all_q)

            if name == "training":
                # Rule calibrated with the toys: bump if p_glob <= 0.05.
                lab = table["label"].to_numpy()
                prev = table["p_glob"].to_numpy() <= 0.05
                print(f"\n  Rule p_glob <= 0.05 on the training set: accuracy "
                      f"{np.mean(prev == lab):.0%}  (FP {np.sum(prev & (lab == 0))}/50,"
                      f" FN {np.sum(~prev & (lab == 1))}/50)")


if __name__ == "__main__":
    main()
