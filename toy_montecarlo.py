"""
TOY MONTE CARLO for bump_hunt_gp.py  -  GLOBAL p-value and look-elsewhere effect
==============================================================================

WHAT THIS SCRIPT DOES
---------------------
bump_hunt_gp.py gives, for each histogram, Z_max = the LOCAL significance
of the best window. But Z_max is the maximum over ~100 windows, so even
background alone produces Z_max of 2-3 (look-elsewhere effect).
Here we measure HOW OFTEN background alone produces a given Z_max:

  for each histogram
    1. background model B_i: the smooth GP curve over the whole histogram;
    2. N_TOY times: toy n_i ~ Poisson(B_i) in each bin, then the SAME
       identical scan as bump_hunt_gp.py -> Z_max of the toy;
    3. p_glob = (#toys with Z_max >= observed Z_max) / N_TOY
       Z_glob = Phi^-1(1 - p_glob)

We do this on the 10 black box histograms (N_TOY_BLACKBOX toys each) and,
as a check of the method, on the 100 training histograms (N_TOY_TRAINING
toys each): if the toys describe the background well, the p-values of the
background-only histograms (label 0) must be uniformly distributed between
0 and 1.

It does not modify bump_hunt_gp.py: it imports it and uses its functions.

HOW TO USE IT
-------------
    pip install numpy pandas matplotlib scikit-learn scipy
    python toy_montecarlo.py
Time: about 30 minutes on 4 cores (it uses all available cores).
Results in results_toy/.
"""

import os
# Each process uses a single thread for linear algebra: the parallel
# processes are already one per core, and more threads per process slow them down.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

import bump_hunt_gp as bh

warnings.filterwarnings("ignore")

N_TOY_BLACKBOX = 2000
N_TOY_TRAINING = 200
SEED = 12345
RESULTS_FOLDER = bh.FOLDER / "results_toy"


def background_model(counts):
    """Smooth background curve B_i (expected events per bin) estimated by the
    GP using ALL bins."""
    x, y, var_y, y_mean = bh.prepare_gp_data(counts)
    kernel = bh.learn_hyperparameters(x, y, var_y)
    all_bins = np.ones(len(counts), dtype=bool)
    mu, _ = bh.predict_background(x, y, var_y, kernel, all_bins, all_bins)
    return np.exp(mu + y_mean)


def zmax_toy(args):
    """Generates ONE background-only toy and runs the scan on it."""
    B, seed = args
    rng = np.random.default_rng(seed)
    toy = rng.poisson(B).astype(float)
    # ln(0) does not exist: with B_i >= ~10 this almost never happens, but to
    # be safe an empty bin is set to 1 event.
    toy = np.maximum(toy, 1.0)
    Z, _ = bh.scan(toy)
    return Z.max()


def toys_for_histogram(pool, histo, n_toy, base_seed):
    B = background_model(histo["counts"])
    seeds = [(B, base_seed + k) for k in range(n_toy)]
    return np.array(pool.map(zmax_toy, seeds, chunksize=10)), B


def global_p_value(z_toy, z_obs):
    n = len(z_toy)
    k = int(np.sum(z_toy >= z_obs))
    p = k / n
    error = np.sqrt(p * (1 - p) / n)
    # if no toy reaches z_obs, we give a 95% upper limit: p < 3/n
    p_lim = p if k > 0 else 3.0 / n
    return k, p, error, p_lim


def main():
    RESULTS_FOLDER.mkdir(exist_ok=True)
    with Pool() as pool:
        for name, file, n_toy in [("blackbox", bh.FILE_BLACKBOX, N_TOY_BLACKBOX),
                                  ("training", bh.FILE_TRAINING, N_TOY_TRAINING)]:
            print(f"\n{name.upper()}: {n_toy} toys per histogram", flush=True)
            histograms = bh.read_histograms(file)
            rows, all_toys = [], {}
            for j, histo in enumerate(histograms):
                Z, _ = bh.scan(histo["counts"])
                z_obs = Z.max()
                z_toy, B = toys_for_histogram(pool, histo, n_toy,
                                              SEED + 100000 * j)
                all_toys[histo["id"]] = z_toy
                k, p, err, p_lim = global_p_value(z_toy, z_obs)
                p_loc = norm.sf(z_obs)
                Z_glob = norm.isf(p_lim)
                rows.append({
                    "hist_id": histo["id"], "label": histo["label"],
                    "n_bin": len(histo["counts"]), "Z_max": round(z_obs, 3),
                    "p_loc": p_loc, "n_toy": n_toy, "toys_above": k,
                    "p_glob": p, "err_p_glob": err, "Z_glob": round(Z_glob, 3),
                    "limit_only": k == 0,
                    # N_eff from eq. (5.11) of the PDF: p_glob = 1 - (1 - p_loc)^N_eff
                    "N_eff": (np.log1p(-p) / np.log1p(-p_loc))
                             if 0 < k < n_toy else np.nan,
                    "Zmax_toy_95": round(np.quantile(z_toy, 0.95), 3),
                    "Zmax_toy_median": round(np.median(z_toy), 3),
                })
                print(f"  {histo['id']}: Z_max={z_obs:5.2f}  "
                      f"toys above={k:4d}/{n_toy}  p_glob={p:.4f}  "
                      f"Z_glob={Z_glob:4.2f}{'(lim)' if k == 0 else ''}", flush=True)
            pd.DataFrame(rows).to_csv(
                RESULTS_FOLDER / f"toy_{name}.csv", index=False)
            np.savez(RESULTS_FOLDER / f"toy_{name}_zmax.npz", **all_toys)


if __name__ == "__main__":
    main()
