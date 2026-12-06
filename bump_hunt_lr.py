"""
BUMP HUNT CHALLENGE  -  Version 2: background + signal fit and likelihood
ratio test with Poisson statistics
==========================================================================

WHAT THIS SCRIPT DOES
---------------------
It does the same thing as bump_hunt_gp.py (decides which histograms contain
a bump), but with a more powerful statistical test. It does NOT modify
bump_hunt_gp.py: it imports it and reuses three of its functions (reading
the data, preparing the data for the GP, learning the hyperparameters), so
the background model is IDENTICAL to the one of the first version and the
comparison between the two methods is fair: the only thing that changes is
the test.

  1. It runs on the 100 TRAINING histograms, chooses the threshold and
     compares the accuracy with that of the original method (window + Z).
  2. It runs on the 10 BLACK BOX histograms.

WHAT CHANGES WITH RESPECT TO VERSION 1, IN WORDS
------------------------------------------------
Version 1: in each 3-bin window we counted the events N, the GP estimated
the background B, and we computed  Z = (N - B) / sqrt(B + sigma_B^2).
This test only uses the SUM of the 3 bins: it does not know that a real
signal has the shape of a bell (more events in the centre, fewer on the
sides), and it uses a Gaussian approximation of the counts.

Version 2: at each position we do TWO fits of the data, bin by bin:
  - "background only" hypothesis (B):         expected in bin i:  b_i
  - "signal + background" hypothesis (S+B):   expected in bin i:  b_i + s * g_i
where g_i is the fraction of a Gaussian (centre mu, width sigma) that falls
in bin i, and s is the total number of signal events. mu, sigma and s are
FREE parameters of the fit (sigma constrained between 0.6 and 1.2 bins,
because the README says that the signal is 2-3 bins wide).

For each hypothesis we compute the likelihood L = probability of observing
exactly the counts we have, using the Poisson distribution (which is the
correct one for counts), and we maximise it with respect to the parameters.
Then we compare the two hypotheses with

        q = -2 ln( L_B_max / L_SB_max ) = 2 * ( ln L_SB_max - ln L_B_max )

q >= 0 always (the S+B model contains the B model as the case s = 0, so it
cannot fit worse). Large q = the signal improves the fit a lot = bump.
By Wilks' theorem, sqrt(q) reads approximately as a significance in sigma
(Z_loc), like the Z of version 1.
The Neyman-Pearson lemma says that the likelihood ratio is the most
powerful possible test to distinguish two hypotheses: this is why we
expect it to be better than simply counting events.

THE BACKGROUND AND ITS UNCERTAINTY
----------------------------------
The background b_i inside the window comes, as before, from the GP
conditioned on the bins OUTSIDE the window (hidden window = the GP does not
see the bump). The GP however does not only give a prediction: it also
gives a covariance matrix Sigma (how wrong it can be, and how the errors in
neighbouring bins are related). In the fit we let the background move away
from the GP prediction:

        ln b_i = ln B_i(GP) + delta_i

but with a PENALTY if the shift delta is implausible for the GP:
it is a Gaussian term  -1/2 delta^T Sigma^-1 delta  added to ln L.
These delta are called "nuisance parameters": we are not interested in
them, but leaving them free prevents a small GP error from being mistaken
for a signal. Sigma is almost singular (neighbouring bins are almost
perfectly correlated), so we diagonalise it and use only its non-zero
directions (see the function nuisance_parameters).

THE COMPLETE SCHEME
-------------------
For each bin c of the histogram (candidate position):
  a) we hide the window of bins c-3, ..., c+3 (7 bins);
  b) the GP predicts the background B_i and the covariance Sigma in the
     window;
  c) B fit   : we maximise ln L with respect to the delta (s = 0);
  d) S+B fit : we maximise ln L with respect to s >= 0, mu in [c-0.5, c+0.5],
               sigma in [0.6, 1.2] bins and the delta;
  e) q(c) = 2 (ln L_SB - ln L_B),  Z_loc(c) = sqrt(q(c)).
Then Z_max = max over c of Z_loc(c), and the decision is Z_max > THRESHOLD,
with the threshold chosen on the training set exactly as in version 1.

HOW TO USE IT
-------------
    pip install numpy pandas matplotlib scikit-learn scipy
    python bump_hunt_lr.py

The script must stay in the project folder, next to bump_hunt_gp.py and
the download folder. The results go into  results_lr/.
Running time: 2-3 minutes (it also recomputes the version 1 method on the
training set for the comparison).
The global p-value (look-elsewhere effect) of this new test is computed
with  toy_montecarlo_lr.py  (much slower).
"""

import os
# The matrices here are small (at most 200 x 200): using more threads for
# linear algebra costs more than it gains (in a test, the script was
# 4 times slower). One thread only. This must be done BEFORE importing numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr          # ndtr(z) = Phi(z), Gaussian CDF
from scipy.stats import norm

# We reuse the background model of version 1 without modifying it.
import bump_hunt_gp as v1

warnings.filterwarnings("ignore")


# =============================================================================
# PARAMETERS (all the choices of the method in one place)
# =============================================================================
FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results_lr"

# Half width of the hidden window, in bins: bins c-3, ..., c+3 (7 bins) are
# hidden. It must contain almost all of the signal: with sigma = 1.2 bins
# and the centre at the edge of bin c, the fraction of the signal that
# falls OUTSIDE the window is less than 1%, so the GP (which only sees the
# bins outside) practically does not see the signal.
HALF_WINDOW = 3

# Allowed range for the signal width (standard deviation of the Gaussian,
# in bins). The README says "about 2-3 bins wide": if this is the full
# width at half maximum FWHM = 2.355 sigma, then sigma ~ 0.85-1.3 bins;
# if instead "2-3 bins" means the +-2 sigma interval, sigma ~ 0.5-0.75 bins.
# 0.6-1.2 covers both readings. On the training set the fitted sigma of the
# true signals has a median of ~0.85 bins.
SIGMA_MIN = 0.6
SIGMA_MAX = 1.2

# Eigenvalues of the GP covariance smaller than this fraction of the
# largest one are treated as zero (directions in which the GP is certain).
EIGENVALUE_CUTOFF = 1e-6


# =============================================================================
# 1) THE GAUSSIAN PROCESS, WRITTEN BY HAND
# =============================================================================
# In version 1 the conditioning of the GP was done by sklearn. Here we
# write it with numpy: it is the same computation (same formulas), but it is
# about 20 times faster because the kernel matrix is computed only once
# per histogram, and we need speed because now for each window we also do
# two fits.

def prepare_gp(counts):
    """Learns the GP hyperparameters (like version 1) and builds the
    kernel matrix K between all pairs of bins.

    Returns a dictionary with:
      y      -> ln(counts) - mean       (GP data)
      var_y  -> 1/counts                (noise variance of each bin)
      y_mean  -> the mean subtracted from ln(counts)
      K      -> n x n matrix, K[i, j] = A^2 exp(-(i-j)^2 / (2 l^2))
      A2, l  -> hyperparameters found
    """
    x, y, var_y, y_mean = v1.prepare_gp_data(counts)
    kernel = v1.learn_hyperparameters(x, y, var_y)
    # kernel = ConstantKernel(A^2) * RBF(l): k1 is the constant, k2 the RBF
    A2 = kernel.k1.constant_value
    l = kernel.k2.length_scale
    i = np.arange(len(counts), dtype=float)
    distance = i[:, None] - i[None, :]          # matrix of differences i-j
    K = A2 * np.exp(-distance**2 / (2.0 * l * l))
    return {"y": y, "var_y": var_y, "y_mean": y_mean, "K": K, "A2": A2, "l": l}


def gp_background_in_window(gp, inside):
    """Conditions the GP on the bins OUTSIDE the window and predicts the
    bins INSIDE.

    GP formulas (o = observed bins = outside, w = bins of the window):
        C        = K_oo + diag(var_y_o)          (covariance of the data)
        mean_w   = K_wo C^-1 y_o
        Sigma_w  = K_ww - K_wo C^-1 K_ow

    Instead of inverting C we use the Cholesky decomposition C = L L^T
    (L lower triangular), which is more stable and faster:
        C^-1 y_o       = L^-T (L^-1 y_o)
        K_wo C^-1 K_ow = (L^-1 K_ow)^T (L^-1 K_ow) = a^T a,  a = L^-1 K_ow

    Returns:
      lnB   -> ln(predicted background) in each bin of the window
      Sigma -> covariance matrix of ln(background) in the window
    """
    outside = ~inside
    K = gp["K"]
    C = K[np.ix_(outside, outside)] + np.diag(gp["var_y"][outside])
    K_wo = K[np.ix_(inside, outside)]
    L = np.linalg.cholesky(C)
    alpha_vec = np.linalg.solve(L.T, np.linalg.solve(L, gp["y"][outside]))  # C^-1 y_o
    a = np.linalg.solve(L, K_wo.T)                                    # L^-1 K_ow
    lnB = K_wo @ alpha_vec + gp["y_mean"]       # we add back the mean removed earlier
    Sigma = K[np.ix_(inside, inside)] - a.T @ a
    return lnB, Sigma


def nuisance_parameters(Sigma):
    """Rewrites the background shift delta (with covariance Sigma) in
    terms of independent variables eta with variance 1.

    Spectral theorem: Sigma is symmetric, so Sigma = U diag(lambda) U^T
    with U orthogonal (columns = eigenvectors) and lambda >= 0 (eigenvalues).
    If we set
            delta = M eta,     M = U diag(sqrt(lambda))
    and take eta ~ N(0, I), then cov(delta) = M M^T = Sigma, and the
    Gaussian penalty simply becomes
            1/2 delta^T Sigma^-1 delta = 1/2 eta^T eta = 1/2 |eta|^2.
    Advantage: no inversion of Sigma (which is almost singular). The
    directions with eigenvalue ~0 (the GP is certain, the background cannot
    move in that direction) are simply dropped.

    Returns M, a matrix (number of bins in the window) x (number of eta).
    """
    eigenvalues, U = np.linalg.eigh(Sigma)          # eigh: for symmetric matrices
    keep = eigenvalues > EIGENVALUE_CUTOFF * eigenvalues.max()
    return U[:, keep] * np.sqrt(eigenvalues[keep])  # = U diag(sqrt(lambda))


# =============================================================================
# 2) THE SIGNAL MODEL
# =============================================================================
def signal_shape(indices, mu, sigma):
    """Fraction of a Gaussian (centre mu, standard deviation sigma, in
    bin units) that falls in each of the given bins.

    The bin with index i goes from i-0.5 to i+0.5 (in bin units), so
        g_i = Phi((i + 0.5 - mu)/sigma) - Phi((i - 0.5 - mu)/sigma)
    where Phi is the cumulative distribution function of the standard
    Gaussian. Integrating over the bin (instead of taking the value of the
    Gaussian at the bin centre) matters when sigma is ~1 bin.
    """
    return ndtr((indices + 0.5 - mu) / sigma) - ndtr((indices - 0.5 - mu) / sigma)


def shape_derivatives(indices, mu, sigma):
    """Derivatives of g_i with respect to mu and sigma (needed by the fit).

    With  z+ = (i + 0.5 - mu)/sigma,  z- = (i - 0.5 - mu)/sigma  and phi the
    standard Gaussian density (phi = Phi'), by the chain rule:
        dg/dmu    = phi(z+) * (-1/sigma)    - phi(z-) * (-1/sigma)
                  = -(phi(z+) - phi(z-)) / sigma
        dg/dsigma = phi(z+) * (-z+/sigma)   - phi(z-) * (-z-/sigma)
                  = -(z+ phi(z+) - z- phi(z-)) / sigma
    (because d/dsigma [(i+0.5-mu)/sigma] = -(i+0.5-mu)/sigma^2 = -z+/sigma).
    """
    zp = (indices + 0.5 - mu) / sigma
    zm = (indices - 0.5 - mu) / sigma
    phi_p, phi_m = norm.pdf(zp), norm.pdf(zm)
    d_mu = -(phi_p - phi_m) / sigma
    d_sigma = -(zp * phi_p - zm * phi_m) / sigma
    return d_mu, d_sigma


# =============================================================================
# 3) POISSON LIKELIHOOD AND FIT
# =============================================================================
# For a bin with expected value nu and observed count n, the Poisson
# probability is  P(n | nu) = nu^n e^(-nu) / n!.  For all the (independent)
# bins:
#     ln L = sum_i [ n_i ln(nu_i) - nu_i - ln(n_i!) ]
# ln(n_i!) does not depend on the parameters: it cancels in q, so we omit it.
# Minimisers look for the MINIMUM, so we work with
#     F = -ln L + penalty = sum_i [ nu_i - n_i ln(nu_i) ] + 1/2 |eta|^2
# and the maximum of ln L corresponds to the minimum of F. At the end
# q = 2 (F_B - F_SB).

def fit_background_only(n, B0, M):
    """B fit: minimises F with respect to eta, with b_i = B0_i exp((M eta)_i).

    Gradient (needed by the minimiser; chain rule):
        dF/db_i     = 1 - n_i/b_i
        db_i/deta_k = b_i M_ik
        dF/deta_k   = sum_i (1 - n_i/b_i) b_i M_ik + eta_k
                    = [ M^T (b - n) ]_k + eta_k
    Returns the scipy result (x = best eta, fun = minimum F).
    """
    def F_and_gradient(eta):
        b = B0 * np.exp(M @ eta)
        F = np.sum(b - n * np.log(b)) + 0.5 * eta @ eta
        grad = M.T @ (b - n) + eta
        return F, grad

    eta0 = np.zeros(M.shape[1])     # starting point: the GP prediction
    return minimize(F_and_gradient, eta0, jac=True, method="L-BFGS-B")


def fit_signal_plus_background(n, B0, M, indices, c, eta_start):
    """S+B fit: minimises F with respect to p = (s, mu, sigma, eta).

    Expected value: nu_i = b_i + s g_i(mu, sigma), b_i = B0_i exp((M eta)_i).
    With r_i = dF/dnu_i = 1 - n_i/nu_i, the gradient is
        dF/ds      = sum_i r_i g_i
        dF/dmu     = s sum_i r_i dg_i/dmu
        dF/dsigma  = s sum_i r_i dg_i/dsigma
        dF/deta_k  = sum_i r_i b_i M_ik + eta_k = [ M^T (r * b) ]_k + eta_k
    Constraints (bounds): s >= 0 (a signal is an EXCESS: a "dip" does not
    interest us), mu within half a bin of c, sigma in [SIGMA_MIN, SIGMA_MAX].
    """
    def F_and_gradient(p):
        s, mu, sigma, eta = p[0], p[1], p[2], p[3:]
        b = B0 * np.exp(M @ eta)
        g = signal_shape(indices, mu, sigma)
        nu = b + s * g
        r = 1.0 - n / nu
        F = np.sum(nu - n * np.log(nu)) + 0.5 * eta @ eta
        dg_mu, dg_sigma = shape_derivatives(indices, mu, sigma)
        grad = np.concatenate([[r @ g, s * (r @ dg_mu), s * (r @ dg_sigma)],
                               M.T @ (r * b) + eta])
        return F, grad

    # Starting point: s = observed excess in the 3 central bins (at least 1),
    # mu at the centre of bin c, sigma in the middle of the range, eta from
    # the B fit.
    neighbours = np.abs(indices - c) <= 1
    s0 = max(np.sum(n[neighbours] - B0[neighbours]), 1.0)
    p0 = np.concatenate([[s0, c, 0.5 * (SIGMA_MIN + SIGMA_MAX)], eta_start])
    bounds_list = ([(0.0, None), (c - 0.5, c + 0.5), (SIGMA_MIN, SIGMA_MAX)]
               + [(None, None)] * M.shape[1])
    return minimize(F_and_gradient, p0, jac=True, method="L-BFGS-B",
                    bounds=bounds_list)


# =============================================================================
# 4) THE SCAN
# =============================================================================
def window(n_bin, c):
    """True/False array: True for bins c-HALF_WINDOW ... c+HALF_WINDOW
    (cut at the edges of the histogram)."""
    inside = np.zeros(n_bin, dtype=bool)
    inside[max(c - HALF_WINDOW, 0):c + HALF_WINDOW + 1] = True
    return inside


def test_at_position(counts, gp, c):
    """Does the two fits at position c and returns q(c) and all the details
    (needed for the plots)."""
    inside = window(len(counts), c)
    indices = np.where(inside)[0].astype(float)
    n = counts[inside]

    lnB, Sigma = gp_background_in_window(gp, inside)
    B0 = np.exp(lnB)
    M = nuisance_parameters(Sigma)

    fit_B = fit_background_only(n, B0, M)
    fit_SB = fit_signal_plus_background(n, B0, M, indices, c, fit_B.x)

    # q = -2 ln(L_B/L_SB) = 2 (F_B - F_SB). In theory q >= 0; a slightly
    # negative value can only come from the rounding of the minimiser.
    q = max(2.0 * (fit_B.fun - fit_SB.fun), 0.0)
    s, mu, sigma = fit_SB.x[:3]
    return {"q": q, "s": s, "mu": mu, "sigma": sigma,
            "inside": inside, "indices": indices, "B0": B0, "M": M,
            "eta_B": fit_B.x, "eta_SB": fit_SB.x[3:]}


def scan(counts):
    """Computes q(c) for each bin c and the parameters of the S+B fit.

    Returns:
      Z_loc  -> array, Z_loc[c] = sqrt(q(c))
      fit    -> array (n_bin x 3) with (s, mu, sigma) of the S+B fit at each c
      gp     -> the GP dictionary (needed for the plots)
    """
    gp = prepare_gp(counts)
    n_bin = len(counts)
    q = np.zeros(n_bin)
    fit = np.zeros((n_bin, 3))
    for c in range(n_bin):
        res = test_at_position(counts, gp, c)
        q[c] = res["q"]
        fit[c] = res["s"], res["mu"], res["sigma"]
    return np.sqrt(q), fit, gp


def analyze(histograms):
    """Runs the scan on each histogram and stores the results in its
    dictionary."""
    for k, histo in enumerate(histograms, start=1):
        Z_loc, fit, gp = scan(histo["counts"])
        c = int(Z_loc.argmax())
        histo.update({"Z_loc": Z_loc, "gp": gp, "Z_max": Z_loc[c], "c_max": c,
                    "s": fit[c, 0], "mu": fit[c, 1], "sigma": fit[c, 2]})
        print(f"  [{k:3d}/{len(histograms)}] {histo['id']}: "
              f"Z_max = {histo['Z_max']:5.2f}", flush=True)


# =============================================================================
# 5) THRESHOLD AND COMPARISON BETWEEN THE TWO METHODS
# =============================================================================
def choose_threshold(Z_max, label):
    """As in version 1: the threshold that best classifies the training set
    (mean of the best thresholds if there is more than one)."""
    thresholds = np.arange(1.0, 8.0, 0.01)
    acc = np.array([np.mean((Z_max > s) == label) for s in thresholds])
    return thresholds[acc == acc.max()].mean(), acc.max()


def leave_one_out_accuracy(Z_max, label):
    """"Honest" accuracy: for each histogram k we choose the threshold on the
    OTHER 99 and then classify k. This way k did not contribute to choosing
    its own threshold. Choosing the threshold and measuring the accuracy on
    the same data always gives a somewhat optimistic number; this does not."""
    correct = 0
    for k in range(len(Z_max)):
        others = np.arange(len(Z_max)) != k
        s, _ = choose_threshold(Z_max[others], label[others])
        correct += int((Z_max[k] > s) == label[k])
    return correct / len(Z_max)


def area_roc(Z_max, label):
    """AUC = probability that a histogram with signal has a higher Z_max
    than a background-only one (ties count 1/2). 1 = perfect separation,
    0.5 = random. It does not depend on the threshold: it only measures how
    well the test ORDERS the histograms."""
    z1 = Z_max[label == 1][:, None]
    z0 = Z_max[label == 0][None, :]
    return np.mean((z1 > z0) + 0.5 * (z1 == z0))


def roc_curve(Z_max, label):
    """For each possible threshold: (fraction of false positives, fraction
    of signals found)."""
    thresholds = np.concatenate([[np.inf], np.sort(Z_max)[::-1], [-np.inf]])
    fp = [np.mean(Z_max[label == 0] >= s) for s in thresholds]
    tp = [np.mean(Z_max[label == 1] >= s) for s in thresholds]
    return np.array(fp), np.array(tp)


# =============================================================================
# 6) PLOTS
# =============================================================================
def plot_training(Z_v1, Z_v2, label, threshold_v1, threshold_v2, folder):
    """Three plots for the training set:
       - distribution of Z_max of the new method for the two classes;
       - new Z_max versus old Z_max, histogram by histogram;
       - ROC curves of the two methods."""
    # --- distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(0, np.ceil(Z_v2.max()) + 0.25, 0.25)
    ax.hist(Z_v2[label == 0], bins=bins, alpha=0.6, label="background only (label 0)")
    ax.hist(Z_v2[label == 1], bins=bins, alpha=0.6,
            label="signal + background (label 1)")
    ax.axvline(threshold_v2, color="k", ls="--", label=f"threshold = {threshold_v2:.2f}")
    ax.set_xlabel(r"$Z_{max} = \sqrt{q_{max}}$ (likelihood ratio)")
    ax.set_ylabel("number of histograms")
    ax.set_title("Training, version 2: separation between the two classes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_Zmax_distribution.png", dpi=130)
    plt.close(fig)

    # --- point-by-point comparison
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for lab, col, name in [(0, "C0", "background only"), (1, "C1", "signal + background")]:
        ax.scatter(Z_v1[label == lab], Z_v2[label == lab], c=col, s=18,
                   label=name)
    ax.axvline(threshold_v1, color="gray", ls="--", lw=0.8)
    ax.axhline(threshold_v2, color="gray", ls="--", lw=0.8)
    lim = [0, max(Z_v1.max(), Z_v2.max()) + 0.5]
    ax.plot(lim, lim, "k:", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"$Z_{max}$ version 1 (window + GP)")
    ax.set_ylabel(r"$Z_{max}$ version 2 (likelihood ratio)")
    ax.set_title("Training: the two methods compared")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_comparison_v1_v2.png", dpi=130)
    plt.close(fig)

    # --- ROC
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for Z, name in [(Z_v1, "version 1"), (Z_v2, "version 2")]:
        fp, tp = roc_curve(Z, label)
        ax.step(fp, tp, where="post",
                label=f"{name} (AUC = {area_roc(Z, label):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false positive rate (background called 'bump')")
    ax.set_ylabel("fraction of signals found")
    ax.set_title("Training: ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(folder / "training_roc.png", dpi=130)
    plt.close(fig)


def plot_single_histogram(histo, threshold, file_png):
    """Two panels:
       top:    data, GP background with the best window hidden, S+B fit
               in the best window;
       bottom: Z_loc = sqrt(q) as a function of the position."""
    counts = histo["counts"]
    n_bin = len(counts)
    centers = 0.5 * (histo["bin_low"] + histo["bin_high"])
    edges = np.append(histo["bin_low"], histo["bin_high"][-1])
    gp = histo["gp"]

    # We redo the fits at the best position to have all the details.
    res = test_at_position(counts, gp, histo["c_max"])
    inside, indices = res["inside"], res["indices"]

    # GP background on ALL bins with the best window hidden
    # (same formulas as gp_background_in_window, with "predict everything").
    K = gp["K"]
    outside = ~inside
    C = K[np.ix_(outside, outside)] + np.diag(gp["var_y"][outside])
    background = np.exp(K[:, outside] @ np.linalg.solve(C, gp["y"][outside]) + gp["y_mean"])

    # S+B fit in the window: background shifted by the nuisances + signal.
    b_SB = res["B0"] * np.exp(res["M"] @ res["eta_SB"])
    signal = res["s"] * signal_shape(indices, res["mu"], res["sigma"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.stairs(counts, edges, color="steelblue", lw=1.2, label="data")
    ax1.errorbar(centers, counts, yerr=np.sqrt(counts), fmt="none",
                 ecolor="gray", elinewidth=0.8)
    ax1.plot(centers, background, "r-", lw=1.2, label="GP background (window hidden)")
    ax1.plot(centers[inside], b_SB + signal, "g.-", lw=1.5,
             label="S+B fit in the window")
    ax1.plot(centers[inside], b_SB, "g:", lw=1.2, label="background of the S+B fit")
    ax1.axvspan(histo["bin_low"][inside][0], histo["bin_high"][inside][-1],
                color="orange", alpha=0.25, label="window with maximum Z")
    ax1.set_yscale("log")
    ax1.set_ylabel("events per bin")
    decision = "BUMP" if histo["Z_max"] > threshold else "background only"
    title = f"{histo['id']}   Z_max = {histo['Z_max']:.2f}  ->  {decision}"
    if histo["label"] is not None:
        title += f"   (true label = {histo['label']})"
    ax1.set_title(title)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, which="both")

    ax2.plot(centers, histo["Z_loc"], "k.-", ms=3, lw=0.8)
    ax2.axhline(threshold, color="r", ls="--", label=f"threshold = {threshold:.2f}")
    ax2.set_xlabel("invariant mass [GeV]")
    ax2.set_ylabel(r"$Z_{loc}=\sqrt{q}$")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(file_png, dpi=110)
    plt.close(fig)


# =============================================================================
# 7) MAIN PROGRAM
# =============================================================================
def index_to_mass(histo, mu):
    """Converts a position in bin units (also non-integer) into GeV,
    interpolating linearly between the bin centres."""
    centers = 0.5 * (histo["bin_low"] + histo["bin_high"])
    return np.interp(mu, np.arange(len(centers)), centers)


def main():
    RESULTS_FOLDER.mkdir(exist_ok=True)

    # ---------------- TRAINING: version 2 ----------------
    print("TRAINING: likelihood ratio scan of the 100 histograms...")
    training = v1.read_histograms(v1.FILE_TRAINING)
    analyze(training)
    label = np.array([histo["label"] for histo in training])
    Z_v2 = np.array([histo["Z_max"] for histo in training])
    threshold_v2, acc_v2 = choose_threshold(Z_v2, label)

    # ---------------- TRAINING: version 1, for comparison ----------------
    print("\nTRAINING: version 1 (window + Z) for the comparison...")
    Z_v1 = np.array([v1.scan(histo["counts"])[0].max() for histo in training])
    threshold_v1, acc_v1 = choose_threshold(Z_v1, label)

    print("\nCOMPARISON ON THE TRAINING SET")
    rows = []
    for name, Z, threshold, acc in [("version 1 (window+Z)", Z_v1, threshold_v1, acc_v1),
                                 ("version 2 (likelihood ratio)", Z_v2, threshold_v2, acc_v2)]:
        prev = Z > threshold
        fp = int(np.sum(prev & (label == 0)))
        fn = int(np.sum(~prev & (label == 1)))
        loo = leave_one_out_accuracy(Z, label)
        auc = area_roc(Z, label)
        print(f"  {name:<30} threshold {threshold:.2f}  accuracy {acc:.0%}  "
              f"(FP {fp}/50, FN {fn}/50)  leave-one-out {loo:.0%}  AUC {auc:.3f}")
        rows.append({"method": name, "threshold": round(threshold, 2),
                      "accuracy": acc, "false_positives": fp,
                      "false_negatives": fn, "leave_one_out_accuracy": loo,
                      "AUC": round(auc, 4)})
    pd.DataFrame(rows).to_csv(RESULTS_FOLDER / "training_comparison.csv",
                               index=False)
    pd.DataFrame({"hist_id": [i["id"] for i in training], "label": label,
                  "Z_max_v1": np.round(Z_v1, 3), "Z_max_v2": np.round(Z_v2, 3),
                  "sigma_fit_v2": [round(i["sigma"], 3) for i in training]}
                 ).to_csv(RESULTS_FOLDER / "training_Zmax.csv", index=False)
    plot_training(Z_v1, Z_v2, label, threshold_v1, threshold_v2, RESULTS_FOLDER)

    # ---------------- BLACK BOX ----------------
    print("\nBLACK BOX: scanning the 10 histograms...")
    blackbox = v1.read_histograms(v1.FILE_BLACKBOX)
    analyze(blackbox)

    rows = []
    print("\nBLACK BOX RESULT (version 2)")
    print(f"{'hist_id':<14}{'Z_max':>7}{'mass [GeV]':>13}{'sigma[bin]':>12}"
          f"{'s [events]':>12}   decision")
    for histo in blackbox:
        mass = index_to_mass(histo, histo["mu"])
        decision = "signal" if histo["Z_max"] > threshold_v2 else "background only"
        print(f"{histo['id']:<14}{histo['Z_max']:7.2f}{mass:13.1f}"
              f"{histo['sigma']:12.2f}{histo['s']:12.0f}   {decision}")
        rows.append({"hist_id": histo["id"], "Z_max": round(histo["Z_max"], 2),
                      "peak_mass": round(mass, 1),
                      "sigma_bin": round(histo["sigma"], 2),
                      "signal_events": round(histo["s"], 0),
                      "signal": int(histo["Z_max"] > threshold_v2)})
        plot_single_histogram(histo, threshold_v2, RESULTS_FOLDER / f"{histo['id']}.png")

    pd.DataFrame(rows).to_csv(RESULTS_FOLDER / "blackbox_results.csv",
                               index=False)
    print(f"\nPlots and tables saved in: {RESULTS_FOLDER}")


if __name__ == "__main__":
    main()
