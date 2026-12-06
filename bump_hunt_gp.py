"""
BUMP HUNT CHALLENGE  -  Sliding window + Gaussian Process
==========================================================================

WHAT THIS SCRIPT DOES
---------------------
For each histogram it decides whether it contains a "bump" (signal) or only
background.
  1. It runs on the 100 TRAINING histograms, whose answer we know,
     and chooses the decision threshold there.
  2. It runs on the 10 BLACK BOX histograms and says which ones have a signal.

THE IDEA OF THE METHOD, IN WORDS
--------------------------------
The background is a smooth falling curve. The signal is a small excess of
events concentrated in 2-3 neighbouring bins. So:

  a) We slide a "window" a few bins wide (WINDOW_WIDTH)
     along the whole histogram.

  b) For each window position we HIDE the bins inside the window and ask
     the Gaussian Process (GP): "looking only at the bins outside the
     window, how many events do you expect INSIDE the window if there were
     only smooth background?". This is the background estimate B.
     Hiding the window is essential: if the bump is in there, the GP does
     not see it and so cannot "chase" it; its prediction stays smooth.

  c) We compare the observed events N in the window with the predicted
     background B:

            Z = (N - B) / sqrt( B + sigma_B^2 )

       - N - B      = excess of events over the background
       - B          = Poisson variance of the count (sigma = sqrt(B))
       - sigma_B^2  = uncertainty of the GP on its own prediction
     So Z is "how many standard deviations the data sit above the
     background" in that window (local significance).

  d) Over all positions we keep the largest value, Z_max.
     A background-only histogram has Z_max of about 2-3 (random
     fluctuations: over ~100 windows it is normal for one to reach 2.5-3
     sigma, this is the "look elsewhere effect"). A histogram with a 4-6
     sigma signal typically has a higher Z_max.

  e) Decision rule:  Z_max > THRESHOLD  ->  "there is a bump".
     The THRESHOLD is chosen on the training set: it is the value that
     correctly classifies the largest number of training histograms.

WHY THE GAUSSIAN PROCESS (and not, for example, a polynomial)
-------------------------------------------------------------
The README warns that the black box has DIFFERENT BACKGROUND SHAPES from
the training set. A fit with a fixed function (e.g. exponential, degree-4
polynomial) only works if the true shape is "of that family". The GP
instead does not assume a formula: it only assumes that the background is
SMOOTH, i.e. that neighbouring bins have similar values. This is exactly
the property that distinguishes the background from the bump, so the
method does not depend on the shapes seen in the training set.

WHAT A GAUSSIAN PROCESS IS (minimal version)
--------------------------------------------
A GP is a probability distribution over functions. It is defined by a
"kernel" k(x, x') that says how correlated the values of the function are
at two points x and x'. Here we use the RBF (Gaussian) kernel:

        k(x, x') = A^2 * exp( -(x - x')^2 / (2 * l^2) )

  - A  (amplitude): how far the function can move away from its mean;
  - l  (length scale): over what distance (in bins) the function "changes".
       Points closer than ~l are strongly correlated -> the curve is smooth
       on scales smaller than l.

Given the observed points (x_i, y_i) with noise variance sigma_i^2, the GP
gives a prediction at a new point x* which is a weighted average of the
data (larger weights for nearby points) and also an uncertainty on that
prediction. The formulas (which sklearn computes for us) are:

        K   = matrix k(x_i, x_j) + diag(sigma_i^2)      (observed points)
        k*  = vector k(x*, x_i)                          (new point vs data)
        mean(x*)     = k*^T  K^-1  y
        variance(x*) = k(x*, x*) - k*^T  K^-1  k*

A and l (the "hyperparameters") are chosen automatically by maximising the
likelihood of the data: this is what gp.fit() does when the optimizer is
active.

TWO IMPORTANT CHOICES
---------------------
1) The GP works on  y = ln(counts)  and not on the counts.
   The background falls by 2-3 orders of magnitude; on a log scale it
   becomes a slow, almost straight curve, much easier to describe.
   Noise: the counts are Poisson, sigma_N = sqrt(N). With error
   propagation:  sigma_y = sigma_N / N = 1/sqrt(N),
   so the variance of ln(N) is  1/N.  This is the uncertainty of each bin
   that we pass to the GP (sklearn's alpha parameter).

2) As the x coordinate we use the bin INDEX (0, 1, 2, ...) and not the mass.
   The README says that the bins follow the detector resolution, so the
   signal is always ~2-3 bins wide everywhere. Working in "bin units":
     - the window always has the same useful width;
     - we can impose a minimum length scale on the GP (MIN_LENGTH_SCALE = 10
       bins) much larger than the bump: this way the GP physically CANNOT
       draw a structure 2-3 bins wide, i.e. it cannot "eat" the signal.

For speed the hyperparameters (A, l) are learned ONCE per histogram using
all bins; then, for each window position, only the conditioning of the GP
on the bins outside the window is redone (fixed hyperparameters).
The minimum length scale of 10 bins guarantees that the bump, even if
present in this first fit, cannot make the GP "nervous".

HOW TO USE IT
-------------
    pip install numpy pandas matplotlib scikit-learn
    python bump_hunt_gp.py

The script must stay in the project folder (next to the download folder).
The results (plots + table) go into the folder  results_gp/.
Running time: about half a minute.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

# sklearn warns ("ConvergenceWarning") when a hyperparameter ends up on the
# edge of the allowed range (e.g. l = MIN_LENGTH_SCALE). Here this is intended,
# because we are the ones imposing that limit: we hide these warnings.
warnings.filterwarnings("ignore")


# =============================================================================
# PARAMETERS (all the choices of the method, collected in one place)
# =============================================================================
FOLDER = Path(__file__).resolve().parent
FILE_TRAINING = FOLDER / "download" / "training.csv"
FILE_BLACKBOX = FOLDER / "download" / "black_box.csv"
RESULTS_FOLDER = FOLDER / "results_gp"

# Window width, in bins. The signal is 2-3 bins wide
# (on the training set its standard deviation is about 0.8 bins, so +-2 sigma
# covers about 3 bins).
WINDOW_WIDTH = 3

# Minimum length scale of the GP, in bins. It must be much larger than the
# width of the bump, so the GP can describe the background but not the signal.
MIN_LENGTH_SCALE = 10.0


# =============================================================================
# 1) READING THE DATA
# =============================================================================
def read_histograms(file_csv):
    """Reads the CSV and returns a list of histograms.

    Each histogram is a dictionary with:
      id        -> e.g. "train_001"
      counts  -> array with the number of events in each bin
      bin_low   -> left edge of each bin (GeV)
      bin_high  -> right edge of each bin (GeV)
      label     -> 0 or 1 in the training set, None in the black box
    """
    df = pd.read_csv(file_csv)
    histograms = []
    for hist_id, h in df.groupby("hist_id"):
        h = h.sort_values("bin_low")  # bins in order of increasing mass
        histograms.append({
            "id": hist_id,
            "counts": h["counts"].to_numpy(dtype=float),
            "bin_low": h["bin_low"].to_numpy(),
            "bin_high": h["bin_high"].to_numpy(),
            "label": int(h["label"].iloc[0]) if "label" in h.columns else None,
        })
    return histograms


# =============================================================================
# 2) THE GAUSSIAN PROCESS
# =============================================================================
def prepare_gp_data(counts):
    """Transforms the counts into the quantities the GP works on.

    Returns:
      x      -> bin index (0, 1, ..., n-1), as a column (sklearn wants 2D)
      y      -> ln(counts) MINUS its mean
      var_y  -> variance of ln(counts) = 1/counts (error propagation)
      y_mean -> the mean we subtracted (needed to go back)

    Why we subtract the mean: sklearn's GP assumes that, far from the data,
    the function is 0. Centring the data around 0 makes this assumption
    reasonable.
    """
    n = len(counts)
    x = np.arange(n, dtype=float).reshape(-1, 1)
    ln_counts = np.log(counts)
    y_mean = ln_counts.mean()
    y = ln_counts - y_mean
    var_y = 1.0 / counts
    return x, y, var_y, y_mean


def learn_hyperparameters(x, y, var_y):
    """Chooses the amplitude A and length scale l of the kernel from the data.

    Kernel = A^2 * RBF(l), with:
      A^2 between 0.001 and 1000  (initial value 1)
      l   between MIN_LENGTH_SCALE and 10000 bins  (initial value 20)
    gp.fit() finds the values that make the data most probable (maximum
    likelihood) and stores them in gp.kernel_.
    """
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=20.0, length_scale_bounds=(MIN_LENGTH_SCALE, 1e4))
    # alpha = noise variance of each point (here: 1/N for each bin)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=var_y)
    gp.fit(x, y)
    return gp.kernel_


def predict_background(x, y, var_y, kernel, bins_used, bins_to_predict):
    """Conditions the GP on the 'bins_used' only and predicts
    the background in the 'bins_to_predict'.

    bins_used and bins_to_predict are True/False arrays as long as the
    histogram (True = bin selected).

    optimizer=None means: do NOT change the hyperparameters, use the ones
    already found by learn_hyperparameters. So fit() only does the computation
        mean = k*^T K^-1 y,   covariance = k** - k*^T K^-1 k*
    using only the bins outside the window.

    Returns the predicted mean of y = ln(N) - mean and its covariance
    matrix (needed for the background uncertainty).
    """
    gp = GaussianProcessRegressor(kernel=kernel, alpha=var_y[bins_used],
                                  optimizer=None)
    gp.fit(x[bins_used], y[bins_used])
    mu, cov = gp.predict(x[bins_to_predict], return_cov=True)
    return mu, cov


# =============================================================================
# 3) THE SLIDING WINDOW
# =============================================================================
def scan(counts):
    """Slides the window along the histogram and computes Z for each
    position.

    Returns:
      Z       -> array: Z[i] is the significance of the window that starts
                 at bin i (and covers bins i, i+1, ..., i+WINDOW_WIDTH-1)
      kernel  -> the kernel with the hyperparameters found (needed for plots)
    """
    n = len(counts)
    w = WINDOW_WIDTH
    x, y, var_y, y_mean = prepare_gp_data(counts)

    # Step 1: we learn how smooth the background of THIS histogram is.
    kernel = learn_hyperparameters(x, y, var_y)

    # Step 2: we slide the window.
    n_positions = n - w + 1
    Z = np.zeros(n_positions)
    for start_bin in range(n_positions):
        # inside = True for the bins in the window, False for the others
        inside = np.zeros(n, dtype=bool)
        inside[start_bin:start_bin + w] = True
        outside = ~inside

        # The GP sees only the bins OUTSIDE and predicts the ones INSIDE.
        mu, cov = predict_background(x, y, var_y, kernel,
                                bins_used=outside, bins_to_predict=inside)

        # Back from logarithms to events: B_bin = exp(predicted ln N).
        B_bin = np.exp(mu + y_mean)
        B = B_bin.sum()                       # predicted background in the window
        N = counts[inside].sum()            # observed events in the window

        # Uncertainty on B (error propagation with covariance):
        #   B = sum_i exp(y_i)   ->   dB/dy_i = B_i
        #   var(B) = sum_i sum_j B_i * B_j * cov(y_i, y_j)
        # The covariance is needed because the GP predictions in nearby bins
        # are strongly correlated (if it is wrong in one bin, it is also
        # wrong in the next one).
        var_B = B_bin @ cov @ B_bin

        # Local significance: excess divided by the total uncertainty
        # (Poisson fluctuation sqrt(B) + GP uncertainty).
        Z[start_bin] = (N - B) / np.sqrt(B + var_B)

    return Z, kernel


def analyze(histograms):
    """Runs the scan on each histogram and stores the results
    inside the dictionary of the histogram itself."""
    for k, histo in enumerate(histograms, start=1):
        Z, kernel = scan(histo["counts"])
        histo["Z"] = Z
        histo["kernel"] = kernel
        histo["Z_max"] = Z.max()
        histo["pos_max"] = int(Z.argmax())  # first bin of the best window
        print(f"  [{k:3d}/{len(histograms)}] {histo['id']}: "
              f"Z_max = {histo['Z_max']:5.2f}")


# =============================================================================
# 4) CHOOSING THE THRESHOLD ON THE TRAINING SET
# =============================================================================
def choose_threshold(Z_max, label):
    """Tries many thresholds and keeps the one that best classifies the
    training set.

    For each threshold s: prediction = (Z_max > s). Accuracy = fraction of
    histograms classified correctly. If several thresholds give the same
    maximum accuracy, we take their mean (a value "in the middle" of the
    best region, so less sensitive to chance).
    """
    thresholds = np.arange(2.0, 6.0, 0.01)
    accuracies = np.array([np.mean((Z_max > s) == label) for s in thresholds])
    best = thresholds[accuracies == accuracies.max()]
    return best.mean(), accuracies.max()


# =============================================================================
# 5) PLOTS
# =============================================================================
def plot_training(Z_max, label, threshold, file_png):
    """Histogram of the Z_max values for the two classes of the training set."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(np.floor(Z_max.min()), np.ceil(Z_max.max()) + 0.25, 0.25)
    ax.hist(Z_max[label == 0], bins=bins, alpha=0.6, label="background only (label 0)")
    ax.hist(Z_max[label == 1], bins=bins, alpha=0.6, label="signal + background (label 1)")
    ax.axvline(threshold, color="k", ls="--", label=f"threshold = {threshold:.2f}")
    ax.set_xlabel(r"$Z_{max}$ (significance of the best window)")
    ax.set_ylabel("number of histograms")
    ax.set_title("Training: separation between the two classes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(file_png, dpi=130)
    plt.close(fig)


def plot_single_histogram(histo, threshold, file_png):
    """Two panels:
       top:    data, background predicted by the GP without the best window,
               best window highlighted;
       bottom: Z as a function of the window position.
    """
    counts = histo["counts"]
    n = len(counts)
    w = WINDOW_WIDTH
    centers = 0.5 * (histo["bin_low"] + histo["bin_high"])
    edges = np.append(histo["bin_low"], histo["bin_high"][-1])

    # We redo the background prediction hiding the best window,
    # but this time predicting on ALL bins (to draw the curve).
    start_bin = histo["pos_max"]
    inside = np.zeros(n, dtype=bool)
    inside[start_bin:start_bin + w] = True
    x, y, var_y, y_mean = prepare_gp_data(counts)
    mu, cov = predict_background(x, y, var_y, histo["kernel"],
                            bins_used=~inside, bins_to_predict=np.ones(n, bool))
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    background = np.exp(mu + y_mean)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    # --- top panel: data and background
    ax1.stairs(counts, edges, color="steelblue", lw=1.2, label="data")
    ax1.errorbar(centers, counts, yerr=np.sqrt(counts), fmt="none",
                 ecolor="gray", elinewidth=0.8)
    ax1.plot(centers, background, "r-", lw=1.5, label="GP background (window hidden)")
    ax1.fill_between(centers, np.exp(mu + y_mean - sd), np.exp(mu + y_mean + sd),
                     color="r", alpha=0.2, label=r"GP $\pm 1\sigma$ band")
    ax1.axvspan(histo["bin_low"][start_bin], histo["bin_high"][start_bin + w - 1],
                color="orange", alpha=0.3, label="window with maximum Z")
    ax1.set_yscale("log")
    ax1.set_ylabel("events per bin")
    decision = "BUMP" if histo["Z_max"] > threshold else "background only"
    title = f"{histo['id']}   Z_max = {histo['Z_max']:.2f}  ->  {decision}"
    if histo["label"] is not None:
        title += f"   (true label = {histo['label']})"
    ax1.set_title(title)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, which="both")

    # --- bottom panel: Z for each window position
    # x axis = mass at the centre of the window
    window_center = np.array([
        0.5 * (histo["bin_low"][i] + histo["bin_high"][i + w - 1])
        for i in range(len(histo["Z"]))])
    ax2.plot(window_center, histo["Z"], "k.-", ms=3, lw=0.8)
    ax2.axhline(threshold, color="r", ls="--", label=f"threshold = {threshold:.2f}")
    ax2.axhline(0, color="gray", lw=0.5)
    ax2.set_xlabel("invariant mass [GeV]")
    ax2.set_ylabel("window Z")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(file_png, dpi=110)
    plt.close(fig)


# =============================================================================
# 6) MAIN PROGRAM
# =============================================================================
def main():
    RESULTS_FOLDER.mkdir(exist_ok=True)

    # ---------------- TRAINING ----------------
    print("TRAINING: scanning the 100 histograms...")
    training = read_histograms(FILE_TRAINING)
    analyze(training)

    Z_max = np.array([histo["Z_max"] for histo in training])
    label = np.array([histo["label"] for histo in training])
    threshold, accuracy = choose_threshold(Z_max, label)

    prediction = Z_max > threshold
    false_positives = np.sum(prediction & (label == 0))   # background called "bump"
    false_negatives = np.sum(~prediction & (label == 1))  # bump missed
    print(f"\nChosen threshold: Z_max > {threshold:.2f}")
    print(f"Accuracy on the training set: {accuracy:.0%}  "
          f"(false positives: {false_positives}/50, "
          f"false negatives: {false_negatives}/50)")

    plot_training(Z_max, label, threshold,
                     RESULTS_FOLDER / "training_Zmax_distribution.png")

    # ---------------- BLACK BOX ----------------
    print("\nBLACK BOX: scanning the 10 histograms...")
    blackbox = read_histograms(FILE_BLACKBOX)
    analyze(blackbox)

    rows = []
    print("\nBLACK BOX RESULT")
    print(f"{'hist_id':<14}{'Z_max':>7}   {'window [GeV]':<22}decision")
    for histo in blackbox:
        i = histo["pos_max"]
        m_min = histo["bin_low"][i]
        m_max = histo["bin_high"][i + WINDOW_WIDTH - 1]
        decision = "signal" if histo["Z_max"] > threshold else "background only"
        print(f"{histo['id']:<14}{histo['Z_max']:7.2f}   "
              f"{m_min:7.1f} - {m_max:7.1f}       {decision}")
        rows.append({"hist_id": histo["id"], "Z_max": round(histo["Z_max"], 2),
                      "window_mass_min": round(m_min, 1),
                      "window_mass_max": round(m_max, 1),
                      "signal": int(histo["Z_max"] > threshold)})
        plot_single_histogram(histo, threshold,
                           RESULTS_FOLDER / f"{histo['id']}.png")

    pd.DataFrame(rows).to_csv(RESULTS_FOLDER / "blackbox_results.csv",
                               index=False)
    print(f"\nPlots and table saved in: {RESULTS_FOLDER}")


if __name__ == "__main__":
    main()
