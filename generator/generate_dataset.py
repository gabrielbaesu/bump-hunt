"""
==========================================================================
 GENERATES A SIMULATED DATASET IN THE BUMP HUNT CHALLENGE FORMAT
==========================================================================

What this script does (new file: the original generator in
Bump_Generation-main/ is NOT modified, it is only imported):

  1) step 1 of the generator (sample_functions.py): draws smooth
     backgrounds from 11 families of functions (exponential, 1/x^n,
     parabola, ...);
  2) step 2 of the generator (generate.py): injects a Gaussian signal
     with the desired significance Z (wanted_z), applies the Poisson
     fluctuations and computes the "oracle" profile true_z (Z in each bin
     computed knowing the TRUE background);
  3) converts the .npy files into the CSV format of the challenge
        hist_id, label, bin_low, bin_high, counts
     so bump_hunt_gp.py and bump_hunt_lr.py read them without changes;
  4) writes a second CSV with the "truth" of each histogram:
        hist_id, label, family, n_bin, wanted_z, mu, injected_bin,
        injected_mass, injected_true_z, true_z_max
     (family = background family, injected_bin / injected_mass /
     injected_true_z = bin, mass and true_z where the signal was injected)

Usage (from the project folder):
  python generator/generate_dataset.py --name pilot
  python generator/generate_dataset.py --name backgrounds --n_backgrounds 1100 \
         --n_histograms 2000 --signal_fraction 0 --seed 2
  python generator/generate_dataset.py --name signals --n_backgrounds 1100 \
         --n_histograms 2000 --signal_fraction 1 --z_min 2 --z_max 8 --seed 3

The output goes into Project/generated_data/<name>/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# --- paths: this file is in Project/generator/ ---
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
GENERATOR_FOLDER = PROJECT_FOLDER / "Bump_Generation-main"
CONFIG_DEFAULT = Path(__file__).resolve().parent / "config_bumphunt.yaml"

# the generator imports its modules by name ("import functions", ...),
# so its folder must be in the Python path
sys.path.insert(0, str(GENERATOR_FOLDER))
import sample_functions  # noqa: E402  (step 1 of the generator)
import generate          # noqa: E402  (step 2 of the generator)


# the 11 background families of the generator (functions.py)
FAMILIES = ["exponential", "linear", "one_over_x", "one_over_x_squared",
            "one_over_x_cubed", "one_over_x_to_4th", "one_over_x_to_nth",
            "parabola_half", "ln_negative", "cos_quarter", "cosh_half"]


def load_npy(folder, name):
    """Reads a .npy file of the generator (rows of different length -> pickle)."""
    return np.load(folder / f"{name}.npy", allow_pickle=True)


def convert_to_csv(npy_folder, out_folder, prefix):
    """Turns the output of the generator into the two CSV files described above."""
    counts = load_npy(npy_folder, "bin_content")
    edges = load_npy(npy_folder, "bin_edges")
    true_z = load_npy(npy_folder, "true_z")
    signal_shapes = load_npy(npy_folder, "signal_shape")
    z_mu = load_npy(npy_folder, "wanted_z_and_mu")
    names = load_npy(npy_folder, "names")

    bin_rows, truth_rows = [], []
    for k in range(len(counts)):
        hist_id = f"{prefix}_{k + 1:05d}"
        n = np.asarray(counts[k], dtype=int)
        e = np.asarray(edges[k], dtype=float)
        z = np.asarray(true_z[k], dtype=float)
        wanted_z, mu = float(z_mu[k][0]), float(z_mu[k][1])
        label = int(mu > 0)  # mu = 0 -> background only

        # The bin where the signal was injected is the maximum of its
        # shape (the shape exists even if mu = 0, but there it does not matter)
        j = int(np.argmax(signal_shapes[k]))
        # the name is "function_parameters..._copy": we keep only the function,
        # i.e. the longest name in the list that is at the start of the string
        name = str(np.ravel(names[k])[0])
        family = max((f for f in FAMILIES if name.startswith(f + "_")),
                       key=len, default=name)

        for i in range(len(n)):
            bin_rows.append((hist_id, label, e[i], e[i + 1], n[i]))
        truth_rows.append({
            "hist_id": hist_id, "label": label, "family": family,
            "n_bin": len(n),
            "wanted_z": round(wanted_z, 4) if label else 0.0,
            "mu": round(mu, 3),
            "injected_bin": j if label else -1,
            "injected_mass": round(0.5 * (e[j] + e[j + 1]), 2) if label else np.nan,
            "injected_true_z": round(z[j], 4) if label else np.nan,
            "true_z_max": round(z.max(), 4),
        })

    out_folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bin_rows, columns=["hist_id", "label", "bin_low", "bin_high",
                                     "counts"]
                 ).to_csv(out_folder / "histograms.csv", index=False,
                          float_format="%.4f")
    pd.DataFrame(truth_rows).to_csv(out_folder / "truth.csv", index=False)
    print(f"> {len(truth_rows)} histograms written to {out_folder}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIG_DEFAULT))
    p.add_argument("--name", required=True, help="name of the dataset")
    p.add_argument("--n_backgrounds", type=int, help="distinct backgrounds (step 1)")
    p.add_argument("--n_histograms", type=int, help="total histograms (step 2)")
    p.add_argument("--signal_fraction", type=float)
    p.add_argument("--z_min", type=float)
    p.add_argument("--z_max", type=float)
    p.add_argument("--seed", type=int, help="seed of both steps")
    p.add_argument("--pool", type=int, help="parallel processes")
    a = p.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    cf, cg = cfg["functions"], cfg["generate"]

    base = PROJECT_FOLDER / "generated_data" / a.name
    cf["output_dir"] = str(base / "npy_backgrounds")
    cg["input_paths"] = [cf["output_dir"]]
    cg["output_dir"] = str(base / "npy_generated")
    if a.n_backgrounds is not None:
        cf["number_of_samples"] = a.n_backgrounds
    if a.n_histograms is not None:
        cg["number_of_samples"] = a.n_histograms
    if a.signal_fraction is not None:
        cg["percent_with_signal"] = a.signal_fraction
    if a.z_min is not None:
        cg["z_range"][0] = a.z_min
    if a.z_max is not None:
        cg["z_range"][1] = a.z_max
    if a.seed is not None:
        cf["seed"] = a.seed
        cg["seed"] = a.seed
    if a.pool is not None:
        cg["pool"] = a.pool

    sample_functions.sample_functions(cf)   # step 1
    generate.generate(cg)                   # step 2
    convert_to_csv(Path(cg["output_dir"]), base, a.name)


if __name__ == "__main__":
    main()
