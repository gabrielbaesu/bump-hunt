# Bump Hunt

Solution to the **Bump Hunt Challenge**: given an invariant-mass histogram, decide whether it contains a *bump*,
i.e. a small Gaussian peak (2-3 bins wide, local significance between 4σ and 6σ) on top of a smooth, falling
background of unknown shape. The training set has 100 labelled histograms (50 background only, 50 signal +
background); the black box has 10 unlabelled histograms, built from background shapes that do not appear in the
training set.

The original text of the challenge is in [`download/README.md`](download/README.md).

## Methods

| File | What it does |
|---|---|
| `bump_hunt_gp.py` | **Version 1.** Sliding window + Gaussian Process: at each window position the GP estimates the background using only the bins *outside* the window, then computes Z = (N − B) / √(B + σ_B²). The decision uses the maximum Z_max (threshold chosen on the training set). Results in `results_gp/`. |
| `bump_hunt_lr.py` | **Version 2.** Same background model, but the test is a background + signal fit with a Poisson likelihood ratio. Results in `results_lr/`. |
| `toy_montecarlo.py`, `toy_montecarlo_lr.py` | Toy Monte Carlo to compute the global p-value (look-elsewhere effect) of the two methods. Results in `results_toy/` and `results_toy_lr/`. |
| `generator/` | Scripts to generate simulated datasets in the challenge format and compare the methods (pilot run in `generated_data/pilot/`). They need the external generator `Bump_Generation-main/` in the project folder, which is not included in this repository. |
| `plot_histogram.py` | Plots a histogram of the data. |

## Documentation

Detailed explanations (intuition, step-by-step maths and code) are in the PDFs in [`docs/`](docs/):

- `Gaussian_Processes_Bump_Hunt.pdf`: GP method (version 1)
- `Likelihood_Ratio_Bump_Hunt.pdf`: S+B fit and likelihood ratio (version 2)
- `Toy_Monte_Carlo_Bump_Hunt.pdf`: toy Monte Carlo and global p-value

## Usage

```bash
pip install -r requirements.txt
python bump_hunt_gp.py      # version 1
python bump_hunt_lr.py      # version 2
```

The data (`training.csv`, `black_box.csv`) are in the `download/` folder.
