# Bump Hunt Challenge

## Background

At the LHC, new particles are often searched for as a **bump**: a narrow, local excess of events on top of a
smoothly falling *invariant-mass* spectrum. The smooth part (the **background**) comes from known physics, and
its exact shape is usually not known in advance. A new particle decaying into the measured final state shows up
as extra events concentrated in a few neighbouring mass bins.

Every histogram in this challenge is a simulated mass spectrum:

* the **background** is a smooth, falling curve. Different histograms have different shapes, normalisations and
  mass ranges;
* the bin contents are **Poisson-distributed** event counts, so every histogram fluctuates statistically;
* some histograms also contain a **signal**: a narrow Gaussian bump, roughly 2–3 bins wide. Its position
  is random. Its strength is between **4σ and 6σ** of local significance, which is not obvious to the eye and
  not hopeless either.

## Your task

1. Use the **training** set to develop a method that decides whether a histogram contains a bump.
2. Apply your method to the 10 **black-box** histograms and tell us which ones contain a signal.

You can use any method you like, e.g. fitting a background function, a sliding-window test, a machine-learning
classifier, or a combination. **Important:** the black-box histograms are made from **background shapes that do not
appear in the training set**. A method that only memorises the training shapes will fail, so think about what
actually distinguishes a bump from a smooth curve.

## Data

```
training.csv     100 histograms with labels (0 = background only, 1 = signal + background)
black_box.csv    10 histograms, no labels
```

The training set has 50 background-only and 50 signal + background histograms, in random order.
The black box contains some histograms of each kind, and the split is not necessarily 5/5.

Both files have one row per bin, and all bins of one histogram share the same `hist_id`:

| column     | meaning                                   |
|------------|-------------------------------------------|
| `hist_id`  | which histogram the bin belongs to, e.g. `train_001` |
| `label`    | training only: 0 = background only, 1 = signal + background |
| `bin_low`  | lower edge of the bin (mass, GeV)         |
| `bin_high` | upper edge of the bin (mass, GeV)         |
| `counts`   | number of events in the bin (integer)     |

Things to be aware of:

* histograms have **different numbers of bins** (30–200) and **different mass ranges**;
* bins are **not of equal width**. They grow with mass and follow the detector resolution, so a signal has
  about the same width *in bins* everywhere;
* counts range from a few per bin to several thousand, so the statistical uncertainty of a bin is about √counts.

In Python, for example:

```python
import pandas as pd
train = pd.read_csv("training.csv")
for hist_id, h in train.groupby("hist_id"):
    label = h["label"].iloc[0]
    counts = h["counts"].to_numpy()
    ...
```
