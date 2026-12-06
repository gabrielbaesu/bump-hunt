"""
==========================================================================
 APPLIES v1 (GP + window) AND v2 (S+B fit + likelihood ratio) TO A DATASET
==========================================================================

New file: it imports bump_hunt_gp.py (v1) and bump_hunt_lr.py (v2) without
modifying them and uses their scan functions as they are.

For each histogram it saves:
  hist_id, label, n_bin,
  Z_max_v1, c_v1   -> maximum of the v1 scan and the bin where it falls
  Z_max_v2, c_v2   -> same for v2 (c = centre of the S+B fit)
  sigma_v2, s_v2   -> width (bins) and signal events of the v2 fit

Usage (from the project folder):
  python generator/evaluate_methods.py --data generated_data/pilot/histograms.csv
  python generator/evaluate_methods.py --data download/training.csv --output ...

The computations are independent between histograms, so we spread them
over several processes (--processes). Each process uses a single BLAS
thread (OMP_NUM_THREADS=1, already set by bump_hunt_lr.py on import).
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

# the v1 and v2 scripts can be in a "code" subfolder or in the project
# folder itself: we look
# for them in both possible locations
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
for c in (PROJECT_FOLDER / "code", PROJECT_FOLDER):
    if (c / "bump_hunt_lr.py").exists():
        sys.path.insert(0, str(c))
        break
import bump_hunt_gp as v1  # noqa: E402
import bump_hunt_lr as v2  # noqa: E402


def evaluate_one(histo):
    """v1 and v2 scan of a single histogram (run in one process)."""
    n = histo["counts"]
    row = {"hist_id": histo["id"], "label": histo["label"], "n_bin": len(n)}

    # v1: window Z at each position
    try:
        Z1 = v1.scan(n)[0]
        c1 = int(np.nanargmax(Z1))
        row.update(Z_max_v1=float(Z1[c1]), c_v1=c1)
    except Exception as err:  # a failed fit must not stop everything
        row.update(Z_max_v1=np.nan, c_v1=-1, error_v1=str(err)[:80])

    # v2: sqrt(q) of the S+B fit at each position
    try:
        Z2, fit, _ = v2.scan(n)
        c2 = int(np.nanargmax(Z2))
        row.update(Z_max_v2=float(Z2[c2]), c_v2=float(fit[c2, 1]),
                    sigma_v2=float(fit[c2, 2]), s_v2=float(fit[c2, 0]))
    except Exception as err:
        row.update(Z_max_v2=np.nan, c_v2=-1, error_v2=str(err)[:80])
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="CSV in the challenge format")
    p.add_argument("--output", help="results CSV (default: next to the data)")
    p.add_argument("--processes", type=int, default=os.cpu_count())
    a = p.parse_args()

    data = Path(a.data)
    output = Path(a.output) if a.output else data.parent / "results_v1_v2.csv"
    histograms = v1.read_histograms(data)
    print(f"{len(histograms)} histograms from {data}, {a.processes} processes")

    t0 = time.time()
    rows = []
    with Pool(a.processes) as pool:
        for k, r in enumerate(pool.imap(evaluate_one, histograms, chunksize=2), 1):
            rows.append(r)
            if k % 50 == 0 or k == len(histograms):
                print(f"  {k}/{len(histograms)}  ({time.time() - t0:.0f} s)",
                      flush=True)
    pd.DataFrame(rows).round(4).to_csv(output, index=False)
    print(f"> results in {output}")


if __name__ == "__main__":
    main()
