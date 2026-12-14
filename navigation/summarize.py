# SPDX-License-Identifier: MIT
"""Summary of navigation Monte Carlo results (folders written by run_filter.py).

Per folder, pooling all runs of all trajectories:
  diverged [%]     runs whose position RMSE exceeds 10% of the mean range of the trajectory
  RMSE/range [%]   position RMSE normalized by the mean range, converged runs only (mean +- std)
  epi / NIS [%]    frames rejected by the epistemic gate / by the NIS gate (mean over runs)

    python -m navigation.summarize results/clean/*
"""

import argparse
import glob
import os

import numpy as np

DIVERGENCE_FRACTION = 0.10


def summarize(folder):
    rmse, epi, nis = [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "trajectory_*.npz"))):
        d = np.load(path)
        err = np.linalg.norm(d["x_est"][..., :3] - d["x_true"][None, :, :3], axis=2)        # (runs, N)
        rmse.append(np.sqrt(np.mean(err ** 2, axis=1)) / np.linalg.norm(d["x_true"][:, :3], axis=1).mean())
        epi.append(d["epistemic_rejected"].reshape(len(err), -1, 3).any(axis=2).mean(axis=1))
        nis.append(d["nis_rejected"].mean(axis=1))
    if not rmse:
        return None
    rmse, epi, nis = (np.concatenate(a) for a in (rmse, epi, nis))
    ok = rmse <= DIVERGENCE_FRACTION
    return dict(runs=len(rmse), diverged=100 * (~ok).mean(), rmse=100 * rmse[ok].mean() if ok.any() else np.nan,
                rmse_std=100 * rmse[ok].std() if ok.any() else np.nan, epi=100 * epi.mean(), nis=100 * nis.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    args = ap.parse_args()
    print(f"{'folder':40s} {'runs':>6s} {'diverged %':>11s} {'RMSE/range %':>15s} {'epi %':>7s} {'NIS %':>7s}")
    for folder in args.folders:
        s = summarize(folder)
        if s is not None:
            print(f"{os.path.basename(os.path.normpath(folder)):40s} {s['runs']:6d} {s['diverged']:11.1f} "
                  f"{s['rmse']:8.2f} ± {s['rmse_std']:4.2f} {s['epi']:7.1f} {s['nis']:7.1f}")


if __name__ == "__main__":
    main()
