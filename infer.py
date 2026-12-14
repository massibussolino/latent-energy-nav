# SPDX-License-Identifier: MIT
"""Run a trained method and save predictions and uncertainties, one npz per split.

    # SPEED+: validation, hardware-in-the-loop domains, SPEED+-C and an out-of-distribution image folder
    python infer.py --method energy --checkpoint runs/energy/speed/<run>/best_model.pth \
        --dataset speed --root /data/speedplusv2 --splits validation lightbox sunlamp degraded --ood /data/coco_subset

    # Envisat trajectories (clean / degraded), used by the navigation filter
    python infer.py --method der --checkpoint runs/der/envisat/<run>/best_model.pth \
        --dataset envisat --root /data/envisat --trajectory-root /data/trajectories --trajectories 0-19
    python infer.py ... --trajectory-root /data/trajectories_degraded --trajectories 0-4 --noise-sigma 0.02 --tag degraded

The validation split is always processed first and divided into two random halves (validation.npz, "calibration"
mask): the calibration half sets the Gaussian of the proposed method (gaussian.npz) and the epistemic gate thresholds,
the other half is the one on which validation metrics are reported. normalization.npz holds the training statistics of
the targets. Saved arrays (npz):
    target, mean      : (N, 3) [los_x, los_y, range] in physical units (no target for the OOD folder)
    aleatoric         : (N, 3) predicted variance, standardized units      (energy, ensemble, der, nll)
    epistemic         : (N,) Mahalanobis distance (energy) / (N, 3) variance in standardized units (ensemble, der)
    z                 : (N, 8) conditioned latent (energy)
    inference_time    : (N,) forward time per sample [s]
"""

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from energyuq.datasets import EnvisatDataset, ImageFolderDataset, SpeedDataset, TrajectoryDataset, unnormalize
from energyuq.methods import METHODS, Predictor, calibration_split


def run(predictor, dataset, batch_size, workers):
    """Predictions over a dataset; the mean (and target) are unnormalized with the checkpoint statistics."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    sync = torch.cuda.synchronize if predictor.device.type == "cuda" else (lambda: None)
    predictor.predict(next(iter(loader))[0])        # warm-up, excluded from the timing
    out = {}
    for batch in loader:
        sync()
        t0 = time.perf_counter()
        pred = predictor.predict(batch[0])
        sync()
        pred["inference_time"] = np.full(len(batch[0]), (time.perf_counter() - t0) / len(batch[0]))
        if len(batch) > 1:
            pred["target"] = batch[1].numpy()
        for k, v in pred.items():
            out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    for k in ("mean", "target"):
        if k in out:
            out[k] = unnormalize(torch.from_numpy(out[k]), predictor.normalization).numpy()
    return out


def save(path, arrays):
    np.savez(path, **arrays)
    print(f"saved {path} ({len(arrays['mean'])} samples)")


def parse_ids(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--checkpoint", required=True, help="best_model.pth (ensemble: folder with member_XX/)")
    ap.add_argument("--dataset", required=True, choices=["speed", "envisat"])
    ap.add_argument("--root", required=True, help="dataset root (its validation split is always evaluated)")
    ap.add_argument("--splits", nargs="*", default=[], help="speed: lightbox sunlamp degraded")
    ap.add_argument("--ood", default=None, help="folder of unlabelled out-of-distribution images")
    ap.add_argument("--ood-samples", type=int, default=500)
    ap.add_argument("--trajectory-root", default=None, help="envisat: folder of the rendered trajectories")
    ap.add_argument("--trajectories", type=parse_ids, default=range(0), help="trajectory ids, e.g. 0-19")
    ap.add_argument("--noise-sigma", type=float, default=0.0, help="Gaussian image noise on the trajectories")
    ap.add_argument("--tag", default="", help="suffix of the trajectory files, e.g. degraded")
    ap.add_argument("--out", default=None, help="output folder (default: next to the checkpoint)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = Predictor(args.method, args.checkpoint, device)
    out_dir = args.out or (args.checkpoint if os.path.isdir(args.checkpoint) else os.path.dirname(args.checkpoint))
    out_dir = os.path.join(out_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    Dataset = SpeedDataset if args.dataset == "speed" else EnvisatDataset
    norm = predictor.normalization
    np.savez(os.path.join(out_dir, "normalization.npz"), **norm)

    # In-distribution reference: fit of the latent Gaussian (energy) and epistemic gate thresholds (all methods)
    val = run(predictor, Dataset(args.root, "validation", normalization=norm), args.batch_size, args.workers)
    cal_idx, _ = calibration_split(len(val["mean"]))
    val["calibration"] = np.isin(np.arange(len(val["mean"])), cal_idx)
    if args.method == "energy":
        mu, precision = predictor.fit_gaussian(val["z"][cal_idx])
        val["epistemic"] = predictor.mahalanobis(val["z"])
        np.savez(os.path.join(out_dir, "gaussian.npz"), mean=mu, precision=precision)
    save(os.path.join(out_dir, "validation.npz"), val)

    for split in args.splits:
        save(os.path.join(out_dir, f"{split}.npz"), run(predictor, Dataset(args.root, split, normalization=norm), args.batch_size, args.workers))

    if args.ood:
        ood = ImageFolderDataset(args.ood)
        idx = torch.randperm(len(ood), generator=torch.Generator().manual_seed(0))[:args.ood_samples].tolist()
        save(os.path.join(out_dir, "ood.npz"), run(predictor, Subset(ood, idx), args.batch_size, args.workers))

    for tid in args.trajectories:
        traj = TrajectoryDataset(args.trajectory_root, tid, norm, noise_sigma=args.noise_sigma, noise_seed=tid)
        suffix = f"_{args.tag}" if args.tag else ""
        save(os.path.join(out_dir, f"trajectory_{tid}{suffix}.npz"), run(predictor, traj, args.batch_size, args.workers))


if __name__ == "__main__":
    main()
