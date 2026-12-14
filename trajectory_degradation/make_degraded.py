# SPDX-License-Identifier: MIT
"""Create degraded copies of Envisat trajectories with target glare and/or Sun lens flare.

Input:  the released trajectories, <root>/trajectory_XX/{poses_j2000.csv, rgb/, mask/, mask_earth/}
Output: <out>/trajectory_XX/{poses_j2000.csv, rgb/, degradation_frames.csv, degradation_info.json},
        readable by energyuq.datasets.TrajectoryDataset (infer.py --trajectory-root <out>)

    # the five degraded trajectories of the paper
    python -m trajectory_degradation.make_degraded --root $TRAJ --out $TRAJ_DEGRADED --flare-dir $FLARES --paper

    # custom
    python -m trajectory_degradation.make_degraded --root $TRAJ --out $OUT --flare-dir $FLARES \
        --trajectories 7 --variant combined --glare-severity 4 --flare-severity 2 --seed 3

The flare images (1440x1440, named as the keys of artifacts.FLARE_ASSETS, e.g. 0047.png) are not distributed here.
"""

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from trajectory_degradation.artifacts import VARIANTS, TrajectoryArtifacts

# Settings of the degraded trajectories of the paper (one event of 30-40% of the trajectory each)
PAPER = {
    0: dict(variant="combined", glare_severity=4, flare_severity=1, strength=2.0, seed=9890, flare_assets=["0047"]),
    1: dict(variant="sun_flare", flare_severity=1, strength=2.0, seed=1, flare_assets=["0001", "0029", "0035", "0047"]),
    2: dict(variant="sun_flare", flare_severity=1, strength=2.0, seed=989, flare_assets=["0035"]),
    3: dict(variant="target_glare", glare_severity=4, strength=4.0, seed=3),
    4: dict(variant="target_glare", glare_severity=5, strength=1.0, seed=4),
}
COMMON = dict(n_events=1, duration_frac=(0.3, 0.4))


def read_mask(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("L")) > 0)


def degrade(root, out, tid, flare_dir, settings):
    name = f"trajectory_{tid:02d}"
    src, dst = os.path.join(root, name), os.path.join(out, name)
    os.makedirs(os.path.join(dst, "rgb"), exist_ok=True)
    shutil.copy(os.path.join(src, "poses_j2000.csv"), dst)
    poses = pd.read_csv(os.path.join(src, "poses_j2000.csv"), comment="#")
    art = TrajectoryArtifacts(poses, flare_dir=flare_dir, **settings)

    for i, pose in enumerate(tqdm(poses["pose_id"].values.astype(int), desc=name)):
        img = np.asarray(Image.open(os.path.join(src, "rgb", f"{pose:06d}.png")).convert("RGB"), dtype=np.float32)
        x = torch.from_numpy(img / 255.0).permute(2, 0, 1).clone()
        target = read_mask(os.path.join(src, "mask", f"{pose:06d}_000000.png")) if art.glare_active(i) else None
        earth = read_mask(os.path.join(src, "mask_earth", f"{pose:06d}.png")) if art.flare_active(i) else None
        x = art(x, i, target_mask=target, earth_mask=earth)
        out_img = (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(out_img).save(os.path.join(dst, "rgb", f"{pose:06d}.png"))

    glare, flare = art.glare_intensity, art.flare_intensity
    affected = (glare > 1e-3) | (flare > 1e-3)
    pd.DataFrame({"pose_id": poses["pose_id"].values, "affected": affected.astype(int), "glare_intensity": glare.round(4),
                  "flare_intensity": flare.round(4), "sun_angle_deg": art.theta.round(2)}
                 ).to_csv(os.path.join(dst, "degradation_frames.csv"), index=False)
    with open(os.path.join(dst, "degradation_info.json"), "w") as f:
        json.dump({**settings, "duration_frac": list(settings["duration_frac"]), "trajectory": tid,
                   "flare_asset": art.asset_name, "n_affected_frames": int(affected.sum())}, f, indent=2)
    print(f"{name}: {int(affected.sum())} degraded frames -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="released trajectories (extracted tars)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flare-dir", default=None, help="folder of the flare images (needed for sun_flare / combined)")
    ap.add_argument("--paper", action="store_true", help="the five degraded trajectories of the paper")
    ap.add_argument("--trajectories", type=int, nargs="+", default=[])
    ap.add_argument("--variant", choices=VARIANTS, default="combined")
    ap.add_argument("--glare-severity", type=int, default=3, choices=range(1, 6))
    ap.add_argument("--flare-severity", type=int, default=3, choices=range(1, 6))
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="seed of the first trajectory (+1 for each following one)")
    ap.add_argument("--n-events", type=int, default=COMMON["n_events"])
    ap.add_argument("--duration-frac", type=float, nargs=2, default=COMMON["duration_frac"])
    ap.add_argument("--flare-assets", nargs="+", default=None)
    args = ap.parse_args()

    if args.paper:
        jobs = {tid: {**COMMON, "glare_severity": 3, "flare_severity": 3, **s} for tid, s in PAPER.items()}
    else:
        jobs = {tid: dict(variant=args.variant, glare_severity=args.glare_severity, flare_severity=args.flare_severity,
                          strength=args.strength, seed=args.seed + k, n_events=args.n_events,
                          duration_frac=tuple(args.duration_frac), flare_assets=args.flare_assets)
                for k, tid in enumerate(args.trajectories)}
    for tid, settings in jobs.items():
        degrade(args.root, args.out, tid, args.flare_dir, settings)


if __name__ == "__main__":
    main()
