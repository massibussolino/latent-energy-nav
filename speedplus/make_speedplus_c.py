# SPDX-License-Identifier: MIT
"""Generate SPEED+-C: corrupted copies of SPEED+ synthetic validation images.

Each image receives one corruption drawn uniformly from corruptions.CORRUPTIONS, at a severity drawn uniformly in
1..5. Output, read by energyuq.datasets.SpeedDataset(split="degraded"):

    <root>/synthetic/test_degraded/<filename>      corrupted images
    <root>/synthetic/test_degraded.json            validation labels of those images + corruption and severity

    python -m speedplus.make_speedplus_c --root /data/speedplusv2 --num-images 2000 --seed 0
"""

import argparse
import os
import random

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from speedplus.corruptions import corrupt


class _Corrupt(Dataset):
    """One item = one image corrupted and written to disk (parallelized by the DataLoader workers)."""

    def __init__(self, src_dir, dst_dir, filenames, seed):
        self.src_dir, self.dst_dir, self.filenames, self.seed = src_dir, dst_dir, filenames, seed

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        random.seed(self.seed * 1_000_003 + idx)        # reproducible regardless of the number of workers
        torch.manual_seed(self.seed * 1_000_003 + idx)
        name = self.filenames[idx]
        img, corruption, severity = corrupt(Image.open(os.path.join(self.src_dir, name)))
        img.save(os.path.join(self.dst_dir, name))
        return name, corruption, severity


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="SPEED+ root (contains synthetic/)")
    ap.add_argument("--num-images", type=int, default=2000, help="validation images to corrupt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    synthetic = os.path.join(args.root, "synthetic")
    labels = pd.read_json(os.path.join(synthetic, "validation.json"))
    labels = labels.sample(n=min(args.num_images, len(labels)), random_state=args.seed).reset_index(drop=True)
    dst = os.path.join(synthetic, "test_degraded")
    os.makedirs(dst, exist_ok=True)

    loader = DataLoader(_Corrupt(os.path.join(synthetic, "images"), dst, labels["filename"].tolist(), args.seed),
                        batch_size=1, num_workers=args.workers, collate_fn=lambda b: b[0])
    log = {name: (c, s) for name, c, s in loader}
    labels["corruption"] = labels["filename"].map(lambda f: log[f][0])
    labels["severity"] = labels["filename"].map(lambda f: log[f][1])
    labels.to_json(os.path.join(synthetic, "test_degraded.json"), orient="records")
    print(f"{len(labels)} corrupted images in {dst}")
    print(labels.groupby("corruption").size().to_string())


if __name__ == "__main__":
    main()
