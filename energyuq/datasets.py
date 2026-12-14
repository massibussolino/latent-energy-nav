# SPDX-License-Identifier: MIT
"""Datasets. Every labelled item is (image, los_rng[, mask]):

  image   : (3, 480, 480) float tensor in [0, 1]
  los_rng : [los_x, los_y, range], standardized. los is the projection of the target centre as a fraction of the
            image width/height, range is the camera-target distance in metres.
  mask    : (1, 480, 480) target mask (only with masks=True)

Standardization uses the statistics of the split itself unless `normalization` is given: pass the training-set
statistics (stored in every checkpoint) for validation/test splits.
"""

import json
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

IMAGE_SIZE = (480, 480)
NORMALIZATION_KEYS = ("los_mean", "los_std", "rng_mean", "rng_std")


def unnormalize(los_rng, normalization):
    """Standardized (..., 3) tensor -> physical [los_x, los_y, range]."""
    n = {k: torch.as_tensor(np.asarray(normalization[k]), dtype=los_rng.dtype, device=los_rng.device) for k in NORMALIZATION_KEYS}
    return torch.cat([los_rng[..., :2] * n["los_std"] + n["los_mean"],
                      los_rng[..., 2:] * n["rng_std"] + n["rng_mean"]], dim=-1)


def load_image(path):
    return TF.to_tensor(Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR))


def load_mask(path):
    return TF.to_tensor(Image.open(path).convert("L").resize(IMAGE_SIZE, Image.BILINEAR))


class LosRangeDataset(Dataset):
    """Shared logic: standardization of [los, range], training augmentation, item assembly.

    Subclasses set self.image_paths, self.mask_paths (or None), self.los (N, 2), self.rng (N,) and call _setup().
    """

    rotations = (0,)        # allowed multiples of 90 deg for the training augmentation

    def _setup(self, normalization, augment):
        if normalization is None:
            normalization = {"los_mean": self.los.mean(0), "los_std": self.los.std(0),
                             "rng_mean": self.rng.mean(), "rng_std": self.rng.std()}
        self.normalization = {k: np.asarray(normalization[k], dtype=np.float64) for k in NORMALIZATION_KEYS}
        n = self.normalization
        los = (self.los - n["los_mean"]) / n["los_std"]
        rng = (self.rng - n["rng_mean"]) / n["rng_std"]
        self.targets = np.concatenate([los, rng[:, None]], axis=1).astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        image = load_image(self.image_paths[idx])
        los_rng = torch.from_numpy(self.targets[idx].copy())
        mask = load_mask(self.mask_paths[idx]) if self.mask_paths is not None else None
        if self.augment:
            image, los_rng, mask = self._augment(image, los_rng, mask)
        return (image, los_rng) if mask is None else (image, los_rng, mask)

    def _augment(self, image, los_rng, mask):
        # Rotation by k x 90 deg about the image centre; the LOS is rotated in physical units
        k = self.rotations[torch.randint(len(self.rotations), (1,)).item()]
        if k:
            image = TF.rotate(image, 90 * k)
            mask = TF.rotate(mask, 90 * k) if mask is not None else None
            mean = torch.as_tensor(self.normalization["los_mean"], dtype=los_rng.dtype)
            std = torch.as_tensor(self.normalization["los_std"], dtype=los_rng.dtype)
            x, y = (los_rng[:2] * std + mean - 0.5).unbind()
            for _ in range(k):
                x, y = y, -x
            los_rng[:2] = (torch.stack([x, y]) + 0.5 - mean) / std
        if torch.rand(1) < 0.5:
            image = torch.clamp(image + torch.randn_like(image) * np.random.uniform(0, 0.1), 0, 1)
        if torch.rand(1) < 0.5:
            image = TF.gaussian_blur(image, kernel_size=5, sigma=np.random.uniform(0.1, 2.0))
        return image, los_rng, mask


class SpeedDataset(LosRangeDataset):
    """SPEED+ (Park et al., 2022).

    split: train | validation | degraded (SPEED+-C) | lightbox | sunlamp
    Layout: <root>/synthetic/{images, masks, test_degraded, train.json, validation.json, test_degraded.json}
            <root>/{lightbox, sunlamp}/{images, masks, test.json}
    """

    K = np.array([[2988.5795163815555, 0.0, 960.0],
                  [0.0, 2988.3401159176124, 600.0],
                  [0.0, 0.0, 1.0]])
    rotations = (0, 2)      # images are resized to a square: only 180 deg keeps the geometry consistent

    def __init__(self, root, split="train", masks=False, normalization=None):
        domain = split if split in ("lightbox", "sunlamp") else "synthetic"
        label_file = {"train": "train.json", "validation": "validation.json", "degraded": "test_degraded.json"}.get(split, "test.json")
        image_dir = os.path.join(root, domain, "test_degraded" if split == "degraded" else "images")
        labels = pd.read_json(os.path.join(root, domain, label_file))

        r = np.stack(labels["r_Vo2To_vbs_true"].values).astype(np.float64)    # target position in the camera frame
        uv = (self.K @ r.T).T
        self.los = uv[:, :2] / uv[:, 2:] / (2 * self.K[:2, 2])
        self.rng = np.linalg.norm(r, axis=1)
        self.image_paths = [os.path.join(image_dir, f) for f in labels["filename"]]
        self.mask_paths = ([os.path.join(root, domain, "masks", os.path.splitext(f)[0] + ".png") for f in labels["filename"]]
                           if masks else None)
        self._setup(normalization, augment=split == "train")


class EnvisatDataset(LosRangeDataset):
    """Envisat random-pose training set.

    split: train | validation
    Layout: <root>/{images_raw, masks}, <root>/database_info/{labels.json, train.json, validation.json}
    """

    rotations = (0, 1, 2, 3)

    def __init__(self, root, split="train", masks=False, normalization=None):
        info = os.path.join(root, "database_info")
        with open(os.path.join(info, f"{split}.json")) as f:
            names = set(json.load(f))
        with open(os.path.join(info, "labels.json")) as f:
            labels = [e for e in json.load(f) if os.path.basename(e["img_raw_path"]) in names]
        files = [os.path.basename(e["img_raw_path"]) for e in labels]

        self.los = np.array([e["Target center"] for e in labels], dtype=np.float64)
        self.rng = np.array([e["Target range"] for e in labels], dtype=np.float64)
        self.image_paths = [os.path.join(root, "images_raw", f) for f in files]
        self.mask_paths = [os.path.join(root, "masks", f) for f in files] if masks else None
        self._setup(normalization, augment=split == "train")


class TrajectoryDataset(LosRangeDataset):
    """One relative trajectory around Envisat (inference only), in the layout of the released dataset
    (https://huggingface.co/datasets/panoptes-render/envisat-trajectories):

        <root>/trajectory_XX/poses_j2000.csv, <root>/trajectory_XX/rgb/<pose_id:06d>.png

    The ground truth [los, range] is the pinhole projection of the target centre with the camera pose.
    noise_sigma adds Gaussian noise to the image, deterministic per (noise_seed, pose).
    """

    RENDER_SIZE = 960
    K = np.array([[1182.0, 0.0, 480.0], [0.0, 1182.0, 480.0], [0.0, 0.0, 1.0]])     # on the native 960x960 render

    def __init__(self, root, trajectory_id, normalization, noise_sigma=0.0, noise_seed=0):
        self.trajectory_root = os.path.join(root, f"trajectory_{int(trajectory_id):02d}")
        self.labels = pd.read_csv(os.path.join(self.trajectory_root, "poses_j2000.csv"), comment="#")
        col = lambda *names: self.labels[list(names)].values.astype(np.float64)

        self.pose_ids = self.labels["pose_id"].values.astype(np.int64)
        self.time_s = self.labels["timestamp_mjd"].values.astype(np.float64) * 86400.0
        self.camera_pos, self.camera_quat = col("camera_x", "camera_y", "camera_z"), col("camera_qx", "camera_qy", "camera_qz", "camera_qw")
        self.target_pos, self.target_vel = col("target_x", "target_y", "target_z"), col("target_vx", "target_vy", "target_vz")
        self.chaser_pos, self.chaser_vel = col("chaser_x", "chaser_y", "chaser_z"), col("chaser_vx", "chaser_vy", "chaser_vz")
        self.chaser_quat = col("chaser_qx", "chaser_qy", "chaser_qz", "chaser_qw")

        # Quaternions are J2000, object -> world, scalar last; the camera frame is +X right, +Y down, +Z forward
        d_world = self.target_pos - self.camera_pos
        d_cam = np.einsum("nji,nj->ni", Rotation.from_quat(self.camera_quat).as_matrix(), d_world)
        uv = (self.K @ d_cam.T).T
        self.los = uv[:, :2] / uv[:, 2:] / self.RENDER_SIZE
        self.rng = np.linalg.norm(d_world, axis=1)

        self.image_paths = [os.path.join(self.trajectory_root, "rgb", f"{p:06d}.png") for p in self.pose_ids]
        self.mask_paths = None
        self.noise_sigma, self.noise_seed = noise_sigma, noise_seed
        self._setup(normalization, augment=False)

    def __getitem__(self, idx):
        image, los_rng = super().__getitem__(idx)
        if self.noise_sigma > 0:
            g = torch.Generator().manual_seed(self.noise_seed * 1_000_003 + int(self.pose_ids[idx]))
            image = torch.clamp(image + torch.randn(image.shape, generator=g) * self.noise_sigma, 0, 1)
        return image, los_rng


class ImageFolderDataset(Dataset):
    """Unlabelled images of a folder (out-of-distribution probe, e.g. a COCO subset). Items: (image,)."""

    def __init__(self, root, extensions=(".png", ".jpg", ".jpeg")):
        self.image_paths = sorted(os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(extensions))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        return (TF.resize(TF.to_tensor(Image.open(self.image_paths[idx]).convert("RGB")), list(IMAGE_SIZE)),)
