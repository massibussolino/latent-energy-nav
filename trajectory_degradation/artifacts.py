# SPDX-License-Identifier: MIT
"""Optical degradations of a trajectory: target glare and Sun lens flare, fading in and out over the sequence.

- Target glare: bloom (Gaussian core + Moffat halo) and diffraction spikes, whose sources are only the bright pixels
  inside the target mask, so the Earth in the background never blooms.
- Sun flare: ghost polygons extracted from real flare renders (Flare7K++-style images, 1440x1440), placed along the
  axis from the projected Sun position to the image centre and screen-blended. The Sun direction comes from the
  trajectory dynamics, never from image intensities. The flare is attenuated when the Sun is behind the Earth.

Images are (3, H, W) float tensors in [0, 1]. Severities 1..5 index the tables below. Everything random (events,
flare asset, mirroring, spikes) is drawn once per trajectory from the seed, so the artifact is coherent over frames.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from energyuq.datasets import TrajectoryDataset

VARIANTS = ("target_glare", "sun_flare", "combined")

GLARE_THRESHOLD = 0.35                      # luminance at which target pixels reach full emission
GLARE_GAIN = [1.0, 1.6, 2.4, 3.4, 3.8]
GLARE_RADIUS = [0.7, 0.85, 1.0, 1.6, 2.0]  # multiplier on the bloom radius
SPIKE_WEIGHT = 0.5                          # spikes relative to the bloom

FLARE_GAIN = [1.2, 1.8, 2.6, 3.6, 4.2]
FLARE_SIZE = [0.8, 0.9, 1.0, 1.1, 1.15]
FLARE_OCCLUDED = 0.3                        # attenuation when the Sun is behind the Earth disc
THETA_FULL, THETA_ZERO = 75.0, 115.0        # flare at full strength up to THETA_FULL from the optical axis, zero at THETA_ZERO [deg]
SUN_RADIUS_MAX = 1.0                        # soft limit of the projected Sun distance from the centre [image widths]

# Ghost region of each flare image (1440x1440): ghosts lie in a band from d[0] to d[1] px from the light source, along
# the direction of ghost_pt, with half-width w.
FLARE_ASSETS = {
    "0001": dict(ghost_pt=(740, 900), d=(110, 860), w=240),
    "0009": dict(ghost_pt=(535, 600), d=(170, 900), w=150),
    "0029": dict(ghost_pt=(720, 700), d=(150, 660), w=130),
    "0035": dict(ghost_pt=(490, 580), d=(190, 1130), w=110),
    "0047": dict(ghost_pt=(895, 810), d=(130, 780), w=130),
    "0060": dict(ghost_pt=(870, 570), d=(130, 760), w=280),
}


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _fft_conv(x, k):
    """'Same' convolution of a (C, H, W) tensor with an odd kernel, zero padded."""
    _, h, w = x.shape
    kh, kw = k.shape
    sh, sw = h + kh - 1, w + kw - 1
    y = torch.fft.irfft2(torch.fft.rfft2(x, s=(sh, sw)) * torch.fft.rfft2(k, s=(sh, sw)), s=(sh, sw))
    return y[:, kh // 2:kh // 2 + h, kw // 2:kw // 2 + w]


def _screen(img, layer):
    return 1 - (1 - img) * (1 - layer.clamp(0, 1))


def make_envelope(n, rng, n_events, duration_frac, weights=None):
    """(n,) intensity in [0, 1]: n_events sin^2-shaped events, each lasting a fraction of the trajectory drawn from
    duration_frac and placed in its own slot (with weights: in one of the 25% best windows of the slot)."""
    env = np.zeros(n)
    slot = n / n_events
    for e in range(n_events):
        lo, hi = int(e * slot), int((e + 1) * slot)
        d = max(4, int(min(rng.uniform(*duration_frac) * n, 0.9 * slot)))
        starts = np.arange(lo, max(lo + 1, hi - d + 1))
        if weights is not None and len(starts) > 1:
            cs = np.concatenate([[0.0], np.cumsum(weights)])
            score = (cs[np.minimum(starts + d, n)] - cs[starts]) / d
            starts = starts[score >= np.quantile(score, 0.75)]
        start = int(rng.choice(starts))
        w = np.sin(np.pi * (np.arange(d) + 0.5) / d) ** 2
        seg = env[start:start + d]
        env[start:start + len(seg)] = np.maximum(seg, w[:len(seg)])
    return env


def project_sun(poses, size):
    """Sun position in the image (equidistant model, softly limited) and its angle from the optical axis [deg]."""
    cam = poses[["camera_x", "camera_y", "camera_z"]].values.astype(np.float64)
    quat = poses[["camera_qx", "camera_qy", "camera_qz", "camera_qw"]].values.astype(np.float64)
    v = poses[["sun_x", "sun_y", "sun_z"]].values.astype(np.float64) - cam
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v_cam = np.einsum("nji,nj->ni", Rotation.from_quat(quat).as_matrix(), v)      # camera quaternion: camera -> J2000

    theta = np.arccos(np.clip(v_cam[:, 2], -1, 1))
    planar = np.hypot(v_cam[:, 0], v_cam[:, 1])
    dir_xy = np.where(planar[:, None] > 1e-9, v_cam[:, :2] / np.maximum(planar, 1e-9)[:, None], np.array([0.0, -1.0]))
    f_px = TrajectoryDataset.K[0, 0] * size / TrajectoryDataset.RENDER_SIZE
    r_max = SUN_RADIUS_MAX * size
    r = r_max * np.tanh(f_px * theta / r_max)
    return size / 2 + r[:, None] * dir_xy, np.degrees(theta)


def bloom_kernel(size, radius_mult):
    """Gaussian core + heavy-tailed (Moffat) halo, normalized to sum 1."""
    r_max = int(0.4 * size * radius_mult)
    ax = torch.arange(-r_max, r_max + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    core = torch.exp(-r2 / (2 * (0.012 * size * radius_mult) ** 2))
    halo = (1 + r2 / (0.03 * size * radius_mult) ** 2) ** -1.5 * (r2 <= r_max ** 2)
    return 0.45 * core / core.sum() + 0.55 * halo / halo.sum()


def spike_kernel(size, n_lines, angle0, radius_mult):
    """n_lines thin lines through the centre (2 n_lines spikes) with a 1/r falloff, normalized to sum 1."""
    r_max = int(0.45 * size * radius_mult)
    ax = torch.arange(-r_max, r_max + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    width, r0 = max(1.0, 0.002 * size), 0.02 * size
    k = torch.zeros_like(xx)
    for i in range(n_lines):
        a = angle0 + math.pi * i / n_lines
        along = xx * math.cos(a) + yy * math.sin(a)
        perp = -xx * math.sin(a) + yy * math.cos(a)
        k += torch.exp(-0.5 * (perp / width) ** 2) / (1 + along.abs() / r0) ** 1.2
    k *= (torch.sqrt(xx ** 2 + yy ** 2) <= r_max).float()
    return k / k.sum()


def _subtract_radial_median(a, src):
    """Removes what is radially symmetric around the light source (halo), leaving the ghosts."""
    yy, xx = np.indices(a.shape)
    r = np.hypot(xx - src[0], yy - src[1]).astype(np.int64)
    order = np.argsort(r.ravel(), kind="stable")
    rs, vs = r.ravel()[order], a.ravel()[order]
    bounds = np.searchsorted(rs, np.arange(rs.max() + 2))
    med = np.array([np.median(vs[bounds[i]:bounds[i + 1]]) if bounds[i + 1] > bounds[i] else 0.0 for i in range(rs.max() + 1)])
    return np.clip(a - med[r], 0, None)


class FlareAsset:
    """Ghost-only layer of one flare image as a half-resolution pyramid, with the light source pixel (src), the
    angle of the ghost axis (axis) and the middle of the ghost band (d_mid)."""

    def __init__(self, path, params, levels=4):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = rgb.shape
        y0, x0 = np.unravel_index(ndi.gaussian_filter(rgb.mean(-1), 8).argmax(), (h, w))
        self.src = np.array([x0, y0], dtype=np.float64)
        self.axis = math.atan2(params["ghost_pt"][1] - y0, params["ghost_pt"][0] - x0)
        (d0, d1), half_w = params["d"], params["w"]
        self.d_mid = 0.5 * (d0 + d1)

        ghosts = np.stack([_subtract_radial_median(rgb[..., c], self.src) for c in range(3)], axis=0)
        yy, xx = np.indices((h, w))
        along = (xx - x0) * math.cos(self.axis) + (yy - y0) * math.sin(self.axis)
        perp = -(xx - x0) * math.sin(self.axis) + (yy - y0) * math.cos(self.axis)
        fa = 0.1 * (d1 - d0)
        band = (_smoothstep((along - d0) / fa) * _smoothstep((d1 - along) / fa)
                * _smoothstep((half_w - np.abs(perp)) / (0.3 * half_w)))
        self.pyramid = [torch.from_numpy((ghosts * band).astype(np.float32)).unsqueeze(0)]
        for _ in range(levels - 1):
            self.pyramid.append(F.avg_pool2d(self.pyramid[-1], 2))


class TrajectoryArtifacts:
    """Glare and/or Sun flare of one trajectory.

    poses:           DataFrame of poses_j2000.csv
    variant:         target_glare | sun_flare | combined
    glare_severity, flare_severity: 1..5
    strength:        extra multiplier on both effects
    n_events, duration_frac: number of events and (min, max) length of each, as a fraction of the trajectory
    flare_assets:    flare image names to choose from (default: all of FLARE_ASSETS found in flare_dir)
    """

    def __init__(self, poses, variant, glare_severity=3, flare_severity=3, flare_dir=None, size=960, seed=0,
                 n_events=1, duration_frac=(0.3, 0.4), flare_assets=None, strength=1.0):
        assert variant in VARIANTS
        self.glare_sev, self.flare_sev, self.size, self.strength = glare_severity, flare_severity, size, strength
        n = len(poses)
        rng = np.random.default_rng(seed)
        self.sun_px, self.theta = project_sun(poses, size)
        gate = 1 - _smoothstep((self.theta - THETA_FULL) / (THETA_ZERO - THETA_FULL))

        self.glare_on = variant in ("target_glare", "combined")
        self.flare_on = variant in ("sun_flare", "combined")
        self.glare_intensity, self.flare_intensity = np.zeros(n), np.zeros(n)
        self.asset_name = None

        if self.glare_on:
            self.glare_intensity = make_envelope(n, rng, n_events, duration_frac)
            radius = GLARE_RADIUS[glare_severity - 1]
            self.bloom_k = bloom_kernel(size, radius)
            self.spike_k = spike_kernel(size, int(rng.choice([2, 3, 4])), rng.uniform(0, math.pi), radius)

        if self.flare_on:
            self.flare_intensity = make_envelope(n, rng, n_events, duration_frac, weights=gate) * gate
            names = flare_assets or sorted(a for a in FLARE_ASSETS if os.path.exists(os.path.join(flare_dir, f"{a}.png")))
            if not names:
                raise FileNotFoundError(f"None of the flare images {sorted(FLARE_ASSETS)} found in {flare_dir}")
            self.asset_name = str(rng.choice(names))
            self.asset = FlareAsset(os.path.join(flare_dir, f"{self.asset_name}.png"), FLARE_ASSETS[self.asset_name])
            self.mirror = float(rng.choice([-1.0, 1.0]))
            self._yo, self._xo = torch.meshgrid(torch.arange(size, dtype=torch.float32),
                                                torch.arange(size, dtype=torch.float32), indexing="ij")

    def _render_ghosts(self, p):
        """(3, H, W) ghosts whose axis goes from the Sun position p towards the image centre."""
        size, asset = self.size, self.asset
        u = np.array([size / 2, size / 2]) - p
        r = float(np.hypot(*u))
        beta = math.atan2(u[1], u[0]) if r > 1.0 else math.pi / 2
        s = float(np.clip(1.3 * r / asset.d_mid, 0.25 * size / 960, 1.6 * size / 960)) * FLARE_SIZE[self.flare_sev - 1]
        level = int(np.clip(np.floor(np.log2(1 / s)), 0, len(asset.pyramid) - 1))
        layer, f = asset.pyramid[level], 2 ** level

        dx, dy = self._xo - p[0], self._yo - p[1]
        cb, sb = math.cos(beta), math.sin(beta)
        ex, ey = cb * dx + sb * dy, (-sb * dx + cb * dy) * self.mirror
        ca, sa = math.cos(asset.axis), math.sin(asset.axis)
        ax = (asset.src[0] + (ca * ex - sa * ey) / s) / f
        ay = (asset.src[1] + (sa * ex + ca * ey) / s) / f
        hl, wl = layer.shape[-2:]
        grid = torch.stack([ax / (wl - 1) * 2 - 1, ay / (hl - 1) * 2 - 1], dim=-1).unsqueeze(0)
        return F.grid_sample(layer, grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(0)

    def _apply_flare(self, x, i, earth_mask):
        p = self.sun_px[i]
        intensity = self.flare_intensity[i] * FLARE_GAIN[self.flare_sev - 1] * self.strength
        px, py = int(round(p[0])), int(round(p[1]))
        if earth_mask is not None and 0 <= px < self.size and 0 <= py < self.size and earth_mask[py, px] > 0:
            intensity *= FLARE_OCCLUDED
        return _screen(x, self._render_ghosts(p) * intensity)

    def _apply_glare(self, x, i, target_mask):
        w = ((x.mean(0) - GLARE_THRESHOLD) / (1 - GLARE_THRESHOLD)).clamp(0, 1)
        src = x * (w * (target_mask > 0).float())
        if src.max() <= 0:
            return x
        glare = _fft_conv(src, self.bloom_k) + SPIKE_WEIGHT * _fft_conv(src, self.spike_k)
        radius = GLARE_RADIUS[self.glare_sev - 1]       # a wider normalized kernel is dimmer: compensate with its area
        return x + glare * GLARE_GAIN[self.glare_sev - 1] * radius ** 2 * self.strength * self.glare_intensity[i]

    def glare_active(self, i):
        return self.glare_on and self.glare_intensity[i] > 1e-3

    def flare_active(self, i):
        return self.flare_on and self.flare_intensity[i] > 1e-3

    def __call__(self, x, i, target_mask=None, earth_mask=None):
        """x: (3, H, W) image of frame i. target_mask is needed when glare_active(i), earth_mask when flare_active(i)."""
        if self.glare_active(i):
            x = self._apply_glare(x, i, torch.as_tensor(target_mask))
        if self.flare_active(i):
            x = self._apply_flare(x, i, None if earth_mask is None else np.asarray(earth_mask))
        return x.clamp(0.0, 1.0)
