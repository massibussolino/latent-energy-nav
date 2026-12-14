# SPDX-License-Identifier: MIT
"""Image corruptions of SPEED+-C, after ImageNet-C (Hendrycks and Dietterich, 2019).

Each corruption takes a (3, H, W) float tensor in [0, 1] and a severity in 1..5 and returns a tensor in [0, 1].
The ImageNet-C tables refer to 224 px images: spatial parameters are multiplied by min(H, W) / 224, so a given
severity covers the same fraction of the frame at any resolution. Per-pixel corruptions are not scaled.
"""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REFERENCE_SIZE = 224


def _scale(x):
    return min(x.shape[-2:]) / REFERENCE_SIZE


def _gauss_blur(x, sigma):
    """Separable Gaussian blur of a (C, H, W) tensor, sigma in pixels."""
    if sigma < 0.3:
        return x
    c, h, w = x.shape
    r = int(math.ceil(3 * sigma))
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype) / sigma) ** 2)
    g = g / g.sum()
    out = F.pad(x.unsqueeze(0), (r, r, r, r), mode="reflect" if r < min(h, w) else "replicate")
    out = F.conv2d(out, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    out = F.conv2d(out, g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return out.squeeze(0)


def _conv(x, k):
    """'Same' depthwise convolution with one odd-sized kernel, reflect padding (FFT for large kernels)."""
    kh, kw = k.shape
    h, w = x.shape[-2:]
    xp = F.pad(x.unsqueeze(0), (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect")
    if kh * kw <= 225:
        return F.conv2d(xp, k.view(1, 1, kh, kw).expand(3, 1, kh, kw), groups=3).squeeze(0)
    hp, wp = xp.shape[-2:]
    kf = torch.zeros(hp, wp)
    kf[:kh, :kw] = k.flip(0, 1)
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(kf), s=(hp, wp))
    return y[..., kh - 1:kh - 1 + h, kw - 1:kw - 1 + w].squeeze(0)


# ---- noise ----

def gaussian_noise(x, severity):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]
    return (x + torch.randn_like(x) * c).clamp(0, 1)


def impulse_noise(x, severity):
    """Salt and pepper on a fraction of the pixel locations (shared across channels)."""
    frac = [0.03, 0.06, 0.09, 0.17, 0.27][severity - 1]
    hit = (torch.rand_like(x[:1]) < frac).expand_as(x)
    salt = (torch.rand_like(x[:1]) < 0.5).expand_as(x)
    out = torch.where(hit & salt, torch.ones_like(x), x)
    return torch.where(hit & ~salt, torch.zeros_like(x), out)


# ---- blur ----

def defocus_blur(x, severity):
    r = max(1, round([3, 4, 6, 8, 10][severity - 1] * _scale(x)))
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
    disk = ((xx ** 2 + yy ** 2) <= r ** 2).float()
    return _conv(x, disk / disk.sum()).clamp(0, 1)


def motion_blur(x, severity):
    """Line kernel at a random angle."""
    length = max(3, round([3, 5, 9, 13, 18][severity - 1] * _scale(x)))
    size, theta = length | 1, math.radians(random.uniform(0, 360))
    k, c = torch.zeros(size, size), size // 2
    for i in range(size):
        y, xx = int(round(c + (i - c) * math.sin(theta))), int(round(c + (i - c) * math.cos(theta)))
        if 0 <= y < size and 0 <= xx < size:
            k[y, xx] = 1.0
    return _conv(x, k / k.sum()).clamp(0, 1)


def zoom_blur(x, severity):
    """Average of progressively upscaled centre crops."""
    max_zoom = [1.05, 1.11, 1.17, 1.24, 1.32][severity - 1]
    _, h, w = x.shape
    acc = torch.zeros_like(x)
    factors = torch.linspace(1.0, max_zoom, steps=6)
    for f in factors:
        nh, nw = max(h, int(h * f.item())), max(w, int(w * f.item()))
        z = F.interpolate(x.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
        top, left = (nh - h) // 2, (nw - w) // 2
        acc += z[:, top:top + h, left:left + w]
    return (acc / len(factors)).clamp(0, 1)


def glass_blur(x, severity):
    """Blur, local random pixel shuffles, blur."""
    sigma, delta, iterations = [(0.7, 1, 2), (0.9, 2, 1), (1.0, 2, 3), (1.1, 3, 2), (1.5, 4, 2)][severity - 1]
    s = _scale(x)
    sigma, r = sigma * s, max(1, round(delta * s))
    _, h, w = x.shape
    out = _gauss_blur(x, sigma)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    for _ in range(iterations):
        ny = (yy + torch.randint(-r, r + 1, (h, w))).clamp(0, h - 1)
        nx = (xx + torch.randint(-r, r + 1, (h, w))).clamp(0, w - 1)
        out = out[:, ny, nx]
    return _gauss_blur(out, sigma)


# ---- photometric ----

def brightness(x, severity):
    c = [0.06, 0.12, 0.18, 0.24, 0.32][severity - 1]
    return (x + (1.0 if random.random() < 0.5 else -1.0) * c).clamp(0, 1)


def contrast(x, severity):
    c = [0.75, 0.6, 0.45, 0.3, 0.15][severity - 1]
    mean = x.mean(dim=(1, 2), keepdim=True)
    return ((x - mean) * c + mean).clamp(0, 1)


def haze(x, severity):
    """Additive low-frequency stray-light layer."""
    c = [0.15, 0.25, 0.35, 0.45, 0.55][severity - 1]
    _, h, w = x.shape
    low = torch.rand(1, 1, max(2, h // 32), max(2, w // 32))
    layer = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False).squeeze(0).expand(3, h, w)
    return (x * (1 - c) + layer * c).clamp(0, 1)


# ---- digital ----

def pixelate(x, severity):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][severity - 1]
    _, h, w = x.shape
    frac = min(1.0, c / _scale(x))
    down = F.interpolate(x.unsqueeze(0), size=(max(1, int(h * frac)), max(1, int(w * frac))), mode="area")
    return F.interpolate(down, size=(h, w), mode="nearest").squeeze(0).clamp(0, 1)


def elastic_transform(x, severity):
    """Smooth local warp; displacement field generated at the reference resolution, then upsampled."""
    alpha, sigma = [(244 * 2, 244 * 0.7), (244 * 2, 244 * 0.08), (244 * 0.05, 244 * 0.01),
                    (244 * 0.07, 244 * 0.01), (244 * 0.12, 244 * 0.01)][severity - 1]
    _, h, w = x.shape
    s = _scale(x)
    d = _gauss_blur(torch.rand(2, max(8, round(h / s)), max(8, round(w / s))) * 2 - 1, sigma) * alpha
    d = F.interpolate(d.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0) * s
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    grid = torch.stack([(xx + d[0]) / max(w - 1, 1) * 2 - 1, (yy + d[1]) / max(h - 1, 1) * 2 - 1], dim=-1)
    out = F.grid_sample(x.unsqueeze(0), grid.unsqueeze(0), mode="bilinear", padding_mode="reflection", align_corners=True)
    return out.squeeze(0).clamp(0, 1)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise, "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur, "motion_blur": motion_blur, "zoom_blur": zoom_blur, "glass_blur": glass_blur,
    "brightness": brightness, "contrast": contrast, "haze": haze,
    "pixelate": pixelate, "elastic_transform": elastic_transform,
}


def corrupt(img: Image.Image, name=None, severity=None):
    """Apply one corruption (random if name is None) at a severity (random in 1..5 if None).
    Returns the corrupted PIL image, the corruption name and the severity."""
    name = name or random.choice(list(CORRUPTIONS))
    severity = severity or random.randint(1, 5)
    x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).clone()
    x = CORRUPTIONS[name](x, severity).clamp(0, 1)
    return Image.fromarray((x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)), name, severity
