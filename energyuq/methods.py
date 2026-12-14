# SPDX-License-Identifier: MIT
"""Model construction, checkpoints and single-batch inference for the five methods.

  energy   : proposed. RegressionHead + SegmentationDecoder (training only). Aleatoric: predicted variance.
             Epistemic: Mahalanobis distance of z from a Gaussian fitted on the validation latents.
  ensemble : Deep Ensembles, M RegressionHead networks. Aleatoric: mean of variances. Epistemic: variance of means.
  der      : Deep Evidential Regression. Aleatoric: beta / (alpha - 1). Epistemic: beta / (nu (alpha - 1)).
  nll      : RegressionHead trained with the Gaussian NLL only (aleatoric only, navigation baseline).
  mse      : RegressionHead trained with MSE (point estimate only, navigation baseline).

All outputs of predict() are in standardized units; use energyuq.datasets.unnormalize() for the mean.
"""

import glob
import os

import numpy as np
import torch

from .datasets import NORMALIZATION_KEYS
from .models import Encoder, EvidentialHead, RegressionHead, SegmentationDecoder

METHODS = ("energy", "ensemble", "der", "nll", "mse")


def calibration_split(n, seed=0, fraction=0.5):
    """Disjoint (calibration, test) indices of a validation set of n samples. The calibration half sets the Gaussian
    of the proposed method, the epistemic gate thresholds and the fixed covariance of the MSE network; the test half is
    used for the reported validation metrics."""
    perm = np.random.default_rng(seed).permutation(n)
    n_cal = int(round(fraction * n))
    return np.sort(perm[:n_cal]), np.sort(perm[n_cal:])


def build(method, pretrained=True):
    """Encoder + head (+ segmentation decoder for energy) of one network."""
    nets = {"encoder": Encoder(pretrained=pretrained),
            "head": EvidentialHead() if method == "der" else RegressionHead()}
    if method == "energy":
        nets["seg_decoder"] = SegmentationDecoder()
    return torch.nn.ModuleDict(nets)


def save_checkpoint(path, method, nets, normalization, **extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Plain types only, so that the checkpoint loads with torch.load(weights_only=True)
    ckpt = {"method": method,
            "encoder_state_dict": nets["encoder"].state_dict(),
            "decoder_state_dict": nets["head"].state_dict(),
            **{k: np.asarray(normalization[k], dtype=np.float64).tolist() for k in NORMALIZATION_KEYS}, **extra}
    if "seg_decoder" in nets:
        ckpt["seg_decoder_state_dict"] = nets["seg_decoder"].state_dict()
    torch.save(ckpt, path)


def _load_network(path, method, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head_state = ckpt["decoder_state_dict"]
    encoder = Encoder(pretrained=False)
    head = EvidentialHead() if method == "der" else RegressionHead()
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    head.load_state_dict(head_state)
    return (encoder.to(device).eval(), head.to(device).eval()), {k: np.asarray(ckpt[k]) for k in NORMALIZATION_KEYS}


class Predictor:
    """Inference wrapper. checkpoint: best_model.pth, or for the ensemble the folder holding member_XX/best_model.pth."""

    def __init__(self, method, checkpoint, device):
        self.method, self.device = method, device
        paths = sorted(glob.glob(os.path.join(checkpoint, "member_*", "best_model.pth"))) if method == "ensemble" else [checkpoint]
        if not paths:
            raise FileNotFoundError(f"No checkpoint found at {checkpoint}")
        loaded = [_load_network(p, method, device) for p in paths]
        self.networks = [net for net, _ in loaded]
        self.normalization = loaded[0][1]
        self.gaussian = None    # (mean, precision) of the validation latents, energy only

    def fit_gaussian(self, z):
        """Single-class GDA on the calibration latents (N, 8): empirical mean and covariance, no shrinkage."""
        z = np.asarray(z, dtype=np.float64)
        mu = z.mean(0)
        cov = np.cov(z, rowvar=False, bias=True)
        self.gaussian = (mu, np.linalg.pinv(cov, hermitian=True))
        return self.gaussian

    def mahalanobis(self, z):
        mu, precision = self.gaussian
        d = np.asarray(z, dtype=np.float64) - mu
        return np.sqrt(np.einsum("ni,ij,nj->n", d, precision, d))

    @torch.no_grad()
    def predict(self, images):
        """dict of numpy arrays: mean (B, 3), and depending on the method aleatoric (B, 3), epistemic, z (B, 8)."""
        images = images.to(self.device)
        if self.method == "ensemble":
            outs = [head(encoder(images)) for encoder, head in self.networks]
            means, variances = torch.stack([o[0] for o in outs]), torch.stack([o[1] for o in outs])
            out = {"mean": means.mean(0), "aleatoric": variances.mean(0), "epistemic": means.var(0, unbiased=False)}
        elif self.method == "der":
            encoder, head = self.networks[0]
            gamma, nu, alpha, beta = head(encoder(images))
            out = {"mean": gamma, "aleatoric": beta / (alpha - 1), "epistemic": beta / (nu * (alpha - 1))}
        else:
            encoder, head = self.networks[0]
            mean, var, z = head(encoder(images))
            out = {"mean": mean}
            if self.method in ("energy", "nll"):
                out["aleatoric"] = var
            if self.method == "energy":
                out["z"] = z
        out = {k: v.cpu().numpy() for k, v in out.items()}
        if self.method == "energy" and self.gaussian is not None:
            out["epistemic"] = self.mahalanobis(out["z"])
        return out
