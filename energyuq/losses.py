"""Training losses: Gaussian NLL, segmentation (BCE + Dice), per-image IoU, latent energy, evidential."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianNLL(nn.Module):
    """Gaussian negative log-likelihood on standardized targets."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.loss = nn.GaussianNLLLoss(eps=eps)

    def forward(self, mean, var, target):
        return self.loss(mean, target, var)


class BCEDiceLoss(nn.Module):
    """0.5 * BCE + 0.5 * soft Dice, on mask logits."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.bce_weight, self.dice_weight, self.eps = bce_weight, dice_weight, eps

    def forward(self, logits, masks):
        bce = F.binary_cross_entropy_with_logits(logits, masks)
        probs = torch.sigmoid(logits).flatten(1)
        masks = masks.flatten(1)
        dice = (2 * (probs * masks).sum(1) + self.eps) / (probs.sum(1) + masks.sum(1) + self.eps)
        return self.bce_weight * bce + self.dice_weight * (1 - dice.mean())


def batch_iou(logits, masks, threshold: float = 0.5, eps: float = 1e-6):
    """Per-image IoU (B,) between the ground-truth mask and the prediction binarized at `threshold`."""
    preds = (torch.sigmoid(logits) > threshold).float().flatten(1)
    masks = masks.flatten(1)
    intersection = (preds * masks).sum(1)
    union = preds.sum(1) + masks.sum(1) - intersection
    return (intersection + eps) / (union + eps)


class EnergyLoss(nn.Module):
    """Latent conditioning: Huber(||z - c||, m (1 - IoU)) + uniformity term.

    The reference point c is drawn at initialization and kept fixed (buffer). The IoU must be detached by the
    caller, so that no gradient flows through it.
    """

    def __init__(self, latent_dim: int = 8, margin: float = 10.0, t: float = 2.0):
        super().__init__()
        self.margin, self.t = margin, t
        self.register_buffer("center", torch.randn(1, latent_dim))

    def forward(self, z, iou):
        energy = torch.sqrt(((z - self.center) ** 2).sum(1) + 1e-6)
        loss_energy = F.smooth_l1_loss(energy, self.margin * (1 - iou))

        sq_dist = torch.cdist(z, z) ** 2
        off_diag = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
        loss_uniform = torch.log(torch.exp(-self.t * sq_dist[off_diag]).mean() + 1e-6)
        return loss_energy + loss_uniform


class EvidentialLoss(nn.Module):
    """Deep Evidential Regression loss: Student-t NLL of the NIG + coeff * |y - gamma| (2 nu + alpha).

    omega_with_nu=False : Omega = 2 beta            (variant described in the paper)
    omega_with_nu=True  : Omega = 2 beta (1 + nu)   (Amini et al., 2020)
    """

    def __init__(self, coeff: float = 1.0, omega_with_nu: bool = False):
        super().__init__()
        self.coeff, self.omega_with_nu = coeff, omega_with_nu

    def forward(self, gamma, nu, alpha, beta, target):
        omega = 2 * beta * (1 + nu) if self.omega_with_nu else 2 * beta
        nll = (0.5 * torch.log(math.pi / nu)
               - alpha * torch.log(omega)
               + (alpha + 0.5) * torch.log(nu * (target - gamma) ** 2 + omega)
               + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))
        reg = torch.abs(target - gamma) * (2 * nu + alpha)
        return torch.mean(nll + self.coeff * reg)
