"""Network blocks: ResNet-18 encoder, probabilistic regression head, segmentation decoder, evidential head.

All heads read the encoder feature map F = f(I) in R^{512 x H/32 x W/32}.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class Encoder(nn.Module):
    """ResNet-18 without global pooling and classifier: returns the spatial feature map F."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def _trunk(fc1: nn.Linear, fc2: nn.Linear, feature_map: torch.Tensor) -> torch.Tensor:
    """GAP + two fully connected layers (256, 128) with leaky-ReLU."""
    x = F.adaptive_avg_pool2d(feature_map, 1).flatten(1)
    x = F.leaky_relu(fc1(x), negative_slope=0.05)
    return F.leaky_relu(fc2(x), negative_slope=0.05)


class RegressionHead(nn.Module):
    """Probabilistic regression head: GAP -> 256 -> 128 -> z (8, no activation) -> mean (3), variance (3).

    Outputs are [los_x, los_y, range] in standardized units. z is the latent conditioned by the energy term
    and used for the Gaussian fit (epistemic score). The same head is used by the NLL, MSE and Deep Ensembles
    baselines (MSE ignores the variance).
    """

    LATENT_DIM = 8

    def __init__(self, in_channels: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, self.LATENT_DIM)
        self.fc_mean = nn.Linear(self.LATENT_DIM, 3)
        self.fc_log_var = nn.Linear(self.LATENT_DIM, 3)

    def forward(self, feature_map: torch.Tensor):
        z = self.fc3(_trunk(self.fc1, self.fc2, feature_map))
        mean = self.fc_mean(z)
        var = torch.exp(self.fc_log_var(z)) + 1e-6
        return mean, var, z


class SegmentationDecoder(nn.Module):
    """Five (bilinear x2 upsampling + 2 x [conv3x3, BN, ReLU]) stages and a 1x1 conv to mask logits.

    No skip connections: the mask is decoded from F only, so its quality reflects the quality of F.
    Used only during training.
    """

    def __init__(self, in_channels: int = 512):
        super().__init__()
        channels = [in_channels, 256, 128, 64, 32, 16]
        layers = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            layers += [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            ]
        self.decoder = nn.Sequential(*layers)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, feature_map: torch.Tensor, target_size=None) -> torch.Tensor:
        logits = self.head(self.decoder(feature_map))
        if target_size is not None and tuple(logits.shape[-2:]) != tuple(target_size):
            logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class EvidentialHead(nn.Module):
    """Deep Evidential Regression head: Normal-Inverse-Gamma parameters (gamma, nu, alpha, beta) per output.

    bottleneck=True  : GAP -> 256 -> 128 -> 8 -> 12, same trunk as RegressionHead up to the 8-dim layer (paper).
    bottleneck=False : GAP -> 256 -> 128 -> 12, NIG layer directly on the last hidden layer (Amini et al., 2020).
    """

    def __init__(self, in_channels: int = 512, bottleneck: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, RegressionHead.LATENT_DIM) if bottleneck else None
        self.fc_evidential = nn.Linear(RegressionHead.LATENT_DIM if bottleneck else 128, 12)

    def forward(self, feature_map: torch.Tensor):
        x = _trunk(self.fc1, self.fc2, feature_map)
        if self.fc3 is not None:
            x = self.fc3(x)
        gamma, nu, alpha, beta = torch.split(self.fc_evidential(x), 3, dim=-1)
        nu = F.softplus(nu) + 1e-6
        alpha = F.softplus(alpha) + 1.0 + 1e-6
        beta = F.softplus(beta) + 1e-6
        return gamma, nu, alpha, beta
