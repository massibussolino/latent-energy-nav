"""Train one method on SPEED+ (synthetic) or on the Envisat random-pose set.

    python train.py --method energy   --dataset speed   --root /data/speedplusv2
    python train.py --method ensemble --dataset envisat --root /data/envisat
    python train.py --method der      --dataset speed   --root /data/speedplusv2 --der-variant paper

The best model (lowest validation loss) is saved in <out>/best_model.pth (ensemble: <out>/member_XX/best_model.pth),
together with the training-set normalization of the targets.
"""

import argparse
import os
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from energyuq.datasets import EnvisatDataset, SpeedDataset
from energyuq.losses import BCEDiceLoss, EnergyLoss, EvidentialLoss, GaussianNLL, batch_iou
from energyuq.methods import METHODS, build, save_checkpoint

# Hyperparameters of the runs reported in the paper. Common values, then overrides per (method, dataset).
DEFAULTS = dict(lr=2e-5, epochs=100, patience=15, scheduler_patience=5, batch_size=32,
                energy_weight=0.05, energy_warmup_iou=0.85, members=5)
OVERRIDES = {
    ("energy", "envisat"): dict(lr=1e-4, epochs=200, patience=40, scheduler_patience=10,
                                energy_weight=0.1, energy_warmup_iou=0.0),
    ("ensemble", "envisat"): dict(lr=1e-5),
}
# Deep Evidential Regression variants: (8-dim bottleneck, Omega = 2 beta (1 + nu), regularizer weight)
DER_VARIANTS = {"paper": (True, False, 1.0), "amini": (False, True, 1e-2)}


def make_loaders(args, masks):
    Dataset = SpeedDataset if args.dataset == "speed" else EnvisatDataset
    train = Dataset(args.root, "train", masks=masks)
    val = Dataset(args.root, "validation", masks=masks, normalization=train.normalization)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    return train, DataLoader(train, shuffle=True, **kw), DataLoader(val, shuffle=False, **kw)


class Objective:
    """Loss of one batch for a method; returns (total loss, dict of logged terms)."""

    def __init__(self, method, cfg, der_variant, device):
        self.method, self.cfg = method, cfg
        self.nll, self.seg, self.energy = GaussianNLL(), BCEDiceLoss(), EnergyLoss().to(device)
        _, omega_with_nu, coeff = DER_VARIANTS[der_variant]
        self.der = EvidentialLoss(coeff=coeff, omega_with_nu=omega_with_nu)
        self.energy_active = False

    def __call__(self, nets, batch):
        images, targets = batch[0], batch[1]
        feature_map = nets["encoder"](images)
        if self.method == "der":
            loss = self.der(*nets["head"](feature_map), targets)
            return loss, {"DER": loss.item()}
        mean, var, z = nets["head"](feature_map)
        if self.method == "mse":
            loss = F.mse_loss(mean, targets)
            return loss, {"MSE": loss.item()}
        loss_nll = self.nll(mean, var, targets)
        if self.method != "energy":
            return loss_nll, {"NLL": loss_nll.item()}

        masks = batch[2]
        logits = nets["seg_decoder"](feature_map, target_size=images.shape[-2:])
        loss_seg = self.seg(logits, masks)
        iou = batch_iou(logits, masks).detach()
        loss_energy = self.energy(z, iou)
        loss = loss_nll + loss_seg + (self.cfg["energy_weight"] * loss_energy if self.energy_active else 0)
        return loss, {"NLL": loss_nll.item(), "Segmentation": loss_seg.item(), "Energy": loss_energy.item(), "IoU": iou.mean().item()}


def run_epoch(nets, loader, objective, device, optimizer=None):
    nets.train(optimizer is not None)
    totals, n = {}, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in tqdm(loader, leave=False):
            batch = [b.to(device, non_blocking=True) for b in batch]
            loss, terms = objective(nets, batch)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            for k, v in {"Total": loss.item(), **terms}.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
    return {k: v / n for k, v in totals.items()}


def train_network(args, cfg, out_dir, pretrained, device):
    train_set, train_loader, val_loader = make_loaders(args, masks=args.method == "energy")
    der_bottleneck = DER_VARIANTS[args.der_variant][0]
    nets = build(args.method, pretrained=pretrained, der_bottleneck=der_bottleneck).to(device)
    optimizer = Adam(nets.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=cfg["scheduler_patience"], min_lr=1e-7)
    objective = Objective(args.method, cfg, args.der_variant, device)
    writer = SummaryWriter(out_dir)

    best, bad_epochs = float("inf"), 0
    for epoch in range(cfg["epochs"]):
        train_log = run_epoch(nets, train_loader, objective, device, optimizer)
        val_log = run_epoch(nets, val_loader, objective, device)
        for split, log in (("Train", train_log), ("Validation", val_log)):
            for k, v in log.items():
                writer.add_scalar(f"{split}/{k}", v, epoch)
        writer.add_scalar("LearningRate", optimizer.param_groups[0]["lr"], epoch)
        scheduler.step(val_log["Total"])
        print(f"epoch {epoch + 1}/{cfg['epochs']}  train {train_log['Total']:.4f}  val {val_log['Total']:.4f}")

        if val_log["Total"] < best:
            best, bad_epochs = val_log["Total"], 0
            save_checkpoint(os.path.join(out_dir, "best_model.pth"), args.method, nets, train_set.normalization,
                            epoch=epoch, dataset=args.dataset, der_variant=args.der_variant, config=cfg)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        # Energy warm-up: the energy term is switched on once the training IoU exceeds the threshold.
        # The validation loss changes definition, so the best model is selected again from that point.
        if args.method == "energy" and not objective.energy_active and train_log["IoU"] > cfg["energy_warmup_iou"]:
            objective.energy_active, best, bad_epochs = True, float("inf"), 0
            print(f"Energy term active from epoch {epoch + 2} (training IoU {train_log['IoU']:.3f})")
    writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--dataset", required=True, choices=["speed", "envisat"])
    ap.add_argument("--root", required=True, help="dataset root folder")
    ap.add_argument("--out", default=None, help="output folder (default: runs/<method>/<dataset>/<date>)")
    ap.add_argument("--der-variant", default="paper", choices=list(DER_VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = {**DEFAULTS, **OVERRIDES.get((args.method, args.dataset), {})}
    args.batch_size = cfg["batch_size"]
    out = args.out or os.path.join("runs", args.method, args.dataset, datetime.now().strftime("%Y%m%d-%H%M"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.method} on {args.dataset}: {cfg}")

    if args.method == "ensemble":
        # Members differ only by their random initialization (no ImageNet weights) and data order
        for m in range(cfg["members"]):
            torch.manual_seed(args.seed + m)
            train_network(args, cfg, os.path.join(out, f"member_{m:02d}"), pretrained=False, device=device)
    else:
        torch.manual_seed(args.seed)
        train_network(args, cfg, out, pretrained=True, device=device)


if __name__ == "__main__":
    main()
