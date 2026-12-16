# latent-energy-nav

Code for *Uncertainty-Aware Visual Navigation via Latent Energy for Spacecraft Proximity Operations*, by
M. Bussolino, S. Silvestrini and M. Lavagna (Politecnico di Milano), IEEE Aerospace Conference.

Trained weights: <https://huggingface.co/panoptes-render/latent-energy-nav>.
Envisat trajectories: <https://huggingface.co/datasets/panoptes-render/envisat-trajectories>.

A ResNet-18 network regresses the line of sight (LOS) and range of a known target from a monocular image. In a
single forward pass it also returns:

- **aleatoric uncertainty**: a variance head trained with the Gaussian NLL;
- **epistemic uncertainty**: the Mahalanobis distance of an 8-dim latent `z` from a Gaussian fitted on the latents
  of a calibration set (a random half of the validation images). During training, `z` is conditioned by an energy term whose target is the segmentation failure,
  `m (1 - IoU)`, of an auxiliary decoder. The decoder is used only at training time.

The repository also has the baselines (Deep Ensembles, Deep Evidential Regression, NLL and MSE regression), the
script that generates SPEED+-C, and the EKF relative navigation filter used on the Envisat trajectories.

## Structure

```
energyuq/
  models.py        encoder, regression head (z), segmentation decoder, evidential head
  losses.py        Gaussian NLL, BCE + Dice, per-image IoU, energy + uniformity, evidential loss
  datasets.py      SPEED+, Envisat random-pose set, Envisat trajectories, image folder (OOD)
  methods.py       model construction, checkpoints, inference and uncertainty of each method
train.py           training of every method
infer.py           predictions + aleatoric/epistemic uncertainty, one .npz per split
speedplus/
  make_masks.py         SPEED+ target masks from the pose labels and a Tango mesh
  corruptions.py        the 11 corruptions (ImageNet-C style, severity 1-5)
  make_speedplus_c.py   SPEED+-C generation
trajectory_degradation/
  artifacts.py          target glare (bloom + spikes) and Sun lens flare (ghosts), fading in and out
  make_degraded.py      degraded copies of the trajectories (--paper: the five of the paper)
navigation/
  los_kf.py        EKF: HCW dynamics, LOS + range measurements, Gauss-Markov bias, NIS gate
  run_filter.py    Monte Carlo on the trajectories, with the network measurements and epistemic gate
  summarize.py     divergence rate, normalized position RMSE, rejected frames
```

| Method (`--method`) | Aleatoric | Epistemic | Forward passes |
|---|---|---|---|
| `energy` (proposed) | variance head | Mahalanobis distance of `z` | 1 |
| `ensemble` | mean of the members' variances | variance of the members' means | 5 |
| `der` | `beta / (alpha - 1)` | `beta / (nu (alpha - 1))` | 1 |
| `nll` | variance head | - | 1 |
| `mse` | - | - | 1 |

## Installation

```bash
pip install -r requirements.txt
```

## Data

- **SPEED+**: <https://purl.stanford.edu/wv398fc4383>. Layout expected under `--root`:
  `synthetic/{images, masks, train.json, validation.json}` and `{lightbox, sunlamp}/{images, masks, test.json}`.
- **Envisat trajectories**: <https://huggingface.co/datasets/panoptes-render/envisat-trajectories>, 20 trajectories
  of 1001 frames: tumbling (00-04), radial-pointing (05-09), Sun-pointing (10-14) and camera-pointing (15-19) target.
  Extract the tars into one folder, which is the `--trajectory-root`:
  ```bash
  hf download panoptes-render/envisat-trajectories --repo-type dataset --local-dir $TRAJ
  cd $TRAJ && for f in *.tar; do tar -xf "$f"; done
  ```
  The code reads `trajectory_XX/poses_j2000.csv` and `trajectory_XX/rgb/`. The degraded trajectories use the same
  layout under their own root, and can be regenerated from the clean ones (see below).
- **Envisat random-pose training set**: 10,000 images, `random_poses.tar` in the same dataset. Extract it; `random_poses/` is the
  `--root` for `--dataset envisat`, with `images_raw/`, `masks/` and `database_info/{labels.json, train.json, validation.json}`.
- **OOD images**: any image folder. The paper uses 500 images sampled from COCO.

### SPEED+ masks and SPEED+-C

```bash
# masks: Tango mesh in the SPEED+ body frame (paper: model of Montalvo et al., 2024)
python -m speedplus.make_masks --root $SPEED --mesh tango.stl --domain synthetic --split train
python -m speedplus.make_masks --root $SPEED --mesh tango.stl --domain synthetic --split validation

# SPEED+-C: one random corruption, random severity 1-5, on validation images
python -m speedplus.make_speedplus_c --root $SPEED --num-images 2000 --seed 0
```

### Degraded trajectories

Target glare and/or Sun lens flare over one event lasting 30-40% of the trajectory. The flare ghosts are extracted from
external flare renders (1440x1440 PNG, named as the keys of `FLARE_ASSETS` in `trajectory_degradation/artifacts.py`),
which are not distributed here. `--paper` reproduces the five degraded trajectories of the paper (00-04):

```bash
python -m trajectory_degradation.make_degraded --root $TRAJ --out $TRAJ_DEGRADED --flare-dir $FLARES --paper
```

Each output trajectory also has `degradation_frames.csv` (per-frame glare/flare intensity) and `degradation_info.json`.

## Pretrained weights

The weights of the paper are at <https://huggingface.co/panoptes-render/latent-energy-nav>, in the layout below.
Pass the files (or, for the ensemble, the folders) as `--checkpoint` to `infer.py`.

```bash
hf download panoptes-render/latent-energy-nav --local-dir weights
# weights/{energy,der}/{speed,envisat}/best_model.pth, weights/ensemble/{speed,envisat}/member_0X/best_model.pth,
# weights/{nll,mse}/envisat/best_model.pth
```

## Training

```bash
python train.py --method energy   --dataset speed   --root $SPEED
python train.py --method ensemble --dataset speed   --root $SPEED      # 5 members, random init
python train.py --method der      --dataset speed   --root $SPEED
python train.py --method energy   --dataset envisat --root $ENVISAT    # also: ensemble, der, nll, mse
```

The hyperparameters of the paper runs are in `DEFAULTS` / `OVERRIDES` at the top of `train.py`. All methods use
Adam, batch size 32, learning rate halved on plateau of the validation loss, and early stopping. The checkpoint
stores the training-set normalization of the targets.

## Inference

```bash
# SPEED+: validation (its calibration half fits the Gaussian of the proposed method), HIL domains, SPEED+-C, OOD images
python infer.py --method energy --checkpoint runs/energy/speed/<run>/best_model.pth --dataset speed --root $SPEED \
    --splits lightbox sunlamp degraded --ood $COCO_SUBSET

# Envisat trajectories, clean and degraded (degraded frames also get Gaussian noise, sigma = 0.02)
python infer.py --method energy --checkpoint runs/energy/envisat/<run>/best_model.pth --dataset envisat --root $ENVISAT \
    --trajectory-root $TRAJ --trajectories 0-19
python infer.py --method energy --checkpoint runs/energy/envisat/<run>/best_model.pth --dataset envisat --root $ENVISAT \
    --trajectory-root $TRAJ_DEGRADED --trajectories 0-4 --noise-sigma 0.02 --tag degraded
```

For the ensemble, `--checkpoint` is the run folder holding `member_XX/`. Outputs go to `<run>/predictions/*.npz`:
`mean`, `target` (physical units), `aleatoric`, `epistemic`, `z`, `inference_time`. The validation file also has a
`calibration` mask: the calibration half (fixed seed) sets the Gaussian and the gate thresholds, and the validation
metrics of the paper are computed on the other half.

## Navigation filter

```bash
P=runs/energy/envisat/<run>/predictions
python -m navigation.run_filter --method energy --predictions $P --trajectory-root $TRAJ --trajectories 0-19 \
    --epistemic-gate --nis --out results/clean/energy_nis
python -m navigation.run_filter --method energy --predictions $P --trajectory-root $TRAJ_DEGRADED --trajectories 0-4 \
    --tag degraded --epistemic-gate --nis --out results/degraded/energy_nis
python -m navigation.summarize results/clean/* results/degraded/*
```

Configurations of the paper:

| Configuration | Flags |
|---|---|
| MSE | `--method mse --nis` (fixed R from the calibration error) |
| NLL | `--method nll --nis` |
| DE, DER, Energy | `--method {ensemble, der, energy} --epistemic-gate` |
| DE + NIS, DER + NIS, Energy + NIS | `--method {ensemble, der, energy} --epistemic-gate --nis` |
| Energy, no epistemic gate (control) | `--method energy --nis` |
| Energy, random gate (control) | `--method energy --epistemic-gate random --nis` |

The epistemic gate rejects frames above the 90% quantile of the method's scores on the calibration set. The random
gate rejects as many frames as the score gate, chosen at random in each run. Each run `r` uses seed `r`, so every
method sees the same initial errors and navigation noise.

## License

| What | License |
|---|---|
| Code (this repository) | MIT, see [LICENSE](LICENSE) |
| Pretrained weights ([panoptes-render/latent-energy-nav](https://huggingface.co/panoptes-render/latent-energy-nav)) | CC BY-NC-SA 4.0, as they are derived from SPEED+ |
| Envisat trajectories and training set ([panoptes-render/envisat-trajectories](https://huggingface.co/datasets/panoptes-render/envisat-trajectories)) | CC BY 4.0 (the Envisat 3D model is not distributed) |
| SPEED+ and the SPEED+-C / mask files generated from it | CC BY-NC-SA 4.0 (SPEED+ license, Park et al., 2022) |
| Lens-flare images used by `trajectory_degradation` | the terms of the flare dataset they are downloaded from |

The corruptions in `speedplus/corruptions.py` follow ImageNet-C (Hendrycks and Dietterich, 2019).

## Citation

```bibtex
@inproceedings{bussolino2027energy,
  title     = {Uncertainty-Aware Visual Navigation via Latent Energy for Spacecraft Proximity Operations},
  author    = {Bussolino, Massimiliano and Silvestrini, Stefano and Lavagna, Mich{\`e}le},
  booktitle = {IEEE Aerospace Conference},
  year      = {2027}
}
```
