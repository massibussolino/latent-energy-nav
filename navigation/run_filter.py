# SPDX-License-Identifier: MIT
"""Monte Carlo of the relative navigation filter fed by the network predictions on the Envisat trajectories.

Measurements come from infer.py (<predictions>/trajectory_<id>[_<tag>].npz, plus the calibration half of
validation.npz for the epistemic gate threshold and the fixed covariance of the MSE network). The filter is identical
for all methods; only the measurement covariance R and the rejection logic change:

  R      : predicted aleatoric variance (energy, nll); aleatoric + epistemic variance (ensemble, der);
           constant RMS calibration error (mse).
  gates  : --epistemic-gate rejects the frames whose epistemic score exceeds the 90% quantile of the calibration
           scores (energy: one score for the three outputs; ensemble/der: one per output, only the flagged outputs are
           dropped). --epistemic-gate random (control, energy only) rejects as many frames as the score gate, chosen
           at random in every run. --nis applies the chi-square (99%) innovation test inside the filter.

Run r uses seed r for the initial-state error and the navigation noise, so all methods see the same realizations.

    python -m navigation.run_filter --method energy --predictions runs/energy/envisat/<run>/predictions \
        --trajectory-root /data/trajectories --trajectories 0-19 --epistemic-gate --nis --out results/clean/energy_nis
"""

import argparse
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

from energyuq.datasets import NORMALIZATION_KEYS, TrajectoryDataset
from navigation.los_kf import LosKf

MU_EARTH = 3.986004418e14       # m^3/s^2
GATE_QUANTILE = 0.90
R_MIN_SIGMA = np.array([1e-3, 1e-3, 0.5])       # floor of the measurement std [los_x, los_y, range (m)]
BIAS_SIGMA, BIAS_TAU = np.array([0.01, 0.01, 30.0]), 400.0
Q_POS, Q_VEL = 1e-2, 1e-4                       # process noise std per step [m, m/s]
INIT_POS_FRACTION, INIT_VEL = 0.05, 0.05        # initial error std: fraction of the range, m/s
NAV_ATT_DEG, NAV_POS, NAV_VEL = 0.02, 5.0, 0.005    # navigation input noise: attitude, reference orbit pos/vel


# ---- measurements ----

def load_measurements(args, trajectory_id, n_poses, normalization):
    """z (N, 3) physical units, R (N, 3, 3), epistemic rejection mask (N, 3) of the score gate."""
    suffix = f"_{args.tag}" if args.tag else ""
    data = np.load(os.path.join(args.predictions, f"trajectory_{trajectory_id}{suffix}.npz"))
    val = np.load(os.path.join(args.predictions, "validation.npz"))
    val = {k: val[k][val["calibration"]] for k in ("mean", "target", "epistemic") if k in val.files}
    z = data["mean"].astype(np.float64)
    assert len(z) == n_poses, "predictions and trajectory have a different number of poses"

    if args.method == "mse":
        var = np.tile(np.mean((val["mean"] - val["target"]) ** 2, axis=0), (n_poses, 1))
    else:
        var = data["aleatoric"] + (data["epistemic"] if args.method in ("ensemble", "der") else 0)
        std = np.concatenate([np.atleast_1d(normalization["los_std"]), np.atleast_1d(normalization["rng_std"])])
        var = np.maximum(var * std ** 2, R_MIN_SIGMA ** 2)        # standardized -> physical units
    R = np.einsum("ni,ij->nij", var, np.eye(3))

    rejected = np.zeros((n_poses, 3), dtype=bool)
    if args.epistemic_gate:
        score, val_score = data["epistemic"], val["epistemic"]
        if score.ndim == 1:         # energy: one score gates the three outputs together
            score, val_score = score[:, None], val_score[:, None]
        rejected[:] = score > np.quantile(val_score, GATE_QUANTILE, axis=0)
    return z, R, rejected


def random_gate(seed, n, k):
    """(N, 3) control gate: k whole frames rejected at random, from an RNG separate from the navigation noise."""
    frames = np.zeros(n, dtype=bool)
    frames[np.random.default_rng([seed, 1]).choice(n, k, replace=False)] = True
    return np.repeat(frames[:, None], 3, axis=1)


# ---- geometry ----

def lvlh_from_orbit(r, v):
    """(N, 3, 3) rows = LVLH axes in J2000: x radial, z orbit normal, y = z x x."""
    x = r / np.linalg.norm(r, axis=1, keepdims=True)
    z = np.cross(r, v)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], axis=1)


def relative_state(L, r_t, v_t, r_c, v_c):
    """Chaser - target in the rotating LVLH frame (the state propagated by HCW)."""
    r = np.einsum("nij,nj->ni", L, r_c - r_t)
    omega = np.cross(r_t, v_t) / np.sum(r_t ** 2, axis=1, keepdims=True)
    v = np.einsum("nij,nj->ni", L, v_c - v_t) - np.cross(np.einsum("nij,nj->ni", L, omega), r)
    return np.concatenate([r, v], axis=1)


def sensor_geometry(ds):
    """Chaser body -> J2000 rotations, camera lever arm and camera mount (both constant in the body frame)."""
    R_body2world = Rotation.from_quat(ds.chaser_quat).as_matrix()
    R_cam2world = Rotation.from_quat(ds.camera_quat).as_matrix()
    lever = np.einsum("nji,nj->ni", R_body2world, ds.camera_pos - ds.chaser_pos).mean(0)
    R_body2cam = np.einsum("nji,njk->nik", R_cam2world, R_body2world)[0]
    return R_body2world, lever, R_body2cam


# ---- filter ----

def run_once(seed, ds, truth, z, R_meas, epi_rejected, nis_gate, gate="score"):
    t, x_true, R_eci2body_true, R_body2cam, lever = truth
    rng = np.random.default_rng(seed)
    n = len(t)
    if gate == "random":
        epi_rejected = random_gate(seed, n, int(epi_rejected.any(axis=1).sum()))

    # Navigation inputs with white noise: chaser attitude and target (reference) orbit
    dR = Rotation.from_rotvec(rng.normal(0, np.radians(NAV_ATT_DEG), (n, 3))).as_matrix()
    R_eci2body = dR @ R_eci2body_true
    r_ref = ds.target_pos + rng.normal(0, NAV_POS, (n, 3))
    v_ref = ds.target_vel + rng.normal(0, NAV_VEL, (n, 3))
    R_lvlh2eci = lvlh_from_orbit(r_ref, v_ref).transpose(0, 2, 1)
    mean_motion = np.sqrt(MU_EARTH / np.linalg.norm(r_ref[0]) ** 3)

    kf = LosKf(np.diag([Q_POS ** 2] * 3 + [Q_VEL ** 2] * 3), R_body2cam, lever, TrajectoryDataset.K,
               mean_motion, BIAS_SIGMA, BIAS_TAU, nis_gate=nis_gate)
    P0 = np.diag([(INIT_POS_FRACTION * np.linalg.norm(x_true[0, :3])) ** 2] * 3 + [INIT_VEL ** 2] * 3)
    kf.initialize(x_true[0] + rng.multivariate_normal(np.zeros(6), P0), P0)

    x_est, P_diag, nis_rejected = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros(n, dtype=bool)
    for k in range(n):
        if k > 0:
            kf.predict(t[k] - t[k - 1])
        z_k = np.where(epi_rejected[k], np.nan, z[k])
        kf.update(z_k, R_meas[k], R_lvlh2eci[k], R_eci2body[k])
        x_est[k], P_diag[k], nis_rejected[k] = kf.x[:6], np.diag(kf.P)[:6], kf.last_rejected
    return x_est, P_diag, nis_rejected, epi_rejected


def run_trajectory(trajectory_id, args):
    normalization = {k: np.asarray(v) for k, v in np.load(os.path.join(args.predictions, "normalization.npz")).items()}
    ds = TrajectoryDataset(args.trajectory_root, trajectory_id, normalization)
    t = ds.time_s - ds.time_s[0]
    L = lvlh_from_orbit(ds.target_pos, ds.target_vel)
    x_true = relative_state(L, ds.target_pos, ds.target_vel, ds.chaser_pos, ds.chaser_vel)
    R_body2world, lever, R_body2cam = sensor_geometry(ds)
    truth = (t, x_true, R_body2world.transpose(0, 2, 1), R_body2cam, lever)
    z, R_meas, epi_rejected = load_measurements(args, trajectory_id, len(t), normalization)

    runs = [run_once(seed, ds, truth, z, R_meas, epi_rejected, args.nis, args.epistemic_gate) for seed in range(args.runs)]
    x_est, P_diag, nis_rejected, epi_rejected = (np.stack(a) for a in zip(*runs))
    path = os.path.join(args.out, f"trajectory_{trajectory_id}.npz")
    np.savez(path, t=t, x_true=x_true, x_est=x_est, P_diag=P_diag, z=z,
             epistemic_rejected=epi_rejected, nis_rejected=nis_rejected, nis=args.nis, epistemic_gate=str(args.epistemic_gate))
    rmse = np.sqrt(np.mean(np.sum((x_est[..., :3] - x_true[None, :, :3]) ** 2, axis=2), axis=1))
    print(f"trajectory {trajectory_id}: position RMSE {np.median(rmse):.2f} m (median of {args.runs} runs) -> {path}")


def parse_ids(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["energy", "ensemble", "der", "nll", "mse"])
    ap.add_argument("--predictions", required=True, help="folder written by infer.py")
    ap.add_argument("--trajectory-root", required=True)
    ap.add_argument("--trajectories", type=parse_ids, default=parse_ids("0-19"))
    ap.add_argument("--tag", default="", help="suffix of the prediction files, e.g. degraded")
    ap.add_argument("--nis", action="store_true", help="NIS gate inside the filter")
    ap.add_argument("--epistemic-gate", nargs="?", const="score", default=None, choices=["score", "random"],
                    help="epistemic gate before the filter (random: control with the rejection rate of the score gate)")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.epistemic_gate and args.method in ("nll", "mse"):
        ap.error(f"{args.method} has no epistemic score")
    if args.epistemic_gate == "random" and args.method != "energy":
        ap.error("the random gate control is defined for the proposed method (energy)")
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.workers) as pool:
        pool.map(partial(run_trajectory, args=args), args.trajectories)


if __name__ == "__main__":
    main()
