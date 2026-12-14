# SPDX-License-Identifier: MIT
"""Extended Kalman filter on line of sight + range measurements, with HCW dynamics.

State:       x = [r, v, b]: chaser centre of mass relative to the target in the target LVLH frame (x radial,
             y along-track, z cross-track), velocity in the rotating frame, and a measurement bias b (3,) modelled
             as a first-order Gauss-Markov process (the network errors are time-correlated, not white).
Measurement: z = h(r) + b + noise, z = [los_x, los_y, range]: projection of the target centre on the image as a
             fraction of the image size, and camera-target distance. The camera lever arm and mount are modelled.
Update:      Joseph form, with an optional NIS (chi-square) gate on the innovation. NaN measurement entries are skipped.

Rotations are matrices: v_eci = R_lvlh2eci v_lvlh, v_body = R_eci2body v_eci, v_cam = R_body2cam v_body
(camera frame +X right, +Y down, +Z forward).
"""

import numpy as np
from scipy.stats import chi2


class LosKf:

    def __init__(self, Q, R_body2cam, lever_arm_B, K, mean_motion, bias_sigma, bias_tau,
                 nis_gate=True, gate_confidence=0.99):
        """
        Q:            process noise (6, 6) of [r, v], per step.
        R_body2cam:   chaser body -> camera rotation (3, 3).
        lever_arm_B:  chaser centre of mass -> camera, in the body frame [m] (3,).
        K:            camera intrinsics (3, 3); the image size is twice the principal point.
        mean_motion:  target mean motion [rad/s].
        bias_sigma:   steady-state std (3,) of the bias [los_x, los_y, range]; bias_tau its correlation time [s].
        nis_gate:     reject updates whose normalized innovation squared exceeds the chi-square quantile.
        """
        self.Q, self.R_body2cam, self.lever_arm, self.K, self.n = Q, R_body2cam, lever_arm_B, K, mean_motion
        self.image_size = 2 * K[:2, 2]
        self.bias_sigma, self.bias_tau = np.asarray(bias_sigma, dtype=float), float(bias_tau)
        self.nis_gate, self.gate_confidence = nis_gate, gate_confidence
        self.last_rejected = False

    def initialize(self, x0, P0):
        """x0 (6,), P0 (6, 6) of [r, v]; the bias starts at zero with its steady-state covariance."""
        self.x = np.concatenate([x0, np.zeros(3)])
        self.P = np.block([[P0, np.zeros((6, 3))], [np.zeros((3, 6)), np.diag(self.bias_sigma ** 2)]])

    def predict(self, dt):
        decay = np.exp(-dt / self.bias_tau)
        Phi = np.block([[hcw_transition(self.n, dt), np.zeros((6, 3))], [np.zeros((3, 6)), decay * np.eye(3)]])
        Q = np.block([[self.Q, np.zeros((6, 3))], [np.zeros((3, 6)), np.diag(self.bias_sigma ** 2 * (1 - decay ** 2))]])
        self.x = Phi @ self.x
        self.P = Phi @ self.P @ Phi.T + Q

    def update(self, z, R_meas, R_lvlh2eci, R_eci2body):
        """z (3,) with NaN for the discarded entries, R_meas (3, 3). The prior is kept if nothing is valid or the NIS
        gate rejects the measurement."""
        self.last_rejected = False
        valid = ~np.isnan(z)
        if not valid.any():
            return
        H = np.hstack([self.jacobian(self.x[:3], R_lvlh2eci, R_eci2body), np.eye(3)])[valid]
        y = (z - self.measurement(self.x[:3], R_lvlh2eci, R_eci2body) - self.x[6:])[valid]
        R = R_meas[np.ix_(valid, valid)]
        S = H @ self.P @ H.T + R

        if self.nis_gate and y @ np.linalg.solve(S, y) > chi2.ppf(self.gate_confidence, df=len(y)):
            self.last_rejected = True
            return
        G = np.linalg.solve(S.T, H @ self.P).T
        self.x = self.x + G @ y
        IGH = np.eye(9) - G @ H
        self.P = IGH @ self.P @ IGH.T + G @ R @ G.T

    # ---- measurement model ----

    def _target_from_camera(self, r, R_lvlh2eci, R_eci2body):
        """(target - camera) in the body and camera frames: -r - lever arm."""
        d_body = R_eci2body @ (R_lvlh2eci @ (-r)) - self.lever_arm
        return d_body, self.R_body2cam @ d_body

    def measurement(self, r, R_lvlh2eci, R_eci2body):
        d_body, d_cam = self._target_from_camera(r, R_lvlh2eci, R_eci2body)
        p = self.K @ d_cam
        return np.array([*(p[:2] / p[2] / self.image_size), np.linalg.norm(d_body)])

    def jacobian(self, r, R_lvlh2eci, R_eci2body):
        """d h / d [r, v] (3, 6); velocity columns are zero."""
        d_body, d_cam = self._target_from_camera(r, R_lvlh2eci, R_eci2body)
        A = R_eci2body @ R_lvlh2eci
        x, y, z = d_cam
        (fx, fy), (w, h) = (self.K[0, 0], self.K[1, 1]), self.image_size
        J_proj = np.array([[fx / (w * z), 0, -fx * x / (w * z ** 2)],
                           [0, fy / (h * z), -fy * y / (h * z ** 2)]])
        H = np.zeros((3, 6))
        H[:2, :3] = J_proj @ self.R_body2cam @ (-A)
        H[2, :3] = d_body / np.linalg.norm(d_body) @ (-A)
        return H


def hcw_transition(n, dt):
    """Closed-form Hill-Clohessy-Wiltshire state transition matrix (6, 6)."""
    s, c = np.sin(n * dt), np.cos(n * dt)
    return np.array([
        [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0],
        [6 * (s - n * dt), 1, 0, 2 * (c - 1) / n, (4 * s - 3 * n * dt) / n, 0],
        [0, 0, c, 0, 0, s / n],
        [3 * n * s, 0, 0, c, 2 * s, 0],
        [6 * n * (c - 1), 0, 0, -2 * s, 4 * c - 3, 0],
        [0, 0, -n * s, 0, 0, c],
    ])
