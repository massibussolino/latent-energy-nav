# SPDX-License-Identifier: MIT
"""Binary target masks for SPEED+, by projecting a Tango mesh with the ground-truth pose.

The mesh must be expressed in the SPEED+ target body frame (the one of the pose labels). The paper uses the model of
Montalvo et al. (2024), aligned to the body frame. Convention of the labels: q_vbs2tango_true is scalar first and
rotates body vectors into the camera frame, r_Vo2To_vbs_true is the target origin in the camera frame [m]:
    v_cam = R(q) v_body + r

The silhouette is the union of the projected triangles; holes are filled, since the solar panel of the mesh is a
lattice of rails rather than a solid surface.

    python -m speedplus.make_masks --root /data/speedplusv2 --mesh tango.stl --domain synthetic --split train
    Output: <root>/<domain>/masks/<image stem>.png
"""

import argparse
import json
import os

import cv2
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes
from scipy.spatial.transform import Rotation


def render_mask(vertices, faces, q, r, K, dist, size):
    """(H, W) uint8 mask in {0, 255}. Faces with a vertex behind the camera are skipped."""
    R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    z = (vertices @ R.T + r)[:, 2]
    uv, _ = cv2.projectPoints(vertices, cv2.Rodrigues(R)[0], np.asarray(r, dtype=np.float64).reshape(3, 1), K, dist)
    tris = uv.reshape(-1, 2)[faces[z[faces].min(1) > 1e-3]]
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    if len(tris):
        cv2.fillPoly(mask, tris.astype(np.int32), 255)
    return binary_fill_holes(mask > 0).astype(np.uint8) * 255


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="SPEED+ root (contains camera.json)")
    ap.add_argument("--mesh", required=True, help="Tango mesh in the SPEED+ body frame [m]")
    ap.add_argument("--domain", default="synthetic", choices=["synthetic", "lightbox", "sunlamp"])
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = ap.parse_args()

    with open(os.path.join(args.root, "camera.json")) as f:
        cam = json.load(f)
    K, dist, size = np.array(cam["cameraMatrix"]), np.array(cam["distCoeffs"]), (cam["Nu"], cam["Nv"])
    mesh = trimesh.load(args.mesh, process=False, force="mesh")
    vertices, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)

    split = "test" if args.domain != "synthetic" else args.split
    with open(os.path.join(args.root, args.domain, f"{split}.json")) as f:
        records = json.load(f)
    out_dir = os.path.join(args.root, args.domain, "masks")
    os.makedirs(out_dir, exist_ok=True)
    for i, rec in enumerate(records):
        mask = render_mask(vertices, faces, rec["q_vbs2tango_true"], rec["r_Vo2To_vbs_true"], K, dist, size)
        cv2.imwrite(os.path.join(out_dir, os.path.splitext(rec["filename"])[0] + ".png"), mask)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(records)}")
    print(f"{len(records)} masks written to {out_dir}")


if __name__ == "__main__":
    main()
