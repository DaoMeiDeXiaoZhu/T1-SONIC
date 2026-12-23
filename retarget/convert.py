import os, sys, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET
import joblib

model = Path(__file__).resolve().parents[1] / "assets/t1"
rows = json.loads((model / "motor_config_manifest.json").read_text())["joints"]
bounds = {r["t1_joint"]: (r["limit_lower"], r["limit_upper"]) for r in rows}
axes = {
    j.get("name"): list(map(float, j.find("axis").get("xyz").split()))
    for j in ET.parse(model / "urdf/T1_l3_hand.urdf").findall("joint")
    if j.get("name") in bounds
}
names = list(bounds)
assert len(set(names)) == 29 and set(names) == set(bounds) == set(axes)
lo, hi = np.array([bounds[j] for j in names]).T


def convert(src, dest, n):
    with np.load(src) as z:
        ix = [list(z["names"]).index(j) for j in names]
        q = z["q"][:, ix]
        pose = z["pose"]
        assert q.shape == (n, 29) and pose.shape == (n, 7) and np.isclose(z["fps"], 30)
        assert np.isfinite(q).all() and np.isfinite(pose).all()
        excess = float(max(0, np.max(lo - q), np.max(q - hi)))
        a = dict(
            fps=30,
            joint_names=names,
            smpl_joints=np.zeros((n, 24, 3), np.float32),
            pose_aa=np.empty((n, 30, 3), np.float32),
        )
        q = np.clip(q, lo, hi).astype("float32")
        quat = pose[:, [1, 2, 3, 0]]
        assert np.max(np.abs(np.linalg.norm(quat, axis=1) - 1)) < 1e-3
        a.update(dof=q, root_rot=quat, root_trans_offset=pose[:, 4:].copy())
        a["pose_aa"][:, 0] = Rotation.from_quat(quat).as_rotvec()
        a["pose_aa"][:, 1:] = q[:, :, None] * np.array([axes[j] for j in names])
        tmp = dest.with_suffix(".tmp")
        joblib.dump(a, tmp, compress=1)
        check = joblib.load(tmp)
        for j in a:
            np.testing.assert_array_equal(check[j], a[j])
        tmp.replace(dest)
        return excess
