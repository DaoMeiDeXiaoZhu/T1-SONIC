"""Validate an isolated real clip, without accessing the training split."""

import sys, json
from pathlib import Path
import joblib, numpy as np

base = Path(sys.argv[1] if len(sys.argv) > 1 else "work/example")
name = "220713_jog_sideway_090_start_003__A023_M_keypoints"
diag = json.loads((base / "motionlib" / (name + ".json")).read_text())
data = joblib.load(base / "motionlib" / (name + ".pkl"))
rows = json.loads(
    (
        Path(__file__).resolve().parents[1] / "assets/t1/motor_config_manifest.json"
    ).read_text()
)["joints"]
assert data["joint_names"] == [r["t1_joint"] for r in rows]
assert data["fps"] == 30 and diag["source_ok"] and diag["excess_rad"] <= 0.01
for key, shape in [
    ("dof", (80, 29)),
    ("root_rot", (80, 4)),
    ("root_trans_offset", (80, 3)),
    ("pose_aa", (80, 30, 3)),
]:
    assert data[key].shape == shape and np.isfinite(data[key]).all(), key
print(
    name,
    "PASS",
    data["dof"].shape,
    "30 Hz, excess before clipping",
    diag["excess_rad"],
    "rad",
)
