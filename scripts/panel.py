"""Rebuild the fixed T1 validation set. Never use validation clips for training."""

from prepare import A, ds, stem, family, split
from pathlib import Path
import joblib, json, os

root = ds / "panel"
selected = json.loads(Path("configs/repro/panel.json").read_text())
assert len(selected) == len({family(k) for k, _, _ in selected}) == 96
for d in ("t1", "smpl"):
    (root / d).mkdir(parents=True, exist_ok=True)
for k, _, n in selected:
    assert split(k) == "val"
    s = stem(k)
    h = A / (s + ".pkl")
    t = joblib.load(ds / "soma/motionlib" / (k + ".pkl"))
    assert len(t["dof"]) == n == len(joblib.load(h)["original_pose_aa"])
    joblib.dump(
        {s: {a: v for a, v in t.items() if a != "joint_names"}},
        root / "t1" / h.name,
        compress=1,
    )
    link = root / "smpl" / h.name
    if not link.is_symlink():
        link.symlink_to(os.path.relpath(h, link.parent))
    assert link.resolve(strict=True) == h.resolve()
for d in ("t1", "smpl"):
    assert len(list((root / d).glob("*.pkl"))) == 96
Path("reports/panel.json").write_text(json.dumps(selected, indent=2))
