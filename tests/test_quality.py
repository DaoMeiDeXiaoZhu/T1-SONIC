"""Small deterministic fixtures, no training or downloads."""

import sys, json, csv, tempfile, unittest, subprocess
from pathlib import Path
import joblib, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import quality as qc
from retarget import convert


class Audit(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = d = Path(t.name)
        for path in ("keypoints", "solved", "motionlib", "jobs"):
            (d / path).mkdir()
        self.k = k = "example"
        self.src = d / "solved/example.npz"
        self.dst = d / "motionlib/example.pkl"
        self.meta = d / "keypoints/example.json"
        self.meta.write_text('{"source_ok":true}')
        self.m = qc.robot()
        self.raw = np.clip(np.zeros((3, 29)), convert.lo, convert.hi)
        self.pose = np.eye(1, 7).repeat(3, axis=0)
        self.pose[:, 4] = [0, 0.01, 0.025]
        self.save()

    def save(self):
        np.savez(self.src, names=convert.names, q=self.raw, pose=self.pose, fps=30)
        convert.convert(self.src, self.dst, 3)

    def read(self):
        return qc.inspect(self.d, self.k, self.m)

    def test_threshold_before_clipping(self):
        self.assertEqual(self.read()["status"], "pass")
        self.raw[1, 5] = convert.hi[5] + 0.011
        self.save()
        r = self.read()
        self.assertEqual(
            (r["status"], r["worst_joint"], r["frame0"]),
            ("review", convert.names[5], 1),
        )
        self.assertAlmostEqual(r["raw_limit_excess_rad"], 0.011)
        self.assertLessEqual(joblib.load(self.dst)["dof"][1, 5], convert.hi[5] + 1e-5)

    def test_missing_filter_is_not_pass(self):
        self.meta.unlink()
        self.assertEqual(self.read()["status"], "review")
        self.meta.write_text('{"source_ok":false,"reason":"height"}')
        self.assertIn("height", self.read()["reason"])

    def test_bad_quaternion(self):
        a = joblib.load(self.dst)
        a["root_rot"][0] = 0
        joblib.dump(a, self.dst)
        with self.assertRaisesRegex(ValueError, "quaternion"):
            self.read()

    def test_toe_displacement(self):
        self.m = qc.robot(feet=["leg_left_foot_link", "leg_right_foot_link"])
        np.save(
            self.d / "keypoints/example.npy",
            dict(
                left_foot_contacts=np.ones((3, 2)), right_foot_contacts=np.zeros((3, 2))
            ),
        )
        r = self.read()
        self.assertAlmostEqual(r["left_stance_cm"], 2.5)
        self.assertIsNone(r["right_stance_cm"])

    def test_other_robot_and_cli(self):
        u = self.d / "one.urdf"
        u.write_text(
            '<robot name="test"><link name="a"/><link name="b"/><joint name="hip" type="revolute"><parent link="a"/><child link="b"/><limit lower="-1" upper="1"/></joint></robot>'
        )
        np.savez(self.src, names=["hip"], q=np.zeros((3, 1)), pose=self.pose, fps=30)
        joblib.dump(
            dict(
                joint_names=["hip"],
                dof=np.zeros((3, 1)),
                pose_aa=np.zeros((3, 2, 3)),
                root_rot=self.pose[:, [1, 2, 3, 0]],
                root_trans_offset=self.pose[:, 4:],
                fps=30,
            ),
            self.dst,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/quality.py"),
                "--root",
                str(self.d),
                "--urdf",
                str(u),
                "--workers",
                "1",
            ],
            check=True,
            capture_output=True,
        )
        summary = json.loads((self.d / "quality/summary.json").read_text())
        self.assertEqual((summary["passed"], summary["errors"]), (1, 0))
        self.assertFalse((self.d / "training_motionlib").exists())

    def test_t1_order(self):
        import runpy

        p = ROOT / "engine/gear_sonic/envs/manager_env/robots/order.py"
        o = runpy.run_path(str(p))
        manifest = json.loads(
            (ROOT / "assets/t1/motor_config_manifest.json").read_text()
        )
        names = [r["sonic_joint"] for r in manifest["joints"]]
        mapping = json.loads((ROOT / "assets/t1/mapping.json").read_text())
        self.assertEqual(
            [names[i] for i in o["T1_MUJOCO_TO_ISAACLAB_DOF"]], mapping["isaac_order"]
        )
        self.assertEqual(set(o["T1_ISAACLAB_JOINTS"]), set(mapping["links"].values()))


if __name__ == "__main__":
    unittest.main()
