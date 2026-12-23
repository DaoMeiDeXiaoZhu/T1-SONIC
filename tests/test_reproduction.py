"""Offline checks for calibration, raw inventory, split isolation, MotionLib and SMPL pairing."""

import hashlib, json, sys, tempfile, unittest, subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np, joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import prepare as p, retarget as rt
from retarget import convert
from retarget.sparse_edges import apply


class Reproduction(unittest.TestCase):
    def test_source(self):
        for line in Path("configs/repro/engine.sha256").read_text().splitlines():
            sha, name = line.split("  ", 1)
            with open(name, "rb") as f:
                self.assertEqual(
                    hashlib.file_digest(f, "sha256").hexdigest(), sha, name
                )
        for script in [*Path("scripts").glob("*.sh"), Path("progress.sh")]:
            subprocess.run(["bash", "-n", str(script)], check=True)
        path = next(Path("retarget/vendor/protomotions_src/pyroki").glob("batch*.py"))
        compile(apply(path.read_text()), str(path), "exec")
        from xml.etree.ElementTree import parse

        for path in [
            *Path("assets/t1/urdf").glob("*.urdf"),
            *Path("retarget").glob("*.urdf"),
        ]:
            for m in parse(path).iter("mesh"):
                self.assertTrue((path.parent / m.get("filename")).is_file(), m.attrib)

    def test_inventory(self):
        keys = set()
        admitted = set()
        long = {}
        families = {}
        for k, n, size, h, ok, path in rt.records(Path("raw")):
            self.assertTrue(
                k not in keys and n > 0 and size > 0 and len(bytes.fromhex(h)) == 32
            )
            self.assertEqual(Path(path).stem, p.stem(k))
            keys.add(k)
            if (n + 3) // 4 > 4096:
                long[k] = (n + 3) // 4
            if ok:
                admitted.add(k)
                self.assertEqual(
                    families.setdefault(p.family(k), p.split(k)), p.split(k)
                )
        self.assertEqual((len(keys), len(admitted)), (142220, 136057))
        self.assertEqual(
            long, json.loads(Path("configs/repro/long14.json").read_text())
        )
        panel = json.loads(Path("configs/repro/panel.json").read_text())
        self.assertEqual(len({p.family(k) for k, _, _ in panel}), 96)
        self.assertTrue(all(k in admitted and p.split(k) == "val" for k, _, _ in panel))
        expected = json.loads(Path("configs/repro/expected.json").read_text())
        self.assertEqual(sum(expected.values()), len(admitted))

    def test_pair(self):
        k = "220713_jog_sideway_090_start_003__A023_M_keypoints"
        with (
            tempfile.TemporaryDirectory() as d,
            patch.multiple(p, ds=Path(d), bank=Path(d) / "robot", A=Path(d) / "smpl"),
        ):
            p.A.mkdir()
            p.bank.mkdir()
            self.assertEqual(p.pair(k)[1], "missing")
            src = p.ds / "raw.npz"
            np.savez(
                src,
                names=convert.names[::-1],
                q=np.zeros((3, 29)),
                pose=np.eye(1, 7).repeat(3, axis=0),
                fps=30.0,
            )
            convert.convert(src, p.bank / (k + ".pkl"), 3)
            smpl = dict(
                fps=50,
                smpl_joints=np.zeros((4, 24, 3)),
                pose_aa=np.zeros((4, 72)),
                transl=np.zeros((4, 3)),
            )
            side = p.A / (p.stem(k) + ".pkl")
            joblib.dump(smpl, side)
            for _ in range(2):
                self.assertEqual(p.pair(k), (k, "train", 3, 4))
            smpl["transl"][0, 0] = np.nan
            joblib.dump(smpl, side)
            self.assertEqual(p.pair(k)[1], "invalid")
            joblib.dump(dict(smpl, fps=30), side)
            self.assertEqual(p.pair(k)[1], "timing")


if __name__ == "__main__":
    unittest.main()
