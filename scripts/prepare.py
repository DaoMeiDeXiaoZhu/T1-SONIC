"""Prepare directory-mode SONIC pairs without changing either source."""

from pathlib import Path
import json, joblib, hashlib, numpy as np, shutil, os, tarfile, subprocess, time, fcntl, math, sys, collections
from concurrent.futures import ProcessPoolExecutor

R = Path(__file__).resolve().parents[1]
os.chdir(R)
ds = Path("datasets")
bank = ds / "soma/training_motionlib"
A = ds / "smpl_filtered"


def extract():
    paths = [
        Path("datasets/official/bones_seed_smpl") / ("bones_seed_smpl.tar.part_a" + c)
        for c in "abcdefg"
    ]
    if not all(p.is_file() for p in paths):
        raise SystemExit("Run scripts/download.py smpl first")
    A.mkdir(exist_ok=True, parents=True)
    assert shutil.disk_usage(A).free > 40 * 1024**3
    with subprocess.Popen(["cat", *paths], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024 * 1024) as t:
            seen = set()
            for m in t:
                if m.isdir():
                    continue
                p = Path(m.name)
                assert (
                    m.isfile()
                    and p.parent == A.relative_to(ds)
                    and p.suffix == ".pkl"
                    and m.size < 100000000
                    and p.name not in seen
                ), m.name
                seen.add(p.name)
                dst = A / p.name
                if not dst.exists():
                    with (
                        t.extractfile(m) as inp,
                        dst.with_suffix(".part").open("wb") as out,
                    ):
                        shutil.copyfileobj(inp, out)
                    dst.with_suffix(".part").replace(dst)
                assert dst.stat().st_size == m.size
                if len(seen) % 20000 == 0:
                    print("extracted", len(seen), time.ctime())
        while proc.stdout.read(1024 * 1024):
            pass
        assert proc.wait() == 0
    assert len(seen) == 131455
    Path("state/extracted.done").write_text(str(len(seen)))


def stem(k):
    return k[7:].removesuffix("_keypoints")


def family(k):
    return stem(k).removesuffix("_M")


hold = set(
    Path("configs/official/history_test.txt").read_text().splitlines()
    + Path("configs/official/history_hold.txt").read_text().splitlines()
    + list(json.load(open("configs/official/history_jump.json")))
    + [
        "220713_idle_loop_005__A023_keypoints",
        "210531_walk_forward_amateur_001__A001_keypoints",
    ]
)
hold = {family(k) for k in hold}


def split(k):
    key = family(k)
    x = int(hashlib.sha256(("v11/" + key).encode()).hexdigest()[:8], 16) % 1000
    return (
        "historical"
        if key in hold
        else "test"
        if x < 10
        else "val"
        if x < 20
        else "train"
    )


rows = json.loads(Path("assets/t1/motor_config_manifest.json").read_text())["joints"]
names = [x["t1_joint"] for x in rows]


def pair(k):
    d = split(k)
    s = stem(k)
    name = s + ".pkl"
    side = A / name
    if not side.exists():
        return k, "missing", 0, 0
    h = joblib.load(side)
    r = joblib.load(bank / (k + ".pkl"))
    n = len(r["dof"])
    m = len(h["smpl_joints"])
    assert (
        r["fps"] == 30 and list(r["joint_names"]) == names and r["dof"].shape == (n, 29)
    ), k
    if not (
        h["fps"] == 50
        and m == math.ceil(((n - 1) / 30) / 0.02)
        and len(h.get("original_pose_aa", range(n))) == n
    ):
        return k, "timing", n, m
    for f, shape in [
        ("pose_aa", (m, 72)),
        ("transl", (m, 3)),
        ("smpl_joints", (m, 24, 3)),
    ]:
        if h[f].shape != shape or not np.isfinite(h[f]).all():
            return k, "invalid", n, m
    dst = ds / "paired" / d / k[:6] / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        pack = {
            a: r[a]
            for a in (
                "root_trans_offset",
                "pose_aa",
                "dof",
                "root_rot",
                "smpl_joints",
                "fps",
            )
        }
        joblib.dump({s: pack}, dst.with_suffix(".tmp"), compress=1)
        dst.with_suffix(".tmp").replace(dst)
    rr = joblib.load(dst)[s]
    assert all(np.array_equal(r[a], rr[a]) for a in rr), k
    return k, d, n, m


if __name__ == "__main__":
    lock = open("state/prepare.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for marker in ("prepare.done", "index.done"):
        (Path("state") / marker).unlink(missing_ok=True)
    if not (ds / "soma/retarget.done").exists():
        raise SystemExit("Run full retargeting first")
    quality = json.loads((ds / "soma/quality.done").read_text())
    if quality["total"] != 142220 or quality["errors"] or not quality["accepted"]:
        raise SystemExit("Full quality audit required before pairing")
    if not A.is_dir() or len(list(A.glob("*.pkl"))) != 131455:
        raise SystemExit("Run scripts/download.py smpl")
    for splitname in ("train", "val", "test", "historical"):
        (ds / "paired" / splitname).mkdir(exist_ok=True, parents=True)

    assert shutil.disk_usage(ds / "paired").free > 37 * 1024**3
    keys = [
        Path(x).stem
        for x in Path("datasets/soma/training_motionlib_index.txt")
        .read_text()
        .splitlines()
    ]
    assert len(keys) == len({stem(x) for x in keys}) == quality["accepted"]
    counts = collections.Counter()
    with ProcessPoolExecutor(8) as pool, open("reports/pairs.tsv", "w") as f:
        print("key", "split", "frames30", "frames50", sep="\t", file=f)
        for i, row in enumerate(pool.map(pair, keys, chunksize=48), 1):
            counts[row[1]] += 1
            print(*row, sep="\t", file=f)
            if i % 10000 == 0:
                print(i, counts, time.ctime())
                f.flush()
    print(counts)
    for splitname in ("train", "val", "test", "historical"):
        assert counts[splitname] == sum(
            1 for _ in (ds / "paired" / splitname).rglob("*.pkl")
        )
    assert (
        set(counts) <= {"train", "val", "test", "historical", "missing"}
        and counts["train"] > 0
    ), counts
    reference = json.loads(Path("configs/repro/expected.json").read_text())
    if quality["selection"] == "historical":
        assert dict(counts) == reference, counts
    elif counts != reference:
        print("New quality decisions changed the split. Historical counts:", reference)
    Path("reports/pairs.json").write_text(json.dumps(counts, indent=2))
    Path("state/prepare.done").write_text(time.ctime())
