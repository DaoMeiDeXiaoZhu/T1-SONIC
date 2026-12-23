"""Recheck pre-clip solver output and MotionLib for T1 or another revolute-joint URDF."""

import argparse, csv, fcntl, gzip, hashlib, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
import joblib
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x, shape, label):
    a = np.asarray(x)
    need(
        a.shape == shape and np.isfinite(a).all(),
        f"invalid {label}: shape {a.shape}, expected {shape}, or nonfinite",
    )
    return a


def robot(urdf=None, feet=None):
    t1 = urdf is None
    tree = ET.parse(urdf or PROJECT / "retarget/t1_with_toe_markers_0.urdf")
    bounds = {}
    edges = {}
    for j in tree.findall("joint"):
        kind = j.get("type")
        name = j.get("name")
        if kind != "fixed":
            need(
                kind == "revolute" and j.find("mimic") is None,
                f"Unsupported joint {name}: use independent bounded revolute joints",
            )
            lim = j.find("limit")
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            need(
                np.isfinite([lo, hi]).all() and lo < hi and name not in bounds,
                f"Invalid bounds for {name}",
            )
            bounds[name] = (lo, hi)
        org = j.find("origin")

        def xyz(field):
            return np.fromstring(
                org.get(field, "0 0 0") if org is not None else "0 0 0", sep=" "
            )

        axis = j.find("axis")
        v = np.fromstring(axis.get("xyz") if axis is not None else "1 0 0", sep=" ")
        if kind != "fixed":
            need(np.linalg.norm(v) > 0, "Zero joint axis")
        child = j.find("child").get("link")
        edges[child] = (
            j.find("parent").get("link"),
            name if kind != "fixed" else None,
            xyz("xyz"),
            Rotation.from_euler("xyz", xyz("rpy")).as_matrix(),
            v / max(1e-12, np.linalg.norm(v)),
        )
    need(bounds, "No bounded revolute joints")
    if t1:
        rows = json.loads(
            (PROJECT / "assets/t1/motor_config_manifest.json").read_text()
        )["joints"]
        original = {r["t1_joint"]: (r["limit_lower"], r["limit_upper"]) for r in rows}
        need(
            original.keys() == bounds.keys()
            and all(np.allclose(original[k], bounds[k], atol=1e-6) for k in original),
            "T1 manifest and URDF differ",
        )
        bounds = original
    chains = []
    for link in feet or []:
        need(link in edges, "Unknown foot link " + link)
        path = []
        while link in edges:
            item = edges[link]
            path.append(item)
            link = item[0]
            need(len(path) <= len(edges), "Cycle in URDF")
        chains.append(path[::-1])
    return bounds, chains, t1


def stance(data, names, chain, contacts):
    """Maximum horizontal displacement from touchdown during a continuous toe contact."""
    pos = np.array(data["root_trans_offset"], dtype=float, copy=True)
    rot = Rotation.from_quat(data["root_rot"]).as_matrix()
    for _, joint, xyz, rpy, axis in chain:
        pos += rot @ xyz
        rot = rot @ rpy
        if joint is not None:
            rot = (
                rot
                @ Rotation.from_rotvec(
                    data["dof"][:, names.index(joint), None] * axis
                ).as_matrix()
            )
    ticks = finite(contacts, (len(pos), 2), "contacts")[:, 1]
    need(np.isin(ticks, [0, 1]).all(), "Non-binary toe contacts")
    edges = np.flatnonzero(np.diff(np.r_[0, ticks, 0])).reshape(-1, 2)
    return max(
        (
            float(np.linalg.norm(pos[a:b, :2] - pos[a, :2], axis=1).max() * 100)
            for a, b in edges
            if b - a >= 2
        ),
        default=None,
    )


def inspect(root, k, model, expected=None, threshold=0.01, fps=30):
    bounds, chains, t1 = model
    path = root / "motionlib" / (k + ".pkl")
    a = joblib.load(path)
    names = list(a["joint_names"])
    need(
        len(names) == len(bounds) and set(names) == set(bounds),
        "Joint names differ from URDF",
    )
    if t1:
        need(names == list(bounds), "Wrong T1 joint order")
    lo, hi = np.array([bounds[j] for j in names]).T
    n = len(a["dof"])
    d = len(names)
    need(n > 0 and a["fps"] == fps, "Frame rate or empty clip")
    if expected is not None:
        need(n == (expected[1] + 3) // 4, "Wrong BVH to robot frame count")
    q = finite(a["dof"], (n, d), "dof")
    need(
        np.min(q - lo) > -1e-5 and np.min(hi - q) > -1e-5,
        "Exported joint out of bounds",
    )
    for key, shape in [
        ("root_rot", (4,)),
        ("root_trans_offset", (3,)),
        ("pose_aa", (d + 1, 3)),
    ]:
        finite(a[key], (n, *shape), key)
    need(
        np.max(abs(np.linalg.norm(a["root_rot"], axis=1) - 1)) < 1e-3,
        "Non-unit quaternion",
    )
    with np.load(root / "solved" / (k + ".npz"), allow_pickle=False) as z:
        order = list(z["names"])
        need(
            len(order) == d and set(order) == set(names) and np.isclose(z["fps"], fps),
            "Raw joint names or fps",
        )
        raw = finite(z["q"], (n, d), "raw q")[:, [order.index(j) for j in names]]
        base = finite(z["pose"], (n, 7), "raw pose")
    need(
        np.allclose(np.clip(raw, lo, hi), q, rtol=0, atol=1e-6),
        "Clipped joints differ from solver",
    )
    need(
        np.allclose(base[:, 4:], a["root_trans_offset"], atol=1e-6, rtol=0)
        and np.allclose(base[:, [1, 2, 3, 0]], a["root_rot"], atol=1e-6, rtol=0),
        "Root differs from solver",
    )
    diff = np.maximum(0, np.maximum(raw - hi, lo - raw))
    frame, joint = np.unravel_index(diff.argmax(), diff.shape)
    excess = float(diff[frame, joint])
    meta = root / "keypoints" / (k + ".json")
    src = json.loads(meta.read_text()) if meta.is_file() else {}
    source = src.get("source_ok")
    need(source is None or type(source) is bool, "Bad source_ok")
    if expected is not None and src:
        need(src.get("sha256") == expected[3], "Source hash mismatch")
    reasons = []
    if source is not True:
        reasons.append(
            ("source: " + str(src.get("reason", "filtered")))
            if source is False
            else "missing source filter"
        )
    if excess > threshold:
        reasons.append("raw joint limit")
    res = dict(
        status="review" if reasons else "pass",
        frames=n,
        source_ok=source,
        raw_limit_excess_rad=excess,
        worst_joint=names[joint] if excess else "",
        frame0=int(frame) if excess else "",
        peak_speed_rad_s=float(np.max(np.abs(np.diff(q, axis=0)), initial=0) * fps),
        reason=" | ".join(reasons),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if chains:
        kp = np.load(root / "keypoints" / (k + ".npy"), allow_pickle=True).item()
        for side, chain in zip(("left", "right"), chains):
            res[side + "_stance_cm"] = stance(
                a, names, chain, kp[side + "_foot_contacts"]
            )
    return res


def init(root, model, threshold, fps):
    global context
    context = (root, model, threshold, fps)


def check(task):
    k, expected = task
    root, model, threshold, fps = context
    try:
        return dict(key=k, **inspect(root, k, model, expected, threshold, fps))
    except Exception as e:
        return dict(key=k, status="error", reason=f"{type(e).__name__}: {e}")


def publish(root, keys, approved, summary):
    need(approved, "No admitted clips")
    for label, group in [
        ("training_motionlib", approved),
        ("review_only", keys - approved),
    ]:
        folder = root / label
        folder.mkdir(exist_ok=True)
        need(not folder.is_symlink(), "Refuse to publish into a linked directory")
        for link in folder.glob("*.pkl"):
            need(
                link.is_symlink() and os.readlink(link) == "../motionlib/" + link.name,
                "Unmanaged output " + str(link),
            )
            if link.stem not in group:
                link.unlink()
        for k in sorted(group):
            link = folder / (k + ".pkl")
            if not link.is_symlink():
                link.symlink_to("../motionlib/" + link.name)
            need(link.is_file(), "Broken link " + str(link))
        (root / (label + "_index.txt")).write_text(
            "".join(k + ".pkl\n" for k in sorted(group))
        )
    tmp = root / "quality.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(root / "quality.done")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=PROJECT / "datasets/soma")
    ap.add_argument(
        "--urdf", type=Path, help="Other robot, matching motionlib joint_names"
    )
    ap.add_argument("--feet", nargs=2, metavar=("LEFT_TOE_LINK", "RIGHT_TOE_LINK"))
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--max-excess", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--publish",
        action="store_true",
        help="Update T1 training links only after a complete audit",
    )
    ap.add_argument(
        "--historical",
        action="store_true",
        help="Explicit T1 historical eligibility instead of fresh decisions",
    )
    args = ap.parse_args()
    if (
        args.workers < 1
        or not np.isfinite([args.fps, args.max_excess]).all()
        or args.fps <= 0
        or args.max_excess < 0
    ):
        ap.error("Invalid settings")
    root = args.root.resolve()
    if not (root / "motionlib").is_dir():
        ap.error("Missing motionlib under " + str(root))
    if args.urdf and (args.publish or args.historical):
        ap.error("Alternative URDF is audit-only")
    model = robot(args.urdf, args.feet)
    manifest = root / "all.json"
    source = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if args.publish:
        need(
            source and (root / "retarget.done").is_file() and args.fps == 30,
            "Run T1 retarget first",
        )
        guard = (root / "jobs/run.lock").open("a")
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "quality.done").unlink(missing_ok=True)
    if args.historical:
        need(len(source) == 142220, "Historical mode requires the full T1 inventory")
    keys = set(source)
    for sub, suffix in [("motionlib", "*.pkl"), ("solved", "*.npz")]:
        keys.update(p.stem for p in (root / sub).glob(suffix))
    need(
        keys and all(k and Path(k).name == k for k in keys),
        "Invalid or empty inventory",
    )
    if source:
        need(keys == source.keys(), "Untracked files in output directory")
    historic = set()
    if not args.urdf:
        with gzip.open(PROJECT / "configs/repro/soma-index.tsv.gz", "rt") as f:
            for line in f:
                k, n, size, sha, ok = line.rstrip().split("\t")
                if k in source:
                    need(
                        source[k][1:] == [int(n), int(size), sha], "Wrong manifest " + k
                    )
                if ok == "1":
                    historic.add(k)
    out = args.out or root / "quality"
    out.mkdir(parents=True, exist_ok=True)
    fields = "key status frames source_ok raw_limit_excess_rad worst_joint frame0 peak_speed_rad_s left_stance_cm right_stance_cm reason sha256".split()
    stats = dict(
        total=len(keys),
        passed=0,
        review=0,
        errors=0,
        source_failed=0,
        missing_source=0,
        over_limit=0,
        threshold_rad=args.max_excess,
        robot=str(args.urdf or "T1"),
        fps=args.fps,
        selection="historical" if args.historical else "fresh",
    )
    passed = set()
    with (
        (out / "clips.csv").open("w", newline="") as f,
        (out / "review.csv").open("w", newline="") as bad,
        ProcessPoolExecutor(
            args.workers,
            initializer=init,
            initargs=(root, model, args.max_excess, args.fps),
        ) as pool,
    ):
        writers = [csv.DictWriter(x, fieldnames=fields) for x in (f, bad)]
        for w in writers:
            w.writeheader()
        for i, r in enumerate(
            pool.map(check, ((k, source.get(k)) for k in sorted(keys)), chunksize=64), 1
        ):
            writers[0].writerow(r)
            if r["status"] == "pass":
                passed.add(r["key"])
            else:
                writers[1].writerow(r)
            stats[
                {"pass": "passed", "review": "review", "error": "errors"}[r["status"]]
            ] += 1
            stats["source_failed"] += r.get("source_ok") is False
            stats["missing_source"] += (
                r["status"] != "error" and r.get("source_ok") is None
            )
            stats["over_limit"] += r.get("raw_limit_excess_rad", 0) > args.max_excess
            if i % 10000 == 0:
                print("Checked", i, "/", len(keys), flush=True)
    if source and not args.urdf:
        stats["different_from_history"] = len(passed ^ (historic & keys))
    approved = historic & keys if args.historical else passed
    stats.update(
        accepted=len(approved), pass_pct=round(100 * len(passed) / len(keys), 4)
    )
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out / "pass.txt").write_text("".join(k + ".pkl\n" for k in sorted(passed)))
    print(json.dumps(stats, ensure_ascii=False), out)
    if stats["errors"]:
        raise SystemExit(2)
    if args.publish:
        publish(root, keys, approved, stats)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
