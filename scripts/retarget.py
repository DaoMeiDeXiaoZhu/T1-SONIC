"""Build T1 30 Hz MotionLib from verified BONES-SEED SOMA Uniform BVH files."""

import argparse, gzip, json, os, sys, fcntl, subprocess, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "configs/repro/soma-index.tsv.gz"
WORKER = ROOT / "retarget/worker.py"


def records(raw):
    with gzip.open(INDEX, "rt") as f:
        for line in f:
            k, n, size, sha, ok = line.rstrip().split("\t")
            path = raw / k[:6] / (k[7:].removesuffix("_keypoints") + ".bvh")
            yield [k, int(n), int(size), sha, int(ok), str(path)]


def run(step, rows, slots, python, out, kind=""):
    if not rows:
        return
    procs = []
    print(step, kind, len(rows), "clips", len(slots), "workers", flush=True)
    try:
        for i, slot in enumerate(slots):
            items = rows[i :: len(slots)]
            if not items:
                continue
            q = out / "jobs" / f"{step}{kind}-{i}.jsonl"
            q.write_text("".join(json.dumps(r) + "\n" for r in items))
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="" if slot == "cpu" else slot,
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                PYTHONHASHSEED="0",
                PYTHONNOUSERSITE="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
                XLA_PYTHON_CLIENT_MEM_FRACTION=".82",
                JAX_COMPILATION_CACHE_DIR=str(out / "cache"),
                T1_EDGES=str(int(kind == "sparse")),
                T1_PLATFORM="cpu" if slot == "cpu" else "gpu",
            )
            env.pop("PYTHONPATH", None)
            if slot == "cpu":
                env["JAX_PLATFORMS"] = "cpu"
                env.setdefault("XLA_FLAGS", "--xla_disable_hlo_passes=constant_folding")
            log = q.with_suffix(".log")
            with log.open("w") as fp:
                proc = subprocess.Popen(
                    [python, "-B", "-u", str(WORKER), step, str(out), str(q)],
                    env=env,
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                )
                procs.append((proc, log))
        failed = [str(log) for p, log in procs if p.wait()]
        if failed:
            raise SystemExit("Failed, see " + ", ".join(failed))
    finally:
        for p, _ in procs:
            if p.poll() is None:
                p.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input",
        type=Path,
        default=ROOT / "datasets/raw/soma_uniform/bvh",
        help="Directory containing session folders",
    )
    ap.add_argument("--output", type=Path, default=ROOT / "datasets/soma")
    ap.add_argument("--extract-python", default=os.getenv("EXTRACT_PY", sys.executable))
    ap.add_argument("--solve-python", default=os.getenv("SOLVE_PY", sys.executable))
    ap.add_argument(
        "--devices", default="0", help="GPU ids e.g. 0,1,2,3 or cpu for a short test"
    )
    ap.add_argument("--workers", type=int, default=4)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--key", action="append", help="Full key, repeatable")
    group.add_argument("--limit", type=int)
    group.add_argument("--all", action="store_true")
    ap.add_argument(
        "--plan", action="store_true", help="Show selection only, no raw inputs needed"
    )
    ap.add_argument(
        "--sparse", action="store_true", help="Use active edges even on short clips"
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate BVH paths and sizes without starting workers",
    )
    ap.add_argument(
        "--extract-only",
        action="store_true",
        help="Finish CPU preprocessing and stop before GPU work",
    )
    args = ap.parse_args()
    if not re.fullmatch(r"cpu|\d+(,\d+)*", args.devices) or args.workers < 1:
        ap.error("Invalid workers or devices")
    slots = args.devices.split(",")
    if slots == ["cpu"]:
        args.sparse = True
    if len(set(slots)) != len(slots):
        ap.error("Duplicate device")
    rows = list(records(args.input.resolve()))
    if args.key:
        keys = set(args.key)
        rows = [r for r in rows if r[0] in keys]
        if len(rows) != len(keys):
            ap.error("Unknown key(s) " + str(keys - set(r[0] for r in rows)))
    if args.limit is not None:
        if args.limit < 1:
            ap.error("limit must be positive")
        rows = rows[: args.limit]
    if not rows:
        ap.error("No motions selected")
    print(
        "selected",
        len(rows),
        "historical_eligible",
        sum(r[4] for r in rows),
        "first",
        rows[0][0],
        flush=True,
    )
    if args.plan:
        return
    for r in rows:
        path = Path(r[-1])
        if not path.is_file() or path.stat().st_size != r[2]:
            ap.error(
                f"Missing or incomplete BVH: {path} (expected {r[2]} bytes). Extract soma_uniform.tar.gz into datasets/raw/"
            )
    if args.check:
        print("BVH paths and sizes OK. SHA-256 is checked during keypoint extraction.")
        return
    out = args.output.resolve()
    for name in [
        "jobs",
        "keypoints",
        "solved",
        "motionlib",
        "training_motionlib",
        "review_only",
        "cache",
    ]:
        (out / name).mkdir(parents=True, exist_ok=True)
    with (out / "jobs/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import hashlib

        stamp = out / "jobs/selection.json"
        signature = dict(
            index=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
            sparse=args.sparse,
            selection=hashlib.sha256(
                "\n".join(r[0] for r in rows).encode()
            ).hexdigest(),
        )
        if stamp.exists() and json.loads(stamp.read_text()) != signature:
            ap.error("Use a fresh --output for another selection or solver")
        if not stamp.exists() and any((out / "motionlib").glob("*.pkl")):
            ap.error("Output already populated")
        stamp.write_text(json.dumps(signature))
        (out / "retarget.done").unlink(missing_ok=True)
        (out / "quality.done").unlink(missing_ok=True)
        jobs = sorted(rows, key=lambda r: -r[1])
        run("extract", jobs, ["cpu"] * args.workers, args.extract_python, out)
        if args.extract_only:
            print(
                "CPU keypoints ready. Repeat the same command without --extract-only to solve."
            )
            return
        dense = []
        sparse = []
        for r in jobs:
            if (out / "solved" / (r[0] + ".npz")).is_file():
                continue
            (sparse if args.sparse or (r[1] + 3) // 4 > 4096 else dense).append(r)
        run("solve", dense, slots, args.solve_python, out, "dense")
        run("solve", sparse, slots, args.solve_python, out, "sparse")
        run("convert", jobs, ["cpu"] * args.workers, args.extract_python, out)
        (out / "all.json").write_text(
            json.dumps(
                {
                    k: [f"soma_uniform/bvh/{k[:6]}/{Path(path).name}", n, size, h]
                    for k, n, size, h, _, path in rows
                }
            )
        )
        (out / "retarget.done").write_text(
            json.dumps(
                {"total": len(rows), "historical_eligible": sum(r[4] for r in rows)}
            )
        )
        print("Saved", out, "Next: scripts/quality.py --root", out)


if __name__ == "__main__":
    main()
