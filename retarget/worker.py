"""One resident process per device. Exchange arrays on disk across Python environments."""

import sys, os, json, traceback, time
from pathlib import Path

stage, root, queue = sys.argv[1:]
base = Path(root)
if not __debug__:
    raise RuntimeError("Do not disable validation with -O")
if stage == "extract":
    import numpy as np
    from extract import make
elif stage == "solve":
    from solve import solve
elif stage == "convert":
    from convert import convert
else:
    raise ValueError(stage)


def process(row):
    k, n, size, sha, admitted, path = row
    kp = base / "keypoints" / (k + ".npy")
    meta = kp.with_suffix(".json")
    npz = base / "solved" / (k + ".npz")
    dst = base / "motionlib" / (k + ".pkl")
    if stage == "extract":
        if (
            kp.exists()
            and meta.exists()
            and json.loads(meta.read_text())["sha256"] == sha
        ):
            return
        data, ok, reason = make(Path(path), n, size, sha)
        tmp = kp.with_suffix(".part.npy")
        np.save(tmp, data)
        tmp.replace(kp)
        meta.write_text(json.dumps(dict(source_ok=bool(ok), reason=reason, sha256=sha)))
    elif stage == "solve":
        if not npz.exists():
            solve(kp, npz)
    else:
        source = json.loads(meta.read_text())
        assert source["sha256"] == sha
        excess = convert(npz, dst, (n + 3) // 4)
        result = {"key": k, "excess_rad": excess, **source}
        dst.with_suffix(".json").write_text(json.dumps(result))


errors = 0
for i, line in enumerate(Path(queue).read_text().splitlines(), 1):
    row = json.loads(line)
    try:
        process(row)
    except Exception:
        print("FAILED", row[0], flush=True)
        traceback.print_exc()
        errors += 1
    if i == 1 or i % 100 == 0:
        print(time.ctime(), stage, i, row[0], flush=True)
sys.exit(int(bool(errors)))
