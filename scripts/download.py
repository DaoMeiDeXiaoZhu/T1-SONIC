"""Acquire pinned public inputs. Gated BONES-SEED requires the user's own HF authorization."""

import argparse, hashlib, json, tarfile, shutil, subprocess, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
SEED = json.loads(Path("configs/repro/seed.json").read_text())
SONIC = json.loads(Path("configs/repro/sonic.json").read_text())


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as src:
        for b in iter(lambda: src.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def obtain(repo, revision, folder, file, n, sha, kind="model"):
    dst = folder / file
    cache = os.environ.get("T1_SONIC_CACHE") if kind == "model" else None
    if not dst.is_file() and cache:
        src = Path(cache).expanduser() / file
        if not src.is_file() or src.stat().st_size != n:
            raise ValueError(f"Missing or incomplete official file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Never write into the cache or publish an unverified copy.
        tmp = dst.with_name(dst.name + f".{os.getpid()}.partial")
        try:
            if tmp.exists() or tmp.is_symlink():
                raise FileExistsError(tmp)
            with src.open("rb") as source, tmp.open("xb") as output:
                shutil.copyfileobj(source, output, length=4194304)
            if tmp.stat().st_size != n or digest(tmp) != sha:
                raise ValueError(f"Integrity check failed: {src}")
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
        print("Verified cached file", dst, flush=True)
        return dst
    if not dst.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=repo,
            repo_type=kind,
            filename=file,
            revision=revision,
            local_dir=folder,
        )
    if dst.stat().st_size != n or digest(dst) != sha:
        raise ValueError(f"Integrity check failed: {dst}")
    print("Verified", dst, flush=True)
    return dst


def extract(archive, dest, top, suffix, only=None):
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as tar:
        for member in tar:
            if member.isdir():
                continue
            p = Path(member.name)
            if p.is_absolute() or ".." in p.parts or not member.isfile():
                raise ValueError(member.name)
            if p.suffix.lower() != suffix:
                continue
            if not p.is_relative_to(top) or len(p.parts) != len(Path(top).parts) + 2:
                raise ValueError(member.name)
            if only and str(p) != only:
                continue
            dst = dest / p
            if not dst.resolve().is_relative_to(dest.resolve()):
                raise ValueError(member.name)
            if not dst.exists():
                dst.parent.mkdir(exist_ok=True, parents=True)
                tmp = dst.with_suffix(".part")
                with tar.extractfile(member) as fi, tmp.open("wb") as fo:
                    shutil.copyfileobj(fi, fo)
                if tmp.stat().st_size != member.size:
                    raise IOError(tmp)
                tmp.replace(dst)
            if dst.stat().st_size != member.size:
                raise IOError(dst)
            count += 1
            if only:
                break
            if count % 20000 == 0:
                print("Extracted", count, flush=True)
    if count == 0:
        raise ValueError(f"No {suffix} found in {archive}")
    print("Extracted", count, top)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "parts", nargs="+", choices=["seed", "weights", "sample", "smpl", "all"]
    )
    ap.add_argument(
        "--example-only",
        action="store_true",
        help="Extract just the example BVH from the full SEED archive",
    )
    ap.add_argument("--archives-only", action="store_true")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    chosen = set(args.parts)
    if args.example_only and (chosen != {"seed"} or args.archives_only):
        ap.error("Use seed --example-only")
    if "all" in chosen:
        chosen.update(["seed", "weights", "sample", "smpl"])
    for d in (
        ()
        if args.plan
        else (
            "datasets",
            "state",
            "reports",
            "logs",
            "experiments",
            "checkpoints/official",
        )
    ):
        Path(d).mkdir(exist_ok=True, parents=True)
    for f, (size, h) in SEED["files"].items():
        if "seed" not in chosen:
            continue
        if args.plan:
            print(SEED["repo"], f, size)
            continue
        raw = Path("datasets/raw")
        path = obtain(SEED["repo"], SEED["revision"], raw, f, size, h, "dataset")
        if not args.archives_only:
            if f == "soma_uniform.tar.gz":
                extract(
                    path,
                    raw,
                    "soma_uniform/bvh",
                    ".bvh",
                    "soma_uniform/bvh/220713/jog_sideway_090_start_003__A023_M.bvh"
                    if args.example_only
                    else None,
                )
    for x in SONIC["siblings"]:
        f = x["rfilename"]
        if f.startswith("bones_seed_smpl/"):
            group = "smpl"
        elif f.startswith("sample_data/smpl_filtered/"):
            group = "sample"
        elif f == "sonic_v1_1/last.pt":
            group = "weights"
        else:
            continue
        if group not in chosen:
            continue
        if args.plan:
            print("nvidia/GEAR-SONIC", f, x["size"])
            continue
        obtain(
            "nvidia/GEAR-SONIC",
            SONIC["sha"],
            Path("checkpoints/official" if group == "weights" else "datasets/official"),
            f,
            x["size"],
            x["lfs"]["sha256"],
        )
    if "smpl" in chosen and not args.plan:
        Path("state/download.done").write_text(SONIC["sha"])
        if not args.archives_only:
            from prepare import extract as extract_smpl

            extract_smpl()


if __name__ == "__main__":
    main()
