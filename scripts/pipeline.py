"""Stage-level evaluation supervisor. No running policy is changed in place."""

import os, subprocess, sys, fcntl, time, json, math, shutil, re, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

D = Path(__file__).resolve().parents[1]
os.chdir(D)
gpus = [int(x) for x in os.environ.get("T1_GPUS", "0,1,2,3").split(",")]
state = Path("state")
out = Path("reports")
ex = Path("experiments")


def write(p, x):
    tmp = p.with_suffix(".new")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(p)


def note(stage, phase, **kw):
    obj = dict(stage=stage, phase=phase, updated=time.time(), **kw)
    print(time.ctime(), obj, flush=True)
    write(state / "pipeline.json", obj)
    with (state / "history.jsonl").open("a") as f:
        print(json.dumps(obj), file=f)


def get(p):
    return json.loads(p.read_text())


def read(label):
    p = out / label / "metrics_eval.json"
    data = get(p)
    s = data["eval/success/success_rate"]
    q = data["eval/success/progress_rate"]
    error = data["eval/all/mpjpe_g"]
    assert all(math.isfinite(x) for x in (s, q, error))
    assert (
        len(data["failed_keys"]) == round(96 * (1 - s))
        and 0 <= s <= 1
        and 0 <= q <= 1.01
    )
    return dict(label=label, success=s, progress=q, error_mm=error)


def available():
    for i in range(180):
        if (state / "STOP").exists():
            raise RuntimeError("STOP")
        mem = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                ",".join(map(str, gpus)),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        if len(mem.split()) == len(gpus) and min(map(int, mem.split())) >= int(
            os.getenv("T1_FREE_MIB", "75000")
        ):
            return
        time.sleep(60)
    raise RuntimeError("Configured GPUs are not available")


def evaluate(job):
    label, ck, gpu = job
    dst = out / label
    if not (dst / "metrics_eval.json").exists():
        dst.mkdir(exist_ok=True, parents=True)
        local = dst / "check"
        local.mkdir(exist_ok=True)
        shutil.copyfile(ck.parent / "config.yaml", local / "config.yaml")
        step = 0
        if ck.name == "last.pt":
            step = get(ck.parent / "progress.json")["step"]
        else:
            import torch

            step = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)[
                "state"
            ].global_step
        ln = local / f"model_step_{step:06d}.pt"
        if not ln.exists():
            ln.symlink_to(ck.resolve())
        assert ln.resolve() == ck.resolve()
        with open("logs/" + label + ".log", "w") as log:
            args = [
                "bash",
                "scripts/eval.sh",
                str(gpu),
                label,
                str(ln.absolute()),
                str(D / "datasets/panel/t1"),
                str(D / "datasets/panel/smpl"),
                "96",
                "smpl",
            ]
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    return dict(read(label), ck=str(ck.absolute()))


def wait_initial(stage):
    # Wait on the exclusive train lock, not a loop of status requests.
    with open(state / "train.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
    p = ex / stage / "progress.json"
    if not p.exists() or get(p)["status"] != "complete":
        raise RuntimeError(f"{stage} did not complete; inspect stage log")


def resume(name, seconds, ck):
    available()
    assert shutil.disk_usage(D).free > 30 * 1024**3
    note(name, "training", seconds=seconds, parent=ck)
    with open("logs/" + name + ".log", "x") as f:
        subprocess.run(
            [
                "bash",
                "scripts/train4.sh",
                name,
                str(seconds),
                os.environ.get("T1_ENVS", "4096"),
                ck,
                "true",
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main(stages):
    prior = read("t1_v11_zero")
    for i, (name, seconds) in enumerate(stages):
        path = ex / name
        if i and not path.exists():
            resume(name, seconds, prior["ck"])
        elif i == 0:
            note(name, "training", seconds=seconds)
        wait_initial(name)
        assert len(list(path.glob("rank*.json"))) == len(gpus)
        note(name, "evaluation")
        available()
        with ThreadPoolExecutor(min(2, len(gpus))) as pool:
            metrics = list(
                pool.map(
                    evaluate,
                    [
                        (name + "_" + tag, path / (tag + ".pt"), gpus[j % len(gpus)])
                        for j, tag in enumerate(("half", "last"))
                    ],
                )
            )

        # Prefer complete trajectories. Early falls can bias positional errors downward.
        def improved(m):
            ds = m["success"] - prior["success"]
            dp = m["progress"] - prior["progress"]
            return (
                (ds >= 0.01 and dp >= -0.01)
                or (ds >= -1e-6 and dp >= 0.02)
                or (
                    prior["success"] >= 0.7
                    and ds >= 0
                    and dp >= -0.005
                    and m["error_mm"] < 0.97 * prior["error_mm"]
                )
            )

        good = [m for m in metrics if improved(m)]
        summary = dict(prior=prior, candidates=metrics)
        if not good:
            write(out / (name + ".json"), summary)
            note(name, "needs_review", reason="no validated improvement")
            return
        prior = max(good, key=lambda r: (r["success"], r["progress"], -r["error_mm"]))
        write(out / (name + ".json"), dict(summary, selected=prior))
        best = Path("checkpoints/best")
        for k, src in [
            ("last.pt", Path(prior["ck"])),
            ("config.yaml", path / "config.yaml"),
        ]:
            tmp = best / (k + ".tmp")
            if tmp.is_symlink():
                tmp.unlink()
            tmp.symlink_to(src.resolve())
            tmp.replace(best / k)
        write(best / "score.json", prior)
        note(name, "validated", selected=prior)
    note(name, "ready_for_independent_test", selected=prior)


if __name__ == "__main__":
    lock = open(state / "supervisor.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    initial = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    stages = [(initial, 7200), ("adapt4", 14400), ("full8", 28800), ("refine4", 14400)]
    try:
        main(stages)
    except Exception as err:
        traceback.print_exc()
        now = get(state / "pipeline.json") if (state / "pipeline.json").exists() else {}
        note(now.get("stage", initial), "failed", reason=str(err))
        raise
