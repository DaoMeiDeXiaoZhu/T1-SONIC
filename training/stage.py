"""Measurement and stage boundary only. No changes to rewards, gradients or observations."""

import torch, time, os, json, math, shutil
import torch.distributed as dist
from pathlib import Path
from transformers import TrainerCallback
from gear_sonic.trl.callbacks.model_save_callback import ModelSaveCallback

ROOT = Path(__file__).resolve().parents[1]


def atomic(dst, x):
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    tmp.replace(dst)


class Stage(TrainerCallback):
    def __init__(self):
        self.out = Path(os.environ["STAGE_OUT"])
        self.limit = int(os.environ["BUDGET_SECONDS"])
        self.start = None
        self.mark = 1

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        data = {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))}
        bad = [
            k
            for k, v in data.items()
            if not math.isfinite(v) and k.startswith(("loss/", "policy/"))
        ]
        if bad:
            raise FloatingPointError(bad)
        if state.is_world_process_zero:
            with (self.out / "scalars.jsonl").open("a") as f:
                print(
                    json.dumps(dict(data, step=state.global_step, utc=time.time())),
                    file=f,
                )

    def on_step_end(self, args, state, control, **kw):
        env = kw["env"]
        ac = kw["accelerator"]
        if self.start is None:
            self.start = time.time()
            robot = env.env.scene["robot"]
            rows = json.load(open(ROOT / "assets/t1/motor_config_manifest.json"))[
                "joints"
            ]
            mapping = json.load(open(ROOT / "assets/t1/mapping.json"))
            assert list(robot.joint_names) == mapping["isaac_order"], robot.joint_names
            limits = robot.root_physx_view.get_dof_limits()[0].cpu()
            expected = {
                r["sonic_joint"]: [r["limit_lower"], r["limit_upper"]] for r in rows
            }
            torch.testing.assert_close(
                limits,
                limits.new_tensor([expected[k] for k in robot.joint_names]),
                rtol=0,
                atol=2e-5,
            )
            assert ac.num_processes == int(os.environ["T1_NPROC"])
            atomic(
                self.out / f"rank{ac.process_index}.json",
                dict(
                    rank=ac.process_index,
                    envs=env.num_envs,
                    device=str(ac.device),
                    visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                    joint_names=list(robot.joint_names),
                    body_names=list(robot.body_names),
                    pid=os.getpid(),
                    start=self.start,
                ),
            )
            print("VERIFIED live T1", ac.process_index, env.num_envs, flush=True)
        elapsed = time.time() - self.start
        cmd = 0
        if ac.is_main_process:
            stop = (ROOT / "state/STOP").exists() or shutil.disk_usage(
                ROOT
            ).free < 22 * 1024**3
            cmd = (
                3
                if stop
                else 2
                if elapsed >= self.limit
                else 1
                if elapsed >= self.mark * self.limit / 2 and self.mark == 1
                else 0
            )
            atomic(
                self.out / "progress.json",
                dict(
                    stage=self.out.name,
                    started=self.start,
                    deadline=self.start + self.limit,
                    step=state.global_step,
                    percent=min(100.0, 100.0 * elapsed / self.limit),
                    updated=time.time(),
                    status="running",
                ),
            )
        flag = torch.tensor(cmd, device=ac.device, dtype=torch.int32)
        if dist.is_initialized():
            dist.broadcast(flag, 0)
        cmd = flag.item()
        if cmd:
            ac.wait_for_everyone()
            if ac.is_main_process:
                fn = self.out / ("half.pt" if cmd == 1 else "last.pt")
                ModelSaveCallback.save_checkpoint(
                    kw["model"],
                    kw.get("optimizer"),
                    kw.get("lr_scheduler"),
                    state,
                    env.get_env_state_dict(),
                    args,
                    str(fn),
                )
                assert fn.is_file() and fn.stat().st_size > 300000000
                if cmd >= 2:
                    info = json.loads((self.out / "progress.json").read_text())
                    info["status"] = "paused" if cmd == 3 else "complete"
                    atomic(self.out / "progress.json", info)
            ac.wait_for_everyone()
            self.mark += 1
            if cmd >= 2:
                control.should_training_stop = True
        return control
