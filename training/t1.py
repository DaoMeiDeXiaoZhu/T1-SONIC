"""Keep the SONIC interface, use T1 geometry, DOFs, neutral pose and actuator data."""

from pathlib import Path
import os
from gear_sonic.envs.manager_env.modular_tracking_env_cfg import ModularTrackingEnvCfg

A = Path(__file__).resolve().parents[1] / "assets/t1"


class T1EnvCfg(ModularTrackingEnvCfg):
    def __init__(self, **kw):
        super().__init__(**kw)
        robot = self.scene.robot
        robot.spawn.asset_path = str(A / "urdf/sonic.urdf")
        cache = (
            A
            / "usd"
            / os.getenv("T1_CACHE_GROUP", "train")
            / ("rank" + os.environ.get("LOCAL_RANK", "0"))
        )
        cache.mkdir(parents=True, exist_ok=True)
        robot.spawn.usd_dir = str(cache)
        robot.spawn.merge_fixed_joints = True
        print("T1_ASSET", robot.spawn.asset_path, flush=True)
