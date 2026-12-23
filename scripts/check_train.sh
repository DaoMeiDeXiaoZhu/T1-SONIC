#!/usr/bin/env bash
# Exercise imports that pip check cannot cover. Does not launch Isaac Sim or use GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/paths.sh
export PYTHONPATH="$PWD/engine:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
"$TRAIN_PY" -m pip check
"$TRAIN_PY" - <<'PY'
from pathlib import Path
from importlib.util import find_spec
import torch, gear_sonic
from trl import ModelConfig, PPOConfig, ScriptArguments
from transformers import HfArgumentParser
from accelerate import Accelerator
from gear_sonic.trl.utils.order_converter import T1Converter
from gear_sonic.trl.trainer import ppo_trainer
from gear_sonic.utils.motion_lib import motion_lib_base, torch_humanoid_batch
from gear_sonic.trl.modules import actor_critic_modules, universal_token_modules
from training.stage import Stage

assert Path(gear_sonic.__file__).resolve().is_relative_to(Path('engine').resolve())
for module in ['isaaclab','isaacsim','smpl_sim']:
    assert find_spec(module), module
assert len(T1Converter().isaaclab_to_mujoco_dof) == 29
print("T1 imports and joint order OK",torch.__version__,gear_sonic.__file__)
PY
sha256sum --quiet -c configs/repro/engine.sha256
cd engine
"$TRAIN_PY" -m gear_sonic.train_agent_trl --cfg job \
  +exp=manager/universal_token/all_modes/sonic_v1_1 \
  manager_env._target_=training.t1.T1EnvCfg +callbacks.stage._target_=training.stage.Stage \
  | "$TRAIN_PY" -c 'import sys,yaml; cfg=yaml.safe_load(sys.stdin); assert cfg["manager_env"]["_target_"]=="training.t1.T1EnvCfg" and cfg["manager_env"]["config"]["robot"]["type"]=="t1"; print("T1 Hydra training config OK")'
