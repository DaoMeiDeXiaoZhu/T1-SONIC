#!/bin/bash
source "$(dirname "$0")/env.sh"
devices "$T1_GPUS"
test -s datasets/soma/quality.done && test -s datasets/paired/train/metadata.pkl && test -s state/index.done && test -s state/prepare.done && test -s reports/audit.json || exit 2
test ! -f state/STOP
exec 8>state/train.lock
flock -n 8 || exit 3
stage=$1
[[ "$stage" =~ ^[a-z0-9_]+$ ]]
export STAGE_OUT="$ROOT/experiments/$stage" BUDGET_SECONDS=$2
envs=$3
ck=$(realpath "$4")
resume=$5
test -s "$ck";test ! -e "$STAGE_OUT"
mkdir "$STAGE_OUT"
if [ "$resume" = true ];then
 ln -s "$(realpath "$ck")" "$STAGE_OUT/parent.pt"
 ck="$STAGE_OUT/parent.pt"
fi
cd engine
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$T1_NPROC" --module gear_sonic.train_agent_trl \
 +exp=manager/universal_token/all_modes/sonic_v1_1 +checkpoint="$ck" ++resume="$resume" num_envs="$envs" headless=True use_wandb=False num_gpus="$T1_NPROC" multi_gpu=True \
 experiment_dir="$STAGE_OUT" hydra.run.dir="$STAGE_OUT" \
 ++manager_env.commands.motion.motion_lib_cfg.motion_file="$ROOT/datasets/paired/train" \
 ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file="$ROOT/datasets/smpl_filtered" \
 ++manager_env.commands.motion.motion_lib_cfg.multi_thread=false ++manager_env.commands.motion.debug_vis=false \
 manager_env._target_=training.t1.T1EnvCfg manager_env.commands.motion.motion_lib_cfg.asset.assetRoot="$ROOT/assets/t1/mjcf/" \
 manager_env.commands.motion.motion_lib_cfg.asset.assetFileName=sonic.xml \
 ++callbacks.model_save.save_last_frequency=100 ++callbacks.model_save.save_frequency=10000 \
 +callbacks.stage._target_=training.stage.Stage
