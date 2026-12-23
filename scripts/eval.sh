#!/bin/bash
source "$(dirname "$0")/env.sh"
devices "$1"
label=$2
model=$3
bank=$4
smpl=$5
n=$6
use=$7
out="$ROOT/reports/$label"
mkdir -p "$out"
export T1_CACHE_GROUP="eval$1"
cd engine
exec "$PY" -m gear_sonic.eval_agent_trl +checkpoint="$model" +headless=True ++eval_callbacks=im_eval ++run_eval_loop=False ++num_envs="$n" "+manager_env/terminations=tracking/eval" ++manager_env.commands.motion.motion_lib_cfg.motion_file="$bank" ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file="$smpl" ++manager_env.commands.motion.motion_lib_cfg.multi_thread=false ++manager_env.commands.motion.debug_vis=false ++manager_env.commands.motion.randomize_wrist_poses=false ++manager_env.commands.motion.teleop_sample_prob_when_smpl=0.0 ++manager_env.commands.motion.cat_upper_body_poses=false ++manager_env.commands.motion.freeze_frame_aug=false ++use_encoder="$use" ++eval_output_dir="$out" hydra.run.dir="$out" ++use_wandb=false ++exp_base=sonic_v1_1
