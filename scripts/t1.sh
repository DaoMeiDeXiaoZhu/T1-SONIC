#!/bin/bash
source "$(dirname "$0")/env.sh"
stage=$1
case $stage in
 smoke) cpus=1;devices "${T1_IDS[0]}";envs=32;steps=2;dest=smoke;freq=2;;
 *) exit 2;;
esac
dst="$ROOT/experiments/t1_$stage"
sample="$ROOT/datasets/$dest"
smpl="$ROOT/datasets/official/sample_data/smpl_filtered"
cd engine
exec "$PY" -m gear_sonic.train_agent_trl +exp=manager/universal_token/all_modes/sonic_v1_1 +checkpoint="$ROOT/checkpoints/official/sonic_v1_1/last.pt" num_envs=$envs headless=True use_wandb=False ++algo.config.num_learning_iterations=$steps experiment_dir="$dst" hydra.run.dir="$dst" ++manager_env.commands.motion.motion_lib_cfg.motion_file="$sample" ++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file="$smpl" ++manager_env.commands.motion.motion_lib_cfg.multi_thread=false ++manager_env.commands.motion.debug_vis=false manager_env._target_=training.t1.T1EnvCfg manager_env.commands.motion.motion_lib_cfg.asset.assetRoot="$ROOT/assets/t1/mjcf/" manager_env.commands.motion.motion_lib_cfg.asset.assetFileName=sonic.xml ++callbacks.model_save.save_last_frequency=$freq
