#!/bin/bash
source "$(dirname "$0")/env.sh"
dir="$ROOT/checkpoints/baseline/t1_v11"
mkdir -p "$dir"
cp "$ROOT/experiments/t1_smoke/config.yaml" "$dir/config.yaml"
ln -sfn ../../official/sonic_v1_1/last.pt "$dir/model_step_100000.pt"
bash scripts/eval.sh "${T1_IDS[0]}" t1_v11_zero "$dir/model_step_100000.pt" "$ROOT/datasets/panel/t1" "$ROOT/datasets/panel/smpl" 96 smpl > logs/t1_v11_zero.log 2>&1
test -s reports/t1_v11_zero/metrics_eval.json
