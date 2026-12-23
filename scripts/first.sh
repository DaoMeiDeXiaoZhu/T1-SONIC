#!/bin/bash
source "$(dirname "$0")/env.sh"
test ! -e experiments/pilot || { echo 'A pilot run already exists. Use a new stage name to resume.'; exit 1; }
test -s reports/t1_v11_zero/metrics_eval.json
bash scripts/train4.sh pilot 7200 "$T1_ENVS" "$ROOT/checkpoints/official/sonic_v1_1/last.pt" false >logs/pilot.log 2>&1
exec "$PY" -u scripts/pipeline.py pilot
