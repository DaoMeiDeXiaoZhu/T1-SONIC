#!/usr/bin/env bash
# Single public entry point for the T1 pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/paths.sh
export T1_GPUS="${T1_GPUS:-0,1,2,3}" T1_ENVS="${T1_ENVS:-4096}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
workers=${T1_WORKERS:-8}
check_python() {
    [[ -x "$1" ]] || { echo "Missing interpreter $1. See docs/环境安装.md" >&2; exit 2; }
    "$1" -c 'import sys;sys.exit(0 if __debug__ and sys.version_info[:2]==(3,11) else "Use Python 3.11 without -O")'
}
data() { check_python "$DATA_PY"; "$DATA_PY" "$@"; }
preflight() {
    data scripts/retarget.py --all --check
    check_python "$TRAIN_PY"
    bash scripts/check_train.sh
    for exe in "$EXTRACT_PY" "$SOLVE_PY"; do
        [[ -x "$exe" ]] || { echo "Missing $exe. See docs/环境安装.md" >&2; exit 2; }
    done
    [[ ! -e experiments/pilot ]] || { echo 'A pilot run already exists. See docs/训练与复现.md before resuming.'; exit 2; }
    [[ ! -e state/STOP ]] || { echo 'state/STOP exists';exit 2; }
    ( source scripts/env.sh; devices "$T1_GPUS"
      "$PY" -c 'import gear_sonic,torch,os,importlib.util as u; from pathlib import Path; assert Path(gear_sonic.__file__).resolve().is_relative_to(Path("engine").resolve()); assert all(u.find_spec(m) for m in ["isaaclab","isaacsim","trl","transformers","accelerate","smpl_sim"]);assert torch.cuda.device_count()==int(os.environ["T1_NPROC"])'
    )
}
step() (
    echo "== T1 / $1 =="
    case "$1" in
      check) data -m unittest discover -s tests -v; data scripts/retarget.py --all --check ;;
      resources) data scripts/download.py weights sample smpl ;;
      retarget) if [[ -f state/prepare.done ]];then echo "Already paired. Refusing to overwrite references.";exit 2;fi; data scripts/retarget.py --all --devices "$T1_GPUS" --workers "$workers" ;;
      quality)
        if [[ -f state/prepare.done ]];then echo "Pairing already complete. Use scripts/quality.py for a read-only audit.";exit 2;fi
        options=()
        if [[ "${T1_SELECTION:-fresh}" == historical ]]; then options+=(--historical)
        elif [[ "${T1_SELECTION:-fresh}" != fresh ]];then echo 'Use fresh or historical'; exit 2;fi
        data scripts/quality.py --workers "$workers" --feet leg_left_foot_link leg_right_foot_link --publish "${options[@]}" ;;
      prepare)
        mkdir -p state reports
        data scripts/prepare.py
        data scripts/index.py ;;
      resume)
        [[ $# == 4 && "$2" =~ ^[a-z0-9_]+$ && "$3" =~ ^[1-9][0-9]*$ && -s "$4" ]] || { echo 'resume NEW_NAME SECONDS CHECKPOINT'; exit 2; }
        check_python "$TRAIN_PY"
        bash scripts/train4.sh "$2" "$3" "$T1_ENVS" "$4" true ;;
      smoke|baseline|train)
        check_python "$TRAIN_PY"
        source scripts/env.sh
        case "$1" in
          smoke) "$PY" scripts/asset.py
                 bash scripts/t1.sh smoke >logs/t1_smoke.log 2>&1
                 "$PY" scripts/audit.py ;;
          baseline) "$PY" scripts/panel.py; bash scripts/panel.sh ;;
          train) bash scripts/first.sh ;;
        esac ;;
      *) echo 'Usage: bash scripts/reproduce.sh all|check|resources|retarget|quality|prepare|smoke|baseline|train|resume'; exit 2 ;;
    esac
)
if [[ $# == 0 ]];then set -- help; fi
if [[ "${1:-help}" == all ]]; then
    preflight
    data -m unittest discover -s tests -v
    for stage in resources retarget quality prepare smoke baseline train;do step "$stage";done
else
    step "$@"
fi
