# Shell environment for training, evaluation and smoke tests only.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$BASH_SOURCE")/.." && pwd)
PY=$(command -v "${TRAIN_PY:-python3}")
export ROOT PY
export PYTHONPATH="$ROOT/engine:$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export T1_GPUS="${T1_GPUS:-0,1,2,3}"
[[ "$T1_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Use numeric GPU IDs, e.g. T1_GPUS=0,1,2,3'; exit 2; }
IFS=, read -ra T1_IDS <<< "$T1_GPUS"
export T1_NPROC="${#T1_IDS[@]}"
export T1_ENVS="${T1_ENVS:-4096}"
cd "$ROOT"
mkdir -p logs state reports experiments checkpoints/best
devices() {
 local ids=$1 visible
 [[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || return 1
 visible=$(nvidia-smi -i "$ids" --query-gpu=uuid --format=csv,noheader)
 [[ -n "$visible" ]] && [[ "$(sort -u <<< "$visible"|wc -l)" -eq "$(tr ',' '\n' <<< "$ids"|wc -l)" ]] || return 1
 export CUDA_VISIBLE_DEVICES=$(paste -sd, <<< "$visible")
 export NVIDIA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
}
