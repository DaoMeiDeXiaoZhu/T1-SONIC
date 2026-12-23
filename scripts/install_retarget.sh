#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-cuda12}
[[ $mode == cuda12 || $mode == cpu ]] || { echo 'Usage: bash scripts/install_retarget.sh [cuda12|cpu]';exit 2; }
python3.11 -m venv .venv-extract
python3.10 -m venv .venv-solve
E=.venv-extract/bin/python
S=.venv-solve/bin/python
"$E" -m pip install --upgrade pip
"$S" -m pip install --upgrade pip
"$E" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
"$E" -m pip install -r requirements/extract.txt
"$S" -m pip install -r requirements/solver.txt
if [[ $mode == cuda12 ]]; then "$S" -m pip install 'jax[cuda12]==0.6.2';fi
"$S" -m pip install --no-deps -r requirements/solver-git.txt
"$E" -m pip check
"$S" -m pip check
PYTHONPATH=retarget "$E" -c 'import extract; print("BVH reader ready")'
"$S" -c 'import jax,pyroki,jaxls;print(jax.devices())'
