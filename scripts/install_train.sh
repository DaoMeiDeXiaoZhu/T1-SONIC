#!/usr/bin/env bash
# Run inside a separate Python 3.11 environment after installing Torch and Isaac Sim.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VIRTUAL_ENV:?Activate the training venv first}"
python - <<'PY'
import sys,importlib.metadata as m
assert sys.version_info[:2]==(3,11) and sys.prefix!=sys.base_prefix
assert m.version("isaacsim")=="5.1.0.0" and m.version("torch").startswith("2.7.0")
PY
rev=46dff135f44683f031edf346e544fcfd8456b2bb
dst=.deps/isaaclab-t1-2.2.0
mkdir -p "$dst"
archive=".deps/IsaacLab-$rev.tar.gz"
if [[ ! -f "$archive" ]]; then
    curl --retry 3 -fLsS "https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/$rev" -o "$archive.part"
    printf '%s  %s\n' 97fecf0a02fc042e72f78bb41d12e7bdc12bc30bcd45b52acc77642cf07e1acf "$archive.part" | sha256sum -c -
    mv "$archive.part" "$archive"
fi
printf '%s  %s\n' 97fecf0a02fc042e72f78bb41d12e7bdc12bc30bcd45b52acc77642cf07e1acf "$archive" | sha256sum -c -
tar xzf "$archive" --strip-components=1 -C "$dst"
python - "$dst" <<'PY'
from pathlib import Path
import sys
for pkg in ("isaaclab","isaaclab_rl"):
    p=Path(sys.argv[1])/"source"/pkg/"setup.py"
    s=p.read_text()
    assert s.count("pillow==11.2.1")==1,p
    p.write_text(s.replace("pillow==11.2.1","pillow==11.3.0"))
PY
python -m pip install 'wheel==0.45.1' 'setuptools==80.9.0'
python -m pip install --no-build-isolation 'flatdict==4.0.1'
args=()
for pkg in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic;do
    args+=(-e "$dst/source/$pkg")
done
# Constrain only strict dependencies of the installed simulator. Avoid pulling
# incompatible newer packages and resolving the simulator a second time.
python - <<'PIN' >.deps/isaacsim.constraints
from importlib.metadata import distributions
from packaging.requirements import Requirement

pins = set()
for dist in distributions():
    if dist.name.startswith("isaacsim"):
        for spec in dist.requires or ():
            req = Requirement(spec)
            if (not req.name.startswith("isaacsim") and str(req.specifier).startswith("==")
                    and (not req.marker or req.marker.evaluate())):
                pins.add(f"{req.name}{req.specifier}")
assert "numpy==1.26.0" in pins and "Pillow==11.3.0" in pins
print("\n".join(sorted(pins)))
PIN
python -m pip install --no-build-isolation -c .deps/isaacsim.constraints -r requirements/train.txt "${args[@]}"
python -m pip install --no-deps -r requirements/body-models.txt
python -m pip install --no-deps -e engine/gear_sonic
TRAIN_PY="$VIRTUAL_ENV/bin/python" bash scripts/check_train.sh
