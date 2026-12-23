#!/usr/bin/env python3
"""Open the T1 Mini + Dex3 model in a persistent MuJoCo viewer."""

from pathlib import Path
import time

import mujoco
import mujoco.viewer


model_path = Path(__file__).with_name("T1_l3_hand.xml")
model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("t1_stand").id)
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
