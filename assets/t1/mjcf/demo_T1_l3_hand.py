#!/usr/bin/env python3
"""Looping upper-body demo; Dex3 fingers are structurally fixed like G1."""

from pathlib import Path
import math
import time

import mujoco
import mujoco.viewer


MODEL_PATH = Path(__file__).with_name("T1_l3_hand.xml")
model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("t1_stand").id)
mujoco.mj_forward(model, data)


def set_joint(name: str, value: float) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise KeyError(name)
    data.qpos[model.jnt_qposadr[joint_id]] = value


with mujoco.viewer.launch_passive(model, data) as viewer:
    # Frame the torso, both arms, wrists and hands.
    viewer.cam.lookat[:] = (0.10, 0.0, 0.91)
    viewer.cam.distance = 1.20
    viewer.cam.azimuth = 150
    viewer.cam.elevation = -10

    start = time.monotonic()
    while viewer.is_running():
        elapsed = time.monotonic() - start
        phase = 2.0 * math.pi * (elapsed / 8.0)

        # Symmetric arm sweep keeps both wrist/hand attachments visible.
        for side, mirror in (("left", 1.0), ("right", -1.0)):
            prefix = f"arm_{side}_"
            set_joint(prefix + "shoulder_pitch_joint", 0.25 + 0.18 * math.sin(phase))
            set_joint(prefix + "shoulder_roll_joint", mirror * (0.55 + 0.14 * math.sin(phase + 0.7)))
            set_joint(prefix + "shoulder_yaw_joint", mirror * 0.25 * math.sin(phase + 1.2))
            set_joint(prefix + "elbow_joint", 0.75 + 0.28 * math.sin(phase + 0.4))
            set_joint(prefix + "wrist_roll_joint", mirror * 0.75 * math.sin(phase * 1.5))
            set_joint(prefix + "wrist_pitch_joint", 0.55 * math.sin(phase * 1.2 + 0.5))
            set_joint(prefix + "wrist_yaw_joint", mirror * 0.70 * math.sin(phase * 1.7))

        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(1.0 / 60.0)
