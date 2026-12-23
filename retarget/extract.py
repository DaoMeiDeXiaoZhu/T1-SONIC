"""SOMA Uniform BVH -> T1 solver keypoints, from the original 1217 run."""

import contextlib, hashlib, io, sys, os
from pathlib import Path
import numpy as np
import torch

S = Path(__file__).resolve().parent / "vendor/protomotions_src"
sys.path[:0] = [str(S / "data/scripts"), str(S)]
torch.set_num_threads(1)
import convert_soma23_bvh_to_proto as c
from keypoint_utils import extract_keypoints_from_motion, get_keypoint_indices
from protomotions.utils.retargeting_fps import fps_from_motion_dt

kin = c.extract_kinematic_info(
    str(S / "protomotions/data/assets/mjcf/soma23_humanoid.xml")
)
off = torch.load(S / c.TPOSE_OFFSETS_PATH, weights_only=False)
concept, _, idx = get_keypoint_indices(kin, "soma")


def make(path, num, size, h):
    raw = path.read_bytes()
    assert len(raw) == size and hashlib.sha256(raw).hexdigest() == h
    sk = c.SkeletonBvh()
    sk.load_from_bvh(str(path), exclude_bones={"Root"})
    t, rot = c.load_bvh_animation(str(path), sk)
    assert len(t) == num and rot.shape[1] == 77, (len(t), num)
    t *= 0.01
    m, _ = c.change_tpose(torch.tensor(rot), off, sk.get_parent_indices())
    motion = c.create_motion_from_soma23_data(
        local_rot_mats=m[::4, c.SOMASKEL77_TO_MJCF_INDICES, :, :].float(),
        root_pos=torch.tensor(t)[::4].float(),
        kinematic_info=kin,
        fps=30,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    msg = io.StringIO()
    with contextlib.redirect_stdout(msg):
        passed = c.passes_exclude_motion_filter(
            motion,
            min_height_threshold=-0.05,
            max_velocity_threshold=15.0,
            max_dof_vel_threshold=40.0,
            duration_height_filter=0.1,
            duration_height_seconds=0.6,
        )
    data = extract_keypoints_from_motion(
        all_body_positions=motion.rigid_body_pos,
        all_body_rotations_quat=motion.rigid_body_rot,
        keypoint_indices_in_mjcf=idx,
        conceptual_keypoint_names=concept,
        device=torch.device("cpu"),
        skeleton_format="soma",
        flat_feet=True,
        aux_points=True,
        contacts=motion.rigid_body_contacts,
        kinematic_info=kin,
    )
    a = {
        x: np.asarray(data[x])
        for x in [
            "positions",
            "orientations",
            "left_foot_contacts",
            "right_foot_contacts",
        ]
    }
    a["fps"] = fps_from_motion_dt(np.float32(1 / 30))
    assert a["positions"].shape == ((num + 3) // 4, 18, 3) and all(
        np.isfinite(y).all() for y in a.values()
    )
    return a, passed, msg.getvalue().strip()
