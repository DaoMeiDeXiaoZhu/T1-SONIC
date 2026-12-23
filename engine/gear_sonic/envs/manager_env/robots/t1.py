# Robot configuration adapted from the BeyondMimic project.
# See: https://github.com/HybridRobotics/whole_body_tracking

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils

# Modified for fixed-hand T1. Read geometry and all motor parameters locally.
import json
from pathlib import Path
from .order import T1_MUJOCO_TO_ISAACLAB_DOF, T1_ISAACLAB_TO_MUJOCO_MAPPING

A = Path(__file__).resolve().parents[5] / "assets/t1"
rows = json.loads((A / "motor_config_manifest.json").read_text())["joints"]
joints = {v["sonic_joint"]: v for v in rows}
assert [list(joints)[i] for i in T1_MUJOCO_TO_ISAACLAB_DOF] == json.loads(
    (A / "mapping.json").read_text()
)["isaac_order"]
ACTION_SCALE = {n: v["action_scale"] for n, v in joints.items()}
T1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=str(A / "urdf/sonic.urdf"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0, damping=0
            )
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.85),
        joint_pos={n: v["default_pos"] for n, v in joints.items()},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        n: ImplicitActuatorCfg(
            joint_names_expr=[n],
            effort_limit_sim=v["effort_limit_sim"],
            velocity_limit_sim=v["velocity_limit_sim"],
            stiffness=v["stiffness"],
            damping=v["damping"],
            armature=v["armature"],
        )
        for n, v in joints.items()
    },
)
