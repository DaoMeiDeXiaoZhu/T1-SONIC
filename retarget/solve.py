"""T1_l3_hand with toe markers. Same 15 targets, 3 auxiliary points and weights as production."""

import sys, json, importlib.util, os
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, pyroki as pk, yourdfpy

P = Path(__file__).resolve().parent
src = P / "vendor/protomotions_src"
tag = "t1mini"
sparse = os.environ.get("T1_EDGES") == "1"
path = src / "pyroki" / f"batch_retarget_to_{tag}_from_keypoints.py"
spec = importlib.util.spec_from_file_location("batch_" + tag, path)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
from sparse_edges import apply

exec(
    compile(
        (apply(path.read_text()) if sparse else path.read_text()).replace(
            "termination=jaxls.TerminationConfig(max_iterations=800),",
            "termination=jaxls.TerminationConfig(max_iterations=800), verbose=False,",
        ),
        str(path),
        "exec",
    ),
    m.__dict__,
)
ur = P / "t1_with_toe_markers_0.urdf"
u = yourdfpy.URDF.load(ur, load_meshes=False)
r = pk.Robot.from_urdf(u)
if tag == "t1mini":
    rows = {
        v["t1_joint"]: v
        for v in json.loads(
            (P.parent / "assets/t1/motor_config_manifest.json").read_text()
        )["joints"]
    }
    names = r.joints.actuated_names
    assert set(names) == rows.keys()
    r = pk.Robot.from_urdf(u, default_joint_cfg=[rows[n]["default_pos"] for n in names])
    np.testing.assert_allclose(
        r.joints.lower_limits, [rows[n]["limit_lower"] for n in names], atol=1e-6
    )
    np.testing.assert_allclose(
        r.joints.upper_limits, [rows[n]["limit_upper"] for n in names], atol=1e-6
    )
setattr(m, tag.upper() + "_LINK_NAMES", list(r.links.names))
human, ids = m.get_humanoid_retarget_indices()
m.human_retarget_names = human
setattr(m, tag + "_joint_retarget_indices", ids)
mask = jnp.zeros((15, 15))
for a, b, w in m.direct_pairs:
    i, j = human.index(a), human.index(b)
    mask = mask.at[i, j].set(w).at[j, i].set(w)
pairs = list(zip(*np.nonzero(np.array(mask))))
assert len(pairs) == 20 and all(i != j and (j, i) in pairs for i, j in pairs)
m.edges = tuple(
    jnp.asarray(p) for p in (*zip(*pairs), [pairs.index((j, i)) for i, j in pairs])
)
weights = m.RetargetingWeights(
    local_alignment=1.0,
    global_alignment=4.0,
    root_smoothness=1.0,
    joint_smoothness=4.0,
    self_collision=0.0,
    joint_rest_penalty=1.0,
    joint_vel_limit=50.0,
    foot_contact=30.0,
    foot_tilt=1.0,
)
assert jax.devices()[0].platform == os.environ["T1_PLATFORM"], jax.devices()


def solve(f, out):
    size = len(np.load(f, allow_pickle=True).item()["positions"])
    buf = max(256, 2 ** (size - 1).bit_length())
    pos, ori, lc, rc, n, fps = m.load_motion_data(str(f), "soma", 1, buf, 30.0)
    assert n == len(np.load(f, allow_pickle=True).item()["positions"])
    rt, q = m.solve_retargeting(
        r, None, pos, ori, lc, rc, ids, mask, weights, 1, fps, "soma"
    )
    qp = np.array(q[:n])
    pose = np.array(rt.wxyz_xyz[:n])
    assert np.isfinite(qp).all() and np.isfinite(pose).all()
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp, q=qp, pose=pose, names=np.array(r.joints.actuated_names), fps=fps
    )
    tmp.replace(out)
