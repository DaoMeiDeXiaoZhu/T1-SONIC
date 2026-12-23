from pathlib import Path
import json, xml.etree.ElementTree as ET, joblib, hashlib

A = Path("assets/t1")
rows = json.load(open(A / "motor_config_manifest.json"))["joints"]
j = {x["t1_joint"]: x["sonic_joint"] for x in rows}
b = {
    "base_link": "pelvis",
    **{
        x["child"]: (
            "torso_link"
            if x["sonic_joint"] == "waist_pitch_joint"
            else x["sonic_joint"].replace("_joint", "_link")
        )
        for x in rows
    },
}
assert len(j) == len(set(j.values())) == 29 and len(b) == len(set(b.values())) == 30
il = [
    j[x["joint"]] for x in json.load(open(A / "verification_isaaclab.json"))["joints"]
]
assert len(il) == 29
(A / "mapping.json").write_text(
    json.dumps(
        dict(joints=j, links=b, isaac_order=il, motion_order=list(j.values())), indent=2
    )
)
for src, dst in [
    ("urdf/T1_l3_hand.urdf", "urdf/sonic.urdf"),
    ("mjcf/T1_sonic_skeleton.xml", "mjcf/sonic.xml"),
]:
    tree = ET.parse(A / src)
    for e in tree.iter():
        if e.tag in ("body", "link", "joint") and "name" in e.attrib:
            old = e.get("name")
            e.set("name", {**b, **j}.get(old, old))
        for key in ["body", "joint", "link", "body1", "body2", "reference"]:
            if key in e.attrib:
                old = e.get(key)
                e.set(key, {**b, **j}.get(old, old))
    if dst.endswith(".urdf"):
        active = [e for e in tree.findall("joint") if e.get("type") != "fixed"]
        assert {e.get("name") for e in active} == set(j.values())
        for e in tree.findall(".//mesh"):
            assert (A / "urdf" / e.get("filename")).exists(), e.attrib
    else:
        assert [
            e.get("name")
            for e in tree.findall(".//body/joint")
            if e.get("type") != "free"
        ] == list(j.values())
    tree.write(A / dst, encoding="utf-8", xml_declaration=True)
samples = list(Path("datasets/official/sample_data/smpl_filtered").glob("*.pkl"))
assert len(samples) == 2, "Download the two official samples first"
out = Path("datasets/smoke")
out.mkdir(exist_ok=True)
for p in samples:
    r = joblib.load(
        Path("datasets/soma/motionlib")
        / ("210531_" + p.stem + "_keypoints.pkl")
    )
    assert r["joint_names"] == list(j)
    assert len(joblib.load(p)["original_pose_aa"]) == len(r["dof"])
    joblib.dump(
        {p.stem: {k: v for k, v in r.items() if k != "joint_names"}}, out / p.name
    )
print("Mapped T1, validated 29 DOFs and two paired reference files.")
