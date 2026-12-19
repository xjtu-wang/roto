"""Dataset-independent tests for the G1 input contract and orientation conventions."""
import json
import runpy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto.inputs import JOINTS, save_motion
from roto.inputs.config import STANDARD, load_config, validate
from roto.inputs.geometry import rotations
from roto.quality.replay import source_soles
from roto.quality.source import PARENTS, Motion, file_hash, read
from roto.retarget.problem import REPO_ROOT
from roto.scale import study, targets

CONFIG = REPO_ROOT/"configs"/"inputs"
MOTION = dict(STANDARD)
LOCAL = dict(STANDARD, rotation=dict(format="matrix", space="local"))


def get(path, cfg=None, **options):
    record = dict(id="sample", path=path.name, sha256=file_hash(path), scene="flat", dataset="motion", **options)
    if cfg is not None:
        if isinstance(cfg, dict):
            src = path.with_suffix(".json")
            src.write_text(json.dumps(cfg))
            cfg = src
        record.update(dataset="custom", config=str(cfg))
    return read(record, path.parent, study.robot(), realtime_fps=120)


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


@pytest.fixture()
def example(tmp_path):
    runpy.run_path(str(REPO_ROOT/"examples/create_motion.py"))["make"](tmp_path)
    return tmp_path


def equal(a, b, tol=5.e-12):
    for x, y in [(a.joints, b.joints), (a.frames, b.frames), (a.time, b.time), (a.source_frame, b.source_frame),
                 (a.source.targets, b.source.targets), (a.source.normal_targets, b.source.normal_targets),
                 (a.source.toe, b.source.toe), (a.source.heel, b.source.heel),
                 (source_soles(a, study.robot()), source_soles(b, study.robot()))]:
        np.testing.assert_allclose(x, y, atol=tol, rtol=0.)
    ga, gb = (targets.construct(m, study.robot())["r3"] for m in (a, b))
    np.testing.assert_allclose(ga.xyz, gb.xyz, atol=tol, rtol=0.)
    np.testing.assert_allclose(ga.rot, gb.rot, atol=tol, rtol=0.)


def test_packaged_examples_and_cropped_original_clock(example):
    a = get(example/"motion.npz")
    b = get(example/"capture.npz", CONFIG/"xyz-quaternion.toml")
    c = get(example/"local.npz", CONFIG/"local-fk.toml")
    d = get(example/"lift.bvh", CONFIG/"bvh.toml")
    equal(a, b)
    # BVH rows are read at the native float32 precision of the original BVH loader.
    equal(c, d, tol=2.e-7)
    # Local-angle FK follows an arc. World position interpolation follows its chord.
    np.testing.assert_allclose(a.joints[::4], c.joints[::4], atol=1.e-14)
    assert np.max(abs(a.joints-c.joints)) < .0003
    np.testing.assert_allclose(a.frames, c.frames, atol=1.e-13)
    assert c.meta["floor"]["n_stance_frames"] == 121
    cropped = get(example/"capture.npz", CONFIG/"xyz-quaternion.toml", start=6, count=9)
    np.testing.assert_allclose(cropped.source_frame, np.arange(24, 57)/4.)
    np.testing.assert_allclose(cropped.source_time, (np.arange(33)+24)/120.)
    cropped.save(example/"x.npz")
    equal(cropped, Motion.load(example/"x.npz"))
    assert cropped.meta["adapter"]["config_sha256"] == file_hash(CONFIG/"xyz-quaternion.toml")


def test_reflected_world_and_index_mapping(example):
    raw = unpack(example/"motion.npz")
    a = np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]])
    r = a.T @ raw["rotations"] @ a
    target = example/"remap.npz"
    np.savez(target, rotations=r[:, ::-1], positions=raw["positions"][:, ::-1] @ a * 100., fps=30)
    cfg = dict(MOTION, axes=["-Z", "X", "Y"], units="cm", joints=dict(zip(JOINTS, range(21, -1, -1))))
    equal(get(example/"motion.npz"), get(target, cfg))


def test_nonuniform_time_uses_original_fractional_frames(example):
    raw = unpack(example/"motion.npz")
    t = 11. + np.cumsum(np.resize([1./30, 1./24], 31))
    path = example/"irregular.npz"
    save_motion(path, raw["positions"], raw["rotations"], time=t)
    motion = get(path, start=1, count=8)
    np.testing.assert_allclose(motion.source_time, t[1]+motion.time)
    np.testing.assert_allclose(motion.source_frame, np.interp(motion.source_time, t, np.arange(31)), atol=1.e-12)
    assert motion.source_frame[-1] <= 8 and motion.source_frame[0] == 1
    assert not np.allclose(np.diff(motion.source_frame), np.diff(motion.source_frame)[0])
    motion.save(example/"x.npz")
    equal(motion, Motion.load(example/"x.npz"))
    data = unpack(example/"x.npz")
    data["source_time"][3] += .001
    np.savez(example/"damaged.npz", **data)
    with pytest.raises(ValueError, match="clock"):
        Motion.load(example/"damaged.npz")


def test_marker_and_rest_orientation_of_each_joint(example):
    x = unpack(example/"motion.npz")
    bind = Rotation.random(22, rng=2026).as_matrix()
    p = x["positions"].copy()
    r = x["rotations"] @ bind
    offsets = {"L_wrist": [.12, .03, 0.], "R_ankle": [-.012, .015, .008]}
    for name, offset in offsets.items():
        i = JOINTS.index(name)
        p[:, i] -= r[:, i] @ offset
    path = example/"custom.npz"
    np.savez(path, positions=p, rotations=r, joint_names=JOINTS, fps=30.)
    # Markers rotate with the link. Correcting at native samples recovers the same interpolated anchors.
    config = dict(MOTION, binding="rest", markers=offsets, skeleton=dict(bind_rotations=bind.tolist()))
    expected = get(example/"motion.npz")
    actual = get(path, config)
    equal(actual, expected)
    with pytest.raises(ValueError, match="bind_rotations"):
        get(path, dict(config, skeleton={}))


def test_local_tree_extra_twist_in_arbitrary_column_order(example):
    raw = unpack(example/"local.npz")
    # Insert a rotating link before the left elbow. Its orientation must reach the wrist.
    xyz = raw["offsets"].copy()
    parents = list(PARENTS)+[16]
    parents[18] = 22
    r = Rotation.from_rotvec(raw["local_rotvec"].reshape(-1, 3)).as_matrix().reshape(31, 22, 3, 3)
    pre = np.tile(np.eye(3), (23, 1, 1))
    pre[22] = Rotation.from_euler("y", .5).as_matrix()
    twist = Rotation.from_euler("y", np.linspace(0., .35, 31)[:, None]).as_matrix()
    r[:, 18] = twist.swapaxes(-1, -2) @ r[:, 18]
    paths = example/"extra.npz", example/"rig.npz"
    # The elbow starts at the intermediate frame's origin.
    offsets = np.vstack([xyz, xyz[18]])
    offsets[18] = 0.
    rot = np.concatenate([r, (pre[22].T @ twist)[:, None]], axis=1)
    np.savez(paths[0], rotations=rot, translation=raw["root_xyz"], fps=30.)
    np.savez(paths[1], offsets=offsets, parents=parents, pre_rotations=pre, joint_names=(*JOINTS, "twist"))
    config = dict(LOCAL, skeleton=dict(file=paths[1].name))
    motion = get(paths[0], config)
    expected = get(example/"local.npz", CONFIG/"local-fk.toml")
    np.testing.assert_allclose(motion.joints[::4], expected.joints[::4], atol=1.e-13)
    np.testing.assert_allclose(motion.frames[::4], expected.frames[::4], atol=1.e-13)
    assert motion.meta["adapter"]["skeleton_sha256"] == file_hash(paths[1])
    assert motion.meta["adapter"]["resolved_skeleton_sha256"] != expected.meta["adapter"]["resolved_skeleton_sha256"]


@pytest.mark.parametrize("fmt,order", [("euler", "zyx"), ("euler", "XYZ"), ("quat_xyzw", None),
                                       ("quat_wxyz", None), ("rotvec", None), ("matrix", None)])
def test_rotation_encodings(fmt, order):
    v = Rotation.random(44, rng=100)
    spec = dict(format=fmt, space="local")
    if fmt == "matrix":
        a = v.as_matrix()
    elif fmt.startswith("quat"):
        a = v.as_quat(scalar_first=fmt == "quat_wxyz")
        a[1::2] *= -1.
    elif fmt == "euler":
        a = v.as_euler(order, degrees=True)
        spec.update(order=order, degrees=True)
    else:
        a = v.as_rotvec(degrees=True)
        spec["degrees"] = True
    validate(dict(MOTION, rotation=spec))
    result = rotations(a.reshape(2, 22, *a.shape[1:]), spec)
    np.testing.assert_allclose(result.reshape(44, 3, 3), v.as_matrix(), atol=3.e-14)


@pytest.mark.parametrize("update,match", [
    (dict(version=2), "version"), (dict(version=True), "version"), (dict(untis="mm"), "untis"),
    (dict(format="fbx"), "format"), (dict(axes=["X", "Y", "-Y"]), "axes"), (dict(units="ft"), "units"),
    (dict(binding="auto"), "binding"), (dict(skeleton={"unknown": []}), "skeleton"),
    (dict(fields=dict(fps="a", time="a")), "two declared"), (dict(joints={"hip": 1}), "unknown joints"),
    (dict(rotation={"format": "rotvec", "space": "local"}), "degrees"),
    (dict(rotation={"format": "euler", "space": "local", "order": "ZZY", "degrees": True}), "order"),
    (dict(rotation={"format": "matrix", "space": "parent"}), "space"),
])
def test_reject_ambiguous_config(update, match):
    with pytest.raises(ValueError, match=match):
        validate(dict(MOTION, **update))


def test_strict_json_and_model_mapping(tmp_path):
    f = tmp_path/"bad.json"
    f.write_text('{"version": 1, "version": 1}')
    with pytest.raises(ValueError, match="duplicate"):
        load_config(f)


@pytest.mark.parametrize("problem,match", [
    ("positions", "missing positions"), ("rotations", "missing rotations"), ("sign", "orthonormal"),
    ("missing", "L_wrist"), ("nans", "finite"), ("clock", "strictly increasing"), ("bad_units", "implausible"),
    ("names", "exactly one"), ("clock_conflict", "disagree"), ("axis", "orthonormal"),
    ("object", "Object arrays"), ("zero_quat", "quaternions"), ("length", "degenerate"),
])
def test_reject_broken_capture(example, problem, match):
    d = unpack(example/"motion.npz")
    cfg = None
    if problem in ("positions", "rotations"):
        del d[problem]
    elif problem == "sign":
        d["rotations"][:, :, 0] *= -1
    elif problem == "missing":
        d["joint_names"][20] = "?"
    elif problem == "names":
        d["joint_names"][20] = "R_wrist"
    elif problem == "nans":
        d["positions"][2, 2] = np.nan
    elif problem == "clock":
        d["time"] = np.arange(31)[::-1]
    elif problem == "clock_conflict":
        d["time"] = np.arange(31)/60
    elif problem == "bad_units":
        cfg = dict(MOTION, units="mm")
    elif problem == "axis":
        d["rotations"][0, 1, 1] = 1.
    elif problem == "object":
        d["positions"] = np.array([None], dtype=object)
    elif problem == "zero_quat":
        d["rotations"] = np.zeros((31, 22, 4))
        cfg = dict(MOTION, rotation=dict(space="world", format="quat_xyzw"))
    else:
        d["positions"][:, 18] = d["positions"][:, 16]
    np.savez(example/"damaged.npz", **d)
    with pytest.raises(ValueError, match=match):
        get(example/"damaged.npz", cfg)


@pytest.mark.parametrize("case", ["cycle", "no_parent", "left_right", "multi_root", "negative"])
def test_bad_parent_tree(example, case):
    d = unpack(example/"local.npz")
    if case == "no_parent":
        del d["parents"]
    else:
        d["parents"][18] = dict(cycle=20, left_right=17, multi_root=-1, negative=-2)[case]
    np.savez(example/"bad.npz", **d)
    with pytest.raises(ValueError, match="parent|cycle"):
        get(example/"bad.npz", CONFIG/"local-fk.toml")


def test_warn_on_positions_with_mislabeled_rotations(example):
    x = unpack(example/"motion.npz")
    x["rotations"][:] = np.eye(3)
    path = example/"untracked.npz"
    np.savez(path, **x)
    checks = get(path).meta["adapter"]["checks"]
    assert checks["direction_drift_p95_deg"]["L_elbow"] > 15.
    assert any("local/world" in warning for warning in checks["warnings"])


def test_timestamp_units_fail_before_resampling(example):
    x = unpack(example/"motion.npz")
    x["time"] = np.arange(len(x["rotations"]))*1000./120
    x.pop("fps")
    path = example/"milliseconds.npz"
    np.savez(path, **x)
    with pytest.raises(ValueError, match="time_unit"):
        get(path)
    assert len(get(path, dict(MOTION, time_unit="ms")).time) == len(x["time"])


def test_fk_landmarks_do_not_move_children(example):
    source = example/"local.npz"
    cfg, _ = load_config(CONFIG/"local-fk.toml")
    a = get(source, cfg)
    b = get(source, dict(cfg, markers={"L_elbow": [.01, 0., 0.], "R_wrist": [.005, 0., 0.]}))
    np.testing.assert_allclose(a.joints[:, 20], b.joints[:, 20], atol=1.e-14)
    np.testing.assert_allclose(b.joints[:, 18] - a.joints[:, 18], .01*b.frames[:, 18, :, 0]*a.meta["scale"],
                               atol=1.e-14)


def test_explicit_root_selects_fk_even_with_other_positions(example):
    raw = unpack(example/"local.npz")
    source = example/"mixed.npz"
    np.savez(source, **raw, positions=np.zeros((31, 22, 3)))
    cfg = CONFIG/"local-fk.toml"
    equal(get(source, cfg), get(example/"local.npz", cfg))
