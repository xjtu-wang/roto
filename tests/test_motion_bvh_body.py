"""Numerical parity with legacy readers, independent skeleton layouts and body model fingerprints."""
import json
import runpy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto.inputs.commands import layout
from roto.inputs.config import load_config
from roto.quality.source import AXES, JOINTS, LAFAN, PARENTS, _lafan_axes, file_hash, read
from roto.retarget.problem import REPO_ROOT
from roto.scale import study, targets

CONFIG = REPO_ROOT/"configs"/"inputs"


def motion(path, cfg, **options):
    row = dict(id="take", path=path.name, sha256=file_hash(path), scene="flat", **options)
    if isinstance(cfg, dict):
        config = path.with_suffix(".json")
        config.write_text(json.dumps(cfg))
        row.update(config=config.name, dataset="custom")
    else:
        row.update(dataset=cfg)
    return read(row, path.parent, study.robot(), realtime_fps=120, smplx=path.parent)


def equivalent(m1, m2, atol=1.e-13):
    for k in ("frames", "joints", "source_frame", "time"):
        np.testing.assert_allclose(getattr(m1, k), getattr(m2, k), atol=atol, rtol=0)
    for k in ("targets", "normal_targets", "toe", "heel"):
        np.testing.assert_allclose(getattr(m1.source, k), getattr(m2.source, k), atol=atol, rtol=0)
    a, b = [targets.construct(m, study.robot())["r3"] for m in (m1, m2)]
    np.testing.assert_allclose(a.xyz, b.xyz, atol=atol, rtol=0)
    np.testing.assert_allclose(a.rot, b.rot, atol=5*atol, rtol=0)


@pytest.fixture
def offsets(tmp_path):
    runpy.run_path(str(REPO_ROOT/"examples/create_motion.py"))["make"](tmp_path)
    with np.load(tmp_path/"local.npz") as z:
        return z["offsets"]


def bvh(path, offsets, *, factor=100., prefix="", single=False, absolute=False):
    lines, columns = ["HIERARCHY"], []
    world = _lafan_axes()
    frames = 12

    def node(i):
        parent = PARENTS[i]
        lines.extend([("ROOT " if not i else "JOINT ")+prefix+LAFAN[i], "{"])
        offset = world[parent].T @ offsets[i] if i else np.array([.02, .10, .04])
        lines.append("OFFSET "+" ".join(map(str, factor*offset)))
        if i == 0:
            lines.append("CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
            v = np.tile([.10, 1., .15], (frames, 1))
            if absolute:
                v -= offset
            columns.append(v*factor)
        elif single and i == 20:
            lines.append("CHANNELS 1 Xrotation")
            columns.append(np.linspace(0., 12., frames)[:, None])
            lines.extend(["End Site", "{", "OFFSET 0 0 0", "}", "}"])
            return
        else:
            lines.append("CHANNELS 3 Zrotation Xrotation Yrotation")
        r = world[parent].T @ world[i] if i else AXES.T @ world[i]
        angles = Rotation.from_matrix(r).as_euler("ZXY", degrees=True)
        block = np.tile(angles, (frames, 1))
        if i == 16:
            block[:, 0] += np.linspace(0., 30., frames)
        columns.append(block)
        for j, a in enumerate(PARENTS):
            if a == i:
                node(j)
        lines.append("}")

    node(0)
    lines.extend(["MOTION", f"Frames: {frames}", "Frame Time: 0.033333"])
    rows = [" ".join(map(str, row)) for row in np.column_stack(columns)]
    path.write_text("\n".join(lines+rows)+"\n")
    return path


@pytest.mark.filterwarnings("ignore:Gimbal lock detected")
def test_bvh_rename_units_and_channel_order(tmp_path, offsets):
    path = bvh(tmp_path/"a.bvh", offsets)
    cfg, _ = load_config(CONFIG/"lafan.toml")
    legacy = motion(path, "lafan", start=2, count=8)
    normal = motion(path, cfg, start=2, count=8)
    equivalent(legacy, normal, atol=0.)
    alias = bvh(tmp_path/"b.bvh", offsets, prefix="Actor:", factor=1000., absolute=True)
    new = dict(cfg, joints={k: "Actor:"+name for k, name in zip(JOINTS, LAFAN)}, units="mm", translation="add")
    equivalent(legacy, motion(alias, new, start=2, count=8))
    info = layout(alias)
    assert len(info["joint_names"]) == 22 and info["joint_names"][0] == "Actor:Hips"
    assert info["frames"] == 12


@pytest.mark.filterwarnings("ignore:Gimbal lock detected")
def test_bvh_single_axis_and_errors(tmp_path, offsets):
    path = bvh(tmp_path/"one.bvh", offsets, single=True)
    cfg, _ = load_config(CONFIG/"lafan.toml")
    m = motion(path, cfg)
    local = m.frames[:, 18].swapaxes(-1, -2) @ m.frames[:, 20]
    np.testing.assert_allclose(local[-1], Rotation.from_euler("X", 12., degrees=True).as_matrix(), atol=1.e-12)
    with pytest.raises(ValueError, match="fps"):
        motion(path, dict(cfg, fps=120.))
    base = path.read_text()
    for before, after, match in [("Zrotation Xrotation", "Xrotation Xrotation", "duplicate"),
                                 ("Xposition", "Uposition", "invalid"),
                                 ("Frames: 12", "Frames: 10", "rows"),
                                 ("CHANNELS 1 Xrotation", "CHANNELS 1 Xposition", "missing BVH rotations"),
                                 ("Frame Time: 0.033333", "Frame Time: 0", "positive")]:
        path.write_text(base.replace(before, after))
        with pytest.raises(ValueError, match=match):
            motion(path, cfg)


def body_files(folder, offsets, family):
    # Regress the first 22 vertices of a small dense fixture. The last two encode sole and crown.
    joints = offsets.copy()
    joints[0] = [.04, 0., .98]
    for i in range(1, 22):
        joints[i] += joints[PARENTS[i]]
    vertices = np.vstack((joints @ AXES, [0., 0., 0.], [0., 1.81, 0.]))
    modes = np.zeros((24, 3, 16))
    modes[1:, 1, 0] = .04
    modes[-2, 1, 0] = 0.  # leave the sole landmark fixed
    tree = np.stack([PARENTS, np.arange(22)])
    model = folder/f"{family.upper()}_NEUTRAL.npz"
    np.savez(model, kintree_table=tree, J_regressor=np.eye(22, 24), v_template=vertices, shapedirs=modes)
    n = 14
    pose = np.zeros((n, {"smpl": 72, "smplh": 156, "smplx": 165}[family]))
    pose[:, :3] = Rotation.from_matrix(AXES).as_rotvec()
    pose[:, 48] = np.linspace(0., .6, n)
    trans = np.tile(joints[0] - vertices[0], (n, 1))
    trans[:, 1] += np.arange(n)/100.
    data = dict(gender="neutral", trans=trans, betas=np.ones(16)*.1, poses=pose, surface_model_type=family)
    if family == "smplx":
        data.update(mocap_frame_rate=60., root_orient=pose[:, :3], pose_body=pose[:, 3:66])
    else:
        data["mocap_framerate"] = 60.
    path = folder/(family+".npz")
    np.savez(path, **data)
    config, _ = load_config(CONFIG/(family+".toml"))
    config["model"] = family.upper()+"_{gender}.npz"
    return path, config, data, model


@pytest.mark.parametrize("family", ["smpl", "smplh", "smplx"])
def test_family_models_and_packed_poses(tmp_path, offsets, family):
    path, cfg, data, model = body_files(tmp_path, offsets, family)
    a = motion(path, cfg, start=2, count=10)
    assert a.meta["model_sha256"] == file_hash(model)
    assert a.meta["identity"] == "NEUTRAL" and a.meta["beta_count"] == 16
    assert a.meta["adapter"]["checks"]["height_m"] == pytest.approx(1.814)
    assert a.source_frame[-1] == 11
    if family == "smplx":
        reference = motion(path, "amass", start=2, count=10)
        equivalent(a, reference)
    data["pose_body"] = data["poses"][:, 3:66]
    data["root_orient"] = data["poses"][:, :3]
    data["trans"] *= 100.
    del data["poses"]
    np.savez(path, **data)
    fields = {k: v for k, v in cfg["fields"].items() if k != "poses"}
    b = motion(path, dict(cfg, fields=fields, units="cm"), start=2, count=10)
    equivalent(a, b)
    # Replacing the body in place must invalidate the cached regressor.
    with np.load(model) as z:
        arrays = dict(z)
    arrays["v_template"][-1, 1] += .1
    np.savez(model, **arrays)
    updated = motion(path, dict(cfg, fields=fields, units="cm"))
    assert a.meta["model_sha256"] != updated.meta["model_sha256"]
    assert updated.meta["adapter"]["checks"]["height_m"] == pytest.approx(1.914)


def test_conflicting_or_unusable_body_data(tmp_path, offsets):
    path, cfg, data, model = body_files(tmp_path, offsets, "smplh")
    with pytest.raises(ValueError, match="gender"):
        motion(path, dict(cfg, gender="male"))
    with pytest.raises(ValueError, match="surface_model_type"):
        motion(path, dict(cfg, format="smpl"))
    with pytest.raises(ValueError, match="pickle"):
        motion(path, dict(cfg, model="model.pkl"))
    with pytest.raises(ValueError, match="beta_count"):
        motion(path, dict(cfg, beta_count=17))
    data["poses"] = np.zeros((14, 63))
    np.savez(path, **data)
    with pytest.raises(ValueError, match="poses"):
        motion(path, cfg)


def test_model_change_refuses_reuse(tmp_path, offsets):
    from roto import cli

    path, cfg, data, model = body_files(tmp_path, offsets, "smplh")
    config = tmp_path/"capture.json"
    config.write_text(json.dumps(cfg))
    root = tmp_path/"run"
    args = [str(path), "--config", str(config), "--out", str(root), "--count", "8"]
    cli.main(args)
    inputs = json.loads((root/"settings.json").read_text())["input"]
    assert inputs["adapters"]["clip"]["model_sha256"] == file_hash(model)
    index = file_hash(root/"robot/index.json")
    cli.main(args)
    with model.open("ab") as f:
        f.write(b"\n")
    with pytest.raises(SystemExit, match="changed settings"):
        cli.main(args)
    assert file_hash(root/"robot/index.json") == index
