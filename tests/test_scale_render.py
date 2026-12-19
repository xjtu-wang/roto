"""Shared 120 Hz panel measurements, exact 30 fps sampling and optional headless MP4 integration."""
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.quality.files import export
from roto.scale import axial
from roto.scale.controls import elbow_orbit
from roto.scale.counterfactual import known
from roto.scale.local import body_poses
from roto.scale.overlap import project

Image = pytest.importorskip("PIL.Image", reason="replays need the quality dependency group")
ImageDraw = pytest.importorskip("PIL.ImageDraw")
ImageFont = pytest.importorskip("PIL.ImageFont")
entry = pytest.importorskip("roto.scale.render")


@pytest.fixture(scope="module")
def scene():
    robot = load_robot("unitree_g1")
    first = robot.bind_qpos.copy()
    first[2] = .796
    first[22:26] = [-1.703, .070, -.706, .655]
    first[29:33] = [-1.895, .065, .225, .370]
    last = first.copy()
    last[22:] = [-1.6927, .1544, -.8253, .7618, .072, -.0123, .2653,
                 -1.8899, .0368, .2382, .3501, .0422, .0574, .0833]
    n = 9
    q = np.tile(first, (n, 1))
    q[:, 3:7] = Rotation.from_euler("z", np.arange(n)[:, None]*.01).as_quat(scalar_first=True)
    b = q + np.linspace(0., 1., n)[:, None]*(last-first)
    m = known(robot, q, 120.).motion
    # Fill the extra human skeleton markers that the known-G1 routine does not need for the solver.
    x = m.joints
    for i, k in enumerate((3, 6, 9, 12, 15)):
        x[:, k] = x[:, 0]+np.array([0., 0., .09*(i+1)])
    x[:, 15, 2] += .1
    x[:, 10:12] = x[:, 7:9]+np.array([.07, 0., -.03])
    x[:, 13:15] = .5*(x[:, 16:18]+x[:, 12:13])
    rec = dict(scene="flat", id="demo-03", dataset="fixture")
    m = replace(m, source_frame=np.arange(n)/4.,
                meta=dict(m.meta, start=0, stop=3, realtime_fps=120., raw_fps=30., record=rec))
    return robot, m, b, q


def test_inclusive_interval_and_physical_clock():
    schedule = entry.samples(401, 216, 324)
    assert schedule["normal"] == list(range(216, 325, 4))
    assert schedule["quarter"] == list(range(216, 325))
    for speed, multiplier in (("normal", 1.), ("quarter", .25)):
        ids = np.asarray(schedule[speed])
        np.testing.assert_allclose((ids-216)/120., multiplier*np.arange(len(ids))/30.)
    assert entry.samples(10, 2, 9, "normal") == {"normal": [2, 6]}
    assert entry.samples(10, 2, 2, "quarter") == {"quarter": [2]}
    for args in ((10, -1, 2), (10, 2, 10), (10, 2, 1), (10, 1, 2, "else")):
        with pytest.raises(ValueError):
            entry.samples(*args)


def test_same_measurement_on_human_and_both_g1_poses(scene):
    robot, m, b, q = scene
    for name in entry.METRICS:
        trace = entry.signal(m, robot, [b, q], name, 2)
        y = trace["values"]
        assert y.shape == (3, 9)
        assert trace["unit"] in ("mm", "deg")
        if name.endswith("_knee"):
            # G1's neutral landmarks are not collinear. Only its actual hinge has a neutral zero.
            np.testing.assert_allclose(y[0], 9.156036, atol=.001)
            np.testing.assert_allclose(y[2], 0.)
        else:
            np.testing.assert_allclose(y[0], y[2], atol=1.e-7, err_msg=name)
        if name == "overlap":
            np.testing.assert_allclose(y[0], project(m.joints, human=True)[:, 2], atol=1.e-8)
            assert y[0].min() > 5. and y[1, -1] < 0.
        if name.endswith(("_upper", "_upper_arc", "_upper_error")):
            assert np.max(np.abs(y[0])) < 1.e-7  # no local turn despite world yaw
            assert y[1, -1] > .01
    with pytest.raises(ValueError, match="metric"):
        entry.signal(m, robot, [b, q], "not_a_measure", 2)


@pytest.mark.parametrize("side,f", [("left", 0), ("right", 1)])
def test_twist_keeps_sign_and_uses_only_the_chosen_side_and_window(scene, side, f):
    robot, m, _, q = scene
    # Turn about the humerus despite a turning chest. The net turn crosses 360 degrees and reverses.
    angle = np.deg2rad([0., 20., 40., 170., 310., 440., 305., 165., 25.])
    axis = m.joints[:, 18+f]-m.joints[:, 16+f]
    rotation = Rotation.from_rotvec(angle[:, None]*axis/np.linalg.norm(axis, axis=1, keepdims=True)).as_matrix()
    frames = m.frames.copy()
    frames[:, 16+f] = rotation @ frames[:, 16+f]
    xyz = m.joints.copy()
    xyz[0, 18+f] = xyz[0, 16+f]
    xyz[:, 19-f] = xyz[:, 17-f]  # the unobserved arm is degenerate
    altered = replace(m, joints=xyz, frames=frames)
    result = entry.signal(altered, robot, [q, q], side+"_twist", 2, 7)
    assert result["unit"] == "deg"
    values = result["values"]
    np.testing.assert_allclose(values[0, 2:8], np.rad2deg(angle[2:8]-angle[2]), atol=1.e-8)
    np.testing.assert_allclose(values[1:, 2:8], 0., atol=1.e-8)
    assert np.isnan(values[:, [0, 1, 8]]).all()
    with pytest.raises(ValueError, match="unobservable"):
        entry.signal(altered, robot, [q, q], side+"_twist", 0, 7)
    one = entry.signal(m, robot, [q, q], side+"_twist", 4, 4)
    np.testing.assert_array_equal(one["values"][:, 4], 0.)


@pytest.mark.parametrize("side,f", [("left", 0), ("right", 1)])
def test_g1_twist_matches_yaw_link_diagnostic_not_shoulder_roll(scene, side, f):
    robot, m, _, q = scene
    model = kin.load_model(robot.model_path)
    pose = q.copy()
    pose[:, 24+7*f] += np.linspace(-.25, .35, len(q))
    _, trace = axial.measure(model, m, pose, *body_poses(robot, pose))
    result = entry.signal(m, robot, [pose, q], side+"_twist", 3)
    expected = np.rad2deg(np.cumsum(trace["twist_robot"][3:, f]))
    assert abs(expected[-1]) > 10.
    np.testing.assert_allclose(result["values"][1, 4:], expected, atol=1.e-8)
    np.testing.assert_allclose(result["values"][[0, 2], 3:], 0., atol=1.e-8)


@pytest.mark.parametrize("side,f", [("left", 0), ("right", 1)])
def test_knee_keeps_negative_hinge_across_neutral_and_human_bend(scene, side, f):
    robot, m, _, q = scene
    pose = q.copy()
    pose[:, 10+6*f] = np.linspace(-.07, .64, len(q))
    phi = np.linspace(0., 2.2, len(q))
    xyz = m.joints.copy()
    xyz[:, 1+f] = [0., 0., .7]
    xyz[:, 4+f] = [0., 0., .3]
    xyz[:, 7+f] = xyz[:, 4+f]-.3*np.column_stack((np.sin(phi), np.zeros_like(phi), np.cos(phi)))
    trace = entry.signal(replace(m, joints=xyz), robot, [q, pose], side+"_knee", 0)
    assert trace["unit"] == "deg" and trace["titles"][0].endswith("GEOMETRY")
    assert all(label.endswith("HINGE") for label in trace["titles"][1:])
    np.testing.assert_allclose(trace["values"][0], np.rad2deg(phi), atol=1.e-9)
    np.testing.assert_allclose(trace["values"][1], 0.)
    np.testing.assert_allclose(trace["values"][2], np.rad2deg(pose[:, 10+6*f]))
    assert trace["values"][2, 0] < 0.


@pytest.mark.parametrize("side,offset", [("left", 0), ("right", 1)])
def test_unobservable_swivel_is_missing_on_the_correct_side(scene, side, offset):
    robot, m, b, q = scene
    x = m.joints.copy()
    x[3:6, 18+offset] = .5*(x[3:6, 16+offset]+x[3:6, 20+offset])
    motion = replace(m, joints=x)
    result = entry.signal(motion, robot, [b, q], side+"_swivel", 1)
    y = result["values"]
    assert np.isnan(y[:, 3:6]).all()
    assert y[1, -1] > 1.
    np.testing.assert_array_equal(np.isfinite(y), result["valid"])
    assert np.all(~result["strict"] | result["valid"])
    other = entry.signal(motion, robot, [b, q], entry.SIDES[1-offset]+"_swivel", 1)
    assert other["valid"].all()


def test_swivel_fk_and_chart_never_connect_a_missing_run(scene):
    robot, m, *_ = scene
    orbit = elbow_orbit(robot)
    good, bad = (np.tile(x, (9, 1)) for x in (orbit[0], orbit[-1]))
    human = known(robot, good, 120.).xyz
    human[3:6, 18] = .5*(human[3:6, 16]+human[3:6, 20])
    panel = entry._Panels.__new__(entry._Panels)
    panel.signal = entry.signal(replace(m, joints=human), robot, [good, bad], "left_swivel", 1)
    panel.start, panel.stop, panel.w, panel.h, panel.chart_height = 1, 8, 320, 240, 100
    panel.graph = panel.signal["values"][:, 1:8]/180.
    panel.fonts = [ImageFont.load_default()]*5
    assert 117. < panel.signal["values"][2, 1] < 119.
    frame = Image.new("RGB", (960, 388))
    panel.chart(ImageDraw.Draw(frame), 2, 4)
    pixels = np.asarray(frame)[320:380, 700:943]
    lines = (pixels == [49, 225, 202]).all(-1) | (pixels == [146, 201, 202]).all(-1)
    assert lines[:, :44].any() and lines[:, -44:].any() and not lines[:, 50:190].any()
    assert not (pixels == [255, 242, 217]).all(-1).any()  # no marker at an invalid cursor
    panel.signal["valid"][:] = False
    panel.graph[:] = np.nan
    panel.chart(ImageDraw.Draw(frame), 2, 4)
    assert not (np.asarray(frame) == [49, 225, 202]).all(-1).any()


def test_batch_paths_and_item_override(tmp_path, monkeypatch):
    jobs = [dict(human="input.npz", first="left.npz", second="right.npz", out="clips/A", start=3, stop=9),
            dict(human="input.npz", first="left.npz", second="right.npz", out="clips/B", view="top", metric="overlap",
                 follow=False)]
    path = tmp_path/"jobs.json"
    path.write_text(json.dumps(jobs))
    calls = []
    def record(**kwargs):
        calls.append(kwargs)
        return {"frames": {}}
    monkeypatch.setattr(entry, "render", record)
    monkeypatch.setattr(sys, "argv", ["render", "--batch", str(path), "--view", "side", "--metric", "left_upper",
                                      "--follow"])
    entry.main()
    assert len(calls) == 2 and calls[0]["out"] == tmp_path/"clips/A"
    assert calls[0]["view"] == "side" and calls[0]["metric"] == "left_upper"
    assert calls[1]["view"] == "top" and calls[1]["metric"] == "overlap"
    assert calls[0]["follow"] and not calls[1]["follow"]


def panel(scene, shift, *, drift=0.):
    robot, m, b, q = scene
    p = entry._Panels.__new__(entry._Panels)
    p.model = kin.load_model(robot.model_path)
    p.data = mujoco.MjData(p.model)
    p.model.vis.global_.fovy = 23.
    p.start, p.stop, p.w, p.h, p.heading, p.signal = 1, 8, 360, 288, 20., None
    p.base = (m.joints+shift[:, None])[p.start:p.stop]
    p.poses = [b.copy(), q.copy()]
    for x in p.poses:
        x[:, :3] += shift
    p.poses[0][-2, 0] += drift
    return p


@pytest.mark.parametrize("view", ["front", "side", "top", "feet"])
def test_follow_preserves_scale_across_long_translation_and_fits_both_exports(scene, view):
    shift = np.linspace([4., 7., 0.], [14., -11., 0.], 9)
    moving = panel(scene, shift)
    static = panel(scene, np.zeros_like(shift))
    stationary = static.fix(view, None, follow=True)
    original = moving.base.copy()
    fixed = moving.fix(view, None)
    assert moving.lookat is None
    first = moving.fix(view, None, follow=True)
    assert first[3] < fixed[3]/3.
    np.testing.assert_allclose(first[3:], stationary[3:], atol=1.e-10)
    np.testing.assert_allclose(moving.lookat-shift[1:8], static.lookat, atol=1.e-10)
    np.testing.assert_allclose(moving.lookat[0], first[:3])
    np.testing.assert_array_equal(moving.base, original)
    # A candidate that drifts independently must remain visible, without its own private camera.
    drifted = panel(scene, shift, drift=9.)
    larger = drifted.fix(view, None, follow=True)
    assert larger[3] > first[3]
    np.testing.assert_allclose(np.diff(drifted.lookat, axis=0), np.diff(moving.lookat, axis=0))


def test_follow_camera_never_reorients_or_cancels_vertical_jumps(scene, monkeypatch):
    shift = np.linspace([0., 0., 0.], [1., 2., .5], 9)
    p = panel(scene, shift)
    initial = [3., 4., .72, 5.1, 226., -14.]
    assert p.fix("side", initial, follow=True) == initial
    p.fonts = [ImageFont.load_default()]*5
    calls = []

    def capture(self, t, view):
        c = self.camera(view)
        calls.append([*c.lookat, c.distance, c.azimuth, c.elevation])
        return Image.new("RGB", (1080, 484))

    monkeypatch.setattr(entry.Panels, "frame", capture)
    schedule = [1, 7, 2, 7]
    for t in schedule:
        p.frame(t, "side")
    expected = np.tile(initial, (len(schedule), 1))
    expected[:, :2] += shift[schedule, :2]-shift[1, :2]
    np.testing.assert_allclose(calls, expected)
    # The original fixed mode, including explicit camera overrides, remains unchanged.
    p.fix("side", initial)
    for t in schedule:
        p.frame(t, "side")
    np.testing.assert_allclose(calls[-len(schedule):], np.tile(initial, (len(schedule), 1)))


def test_reject_misaligned_exports_before_rendering(tmp_path, scene):
    robot, motion, b, q = scene
    motion.save(tmp_path/"human.npz")
    export(tmp_path/"a.npz", b, motion, robot, {})
    export(tmp_path/"b.npz", q, replace(motion, source_frame=motion.source_frame+1.), robot, {})
    with pytest.raises(ValueError, match="time mapping"):
        entry.render(tmp_path/"human.npz", tmp_path/"a.npz", tmp_path/"b.npz", tmp_path/"out", metric="right_upper")
    assert not (tmp_path/"out"/"key.json").exists()


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa")
                    or not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="set MUJOCO_GL=egl or osmesa with ffmpeg and ffprobe for a headless encoding test")
@pytest.mark.parametrize("metric", ["overlap", "left_swivel", "right_twist", "left_knee"])
def test_headless_encode_decode_at_both_speeds(tmp_path, scene, metric):
    robot, m, b, q = scene
    if metric == "left_swivel":
        x = m.joints.copy()
        x[3:6, 18] = .5*(x[3:6, 16]+x[3:6, 20])
        m = replace(m, joints=x)
    elif metric == "left_knee":
        b = b.copy()
        b[:, 10] = np.linspace(.08, -.06, len(b))
    m.save(tmp_path/"human.npz")
    export(tmp_path/"a.npz", b, m, robot, {})
    export(tmp_path/"b.npz", q, m, robot, {})
    job = dict(human="human.npz", first="a.npz", second="b.npz", out="film", metric=metric,
               labels=["DAMPED", "TOPOLOGY"], size=[360, 288])
    batch = tmp_path/"jobs.json"
    batch.write_text(json.dumps([job]))
    command = [sys.executable, "-m", "roto.scale.render", "--batch", str(batch)]
    subprocess.run(command, check=True, timeout=90)
    folder = tmp_path/"film"
    key = json.loads((folder/"key.json").read_text())
    assert key["frames"] == entry.samples(9, 0, 8) and key["preview_frame"] == 4
    for mode, count in (("normal", 3), ("quarter", 9)):
        cmd = ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-of", "json",
               "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", str(folder/(mode+".mp4"))]
        stream, = json.loads(subprocess.check_output(cmd))["streams"]
        assert int(stream["nb_read_frames"]) == count and stream["r_frame_rate"] == "30/1"
        assert (stream["width"], stream["height"]) == (1080, 484)
    with Image.open(folder/"preview.png") as image:
        assert image.size == (1080, 484)
    with np.load(folder/"metric.npz", allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace["source_frame"], m.source_frame)
        assert trace["values"].shape == (3, 9)
        if metric == "left_swivel":
            assert np.isnan(trace["values"][:, 3:6]).all()
            np.testing.assert_array_equal(trace["valid"], np.isfinite(trace["values"]))
            assert np.all(~trace["strict"] | trace["valid"])
        elif metric == "right_twist":
            assert str(trace["unit"]) == "deg"
            np.testing.assert_array_equal(trace["values"][:, 0], 0.)
            assert abs(trace["values"][1, -1]) > .1
        elif metric == "left_knee":
            assert trace["titles"].tolist() == ["LEFT KNEE GEOMETRY", "LEFT KNEE HINGE", "LEFT KNEE HINGE"]
            np.testing.assert_allclose(trace["values"][1], np.rad2deg(b[:, 10]), atol=1.e-6)
            np.testing.assert_allclose(trace["values"][2], 0.)
            assert trace["values"][1, -1] < -3.
    files = [tmp_path/job[k] for k in ("human", "first", "second", "out")]
    assert entry.render(*files, labels=job["labels"], size=job["size"], metric=metric) == key
    with pytest.raises(FileExistsError):
        entry.render(*files, labels=job["labels"], size=job["size"], metric="left_upper")


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa") or not shutil.which("ffmpeg"),
                    reason="set a headless backend to test following video output")
def test_headless_follow_persists_camera_path_and_world_grid(tmp_path, scene, monkeypatch):
    from roto.quality import render as base

    robot, m, b, q = scene
    shift = np.linspace([-.15, .3, 0.], [.95, 1.4, .08], 9)
    motion = replace(m, joints=m.joints+shift[:, None])
    motion.save(tmp_path/"source.npz")
    shots, centers = [], []
    for name, x in (("one", b), ("two", q)):
        x = x.copy()
        x[:, :3] += shift
        export(tmp_path/(name+".npz"), x, motion, robot, {})
    original = base.floor

    def floor(world, center):
        centers.append(center.copy())
        first = world.ngeom
        original(world, center)
        # Each tile stays anchored to world metre boundaries, even as the camera crosses a tile edge.
        shots.append(world.geoms[first].pos[:2].copy())

    monkeypatch.setattr(base, "floor", floor)
    args = [tmp_path/name for name in ("source.npz", "one.npz", "two.npz", "film")]
    options = dict(size=(360, 288), start=1, stop=7, view="side", follow=True)
    result = entry.render(*args, **options)
    assert result["config"]["follow"] and "camera.npz" in result["files"]
    assert result["frames"] == {"normal": [1, 5], "quarter": list(range(1, 8))}
    with np.load(args[-1]/"camera.npz") as z:
        np.testing.assert_array_equal(z["frames"], np.arange(1, 8))
        np.testing.assert_array_equal(z["time"], motion.time[1:8])
        np.testing.assert_array_equal(z["source_frame"], motion.source_frame[1:8])
        np.testing.assert_allclose(z["lookat"][:, :2]-z["lookat"][0, :2], shift[1:8, :2]-shift[1, :2])
        np.testing.assert_allclose(z["lookat"][:, 2], result["camera"][2])
        np.testing.assert_allclose(centers, z["lookat"].repeat(3, axis=0))
        np.testing.assert_allclose(shots, np.round(np.asarray(centers)[:, :2]))
        assert len(np.unique(shots, axis=0)) > 1
        assert [float(z[k]) for k in ("distance", "azimuth", "elevation")] == result["camera"][3:]
    assert entry.render(*args, **options) == result
    with pytest.raises(FileExistsError):
        entry.render(*args, **dict(options, follow=False))
    with pytest.raises(ValueError, match="boolean"):
        entry.render(*args, **dict(options, follow="False"))
