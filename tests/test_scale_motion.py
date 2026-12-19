"""Whole-motion objective Jacobians, including the added inter-frame velocity rows."""
import numpy as np
import pytest

import conftest
from roto import kin, load_robot
from roto.quality.source import file_hash, read
from roto.scale.motion import COSTS, MotionSolver, endpoint_precision
from roto.scale.soft import SoftSolver
from roto.scale.targets import construct


@pytest.mark.parametrize("mode", ["motion", "body", "body-no-body", "axis", "prior", "guard", "height", "vertical",
                                  "rate", "arc", "reserve", "coupled", "knees", "kneepos", "leg", "integral",
                                  "length-weighted", "torso", "edge", "feet", "feet-double", "glide", "light"])
def test_motion_derivative(tmp_path, mode):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    r = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=30.)
    target = construct(m, r)["team"]
    settings = COSTS[mode]
    b = SoftSolver(r, target, settings.tracking, human=m)
    q = np.tile(r.bind_qpos, (len(m.time), 1))
    q[:, 2] = .8
    q[:, 22] = np.linspace(.25, .35, len(q))
    if settings.rate:
        q[:, 22] += .25*np.sin(np.arange(len(q)))
    if settings.reserve:
        q[:, 23] = b.hinge_hi[16]-.025
    if settings.knee:
        q[:, 10] = -.023
        q[:, 17] = .18
    seed = q.copy()
    seed[:, 22] += .5
    a = MotionSolver(r, target, settings, human=m, seed=seed)
    if settings.branch:
        assert np.all((a.trust >= 0.) & (a.trust <= 1.))
        assert np.max(a.trust[:, 15]) > 0.
        np.testing.assert_array_equal(a.trust[:, 12:15], 0.)
    rng = np.random.default_rng(4)
    dq = rng.normal(size=(len(q), a.nv))
    left, c, terms = a.assemble(q, .1)
    right, _, base = b.assemble(q, .1)
    assert terms.f > base.f

    def directional(stages):
        value = sum(s.g @ step for s, step in zip(stages, dq))
        for i, stage in enumerate(stages[:-1]):
            if stage.con_C is not None:
                value -= stage.con_grad @ (stage.con_C @ dq[i] + stage.con_D @ dq[i + 1])
        return value

    def extra(h):
        pose = kin.integrate(a.model, q, dq, h)
        first, second = a.evaluate(pose), b.evaluate(pose)
        # Native inter-frame contact rows are outside Terms.f. Their gradients occur in con_grad.
        return first.f - second.f + (first.contact_cost - second.contact_cost)

    predicted = directional(left) - directional(right)
    if a.temporal is not None:
        # HPIPM assembles the hinge second differences separately from each frame's linear term.
        delta = (a.temporal-a.lam)[1:-1, 6:]
        predicted += np.sum(delta*c[1:-1, 6:]*np.diff(dq[:, 6:], n=2, axis=0))
    np.testing.assert_allclose((extra(1e-6) - extra(-1e-6)) / 2e-6, predicted, rtol=1e-6, atol=1e-6)


def test_per_frame_weights_in_hp_ipm_match_dense_solution():
    from roto import ocp
    n, d = 9, 3
    rng = np.random.default_rng(872)
    g = rng.normal(size=(n, d)) * .07
    c = rng.normal(size=(n, d)) * .02
    weight = rng.uniform(.01, 3., (n, d))
    stages = [ocp.Stage(H=np.eye(d), g=row, lb=-np.ones(d), ub=np.ones(d), C_ground=np.empty((0, d)),
                        l_ground=np.empty(0), C_coll=np.empty((0, d)), l_coll=np.empty(0), w_coll=np.empty(0))
              for row in g]
    cache = ocp.HpipmCache()
    D = np.diff(np.eye(n), 2, axis=0)
    for lam in (np.ones(d), weight, weight[::-1].copy()):
        prob = ocp.OcpProblem(stages, c, lam, np.arange(d), .9)
        result = ocp.solve_step(prob, cache)
        assert result.status == 0
        w = np.broadcast_to(lam, (n, d))[1:-1]
        expected = np.stack([np.linalg.solve(np.eye(n) + D.T @ np.diag(w[:, j]) @ D,
                                             -g[:, j] - D.T @ (w[:, j]*c[1:-1, j])) for j in range(d)], axis=1)
        np.testing.assert_allclose(result.dq, expected, atol=1.e-6)
        delta = .5*np.sum(w*((D@expected+c[1:-1])**2 - c[1:-1]**2)) + np.sum(.5*expected**2 + g*expected)
        np.testing.assert_allclose(-result.pred, delta, atol=1.e-8)


def test_dynamic_smoothing_changes_hinges_only():
    from roto.scale.counterfactual import known
    from roto.scale.motion import temporal_weights
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (120, 1))
    q[60:, 22] = .75 * np.sin(np.arange(60) * .27)
    plan = known(r, q)
    w = temporal_weights(plan.motion, np.ones(35), 4.)
    np.testing.assert_array_equal(w[:, :6], 1.)
    np.testing.assert_allclose(w[:25, 21], 5., atol=1.e-3)
    assert w[85:, 21].max() < 1.1
    sv = MotionSolver(r, plan, COSTS["match"], human=plan.motion)
    _, c, terms = sv.assemble(q, .1)
    assert np.max(sv.temporal[:, :6] - sv.lam[:6]) == 0.
    assert terms.smooth >= .5*np.sum(sv.temporal * c*c) - 1.e-7
    assert np.isclose(terms.smooth, sv.evaluate(q).smooth)


def test_velocity_cost_and_activity_frame_invariance():
    from scipy.spatial.transform import Rotation

    from roto.scale.counterfactual import known
    from roto.scale.motion import reference_rates, velocity_loss
    v = np.linspace(-25., 25., 51)
    s = np.linspace(3., 10., 51)
    value, g, H = velocity_loss(v, s, .12)
    assert value > 0. and H.min() >= 0. and g[25] == H[25] == 0.
    d = np.cos(v*.25)
    plus, minus = (velocity_loss(v+a*d, s, .12) for a in (1.e-6, -1.e-6))
    np.testing.assert_allclose((plus[0]-minus[0])/2.e-6, g@d, atol=1.e-7)
    np.testing.assert_allclose((plus[1]-minus[1])/2.e-6, H*d, atol=1.e-8)
    r = load_robot("unitree_g1")
    x = np.tile(r.bind_qpos, (len(v), 1))
    x[:, 22] += .25*d
    a = reference_rates(known(r, x).motion)
    x[:, :2] = v[:, None] * [.02, .2]
    x[:, 3:7] = Rotation.from_euler("z", .1*v[:, None]).as_quat(scalar_first=True)
    b = reference_rates(known(r, x).motion)
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert np.all(a[:, 15] > a[:, 22])


def test_hinge_travel_on_two_pulses_and_matched_motion():
    from roto.scale.counterfactual import known
    from roto.scale.excursion import HingeTravel
    r = load_robot("unitree_g1")
    t = np.arange(181)/60.
    q = np.tile(r.bind_qpos, (len(t), 1))
    q[:, 22:25] = [-1.05, 1.85, -1.05]
    prior = HingeTravel(known(r, q, 60.).motion, 20.)
    q[:, [22, 24]] += 1.05*(np.clip((t-.25)/.21, 0, 1)+np.clip((t-1.1)/.21, 0, 1))[:, None]
    x = q[:, 7:]
    ref = HingeTravel(known(r, q, 60.).motion, 20.)
    assert ref.evaluate(x, False)[0] < 1.e-12
    value, g, h = prior.evaluate(x, True)
    assert value > 1. and h.min() >= 0.
    v = np.random.default_rng(34).normal(size=x.shape)
    small = 1.e-7
    left, right = (prior.evaluate(x+d*small*v, True) for d in (-1, 1))
    np.testing.assert_allclose((right[0]-left[0])/(2*small), (g*v).sum(), rtol=1.e-5)
    assert np.sum(v*(right[1]-left[1]))/(2*small) <= np.sum(h*v*v)+1.e-4


def test_cross_scale_arm_initialization_preserves_legs_waist_and_root():
    from roto.scale.improve import arm_start
    rng = np.random.default_rng(101)
    q, p = rng.normal(size=(2, 9, 36))
    y = arm_start(q, p)
    assert not np.shares_memory(y, q) and not np.shares_memory(y, p)
    np.testing.assert_array_equal(y[:, :22], q[:, :22])
    np.testing.assert_array_equal(y[:, 22:], p[:, 22:])
    with pytest.raises(ValueError):
        arm_start(q[:-1], p)


@pytest.mark.parametrize("fps", [30., 60., 120.])
def test_travel_reference_preserves_both_moving_cuts_and_interior(fps):
    from roto.quality.evidence import smooth
    from roto.scale.motion import travel_reference

    rng = np.random.default_rng(9)
    v = rng.normal(size=(4, 3))
    for size in (1, 2, 4, 50):
        ref = v[None, :, :]*np.arange(size)[:, None, None]/fps+.5
        np.testing.assert_allclose(travel_reference(ref, fps, .018, True), np.diff(ref, axis=0), atol=1.e-14)
    signal = rng.normal(size=(120, 4, 3))
    edge = travel_reference(signal, fps, .018, True)
    original = travel_reference(signal, fps, .018, False)
    np.testing.assert_array_equal(original, np.diff(smooth(signal, fps, .018), axis=0))
    np.testing.assert_allclose(edge.sum(0), signal[-1]-signal[0], atol=1.e-14)
    np.testing.assert_allclose(edge[10:-10], original[10:-10], atol=1.e-14)
    np.testing.assert_allclose(travel_reference(signal[::-1], fps, .018, True), -edge[::-1], atol=1.e-14)
    padded = np.pad(signal, ((12, 12), (0, 0), (0, 0)), mode="reflect", reflect_type="odd")
    np.testing.assert_allclose(edge, np.diff(smooth(padded, fps, .018)[12:-12], axis=0), atol=1.e-14)

@pytest.mark.parametrize("name", ["edge", "feet", "position", "glide"])
@pytest.mark.parametrize("variant, factor", [("half", .5), ("double", 2.)])
def test_endpoint_sweep_keeps_interframe_weights(tmp_path, name, variant, factor):
    from dataclasses import replace

    orig = COSTS[name]
    trial = COSTS[name+"-"+variant]
    assert trial.tracking == replace(orig.tracking, wrist=factor*orig.tracking.wrist,
                                     ankle=factor*orig.tracking.ankle)
    assert replace(trial, tracking=orig.tracking, horizon_s=orig.horizon_s) == orig
    r = load_robot("unitree_g1")
    bvh = conftest.write_fixture_bvh(tmp_path / "test.bvh")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh), id="test", scene="flat")
    m = read(row, tmp_path, r, rig=conftest.RIG, realtime_fps=120.)
    target = construct(m, r)["team"]
    a, b = (MotionSolver(r, target, p, human=m) for p in (orig, trial))
    np.testing.assert_array_equal(a.precision*factor, b.precision)
    np.testing.assert_allclose(a.travel_w, b.travel_w, rtol=2.e-15)
    np.testing.assert_array_equal(a.travel, b.travel)
    with pytest.raises(ValueError):
        endpoint_precision(orig, 0.)

@pytest.mark.parametrize("fps", [30., 60., 120., 240.])
def test_filter_contact_steps_by_slot_without_crossing_gaps_or_turns(fps):
    from roto.retarget.contacts import ContactRows
    from roto.scale.motion import contact_reference

    slots = list(map(np.array, [[2, 7], [7, 2], [2, 7], [7], [2, 7], [2], [], [2]]))
    tangent = [np.tile(np.eye(3)[:2], (len(x), 1, 1)) for x in slots]
    tangent[5][0] = np.eye(3)[1:]
    fade = [np.ones(len(x)) for x in slots]
    disp = [np.zeros((len(x), 2)) for x in slots]
    disp[0][0], disp[1][1], disp[2][0] = (.013, 0), (-.010, .003), (0., 0.)
    for s, d in zip(slots[:5], disp[:5]):
        d[s == 7] = (-.008, .002)
    disp[5][0] = (0., .023)
    src = ContactRows(np.zeros((9, 8)), slots, tangent, disp, fade)
    assert contact_reference(src, fps, 0.) is src
    out = contact_reference(src, fps, .018)
    assert out.slots is slots and out.fade is fade and out.tangent is tangent
    assert out.disp[0][0, 0] < src.disp[0][0, 0] == .013
    steps = np.array([out.disp[0][0], out.disp[1][1], out.disp[2][0]])
    np.testing.assert_allclose(steps.sum(0), (.003, .003), atol=1.e-15)
    for s, d in zip(slots[:5], out.disp[:5]):
        np.testing.assert_allclose(d[s == 7][0], (-.008, .002))
    for i in (4, 5, 6, 7):
        np.testing.assert_allclose(out.disp[i], src.disp[i])
    assert COSTS["glide-no-filter"] == COSTS["feet"]
    assert COSTS["glide-light-no-filter"] == COSTS["light"]
