"""Upper-arm twist and movement of the torso have distinct derivatives."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.scale.counterfactual import known
from roto.scale.spin import ArmSpin, increments


def test_twist_is_signed_and_unchanged_by_swing():
    # Swing AFTER twist around the original bone. Pure swing has zero twist.
    for theta in [-.47, 0., 1.1]:
        r = Rotation.from_euler("y", .8) * Rotation.from_euler("z", theta)
        R = np.array([np.eye(3), r.as_matrix()])
        a = R[:, :, 2]
        x, _, _, _, valid = increments(R, a)
        assert valid.all()
        np.testing.assert_allclose(x, theta, atol=1.e-12)
    R[1] = Rotation.from_euler("x", np.pi).as_matrix()
    assert not increments(R, a)[-1].any()


def test_exact_twist_jac_including_chest_and_moving_bone():
    r = load_robot("unitree_g1")
    model = kin.load_model(r.model_path)
    rng = np.random.default_rng(782)
    q = np.tile(r.bind_qpos, (32, 1))
    q[:, 2] = .80
    q[:, 7:] += rng.normal(size=(len(q), 29))*.19
    data = mujoco.MjData(model)
    spin = ArmSpin(model, known(r, q, 120.).motion)
    def measure(poses, jac=False):
        for t, row in enumerate(poses):
            kin.forward(model, data, row)
            spin.observe(t, data, kin.body_jacobians(model, data) if jac else None)
        return spin.residual(jac)
    err, left, right = measure(q, True)
    np.testing.assert_allclose(left[:, :, :21], 0., atol=2.e-12)
    np.testing.assert_allclose(right[:, :, :21], 0., atol=2.e-12)
    assert np.max(abs(err)) > 1.
    dq = rng.normal(size=(len(q), model.nv))
    analytic = (np.einsum("tsj,tj->ts", right, dq[1:]) - np.einsum("tsj,tj->ts", left, dq[:-1]))
    eps = 1.e-6
    approx = (measure(kin.integrate(model, q, dq, eps))[0] - measure(kin.integrate(model, q, dq, -eps))[0])/(2*eps)
    np.testing.assert_allclose(analytic, approx, atol=2.e-7, rtol=2.e-8)
    q[:, :3] += rng.normal(size=(len(q), 3))
    q[:, 3:7] = Rotation.random(len(q), rng=rng).as_quat(scalar_first=True)
    q[:, 19:22] += rng.normal(size=(len(q), 3))*.16
    np.testing.assert_allclose(measure(q)[0], err, atol=1.e-10)

def test_matched_shoulder_yaw_and_independent_fk_report():
    from roto.scale import axial
    from roto.scale.local import body_poses
    from roto.scale.spin import human_twist

    r = load_robot("unitree_g1")
    model = kin.load_model(r.model_path)
    data = mujoco.MjData(model)
    q = np.tile(r.bind_qpos, (181, 1))
    q[:, 2] = .81
    t = np.clip((np.arange(len(q))/120.-.4)/.55, 0., 1.)
    q[:, 24] = -.75+1.5*t**3*(10.+t*(-15.+6.*t))
    m = known(r, q, 120.).motion
    frames = []
    for pose in q:
        kin.forward(model, data, pose)
        frames.append(data.xmat[model.body("left_shoulder_yaw_link").id].reshape(3, 3).copy())
    # known() supplies the roll landmark for other tests. The human here must carry humeral yaw.
    m.frames[:, 16] = np.stack(frames)
    angles, _ = human_twist(m)
    assert 1.48 < np.abs(angles[:, 0]).sum() < 1.51
    report, values = axial.measure(model, m, q, *body_poses(r, q))
    assert report["worst"] < 1.e-10
    np.testing.assert_allclose(values["twist_robot"], angles, atol=1.e-10)


def test_moved_twist_elsewhere_is_a_rejection():
    from roto.scale.axial import migration

    before = np.zeros((240, 2))
    after = before.copy()
    before[145:, 0] = 1.86
    after[35:, 0] = 1.78
    assert migration(before, after, 120.)
    assert migration(before, before[:, ::-1], 120.)
    assert not migration(before, .55*after, 120.)
    assert not migration(before, np.roll(before, 5, axis=0), 120.)

def test_signed_excess_checks_all_subintervals_including_reversals():
    from roto.scale.axial import envelope, signed_migration

    rng = np.random.default_rng(125)
    x = np.cumsum(rng.normal(size=(381, 2)), axis=0)
    for fps in (30, 60, 120):
        brute = [np.abs(x[max(0, t-2*fps):t+1]-x[t]).max(axis=0) for t in range(len(x))]
        np.testing.assert_allclose(envelope(x, fps), brute)
    a = np.zeros((400, 2))
    # The total lengths match. Equal rotations in opposite directions have different net angles.
    b = a.copy()
    b[110:135, 0] = 1.8
    assert signed_migration(a, b, 120.)
    assert not signed_migration(b, np.roll(b, 5, axis=0), 120.)

def test_earlier_opposite_turn_cannot_hide_later_transferred_error():
    from roto.scale.axial import envelope, signed_migration

    for fps in (30, 60, 120):
        t = np.arange(1.8*fps+1)/fps
        def pulse(delay):
            u = np.clip((t-delay)/.35, 0., 1.)
            return .96*u**3*(10.-15.*u+6.*u**2)
        first, second = pulse(.2), pulse(1.05)
        old = np.stack([-2.*first, np.zeros(len(t))], axis=1)
        new = np.stack([-2.*second, np.zeros(len(t))], axis=1)
        assert (envelope(new, fps) <= envelope(old, fps)+1.e-6).all()
        assert signed_migration(old, new, fps)
        assert not signed_migration(old, old, fps)

def test_integrated_twist_matches_interval_sums_and_signed_cancellation():
    from roto.scale.spin import integrated_twist

    # Equal absolute travel in both arms. Only the left makes a sustained signed excursion.
    for fps in (30, 60, 120):
        n = round(.4*fps)
        rates = np.full((n, 2), 5.)
        rates[n//2:, 1] *= -1.
        valid = np.ones_like(rates, dtype=bool)
        val, grad, bound = integrated_twist(rates, valid, fps, 7.)
        np.testing.assert_allclose(val, .5*7.*1.4**2)
        np.testing.assert_allclose(grad[:, 0], 7.*1.4/fps)
        np.testing.assert_allclose(grad[:, 1], 0.)
        np.testing.assert_allclose(bound[:, 0], 7.*n/fps**2)
        valid[n//2, 0] = False
        assert integrated_twist(rates, valid, fps, 7.)[0] == 0.
        assert integrated_twist(rates[:-1], valid[:-1], fps, 7.)[0] == 0.


def test_integrated_twist_gradient_and_diagonal_bound():
    from roto.scale.spin import integrated_twist

    rng = np.random.default_rng(3479)
    rate = rng.normal(size=(193, 2)) * 2. + (3., -2.)
    valid = rng.random(rate.shape) > .005
    def score(x):
        return integrated_twist(x, valid, 120., 7.)

    value, grad, bound = score(rate)
    assert value > 0. and bound.min() >= 0.
    for direction in (np.ones_like(rate), rng.normal(size=rate.shape), rng.normal(size=rate.shape)):
        eps = 1.e-5
        plus, minus = score(rate+eps*direction), score(rate-eps*direction)
        np.testing.assert_allclose((plus[0]-minus[0])/(2.*eps), np.sum(grad*direction), rtol=1.e-7)
        assert ((plus[1]-minus[1])*direction).sum()/(2.*eps) <= (bound*direction**2).sum()+1.e-7
