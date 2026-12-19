"""SO(3) increments, whole-trajectory SQP rows and true versus spurious returns."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin
from roto.g1.wrist import WristSolver, increments, inverse_left_jacobian
from roto.scale.counterfactual import known
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.study import robot


@pytest.mark.parametrize("theta", [0., 1.e-9, .006, .081, 1.5, np.pi-.0001])
def test_inverse_left(theta):
    direction = np.array([1., -2., 3.])
    x = np.array([3., 4., 0.]) * theta / 5
    def test(eps):
        return (Rotation.from_rotvec(eps*direction) * Rotation.from_rotvec(x)).as_rotvec()
    expected = (test(1.e-7)-test(-1.e-7))/2.e-7
    np.testing.assert_allclose(inverse_left_jacobian(x) @ direction, expected, atol=2.e-8)


def path(n, fps):
    q = np.tile(robot().bind_qpos, (n, 1))
    t = np.arange(n) / fps
    q[:, 2] = .8
    q[:, 0] += t
    q[:, 3] = np.cos(1.5*t)
    q[:, 6] = np.sin(1.5*t)
    q[:, 19] = .1*np.sin(3*t)
    return q, t


def solver(m, q, weight=.35, tracking=True):
    return WristSolver(robot(), m, COSTS["glide"], human=m.motion, seed=q, weight=weight, tracking=tracking)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_shared_turn_constant_spin_and_static(fps):
    q, t = path(fps+1, fps)
    q[:, 28] += t
    m = known(robot(), q, fps)
    s = solver(m, q)
    np.testing.assert_allclose(np.linalg.norm(s.rate.target[:, 0], axis=-1), 1., atol=2.e-12)
    np.testing.assert_allclose(s.rate.target[:, 1], 0., atol=2.e-12)
    s.assemble(q, .1)
    np.testing.assert_allclose(s.rate.apply(.35, None), 0., atol=1.e-12)
    np.testing.assert_allclose(s.rate.angular[..., :15], 0., atol=1.e-12)
    np.testing.assert_allclose(s.rate.angular[..., 18:21], 0., atol=1.e-12)
    assert s.rate.apply(.35, None) < 1.e-10
    d = solver(m, q, tracking=False)
    d.evaluate(q)
    assert d.rate.apply(.35, None) == pytest.approx(.5*.35*fps)


@pytest.mark.parametrize("joint", [26, 27, 28, 33, 34, 35])
def test_genuine_reversal_and_artificial_reversal(joint):
    q, t = path(121, 120)
    other = q.copy()
    other[:, joint] += .6*np.sin(np.pi*t)**2
    for source, expected_low in [(q, False), (other, True)]:
        m = known(robot(), source)
        s = solver(m, q)
        s.evaluate(other)
        cost = s.rate.apply(.35, None)
        if expected_low:
            assert cost < .05
        else:
            assert cost > 30
        # The orientation returns to its starting value in the chest frame.
        _, net = increments(s.rate.observed[[0, -1]])
        np.testing.assert_allclose(net, 0., atol=1.e-12)


@pytest.mark.parametrize("tracking", [True, False])
def test_stage_derivative(tracking):
    q, t = path(16, 120)
    q[:, 27] += t
    q[:, 23] = 1.82
    m = known(robot(), q)
    s, base = solver(m, q, tracking=tracking), solver(m, q, 0.)
    rng = np.random.default_rng(481)
    q[:, 22:] += rng.normal(scale=.02, size=q[:, 22:].shape)
    stages, _, _ = s.assemble(q, .1)
    ref, _, _ = base.assemble(q, .1)
    for _ in range(5):
        dq = rng.normal(size=(len(q), s.nv))
        predicted = 0.
        for i, (a, b) in enumerate(zip(stages[:-1], ref[:-1])):
            n = 0 if b.con_grad is None else len(b.con_grad)
            assert len(a.con_grad) == n+6
            assert (a.con_curv[n:] == .35).all()
            def edge(z):
                return z.con_grad @ (z.con_C @ dq[i] + z.con_D @ dq[i+1])
            predicted -= edge(a) - edge(b)
        def gain(h):
            x = kin.integrate(s.model, q, dq, h)
            return s.evaluate(x).f - base.evaluate(x).f
        eps = 1.e-6
        assert predicted == pytest.approx((gain(eps)-gain(-eps))/(2*eps), rel=1.e-7, abs=1.e-5)


def test_off_means_identity():
    q, t = path(17, 120)
    m = known(robot(), q)
    old = MotionSolver(robot(), m, COSTS["glide"], human=m.motion, seed=q, max_iter=16)
    s = solver(m, q, 0.)
    assert s.rate is None
    a, _, ta = old.assemble(q, .1)
    b, _, tb = s.assemble(q, .1)
    assert ta.f == tb.f
    for orig, current in zip(a,b):
        for name in ("g", "H", "con_C", "con_D", "con_grad", "con_curv"):
            np.testing.assert_array_equal(getattr(orig, name), getattr(current, name))
    with pytest.raises(ValueError):
        solver(m, q, -2.)

@pytest.mark.parametrize("sigma", [0., -1., np.inf, np.nan])
def test_sigma_validation(sigma):
    q, _ = path(20, 120)
    m = known(robot(), q)
    with pytest.raises(ValueError):
        WristSolver(robot(), m, COSTS["glide"], human=m.motion, seed=q, sigma_s=sigma)


def test_longer_smoother_only_affects_target():
    q, t = path(120, 120)
    q[:, 27] += t + .12*np.sin(t*16*np.pi)
    m = known(robot(), q)
    a = solver(m, q)
    b = WristSolver(robot(), m, COSTS["glide"], human=m.motion, seed=q, sigma_s=.040)
    sa, _, _ = a.assemble(q, .1)
    sb, _, _ = b.assemble(q, .1)
    np.testing.assert_array_equal(a.rate.observed, b.rate.observed)
    np.testing.assert_array_equal(a.rate.angular, b.rate.angular)
    np.testing.assert_allclose(a.rate.target.sum(0), b.rate.target.sum(0), atol=1.e-11)
    assert b.rate.target[:, 0].std() < a.rate.target[:, 0].std()
    for u,v in zip(sa,sb):
        for name in ("g", "H", "con_C", "con_D", "con_curv"):
            np.testing.assert_array_equal(getattr(u, name), getattr(v, name))
