"""The prominence loss observes both bases and the peak without a dense trajectory Hessian."""
from types import SimpleNamespace

import numpy as np
import pytest

from roto import kin, load_robot
from roto.quality.evidence import Peak, phase_curves, smooth
from roto.quality.replay import sole_samples
from roto.scale.counterfactual import known
from roto.scale.local import body_poses
from roto.scale.motion import COSTS, MotionSolver
from roto.scale.salience import Contrast, Prominence, hinge, stencil


@pytest.mark.parametrize("fps", [30., 60., 120.])
def test_source_stencil_nearest_and_banded_majorant(fps):
    rng = np.random.default_rng(1987)
    x = rng.normal(size=70)
    for a, b in [(0, 69), (7, 4), (27, 68)]:
        ix, c = stencil(len(x), fps, a, b)
        y = smooth(x, fps)
        np.testing.assert_allclose(c @ x[ix], y[a]-y[b], atol=1.e-12)
        term = Contrast("left_hand", ix, c, 1.+y[a]-y[b], 3., a, b)
        value, g, H = hinge(x, term)
        np.testing.assert_allclose(value, 1.5)
        for _ in range(10):
            dx = rng.normal(size=len(x))
            after = hinge(x+dx, term)[0]
            assert after <= value + g@dx[ix] + .5*H@dx[ix]**2 + 1.e-11
        np.testing.assert_allclose(hinge(x+1.e3, term)[0], value, atol=1.e-11)
        assert hinge(x+1.e4*np.eye(len(x))[a], term)[0] == 0.


def test_all_spatial_signals_match_replayed_g1_and_directional_derivative():
    r = load_robot("unitree_g1")
    n, fps = 61, 60.
    t = np.arange(n)/fps
    q = np.tile(r.bind_qpos, (n, 1))
    q[:, 2] = .88
    q[:, 11] = -.26
    q[:, 12] = .03
    true = q.copy()
    w = np.sin(np.pi*t)**4
    true[:, 2] -= .21*w
    true[:, 22] -= 1.4*w
    true[:, 25] -= .9*w
    true[:, 9] -= 1.7*w
    true[:, 10] += 1.6*w
    plan = known(r, true, fps)
    model = kin.load_model(r.model_path)
    kinds = ["squat", "left_lift", "left_relative_lift", "left_hand", "left_reach"]
    events = SimpleNamespace(peaks=[Peak(k, 30, 0, 60, .12) for k in kinds])
    loss = Prominence(r, model, events, plan, 1.e4)
    # Some features can decrease in the reference pose. Exercise every measurement in this Jacobian check.
    ix, c = stencil(n, fps, 30, 0)
    loss.terms = [Contrast(k, ix, c, .1, 5.e3, 30, 0) for k in kinds]
    loss.sample = [set(kinds) for _ in t]
    loss.trace = {k: np.zeros(n) for k in kinds}
    loss.jac = {k: np.zeros((n, model.nv)) for k in kinds}
    rng = np.random.default_rng(65)
    dq = rng.normal(size=(n, model.nv))
    a = MotionSolver(r, plan, COSTS["peaks"], human=plan.motion)
    assert a.prominence.terms and {e.kind for e in a.prominence.terms} >= {"left_hand", "squat"}
    a.prominence = loss
    q[:, 22] -= .24*w
    q[:, 25] += .18*w
    a.assemble(q, .1)
    p, rot = body_poses(r, q)
    feet = p[:, 6:8, None] + np.einsum("tfij,fkj->tfki", rot[:, 6:8], sole_samples(r))
    curves = phase_curves(feet, p[:, 2:4].mean(1), p[:, 8:10], p[:, 12:14], t)
    for name in kinds:
        np.testing.assert_allclose(loss.trace[name], curves[name], atol=1.e-10)
    stages = [SimpleNamespace(g=np.zeros(model.nv), H=np.zeros((model.nv, model.nv))) for _ in t]
    assert loss.apply(stages) > 0.
    predicted = sum(s.g@v for s, v in zip(stages, dq))
    def f(h):
        a.evaluate(kin.integrate(model, q, dq, h))
        return loss.apply(None)
    np.testing.assert_allclose((f(1.e-6)-f(-1.e-6))/2.e-6, predicted, atol=2.e-5)


def test_an_already_high_peak_is_not_driven_up_by_insufficient_return():
    from roto.scale.salience import contrasts

    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (151, 1))
    q[:, 2] = .8
    plan = known(r, q, 120.)
    plan.xyz[:, 20, 2] = plan.xyz[:, 16, 2] - .32
    plan.xyz[45:105, 20, 2] += .16
    events = SimpleNamespace(peaks=[Peak("left_hand", 75, 10, 140, .16)])
    signal = plan.xyz[:, 20, 2] - plan.xyz[:, 16, 2] + .05
    signal[45:105] -= .04
    coupled = contrasts(events, plan, sole_samples(r), 12.e3)
    assert sum(hinge(signal, c)[0] for c in coupled) > 0.
    high, a, b = contrasts(events, plan, sole_samples(r), 12.e3, separate=True)
    assert hinge(signal, high)[0] == 0.
    for c in (a, b):
        cost, grad, _ = hinge(signal, c)
        assert cost > 0. and grad.sum() > 0.
    # A one-frame sample at either end is correctly extended, never zero padded.
    for k in (0, 150):
        frames, coeff = stencil(len(q), 120., k)
        assert coeff @ signal[frames] == pytest.approx(smooth(signal, 120.)[k])
