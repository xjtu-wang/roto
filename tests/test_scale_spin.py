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
