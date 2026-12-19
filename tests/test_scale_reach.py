"""Check the conditional bound on real G1 poses and perturbed targets of known achievable error."""
import numpy as np

from roto import kin, load_robot
from roto.scale.local import body_poses
from roto.scale.reach import bound


def test_reach_is_conservative_under_rotation_and_translation():
    r = load_robot("unitree_g1")
    model = kin.load_model(r.model_path)
    rng = np.random.default_rng(512)
    q = np.tile(r.bind_qpos, (1000, 1))
    q[:, :3] = rng.normal(size=(len(q), 3))
    q[:, 3:7] = rng.normal(size=(len(q), 4))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 7:] = rng.uniform(*model.jnt_range[1:].T, size=(len(q), 29))
    p, R = body_poses(r, q)
    y = p[:, 12:14]
    base = (r, p[:, 0], R[:, 0], R[:, 1])
    np.testing.assert_allclose(bound(*base, y), 0., atol=1.e-10)
    noise = rng.normal(0., .30, y.shape)
    result = bound(*base, y+noise)
    assert (result > .10).sum() > 400
    assert np.max(result-np.linalg.norm(noise, axis=2)) <= 1.e-10
