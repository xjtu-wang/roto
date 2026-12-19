"""Exhaustive and kinematic checks of the experimental search."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import conftest
from roto import Solver, SqpConfig, load_robot
from roto.quality.search import Costs, cheapest, motion_terms
from roto.quality.selection import choose, distinct, generate, score
from roto.quality.trajectory import acceleration, canonical, difference, velocities


@pytest.mark.parametrize("n,k", [(1, 1), (1, 3), (2, 2), (3, 2), (5, 3)])
def test_dp_and_constant_pass_match_exhaustive_search(n, k):
    rng = np.random.default_rng(180)
    for _ in range(6):
        node = rng.random((n, k))
        edge = rng.random((n - 1, k, k))
        edge[edge > .82] = np.inf
        c = Costs(node, edge, rng.random((max(0, n - 2), k, k, k)))
        for whole in (True, False):
            opt = min(c.value(np.asarray(p)) for p in product(range(k), repeat=n) if not whole or len(set(p)) == 1)
            route = cheapest(c, whole=whole)
            assert route.cost == pytest.approx(opt)
            if np.isfinite(opt):
                assert c.value(route.pick) == pytest.approx(opt)
            else:
                assert route.pick is None and route.first_break is not None


def test_cut_and_zero_switch_cost():
    node = np.array([[0., 2.], [3., 0.], [0., 3.]])
    c = Costs(node, np.zeros((2, 2, 2)), np.zeros((1, 2, 2, 2)))
    assert cheapest(c).pick.tolist() == [0, 1, 0]
    assert cheapest(c, whole=True).cost == 3
    for i in (1, 0):
        c.edge[i] = np.inf
        assert cheapest(c).first_break == i + 1
    c.node[0] = np.inf
    assert cheapest(c).first_break == 0


def test_quaternion_sign_nonuniform_time_and_finite_hinge_crossing():
    q = np.zeros((3, 8))
    q[:, 3:7] = Rotation.from_euler('Z', [[179.], [181.], [187.]], degrees=True).as_quat(scalar_first=True)
    q[1, 3:7] *= -1
    q[:, 7] = [-3.05, 3.05, 3.05]
    p = canonical(q)
    assert np.all((p[1:, 3:7] * p[:-1, 3:7]).sum(1) > 0)
    stamps = np.array([0., .1, .4])
    v = velocities(p, stamps)
    np.testing.assert_allclose(v[:, 5], np.deg2rad(20.))
    assert v[1, 6] == pytest.approx(61.)
    assert abs(difference(q[0], q[1], [0])[-1]) < .2
    assert acceleration(v[1:], np.diff(stamps))[0, 6] == pytest.approx(-305.)
    edge, triple = motion_terms(p[:, None], stamps, np.array([12.]), np.ones(7))
    assert np.isinf(edge[0, 0, 0]) and triple[0, 0, 0, 0] > 100
    assert cheapest(Costs(np.zeros((3, 1)), edge, triple)).first_break == 1
    with pytest.raises(ValueError, match="timestamp"):
        velocities(q, np.array([0., .1, .1]))
    assert distinct({"a": q, "b": p})[0] == ["a"]


def test_native_pose_remains_available_on_real_g1_ik(tmp_path):
    p = conftest.fixture_problem(tmp_path, load_robot("unitree_g1"))
    sv = Solver(p, SqpConfig(max_iter=1))
    bank = generate(sv)
    c = score(sv, bank.q, np.arange(sv.T) / sv.fps)
    routes, diag = choose(sv, bank)
    assert routes["v1b"].cost <= routes["v1a"].cost + 1e-10
    assert routes["v1a"].cost <= c.value(np.zeros(sv.T, dtype=int)) + 1e-10
    assert diag["first_break"] is None and "native" in bank.names
    for route in routes.values():
        q = bank.q[np.arange(sv.T), route.pick]
        Solver(p, sv.cfg).refine(q)
