"""Constant path and DP run on the same physical pose grid."""
import numpy as np

from roto import kin, load_robot
from roto.scale.counterfactual import known, staggered
from roto.scale.routes import circle, fan_path
from roto.scale.soft import SoftSolver
from roto.scale.study import PRESETS
from roto.scale.targets import LENGTHS


def test_circle_fan_and_unobservable_plane():
    shoulder = np.zeros((2, 3))
    wrist = np.array([[.26, 0., 0.], [.34, 0., 0.]])
    elbow = np.array([[.13, .12, 0.], [.18, .001, 0.]])
    a, b = (circle(shoulder, wrist, elbow, angle) for angle in (-1., 1.))
    assert a[0, 2] < -.1 and b[0, 2] > .1
    np.testing.assert_allclose([np.linalg.norm(a[0]), np.linalg.norm(wrist[0]-a[0])], LENGTHS)
    np.testing.assert_array_equal(b[1], elbow[1])


def test_path_coverage_and_selection():
    r = load_robot("unitree_g1")
    paths, result = staggered(r)
    cells = {(row["paths"], row["whole"]): row for row in result}
    assert cells[1, False]["max_error_rad"] > 2.
    assert cells[2, True]["max_error_rad"] > 2.
    assert cells[2, False]["max_error_rad"] < 1e-7
    assert cells[3, True]["max_error_rad"] < 1e-7
    assert cells[2, False]["objective"] < cells[2, True]["objective"]
    assert np.all(np.abs(np.diff(paths[:, :, 7:], axis=0))*120 < kin.velocity_limits(kin.load_model(r.model_path))[6:])


def test_actual_redundant_seeds_have_distinct_joints():
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (11, 1))
    q[:, 2] = .80
    q[:, 22:29] = [-.1, .45, -.2, .45, .1, 0., 0.]
    target = known(r, q)
    sv = SoftSolver(r, target, PRESETS["firm"])
    nodes = np.array([0, 5, 10])
    paths = [fan_path(sv, target, nodes, q[nodes], 0, a, target.rot[nodes]) for a in (-1.3, 1.3)]
    assert np.max(np.abs(paths[0][:, 22:29] - paths[1][:, 22:29])) > .4
    for p in paths:
        np.testing.assert_array_equal(p[:, 29:], q[nodes, 29:])
        assert sv.limit_violation(p[:, 7:]).max() <= 1.e-7


def test_high_confidence_on_wrong_stationary_branch_is_unsafe():
    from roto.scale.counterfactual import elbow_pair
    from roto.scale.guard import bend_discrepancy
    from roto.scale.motion import COSTS, MotionSolver
    r = load_robot("unitree_g1")
    truth, other = elbow_pair(r, n=41)
    target = known(r, truth)
    ref = target.xyz[:, [16, 18, 20]]
    collinear = ref.copy()
    collinear[:, 1] = .5 * (ref[:, 0] + ref[:, 2])
    np.testing.assert_array_equal(bend_discrepancy(ref, collinear), 0.)
    trust, delta = {}, {}
    for name in ("prior", "aware"):
        s = MotionSolver(r, target, COSTS[name], human=target.motion, seed=other)
        trust[name] = s.trust[20, 15]
        delta[name] = s.evaluate(other).merit(s.cfg) - s.evaluate(truth).merit(s.cfg)
    assert trust["prior"] > .99 and trust["aware"] < .1
    assert delta["prior"] < 0. < delta["aware"]
    matched = MotionSolver(r, target, COSTS["aware"], human=target.motion, seed=truth)
    assert matched.trust[20, 15] > .99


def test_positive_clearance_can_reverse_an_exact_fk_ranking():
    from roto.scale.controls import elbow_orbit
    from roto.scale.routes import choose, energies, rescore
    r = load_robot("unitree_g1")
    orbit = elbow_orbit(r)
    exact = known(r, np.tile(orbit[0], (41, 1)))
    solver = SoftSolver(r, exact, PRESETS["firm"])
    original = solver.margin.copy()
    nodes = np.arange(0, 41, 5)
    q = np.tile(orbit[[0, -1]], (len(nodes), 1, 1))
    costs = energies(solver, exact.motion, exact, nodes, q)
    small, penalties = rescore(solver, nodes, q, costs)
    np.testing.assert_array_equal(costs.edge, small.edge)
    np.testing.assert_array_equal(costs.triple, small.triple)
    np.testing.assert_array_equal(solver.margin, original)
    np.testing.assert_array_equal(penalties[..., 2], 0.)
    for whole in (False, True):
        np.testing.assert_array_equal(choose(costs, 2, whole).pick, 1)
        np.testing.assert_array_equal(choose(small, 2, whole).pick, 0)
