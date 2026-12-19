"""Decision gates and window isolation for the optional repair layer."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import conftest
from roto import load_robot
from roto.quality.accept import GUARDS, compare, windows
from roto.quality.constraints import Modules, Rows
from roto.quality.files import export
from roto.quality.refine import Refiner, constrained_step
from roto.quality.repair import retry_modules, trial_poses
from roto.quality.source import file_hash, read
from roto.quality.trajectory import difference
from roto.quality.verify import Verifier


def report(events):
    return dict(policy="fixed", clip="one", metrics=dict.fromkeys(GUARDS, 0.), peaks=[], supports=[], frames=90,
                source_orders=[], source_contacts=[], events=events)


def event(frame, value=2.):
    return dict(id=str(frame), start=frame - 1, stop=frame, peak=frame, value=value, part="foot",
                kind="ground", confidence=.95)


def test_moving_deleting_and_weakening_the_same_defect():
    a = report([event(25)])
    test = lambda y: compare(a, a, y, a["events"])["accepted"]  # noqa: E731
    assert not test(a)
    assert not test(report([event(20, 1.2)]))
    assert not test(report([event(25, 1.98)]))
    assert test(report([event(25, 1.25)]))
    assert test(report([]))
    wrong = report([])
    wrong["policy"] = "different"
    with pytest.raises(ValueError):
        test(wrong)


def test_cumulative_guard_and_window_merging():
    a = report([event(2), event(18), event(60)])
    b = deepcopy(a)
    b["metrics"]["end_p95_mm"] = 3.
    c = report([])
    c["metrics"]["end_p95_mm"] = 5.
    assert compare(b, b, c, b["events"])["accepted"]
    assert not compare(a, b, c, b["events"])["accepted"]
    w = windows(a, 30.)
    assert [(x["first"], x["last"]) for x in w] == [(0, 26), (51, 68)]
    contact = event(40)
    contact.update(kind="slip", evidence=dict(start=30, stop=80))
    assert windows(report([contact]), 30.)[0]["last"] == 88


def test_marginal_depth_crossing_and_longer_penetration_are_not_gains():
    e = dict(event(4, 1.04), evidence=dict(duration_s=.015))
    base = report([e])
    r = SimpleNamespace(samples=np.array([3., 3.5, 4.]), penetrations={("ground", 0): (np.array([0., .97, 0.]), {})})
    replay = SimpleNamespace(r=r, g=SimpleNamespace(names=["foot"]))
    v = compare(base, base, report([]), [e], replay=replay)
    assert not v["accepted"] and v["marginal"] == ["4"]
    longer = report([dict(e, value=.80, evidence=dict(duration_s=.025))])
    assert "longer:ground:foot" in compare(base, base, longer, [e])["reasons"]


def test_sparse_rows_share_a_contact_anchor():
    rows = Rows(6)
    rows.add([(0, np.eye(2)), (4, -np.eye(2))], [0., 0.], [0., 0.])
    rows.add([(2, np.eye(2)), (4, -np.eye(2))], [0., 0.], [0., 0.])
    m, _, _ = rows.build()
    np.testing.assert_allclose(m @ np.tile([.1, .2], 3), 0.)


def test_retracts_pose_in_tangent_space_and_enables_contact_after_regression():
    from roto import kin

    robot = load_robot("unitree_g1")
    model = kin.load_model(robot.model_path)
    q = np.tile(robot.bind_qpos, (4, 1))
    delta = np.zeros((4, model.nv))
    delta[1:3, [0, 4, 17]] = [.12, .7, -.9]
    goal = kin.integrate(model, q, delta)
    goal[:, 3:7] *= -1
    steps = list(trial_poses(model, q, goal, True))
    assert len(steps) == 3 and len(list(trial_poses(model, q, goal, False))) == 1
    for f, y in steps:
        np.testing.assert_allclose(difference(q, y), delta * f, atol=1e-12)
    attempts = [dict(targets=["id"], accepted=False, reasons=["new_or_moved:float:left_heel_inner"])]
    m = retry_modules("peak", attempts, ["id"])
    assert m.geometry and m.peaks and m.support and m.weight == .5
    assert not retry_modules("peak", attempts, ["other"]).support
    attempts[0]["reasons"] = ["phase:left_relative_lift"]
    assert retry_modules("support", attempts, ["id"]).preserve_lift


def test_sparse_qp_obeys_both_signs_equalities_and_timeout():
    pytest.importorskip("clarabel")
    from scipy import sparse

    A = sparse.eye(3, format="csc")
    g = np.array([5., -5., 9.])
    low, high = np.array([1., -np.inf, .3]), np.array([np.inf, 2., .3])
    q, status = constrained_step(A, g, A, low, high, np.inf)
    np.testing.assert_allclose(q, [1., 2., .3], atol=1e-6)
    assert status == "Solved"
    assert constrained_step(A, g, A, low, high, 0) == (None, "time_limit")
    low[2] = .4
    assert constrained_step(A, g, A, low, high, np.inf) == (None, "PrimalInfeasible")


def test_sqp_window_holds_exterior_and_does_not_create_hard_violations(tmp_path):
    pytest.importorskip("clarabel")
    f = conftest.write_fixture_bvh(tmp_path / "f.bvh")
    robot = load_robot("unitree_g1")
    motion = read(dict(dataset="boneseed", scene="flat", id="f", path=f.name, sha256=file_hash(f)),
                  tmp_path, robot, rig=conftest.RIG)
    q = np.tile(robot.bind_qpos, (len(motion.time), 1))
    q[:, 2] = .796
    path = tmp_path / "start.npz"
    export(path, q, motion, robot, {})
    v = Verifier(robot, motion)
    old = v.check(path)
    refiner = Refiner(v, old, 7, 12, Modules(True, True, True, True, True, endpoints=True))
    patch, log = refiner.solve(max_iter=2)
    assert any(h["accepted"] for h in log)
    assert len(refiner.tasks.anchors) > 0
    np.testing.assert_array_equal(patch[:7], v.r.q[:7])
    np.testing.assert_array_equal(patch[13:], v.r.q[13:])
    end = tmp_path / "end.npz"
    export(end, patch, motion, robot, {}, frozen=(path, 7, 12))
    check = v.check(end)
    assert not {e["kind"] for e in check["events"]} & {"velocity", "limit", "tendon", "ground", "self"}
    with np.load(end) as z, np.load(path) as b:
        np.testing.assert_array_equal(z["qpos"][:7], b["qpos"][:7])
        np.testing.assert_array_equal(z["qpos"][13:], b["qpos"][13:])
