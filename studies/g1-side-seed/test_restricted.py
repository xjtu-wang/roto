"""The arm-only step is the exact restricted quadratic model, including temporal rows."""
from argparse import Namespace

import numpy as np
import pytest
import restricted as rs
from test_experiment import run as recorded

from roto import ocp
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.scale import audit, counterfactual, pipeline, review, tables

run = recorded


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_arm_qp_algebra_and_step(side, adaptive):
    robot = rs.robot()
    h, _ = counterfactual.elbow_pair(robot, n=25)
    plan = counterfactual.known(robot, h)
    q = h.copy()
    cols = rs.exp.columns(side)
    q[:, cols[0]] += .035 * np.sin(np.arange(len(q))*.33)
    sv = rs.ArmOnly(robot, plan, rs.COSTS["glide"], human=plan.motion, seed=q, side=side, max_iter=2)
    if not adaptive:
        sv.temporal = None
    stages, c, terms = sv.assemble(q, .12)
    lam = sv.temporal if adaptive else sv.lam
    prob = ocp.OcpProblem(stages, c, lam, sv.hinge_dof, .12)
    sub = rs.reduced(prob, cols-1)
    assert sub.nv == 7
    rng = np.random.default_rng(255)
    for _ in range(6):
        d = np.zeros_like(c)
        d[:, cols-1] = rng.uniform(-.03, .03, (len(q), 7))
        np.testing.assert_allclose(ocp.model_decrease(prob, d),
                                   ocp.model_decrease(sub, d[:, cols-1]), atol=1.e-8, rtol=1.e-10)
    step = sv.step_qp(stages, c, .12)
    assert step.status == 0 and step.pred > 0
    assert not np.any(np.delete(step.dq, cols-1, axis=1))
    np.testing.assert_allclose(ocp.model_decrease(prob, step.dq), step.pred, atol=1.e-7)
    assert np.max(abs(step.dq[:, cols-1])) <= .12+1e-8
    path, _ = sv.refine(q)
    np.testing.assert_allclose(np.delete(path, cols, axis=1), np.delete(q, cols, axis=1), atol=1.e-14, rtol=0.)
    assert sv.evaluate(path).merit(sv.cfg) <= terms.merit(sv.cfg)+1e-5
    for bad in [[], [0], [6, 6]]:
        with pytest.raises(ValueError, match="distinct"):
            rs.reduced(prob, np.asarray(bad))


def test_triggered_full_pair_and_same_body_control(run, tmp_path, monkeypatch):
    out = tmp_path/"restart"
    monkeypatch.setattr(rs, "versions", lambda _: dict(git_dirty=False, git_commit="stub"))
    generated = rs.main([str(run), str(out), "--workers", "2"])
    assert {r["method"] for r in generated} == set(rs.TAGS)
    record, = load(out/"manifest.json")
    args = Namespace(out=out, cfg=pipeline.REGULAR, version=dict(git_dirty=False, git_commit="stub"),
                     label="review", review="review", pairs=[("team", m) for m in rs.TAGS])
    folder = out/"clip/team"
    with np.load(run/"clip/team/glide-lm-stages.npz") as reference:
        base = reference["refined"]
    with np.load(run/"clip/team/glide-r3-arms-stages.npz") as alternate:
        r3 = alternate["initial"]
    for name, (mode, side) in rs.TAGS.items():
        meta = load(folder/(name+".json"))
        assert meta["output_sha256"] == file_hash(folder/(name+".npz"))
        cols = rs.exp.columns(side)
        expected = base.copy()
        if mode != "repeat":
            expected[:, cols] = r3[:, cols]
        with np.load(folder/(name+"-stages.npz")) as z:
            np.testing.assert_array_equal(z["initial"], expected)
            if mode != "free":
                np.testing.assert_allclose(np.delete(z["refined"], cols, 1), np.delete(base, cols, 1),
                                           atol=1e-13, rtol=0.)
        review.review(record, "team", name, args)
    args.label = "audit"
    assert audit.run(record, args)["measured"] == 6
    for name in rs.TAGS:
        row, _, _ = tables.read_record(out, record, "team", name)
        assert row["method"] == "team/"+name
    assert all(item["reused"] for item in rs.main([str(run), str(out)]))
    with (folder/"glide-hold-right.npz").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(FileExistsError, match="changed restricted"):
        rs.main([str(run), str(out)])
