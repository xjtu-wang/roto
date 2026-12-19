"""The auxiliary measurements use the reloaded pose and every source relationship event."""
import numpy as np

from roto import load_robot
from roto.quality.evidence import Evidence, Policy
from roto.scale.audit import enrich, stage_evidence
from roto.scale.counterfactual import known
from roto.scale.guard import ENDS
from roto.scale.local import body_poses


def test_known_fk_and_short_relationship_loss():
    r = load_robot("unitree_g1")
    q = np.tile(r.bind_qpos, (100, 1))
    q[:, 2] = .79
    target = known(r, q)
    m = target.motion
    ev = Evidence(m, r, Policy())
    ev.touch = [(0, 22, "hands")]
    p, rot = body_poses(r, q)
    goals = dict(rotations=target.rot, team=target.xyz)
    report = dict(supports=[], peaks=[], speed_peaks=[])
    values, touch = enrich(r, m, ev, goals, report, dict(actual=p[:, ENDS]), q, p, rot, "team")
    for name in ("own_base", "own_relative", "chest_deg", "wrist_deg", "highfreq", "touch"):
        np.testing.assert_allclose(values[name], 0., rtol=0., atol=1.e-8)
    assert len(touch) == 1 and len(values["touch"]) == 23
    assert stage_evidence(r, m, q, goals)["candidates"] == 0
