"""Admission requires a dense independent replay, a matching chain of custody and intact frozen poses."""
import json

import numpy as np
import pytest

from roto.quality.accept import GUARDS
from roto.quality.library import admitted, check_history
from roto.quality.source import file_hash


def test_admission_interlocks():
    record = dict(status="pass", source_floor_known=True, events=[], clip="fixture", policy="p",
                  metrics=dict.fromkeys(GUARDS, 0.), peaks=[], supports=[])
    assert admitted(record, record, record, False)
    assert not admitted(record, record, record, True)
    assert not admitted(record, record, dict(record, status="failed"), False)
    assert not admitted(record, dict(record, source_floor_known=False), record, False)
    assert not admitted(dict(record, events=[{"kind": "branch"}]), record, record, False)
    assert not admitted(record, dict(record, metrics={**record["metrics"], "end_p95_mm": 8.}), record, False)


def test_verify_accepted_poses_and_rollback(tmp_path):
    base, child = tmp_path / "v0.npz", tmp_path / "try-01.npz"
    q = np.zeros((16, 36))
    np.savez(base, qpos=q)
    check_history(base, tmp_path, dict(attempts=[{"accepted": False}], retained=base.name, final_hash=file_hash(base)))

    def attempt():
        info = json.dumps(dict(parent_sha256=file_hash(base), window=[6, 11]))
        np.savez(child, qpos=q, info=info)
        sha = file_hash(child)
        step = dict(accepted=True, file=child.name, first=6, last=11, sha256=sha)
        return dict(attempts=[step], retained=child.name, final_hash=sha)

    q[6:12, 1] = .01
    check_history(base, tmp_path, attempt())
    q[12, 1] = 1e-7
    with pytest.raises(ValueError, match="exterior"):
        check_history(base, tmp_path, attempt())
