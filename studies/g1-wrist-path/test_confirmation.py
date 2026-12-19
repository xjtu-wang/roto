from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def confirm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    import confirmation

    return confirmation


def test_balanced_grid(confirm):
    plan = confirm.protocol()
    assert plan["primary"] == "team/quadratic-track40"
    methods = plan["grid"]
    assert len(methods) == 6
    for left, right in (("glide-lm", "glide-no-soft-lm"), ("wrist-track", "quadratic-track"),
                        ("wrist-track40", "quadratic-track40")):
        row, other = methods[left], methods[right]
        assert row["cost"]["tracking"].pop("floor") == .08
        assert other["cost"]["tracking"].pop("floor") == 1.
        assert row == other
    assert sum(map(len, plan["pools"].values())) == 24


def test_ranked_disjoint_and_repeatable(confirm, monkeypatch):
    monkeypatch.setattr(confirm, "POOLS", {"bones": ("up", "down"), "lafan": ("turn",)})
    ix = {"bones": {**{f"a{i}": "up" for i in range(9)}, "b": "down"}, "lafan": {"z": "turn"}}
    rows = confirm.ranked(ix, [{"member": "a0"}])
    assert len(rows) == 6 and not any(r["member"] == "a0" for r in rows)
    assert confirm.ranked({a: dict(reversed(x.items())) for a, x in ix.items()}, [{"member": "a0"}]) == rows
    assert (rows[-1]["start"], rows[-1]["count"]) == (240, 240)
    with pytest.raises(ValueError, match="empty"):
        confirm.ranked(ix, [{"member": "b"}])


def test_initial_and_previous_overlap(confirm, monkeypatch, tmp_path):
    from argparse import Namespace

    monkeypatch.setattr(confirm, "POOLS", {"bones": ("a", "b")})
    monkeypatch.setattr(confirm.study, "robot", lambda: None)
    arrays = {"old": 0., "a0": .011, "a1": .013, "b0": .014, "b1": .030}
    monkeypatch.setattr(confirm, "read", lambda entry, *args, **kw:
                        Namespace(joints=arrays[entry["id"]], source=Namespace(fps=120)))
    monkeypatch.setattr(confirm, "windows", lambda value, fps: [np.array([[value]]), np.array([[-value]])])
    confirm.dump(tmp_path/"old.json", [{"id": "old"}])
    opts = Namespace(history=[tmp_path/"old.json"], rig=None, smplx=None, out=tmp_path)
    rows = [dict(id=x, dataset="boneseed", group=x[0], path=x) for x in arrays if x != "old"]
    result = confirm.isolate(opts, rows)
    assert [r["id"] for r in result] == ["a1", "b1"]
    logs = confirm.load(tmp_path/"selection.json")
    assert [x["keep"] for x in logs] == [False, True, False, True]
    assert logs[0]["other"] == "old" and logs[2]["other"] == "a1"
