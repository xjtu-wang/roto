import draw
import pytest


def test_size_and_prior_exclusions(monkeypatch):
    assert sum(n for _, _, n, _ in draw.POOLS) == 96
    monkeypatch.setattr(draw, "POOLS", (("bones", "branch", 2, "reach.*"),))
    index = {"bones": {"old": "reaching", "a": "reach1", "b": "reach1", "c": "reach2", "d": "reach2"}}
    first = draw.candidates(index, [{"member": "old"}])
    assert {x["member"] for x in first} == set("abcd")
    assert {x["action"] for x in first[:2]} == {"reach1", "reach2"}
    assert [x["rank"] for x in first] == [1, 2, 3, 4]
    assert draw.candidates({"bones": dict(reversed(index["bones"].items()))}, [{"member": "old"}]) == first
    with pytest.raises(ValueError, match="not enough"):
        draw.candidates(index, first)
