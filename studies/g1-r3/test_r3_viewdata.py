import base64
import json

import numpy as np
import pytest
import r3_viewdata as view
import retarget
from test_r3_entry import fixture, setup


def test_signed_coordinates_are_display_only():
    a = np.array([1.01249, -.7, 1.00051, -.4472])
    assert np.frombuffer(base64.b64decode(view.pack(a)), dtype="<i2").tolist() == [1012, -700, 1001, -447]
    for x in [np.inf, np.nan, 35., -34.]:
        with pytest.raises(ValueError):
            view.pack([x])


def test_one_file_per_recording_contains_every_candidate(tmp_path, monkeypatch):
    setup(monkeypatch)
    retarget.main([*fixture(tmp_path, jump=True), "--profile", "both", "--benchmark"])
    out = tmp_path/"review"
    view.export(tmp_path/"result", out, preregistered=False)
    data = json.loads((out/"clip.js").read_text().split("(", 1)[1].strip()[:-2])
    assert len(data["alias"]) == 18 and data["count"] == 20
    assert len(data["methods"]) > 6
    for approach, trace in data["alias"].items():
        method = data["methods"][trace]
        assert method["row"]["code"] == trace
        assert len(base64.b64decode(method["chart"])) == 20*8*2
        assert len(base64.b64decode(method["body"])) == 20*21*3*2
        assert method["row"]["scale"] == ("team" if approach.startswith("T") else "r3")
    assert "private" not in str(data)
