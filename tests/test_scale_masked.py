import csv

import pytest

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.scale.masked import ordering, plan


def test_randomized_order_balanced_by_recording_source():
    rows = [dict(id=f"{g}-{i}", dataset=g) for g, n in (("a", 18), ("b", 12), ("c", 9)) for i in range(n)]
    chosen = ordering(rows)
    assert chosen == ordering(rows[::-1])
    assert chosen != ordering(rows, seed=1)
    for tag in "abc":
        assert abs(sum(2*flip-1 for name, flip in chosen if name.startswith(tag))) <= 1
    for name in ("..", "/bad", "a-0", "a/b"):
        with pytest.raises(ValueError):
            ordering([*rows, dict(id=name, dataset="a")])


def test_blind_views_subset_replay_and_tamper(tmp_path):
    run, dest = tmp_path/"run", tmp_path/"counterbalanced"
    methods = ["team/hierarchy", "team/selected"]
    tags = [f"test-{i}" for i in range(4)]
    dump(run/"settings.json", dict(methods=methods, ids=tags))
    for k in tags:
        root = run/k
        (root/"team").mkdir(parents=True)
        (root/"human.npz").write_bytes(k.encode())
        r = dict(id=k, dataset="test")
        h = file_hash(root/"human.npz")
        dump(root/"input.json", dict(input_record=r, human_sha256=h))
        for m in methods:
            path = root/(m+".npz")
            path.write_bytes((m+k).encode())
            dump(root/(m+".json"), dict(input_record=r, source_hash=h, scale="team", method=m.split("/")[1],
                                        output_sha256=file_hash(path)))
    args = dict(batches=3, views=["front", "side"])
    sheet = dest/"ratings.csv"
    full = plan(run, dest, **args)
    with sheet.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and all("team/" not in str(row) for row in rows)
    jobs = sum((load(path) for path in sorted(dest.glob("batch-*.json"))), [])
    assert len(jobs) == 8
    for job in jobs:
        tag = job["out"].split("/")[0]
        assert job["labels"] == ["A", "B"]
        for field, side in zip(("first", "second"), ("a", "b")):
            assert (dest/job[field]).resolve() == run/tag/(full["key"][tag][side]+".npz")
    subset = plan(run, tmp_path/"one", ids=tags[:1])
    assert subset["key"][tags[0]] == full["key"][tags[0]]
    sheet.write_text("existing review")
    assert plan(run, dest, **args) == full
    assert sheet.read_text() == "existing review"
    with pytest.raises(FileExistsError):
        plan(run, dest, seed=123)
    with pytest.raises(ValueError):
        plan(run, dest, ids=["missing"])
    (run/tags[0]/(methods[0]+".npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="export mismatch"):
        plan(run, tmp_path/"two")

def test_partition_and_reserved_names():
    from roto.scale.tables import subsets

    r = [dict(id="x", dataset="amass", group="all"), dict(id="y", dataset="lafan", group="amass")]
    a = subsets(r, {"x": "all", "y": "walk"})
    assert a["all"] == [0, 1] and a["amass"] == [0] and a["lafan"] == [1]
    assert a["group/all"] == a["cohort/all"] == [0]
    assert a["group/amass"] == a["cohort/walk"] == [1]
    for bad in ({"x": "all"}, {"x": "x", "y": " "}, dict(x="x", y="y", z="z"), []):
        with pytest.raises(ValueError):
            subsets(r, bad)
