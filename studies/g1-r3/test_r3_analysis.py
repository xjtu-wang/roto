"""Analysis regressions with missing support evidence, changing visibility and independent FK."""
import csv
import itertools
from zipfile import ZipFile

import numpy as np
import pytest
import r3_analysis as analysis
import r3_certify as cert
import r3_statistics as stats
import r3_viewdata as view
import retarget
from reader import build, verify
from test_r3_entry import fixture, setup

from roto.quality.files import dump, load
from roto.quality.source import file_hash


def paired_rows(x, y, key):
    return [{"T": {"clip": str(i), key: a}, "C": {"clip": str(i), key: b}}
            for i, (a, b) in enumerate(zip(x, y, strict=True))]


def test_conditioned_median_direction_and_missing():
    data = paired_rows([2, 30, 40, None, 5], [15, 3, 25, 2, None], "slide95")
    r = stats.compare(data, "T", "C", "slide95", "all")
    assert (r["population"], r["n"], r["n_before"], r["n_after"]) == (5, 3, 4, 4)
    assert (r["estimate"], r["better"], r["worse"]) == (-15., 2, 1)
    assert r["worst"] == "0"
    missing = stats.compare(data[-2:], "T", "C", "slide95", "all")
    assert missing["n"] == 0 and "estimate" not in missing
    assert stats.interval([]) == (None, None)


@pytest.mark.parametrize("key", ["peakRatio", "fastBias", "elbowStrictValid", "handExtra"])
def test_descriptive_metrics_do_not_vote(key):
    r = stats.compare(paired_rows([0., 2.], [2., 1.], key), "T", "C", key, "all")
    assert r["direction"] == "descriptive" and "better" not in r and "worse" not in r


def test_flags_and_bootstrap_recomputed():
    pairs = paired_rows([1, 1, 0, 0, 0], [1, 0, 0, 1, 1], "released")
    r = stats.compare(pairs, "T", "C", "released", "all")
    assert (r["better"], r["worse"], r["retained"], r["neither"]) == (2, 1, 1, 1)
    assert r["estimate"] == .2
    g = np.random.default_rng(197705)
    delta = np.array([0., -1., 0., 1., 1.])
    x = g.choice(delta, size=(10000, len(delta)))
    np.testing.assert_allclose(np.percentile(x.mean(axis=1), [2.5, 97.5]), [r["low"], r["high"]])
    pairs[2]["C"]["clip"] = "unpaired"
    with pytest.raises(ValueError, match="unaligned"):
        stats.compare(pairs, "T", "C", "released", "all")


def test_splits_require_symmetric_accuracy_and_independent_t_selection():
    ids = []
    for i, (t, x, y) in enumerate(itertools.product([True, False], repeat=3)):
        ids.append({m: dict(dataset="test", group="group", own10=v, screened=v, released=v, strict10=v,
                            simultaneous10=v, wrist95=2. if v else 12., ankle95=3., clip=i)
                    for m, v in (("T", t), ("B40_full", x), ("Q40_full", y))})
    data = stats.splits(ids, "Q40_full", "B40_full")
    assert [r["T"]["clip"] for r in data["both_own10"]] == [0, 4]
    assert len(data["triple_own10"]) == 1 and len(data["T_released"]) == 4
    assert len(data["error_diff_2mm"]) == 4


def test_unchanged_trajectory_versus_shifted_target():
    z = np.zeros((10, 4, 3))
    move = np.array([.1, -.2, .3])
    p = dict(actual=z, baseXYZ=z[:, 0], ownXYZ=z, ownBaseXYZ=z[:, 0])
    q = dict(p, ownXYZ=z+move, ownBaseXYZ=z[:, 0]+move)
    out = analysis.landmarks(p, q)
    assert out["mappingW95"] == pytest.approx(1000.*np.linalg.norm(move))
    assert out["mappingrelA95"] == 0. and out["exportW95"] == 0.


def test_visibility_is_not_a_repair():
    v = np.zeros((6, 4), dtype=bool)
    v[:5, 0] = True
    angle = np.zeros_like(v, float)
    angle[:4, 0] = 101.
    old = dict(swivel=angle, observable=v, elbowVectors=np.ones((6, 2, 3)))
    new = dict(old, swivel=angle.copy(), observable=~v)
    new["observable"][2:, 0] = True
    new["swivel"][:, 0] = [101., np.nan, 92., 16., 95., 96.]
    d = analysis.masks(old, new, 0)
    assert (d["common_before"], d["common_after"], d["added"], d["common_persistent"]) == (2, 2, 1, 1)
    assert (d["lost_visibility"], d["lost_still_opposite"], d["lost_unobservable"]) == (2, 1, 1)
    assert d["new_visibility"] == 1
    case = next(analysis.cases("test", "a", "b", old, new))
    assert case["start"] == 2 and case["stop"] == 3
    new["observable"][1, 0] = True
    with pytest.raises(ValueError, match="observability"):
        analysis.masks(old, new, 0)


def test_analysis_real_export_and_independent_certification(tmp_path, monkeypatch):
    setup(monkeypatch)
    retarget.main([*fixture(tmp_path, jump=True), "--profile", "both", "--benchmark"])
    out, dest, verified = tmp_path/"result", tmp_path/"evidence", tmp_path/"packs"
    analysis.summarize(out, dest, workers=1, preregistered=False, draws=10)
    cert.certify(out, verified, workers=1, preregistered=False)
    record = load(verified/"verified.json")
    assert record["exported"] == 6 and record["candidates"] > 6
    assert record["position_mm"] < 1.e-7 and record["increment_deg"] < 1.e-5
    for file, sha in record["hashes"].items():
        assert file_hash(verified/file) == sha
    for method in cert.PRODUCTS:
        group = "screened" if load(dest/"summary.json")[method]["counts"]["released"] else "pending"
        with ZipFile(verified/method/(group+".zip")) as arc:
            assert arc.namelist() == ["clip.npz"]
    with (dest/"ledger.csv").open(encoding="utf-8-sig") as f:
        assert all(not int(float(r["iterations"])) > 1000 for r in csv.DictReader(f))
    with pytest.raises(FileNotFoundError):
        analysis.verify_header(out)
    view.export(out, tmp_path/"traces", preregistered=False)
    dump(dest/"choice.json", dict(selected="B40", n=1))
    build.build(tmp_path, videos=False)
    assert (tmp_path/"study.js").read_text().startswith("window.REPORT=")
    assert verify.verify(tmp_path)["products"] == 6
    data = tmp_path/"traces/clip.js"
    data.write_text(data.read_text()+" ")
    with pytest.raises(ValueError, match="trace mismatch"):
        verify.verify(tmp_path)
    with pytest.raises(ValueError, match="bad trace"):
        build.build(tmp_path, videos=False)
    path = out/"results/clip/B40-decision.json"
    report = load(path)
    report["selected"]["full"] = "more"
    dump(path, report)
    with pytest.raises(ValueError, match="changed file"):
        cert.certify(out, tmp_path/"changed", workers=1, preregistered=False)
