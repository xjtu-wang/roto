"""Offline checks of the six robot archives, paired statistics and display traces."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_sources(folder, meta):
    for key, expected in meta["hashes"].items():
        p = folder / key
        require(p.resolve().is_relative_to(folder.resolve()) and digest(p) == expected, f"file mismatch {key}")


def check_product(blob, r, row, frames):
    require(hashlib.sha256(blob).hexdigest() == r["sha256"], "robot archive byte mismatch")
    require(row["exported"] == r["original"], "wrong original export")
    require(int(r["frames"]) == row["frames"] == frames, "unexpected frame count")
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        keys = {"qpos", "qvel", "time", "fps", "stem", "info", "source_frame", "joint_names"}
        require(set(a.files) == keys, "invalid fields")
        meta = json.loads(str(a["info"]))
        require(meta["clip"] == r["clip"] and meta["scale"] == r["scale"] and
                meta["method"] == r["method"], "metadata mismatch")
        require(bool(meta["changed"]) == bool(row["changed"]) and
                bool(meta["retry"]) == bool(row["retry"]), "decision flags mismatch")
        q = a["qpos"]
        v = a["qvel"]
        require(q.shape == (frames, 36) and q.dtype == np.float32 and v.shape == (frames, 35)
                and len(a["joint_names"]) == 30 and v.dtype == np.float64, "motion shape or precision")
        require(np.isfinite(q).all() and np.isfinite(v).all(), "non-finite robot arrays")
        require(float(a["fps"]) == 120 and a["time"].shape == (frames,), "wrong clock")
        np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1., atol=2.e-7, rtol=0.)
        np.testing.assert_allclose(np.diff(a["time"]), 1./120., rtol=0., atol=1.e-10)
        clock = np.stack((a["time"], a["source_frame"]))
        require(np.isfinite(clock).all() and (np.diff(clock, axis=1) > 0).all(), "invalid source frame")
        return clock


def verify(root):
    e, p, t = root / "evidence", root / "packs", root / "traces"
    analysis, products, traces = load(e / "index.json"), load(p / "verified.json"), load(t / "index.json")
    require(analysis["signature"] == traces["settings"] == products["signature"], "different run")
    require(analysis["source"] == products["work"]["completed"], "different completions")
    if analysis["choice"] is not None:
        require(analysis["choice"] == load(e / "choice.json"), "choice does not match sealed report")
    if (e / "settings.json").exists():
        require(digest(e / "settings.json") == analysis["signature"], "different settings")
    check_sources(e, analysis)
    check_sources(p, products)
    groups = {item["T"]["clip"]: item for item in load(e/"clips.json")}
    ids = analysis["recordings"]
    require(len(set(ids)) == len(groups) == len(ids) == products["n"] and set(ids) == set(groups), "coverage")
    require([x["id"] for x in traces["records"]] == ids, "trace list")
    for s in traces["records"]:
        require(digest(t / (s["id"]+".js")) == s["sha256"] and
                s["frames"] == groups[s["id"]]["T"]["frames"], "trace mismatch")
    total = Counter()
    times = {}
    for code in ("T", "H", "B40", "Q40", "B40_full", "Q40_full"):
        with (p / code / "index.csv").open(encoding="utf-8-sig", newline="") as f:
            index = list(csv.DictReader(f))
        require(len(index) == len(ids) and {r["clip"] for r in index} == set(ids), "package list "+code)
        for subset in ("screened", "pending"):
            items = [r for r in index if r["group"] == subset]
            with zipfile.ZipFile(p / code / (subset+".zip")) as z:
                require(sorted(z.namelist()) == sorted(r["file"] for r in items), "missing/extra ZIP entries")
                for r in items:
                    i = r["clip"]
                    row = groups[i][code]
                    require(r["code"] == code and bool(row["released"]) == (subset == "screened")
                            and r["file"] == i+".npz", f"wrong group {code} {i}")
                    clock = check_product(z.read(r["file"]), r, row, groups[i]["T"]["frames"])
                    np.testing.assert_array_equal(times.setdefault(i, clock), clock)
                    total["products"] += 1
                    total["frames"] += row["frames"]
    require(total["products"] == 6*len(ids), "missing products")
    return dict(total, recordings=len(ids), settings=analysis["signature"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
