"""Build an offline reader from verified results. No web server or third-party client code."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINKS = [
    ("evidence/choice.json", "默认选型记录"),
    ("evidence/settings.json", "完整参数"),
    ("dev/dev48.csv", "开发组 48 段"),
    ("dev/branch30.csv", "历史分支 30 段"),
    ("dev/shoulder.csv", "肩轴消融"),
    ("evidence/selection.csv", "逐动作取舍"),
    ("evidence/summary.csv", "全部方法汇总"),
    ("evidence/clips.csv", "每段测量"),
    ("evidence/cohorts.csv", "分组名单"),
    ("evidence/paired.csv", "配对差与区间"),
    ("evidence/ledger.csv", "重试明细"),
    ("evidence/pending.csv", "待审原因"),
    ("evidence/shifts.csv", "目标与骨盆差"),
    ("evidence/plane.csv", "肘向共同可判"),
    ("evidence/hand.csv", "手部转动"),
    ("evidence/phases.csv", "峰值与时序"),
    ("evidence/supports.csv", "支撑与滑移"),
    ("evidence/episodes.csv", "逐事件迁移"),
    ("packs/verified.csv", "回读复验"),
    ("packs/elapsed.csv", "计时记录"),
    ("evidence/preregistered.json", "实验预注册"),
    ("evidence/manifest.json", "样本清单"),
    ("evidence/index.json", "统计文件摘要"),
]
KEEP = "action dataset group duration wrist95 ankle95 released alerts changed retry".split()
NUMBERS = "n before after estimate low high better worse count_before count_after".split()


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def number(raw):
    if raw == "":
        return None
    x = float(raw)
    if not math.isfinite(x):
        raise ValueError("invalid non-finite result")
    return int(x) if x.is_integer() else x


def pair_data(base, groups):
    pairs = {}
    for r in csvrows(base / "cohorts.csv"):
        left, right = r["baseline"], r["method"]
        key = left + "|" + right
        ids = r["clips"].split()
        if r["subset"] == "all" and set(ids) != set(groups):
            raise ValueError(f"incomplete cohort {key}")
        if len(set(ids)) != int(r["n"]) or len(ids) != int(r["n"]):
            raise ValueError(f"bad cohort {key}")
        if any(left not in groups[i] or right not in groups[i] for i in ids):
            raise ValueError("a cohort includes a missing method")
        pairs.setdefault(key, {})[r["subset"]] = dict(ids=ids, stats={})
    for r in csvrows(base / "paired.csv"):
        key = r["baseline"] + "|" + r["method"]
        g = pairs[key][r["subset"]]
        if int(r["population"]) != len(g["ids"]):
            raise ValueError("bad paired denominator")
        g["stats"][r["metric"]] = dict(direction=r["direction"], estimand=r["estimand"],
                                       **{k: number(r[k]) for k in NUMBERS})
    return {k: v for k, v in pairs.items() if "all" in v}


def scenes(root, full):
    items = load(HERE / "scenes.json")
    for m in items:
        for view in ("front", "side"):
            p = root / "media" / m["name"] / view
            key = load(p / "key.json")
            meta = key["config"]
            if (any(meta[k] != m[k] for k in ("start", "stop")) or meta["view"] != view
                    or meta["metric"] != m["curve"] or meta["stop"] >= full[m["id"]]["T"]["frames"]):
                raise ValueError(f"movie clock mismatch {p}")
            for k, side in enumerate(("left", "right"), 1):
                if full[m["id"]][m[side]]["exported"] != meta["hashes"][k]:
                    raise ValueError(f"wrong movie input {m['name']} {side}")
            for name in ("normal.mp4", "quarter.mp4", "preview.png"):
                if not (p / name).is_file():
                    raise FileNotFoundError(p / name)
    return items


def build(root, *, videos=True):
    base = root / "evidence"
    choice = load(base / "choice.json")
    index = load(base / "index.json")
    if index["choice"] is not None and index["choice"] != choice:
        raise ValueError("choice does not match sealed report")
    totals = {k: v["counts"] for k, v in load(base / "summary.json").items()}
    records = load(base / "clips.json")
    groups = {v["T"]["clip"]: v for v in records}
    aliases = {e["id"]: e for e in load(root / "traces/index.json")["records"]}
    ids = list(groups)
    if len(groups) != len(records) or set(aliases) != set(ids) or len(ids) != choice["n"]:
        raise ValueError("reader coverage does not match trial")
    for i, r in groups.items():
        path = root / "traces" / (i + ".js")
        if (aliases[i]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
                or r["T"]["frames"] != aliases[i]["frames"]):
            raise ValueError(f"bad trace {i}")
    code = choice["selected"] + "_full"
    for k in ("T", "H", "B40", "Q40", "B40_full", "Q40_full"):
        p = root / "packs" / k
        if not all((p / name).is_file() for name in ("index.csv", "screened.zip", "pending.zip")):
            raise ValueError(f"incomplete archive {p}")
        if sum(g[k]["released"] for g in records) != totals[k]["released"]:
            raise ValueError("wrong result count")
    rescued = sum(g[code]["released"] and not g["T"]["released"] for g in records)
    lost = sum(not g[code]["released"] and g["T"]["released"] for g in records)
    verdict = (f"{len(ids)} 段新录制中，团队文档重建 T 过筛 {totals['T']['released']} 段，"
               f"默认方案过筛 {totals[code]['released']} 段。相对 T 新增过筛 {rescued} 段，"
               + (f"{lost} 段由过筛转为待审。" if lost else "原先过筛的都保留了。")
               + "腕踝按各自缩放目标计分。")
    pairs = pair_data(base, groups)
    rows = {i: {m: {k: r[k] for k in KEEP} for m, r in g.items()} for i, g in groups.items()}
    result = dict(choice=choice["selected"], verdict=verdict, ids=ids, rows=rows, totals=totals,
                  pairs=pairs, movies=scenes(root, groups) if videos else [],
                  links=[x for x in LINKS if (root / x[0]).is_file()])
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (root / "study.js").write_text("window.REPORT=" + data.replace("<", r"\u003c") + ";\n", encoding="utf8")
    for name in ["index.html", "reader.js", "reader.css", "motion.js"]:
        shutil.copyfile(HERE / name, root / name)
    print(f"{len(ids)} recordings, {len(pairs)} pairs and {len(result['movies'])} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    build(args.root, videos=(args.root / "media").is_dir())
