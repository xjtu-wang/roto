"""Make a separate, development-only manifest of whole AMASS recordings from an existing review archive.

The upstream speed flag is a selection criterion only. It is not evidence that ROTO flips on these clips.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_sources", type=Path)
    parser.add_argument("primary_manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seen = {r["sha256"] for r in json.loads(args.primary_manifest.read_text())}
    records = []
    for item in json.loads((args.review_sources / "manifest.json").read_text())["files"]:
        member = item["source"]
        if not member.startswith(("DanceDB/", "BMLrub/", "TotalCapture/")):
            continue
        if "TotalCapture/" in member and "rom" not in member.lower():
            continue
        raw = args.review_sources / member
        h = hashlib.sha256(raw.read_bytes()).hexdigest()
        if h != item["sha256"] or h in seen:
            raise ValueError("review source changed or already selected")
        seen.add(h)
        records.append(dict(id=f"probe-stress-{len(records) + 1:02d}", split="probe", group="stress",
                            dataset="amass", member=member, path=os.path.relpath(raw, args.out),
                            action=raw.stem, sha256=h, start=0, count=None, scene="flat"))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    payload = json.dumps(records, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != payload:
        raise FileExistsError("use another destination for a different selection")
    path.write_text(payload)
    print(len(records), hashlib.sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
