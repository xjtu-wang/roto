"""R3 retargeting for Unitree G1. All exported candidates undergo independent review and 16-way replay.

python archive/studies/g1-r3/retarget.py walk.bvh --dataset lafan --out out/one
python archive/studies/g1-r3/retarget.py clips.json --split test --out out/paired --profile both --controls --workers 4
"""
import argparse
import json
from pathlib import Path

from r3_batch import LAB, team_control

from roto.g1 import DEFAULT as RELEASE_PROFILE
from roto.g1.r3_solver import PROFILES
from roto.g1.retarget import RESERVED, execute
from roto.g1.retarget import provenance as engine_identity
from roto.quality.source import file_hash
from roto.scale import pipeline

DEFAULT = RELEASE_PROFILE.lower()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False, epilog="""Input options
  source                       A BVH, SMPL-X stageii NPZ or manifest JSON
  --out PATH                   Fresh destination or a matching run to resume
  --dataset boneseed|lafan|amass   Use with a single file
  --start N --count N          Original frames for a LAFAN or AMASS recording
  --split dev|test|probe|blind Select a manifest split
  --ids ID [ID ...]            Restrict the selected split
  --rig PATH                   Matching SOMA-X rig for BONES-SEED
  --smplx PATH                 SMPL-X body models for AMASS
  --workers N                  Worker processes (default 1)
  --controls                   Also replay T (team hierarchy) and H (R3 hierarchy)

The output robot/PROFILE/screened and pending folders contain G1-only NPZ files.
Review the remaining alerts in robot/index.json. The 10 mm summaries never gate export.
""")
    parser.add_argument("--profile", choices=("b40", "q40", "both"), default=DEFAULT,
                        help=f"R3 with reduced near-target gradients or fixed quadratic precision (default {DEFAULT})")
    parser.add_argument("--benchmark", action="store_true",
                        help="include controls, matched team-scale refinements and budgeted continuation")
    parser.add_argument("--continuation", action="store_true",
                        help="also continue each triggered primary under the full retry time allowance")
    parser.add_argument("--prepare-only", action="store_true", help="record settings and input hashes, without solving")
    parser.add_argument("--expected", help="require this SHA-256 of settings.json before solving")
    opts, other = parser.parse_known_args(argv)
    args, records = pipeline.arguments(other)
    if args.scales != ["team"] or any(x.startswith("--scale") for x in other):
        parser.error("this command implements R3, use --profile to choose the objective")
    if any(r["id"] in RESERVED for r in records):
        parser.error("a recording ID conflicts with an output name")
    args.dense = True
    args.controls |= opts.benchmark
    args.benchmark = opts.benchmark
    args.continuation = opts.continuation or args.benchmark
    args.profiles = list(PROFILES) if opts.profile == "both" else [opts.profile.upper()]
    args.prepare_only = opts.prepare_only
    args.expected = opts.expected
    return args, records


def provenance():
    root = Path(__file__).resolve().parent
    files = sorted(root.glob("*.py"))+[LAB/"gesture.py", LAB/"experiment.py"]
    hashes = {f.relative_to(root.parent).as_posix(): file_hash(f) for f in files}
    return dict(**engine_identity(), implementation=hashes)


def main(argv=None):
    args, records = arguments(argv)
    args.team_control = team_control
    summary = execute(args, records, identify=provenance, research=True)
    for code, values in (summary or {}).items():
        print(json.dumps(dict(code=code, **values)), flush=True)


if __name__ == "__main__":
    main()
