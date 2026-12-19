"""Default command for R3 + B40 on the Unitree G1."""
import argparse
import json
import os
import sys

from .g1 import DEFAULT, VERSION


def arguments(argv):
    from .g1.retarget import RESERVED
    from .scale import pipeline

    parser = argparse.ArgumentParser(
        prog="roto", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Unitree G1 · R3 + {DEFAULT} · 120 Hz · {VERSION}\n"
                    "Retarget flat-ground motion with branch checks, conditional retries and rollback.",
        epilog="""Examples
  roto walk.bvh --dataset lafan --out out/walk
  roto clip.npz --dataset amass --smplx models/smplx --out out/clip
  roto uniform.bvh --dataset boneseed --rig models/soma_rig.npz --out out/uniform
  roto clip.npz --dataset motion --out out/motion
  roto clip.bvh --config capture.toml --out out/custom
  roto manifest.json --split test --workers 4 --out out/batch

Use 'roto inspect FILE' to see source fields and 'roto check FILE --config CONFIG' to validate before solving.
Use 'roto manifest DIR --config CONFIG --output manifest.json' to index a directory.
Use 'roto prepare --help' to build the BONES-SEED rig.
Read robot/index.json under --out for the screened and pending trajectories.""")
    parser.add_argument("--version", action="version", version=f"roto {VERSION} (R3 + {DEFAULT})")
    pipeline.add_inputs(parser)
    parser.set_defaults(profiles=[DEFAULT], dense=True, controls=False, benchmark=False, continuation=False,
                        prepare_only=False, expected=None)
    args, records = pipeline.parse_inputs(parser, argv)
    if any(r["id"] in RESERVED for r in records):
        parser.error("a recording ID conflicts with an output name")
    return args, records


def prepare(argv):
    from .datasets import soma

    parser = argparse.ArgumentParser(prog="roto prepare", allow_abbrev=False,
                                     description="Build the matching SOMA rig for BONES-SEED Uniform.")
    parser.add_argument("--bones-seed", required=True, metavar="DIR", help=f"directory containing {soma.SHAPE_FILE}")
    parser.add_argument("--soma-x", metavar="DIR", help="optional local SOMA-X assets")
    parser.add_argument("--soma-rig", metavar="FILE", default=soma.RIG, help=f"output rig (default {soma.RIG})")
    args = parser.parse_args(argv)
    try:
        print(soma.prepare(args.bones_seed, args.soma_x, args.soma_rig))
    except FileNotFoundError as exc:
        parser.error(str(exc))
    except ImportError as exc:
        parser.error(f"missing {exc.name}. Run 'uv run --group prepare roto prepare ...'.")


def main(argv=None):
    # Workers already parallelize over recordings. Set defaults before importing numpy.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["prepare"]:
        return prepare(argv[1:])

    from .inputs import commands

    utilities = {"inspect": commands.inspect, "check": commands.check, "manifest": commands.manifest}
    if argv and argv[0] in utilities:
        try:
            return utilities[argv[0]](argv[1:])
        except commands.INPUT_ERRORS as exc:
            raise SystemExit(f"roto: {exc}") from exc
    try:
        from .g1.retarget import execute

        args, records = arguments(argv)
        final = execute(args, records)[DEFAULT+"_full"]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"roto: {exc}") from exc
    print(json.dumps(dict(release=VERSION, scale="r3", profile=DEFAULT, total=final["total"],
                          screened=final["released"], pending=final["total"]-final["released"],
                          retried=final["triggered"], changed=final["changed"],
                          index=str(args.out/"robot"/"index.json"))), flush=True)


if __name__ == "__main__":
    main()
