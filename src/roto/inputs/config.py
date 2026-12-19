"""Declarative motion readers. Config files contain data, never import paths or executable code."""
import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..quality.source import JOINTS, file_hash

VERSION = 1
FAMILIES = ("smpl", "smplh", "smplx")
UNITS = {"m": 1., "cm": .01, "mm": .001}
SKELETON = {"joint_names", "parents", "offsets", "pre_rotations", "bind_rotations"}
STANDARD = dict(version=VERSION, format="npz", units="m", axes=["+X", "+Y", "+Z"], binding="world",
                rotation=dict(format="matrix", space="world"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate input option {k!r}")
        result[k] = v
    return result


def keys(value, allowed, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    unknown = sorted(value.keys() - set(allowed))
    if unknown:
        raise ValueError(f"unknown {where} option(s): {', '.join(unknown)}")


def axis_matrix(axes):
    """Rows give +forward, +left and +up in source coordinates. Reflections require two-sided conversion."""
    if not isinstance(axes, list) or len(axes) != 3:
        raise ValueError("axes must name three signed source axes for forward, left and up")
    basis = {}
    for k, v in zip("XYZ", np.eye(3)):
        basis.update({k: v, "+"+k: v, "-"+k: -v})
    try:
        a = np.array([basis[k.upper()] for k in axes])
    except (KeyError, AttributeError):
        raise ValueError("axes entries must be X, Y or Z with optional + or -") from None
    if abs(np.linalg.det(a)) != 1:
        raise ValueError("axes must use each of X, Y and Z exactly once")
    return a


def positive(x, name):
    if isinstance(x, np.generic):
        x = x.item()
    if type(x) not in (int, float) or not np.isfinite(float(x)) or x <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(x)


def check_rotation(rot):
    keys(rot, {"format", "space", "order", "degrees"}, "rotation")
    fmt = rot.get("format")
    if fmt not in ("matrix", "quat_xyzw", "quat_wxyz", "rotvec", "euler"):
        raise ValueError("rotation.format must be matrix, quat_xyzw, quat_wxyz, rotvec or euler")
    if rot.get("space") not in ("local", "world"):
        raise ValueError("rotation.space must be local or world")
    if fmt == "euler":
        order = rot.get("order")
        if (not isinstance(order, str) or len(order) != 3 or set(order.upper()) != set("XYZ")
                or not (order.isupper() or order.islower())):
            raise ValueError("rotation.order must be a permutation of XYZ (intrinsic) or xyz (extrinsic)")
    elif "order" in rot:
        raise ValueError("rotation.order only applies to Euler angles")
    if fmt in ("rotvec", "euler"):
        if type(rot.get("degrees")) is not bool:
            raise ValueError("set rotation.degrees to true or false explicitly")
    elif "degrees" in rot:
        raise ValueError("rotation.degrees only applies to Euler angles and rotation vectors")


def validate(c):
    if not isinstance(c, dict) or type(c.get("version")) is not int or c["version"] != VERSION:
        raise ValueError("expected input config version = 1")
    fmt = c.get("format")
    base = {"format", "version", "units", "axes", "fps"}
    if fmt not in ("bvh", "npz", *FAMILIES):
        raise ValueError("format must be bvh, npz, smpl, smplh or smplx")
    if c.get("units") not in tuple(UNITS):
        raise ValueError("units must be m, cm or mm")
    a = axis_matrix(c.get("axes"))
    if "fps" in c:
        positive(c["fps"], "fps")
    fields = c.get("fields", {})
    if not isinstance(fields, dict):
        raise ValueError("fields must be an object")
    if fmt in FAMILIES:
        options = {"fields", "model", "gender", "translation_origin", "time_unit", "betas", "beta_count"}
        keys(c, base | options, "config")
        allowed = {"fps", "time", "gender", "poses", "betas", "translation", "root_orient", "pose_body"}
        if not isinstance(c.get("model"), str) or not c["model"]:
            raise ValueError("model must point to a numeric body model NPZ, relative to the config")
        if c.get("translation_origin", "model") not in ("pelvis", "model"):
            raise ValueError("translation_origin must be pelvis or model")
        if "gender" in c:
            gender_name(c["gender"])
        if "poses" in fields and ("root_orient" in fields or "pose_body" in fields):
            raise ValueError("map either poses or root_orient and pose_body")
    else:
        common = base | {"binding", "joints", "skeleton", "height_m", "markers"}
        if fmt == "bvh":
            keys(c, common | {"translation", "degrees", "intrinsic"}, "config")
            if c.get("translation", "replace") not in ("replace", "add"):
                raise ValueError("BVH translation must be replace or add")
            if any(type(c.get(k, True)) is not bool for k in ("degrees", "intrinsic")):
                raise ValueError("degrees and intrinsic must be booleans")
            allowed = set()
        else:
            keys(c, common | {"rotation", "fields", "time_unit"}, "config")
            check_rotation(c.get("rotation"))
            allowed = SKELETON | {"positions", "rotations", "translation", "fps", "time", "height_m"}
            if "positions" in fields and "translation" in fields:
                raise ValueError("choose either world positions or FK with a root translation")
        if c.get("binding") not in ("world", "rest", "lafan"):
            raise ValueError("binding must be world, rest or lafan")
        if c["binding"] == "lafan" and np.linalg.det(a) < 0:
            raise ValueError("the LAFAN calibrated basis requires right-handed axes")
        if "height_m" in c:
            positive(c["height_m"], "height_m")
        keys(c.get("markers", {}), JOINTS, "markers")
        static = c.get("skeleton", {})
        keys(static, (SKELETON if fmt == "npz" else {"pre_rotations", "bind_rotations"}) | {"file"}, "skeleton")
        if "file" in static and (not isinstance(static["file"], str) or not static["file"]):
            raise ValueError("skeleton.file must be a path to a numeric NPZ")
        joints = c.get("joints", {})
        keys(joints, JOINTS, "joints")
        for k, v in joints.items():
            if not ((isinstance(v, str) and v.strip()) or (type(v) is int and v >= 0)):
                raise ValueError(f"joints.{k} must be a source name or a zero-based column")
    keys(fields, allowed, "fields")
    if any(not isinstance(v, str) or not v.strip() for v in fields.values()):
        raise ValueError("fields entries must be nonempty NPZ key names")
    if len(set(fields.values())) != len(fields):
        raise ValueError("two declared fields use the same NPZ key")
    if c.get("time_unit", "s") not in ("s", "ms"):
        raise ValueError("time_unit must be s or ms")
    return c


def gender_name(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str) or value.upper() not in ("NEUTRAL", "FEMALE", "MALE"):
        raise ValueError("gender must be neutral, female or male")
    return value.upper()


def scalar(x, name):
    if np.size(x) != 1:
        raise ValueError(f"{name} must be scalar")
    return np.asarray(x).item()


@dataclass(frozen=True)
class Adapter:
    config: dict
    path: Path
    fingerprint: dict
    skeleton: Path | None = None
    model: Path | None = None
    gender: str | None = None
    standard: bool = False


def load_config(path):
    raw = path.read_bytes()
    if path.suffix.lower() == ".toml":
        obj = tomllib.loads(raw.decode("utf-8-sig"))
    elif path.suffix.lower() == ".json":
        obj = json.loads(raw, object_pairs_hook=unique)
    else:
        raise ValueError("use a .toml or .json input config")
    return validate(obj), hashlib.sha256(raw).hexdigest()


def resolve(record, folder, *, hashes=None):
    """Identify every file affecting a recording before looking at cached artifacts."""
    try:
        return _resolve(record, folder, hashes if hashes is not None else {})
    except (KeyError, ValueError, IndexError, TypeError, OverflowError, BadZipFile, EOFError, OSError) as exc:
        raise ValueError(f"{record.get('id', 'clip')}: invalid input configuration: {exc}") from exc


def _resolve(record, folder, hashes):
    def fingerprint(asset):
        # Many clips can share a body. Only reuse a digest within one verification pass.
        if asset not in hashes:
            hashes[asset] = file_hash(asset)
        return hashes[asset]

    folder = Path(folder)
    path = (folder / record["path"]).resolve()
    standard = record["dataset"] == "motion"
    if standard:
        c, config_hash = STANDARD, digest(STANDARD)
        base = folder
    else:
        config = (folder / record["config"]).resolve()
        c, config_hash = load_config(config)
        base = config.parent
    fmt = c["format"]
    suffix = ".bvh" if fmt == "bvh" else ".npz"
    if path.suffix.lower() != suffix:
        raise ValueError(f"{fmt} expects {suffix} input")
    signature = dict(version=VERSION, format=fmt, config_sha256=config_hash, recording_sha256=record["sha256"])
    skeleton = model = gender = None
    if "file" in c.get("skeleton", {}):
        skeleton = (base / c["skeleton"]["file"]).resolve()
        if skeleton.suffix.lower() != ".npz":
            raise ValueError("skeleton.file must be a numeric NPZ")
        signature["skeleton_sha256"] = fingerprint(skeleton)
    if fmt in FAMILIES:
        k = c.get("fields", {}).get("gender", "gender")
        with np.load(path, allow_pickle=False) as z:
            if "surface_model_type" in z:
                identity = scalar(z["surface_model_type"], "surface_model_type")
                if isinstance(identity, bytes):
                    identity = identity.decode("ascii")
                if str(identity).lower().replace("-", "") != fmt:
                    raise ValueError(f"surface_model_type conflicts with {fmt}")
            gender = gender_name(scalar(z[k], k)) if k in z else None
        if "gender" in c:
            fixed = gender_name(c["gender"])
            if gender and gender != fixed:
                raise ValueError("configured gender differs from the recording")
            gender = fixed
        if "{gender}" in c["model"] and not gender:
            raise ValueError("model uses {gender}, supply gender or map fields.gender")
        model = (base / c["model"].replace("{gender}", gender or "")).resolve()
        if model.suffix.lower() != ".npz":
            raise ValueError("only numeric NPZ models are supported, never pickle")
        signature.update(model_sha256=fingerprint(model), gender=gender)
    return Adapter(c, path, signature, skeleton, model, gender, standard)
