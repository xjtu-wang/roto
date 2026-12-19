"""Canonicalise an inspected capture, then use the established G1 surface and support calibration."""
import hashlib
import sys
from zipfile import BadZipFile

import numpy as np

from ..quality.source import AXES, JOINTS, PARENTS, _lafan_axes, _segments
from .arrays import load_npz
from .body import load_body
from .bvh import load_bvh
from .config import FAMILIES, UNITS, axis_matrix, digest, resolve
from .geometry import numeric


def signature(capture, config):
    """Fingerprint the resolved column map, hierarchy, effective bind and static geometry."""
    axes = dict(axes=config["axes"], units=config["units"], binding=config.get("binding", "smpl"),
                markers=config.get("markers", {}), names=None if capture.names is None else
                [x.decode() if isinstance(x, bytes) else str(x) for x in capture.names],
                indices=capture.indices, parents=capture.parents, height=capture.height)
    sha = hashlib.sha256(digest(axes).encode())
    if capture.bind is not None:
        sha.update(capture.bind.astype("<f8").tobytes())
    if capture.local_points:
        sha.update(capture.points[0, np.asarray(capture.parents) != -1].astype("<f8").tobytes())
    return sha.hexdigest()


def orient(capture, config):
    world = axis_matrix(config["axes"])
    offsets = {}
    for name, point in config.get("markers", {}).items():
        i = JOINTS.index(name)
        offset = numeric(point, f"markers.{name}")
        if offset.shape != (3,):
            raise ValueError(f"markers.{name} must be an xyz offset in the source joint frame")
        offsets[capture.indices[i]] = offset*UNITS[config["units"]]
    p, r = capture.world(offsets)
    p = p @ world.T
    r = world @ r
    if config["format"] in FAMILIES:
        return p, r, "smplx-segments", r @ AXES.T
    if config["binding"] == "lafan":
        return p, r, "lafan-segments", r @ _lafan_axes().swapaxes(-1, -2)
    if capture.bind is not None:
        r = r @ capture.bind[capture.indices].swapaxes(-1, -2)
    # Also change the local basis: a left-handed source still yields proper rotations.
    r = r @ world.T
    return p, r, "world-segments", r


def geometry_checks(p, rel, height):
    """Detect destructive scale mistakes and expose orientation assumptions even in a valid archive."""
    limbs = np.linalg.norm(p - p[:, PARENTS], axis=-1)
    ids = [4, 5, 7, 8, 18, 19, 20, 21]
    medians = np.median(limbs, axis=0)
    if (limbs[:, ids] < 1.e-6).any():
        raise ValueError("degenerate arm or leg, check markers and joint mapping")
    leg = float(np.median(limbs[:, 4:6] + limbs[:, 7:9]))
    arm = float(np.median(limbs[:, 18:20] + limbs[:, 20:22]))
    if not (.2 < leg < 1.8 and .12 < arm < 1.6):
        raise ValueError(f"implausible leg {leg:.4g} m or arm {arm:.4g} m, check units and joints")
    if height is None:
        # Same crown/sole allowance as the LAFAN reader, using measured segments.
        height = float(leg + medians[[3, 6, 9, 12, 15]].sum() + .225)
    if not .5 < height < 3.5:
        raise ValueError(f"implausible height {height:.4g} m, check units, height_m and skeleton")
    warnings = []
    deviation = np.max(np.abs(limbs[:, ids] / medians[ids] - 1.))
    if deviation > .12:
        warnings.append("segment length varies by over 12%, verify marker offsets and world positions")
    # A rigid bone has a constant direction in the proximal segment's frame. Unlike a neutral
    # pose check this catches a local/world mix-up even when the first frame is correct.
    parents = np.asarray(PARENTS)[ids]
    directions = (p[:, ids] - p[:, parents]) / limbs[:, ids, None]
    body = np.einsum("tnji,tnj->tni", rel[:, parents], directions)
    typical = np.median(body, axis=0)
    typical /= np.maximum(np.linalg.norm(typical, axis=-1, keepdims=True), 1.e-12)
    angles = np.rad2deg(np.arccos(np.clip(np.sum(body * typical, axis=-1), -1., 1.)))
    drift = dict(zip((JOINTS[i] for i in ids), np.percentile(angles, 95, axis=0).tolist()))
    worst = max(drift, key=drift.get)
    if drift[worst] > 15.:
        warnings.append(f"{worst} direction varies in its parent frame, verify local/world rotations and binding")
    if np.median(p[:, 15, 2] - p[:, 7:9, 2].mean(1)) < .25*height:
        warnings.append("head is low relative to ankles, verify the up axis or inspect non-upright motion")
    alignment = {}
    for label, a, b, j, k in (("pelvis", 1, 2, 0, 1), ("chest", 16, 17, 9, 1),
                             ("left foot", 10, 7, 7, 0), ("right foot", 11, 8, 8, 0)):
        v = p[:, a] - p[:, b]
        length = np.linalg.norm(v, axis=-1)
        if np.median(length) < .01:
            raise ValueError(f"degenerate {label} landmarks, check joint mapping")
        dot = np.sum(v*rel[:, j, :, k], axis=-1) / np.maximum(length, 1.e-12)
        alignment[label] = float(np.median(dot))
        if alignment[label] < .25:
            warnings.append(f"{label} markers disagree with segment axes, verify left/right and neutral binding")
    return float(height), dict(leg_m=leg, arm_m=arm, height_m=float(height), max_length_change=float(deviation),
                               alignment=alignment, direction_drift_p95_deg=drift, warnings=warnings)


def read_adapter(record, folder, robot, output_fps):
    if output_fps is None:
        raise ValueError("configured inputs require an explicit real-time output clock")
    try:
        adapter = resolve(record, folder)
        c = adapter.config
        fmt = c["format"]
        reader = {"bvh": load_bvh, "npz": load_npz}.get(fmt, load_body)
        source = reader(adapter, record, output_fps)
        p, r, binding, relative = orient(source, c)
        height, checks = geometry_checks(p, relative, source.height)
        scale = float(robot.soma["robot_height"]) / height
        calibration = dict(**adapter.fingerprint, resolved_skeleton_sha256=signature(source, c),
                           columns=dict(zip(JOINTS, source.indices)), axes=c["axes"], units=c["units"],
                           binding=c.get("binding", "smpl"), checks=checks)
        meta = dict(**source.clock, binding=binding, scale=scale, adapter=calibration)
        m = _segments(p*scale, r, source.tau+meta["start"], meta, robot)
        if not meta["floor"]["n_stance_frames"]:
            checks["warnings"].append("no stable floor estimate, support evidence is unavailable")
        for warning in checks["warnings"]:
            print(f"{record.get('id', 'clip')}: {warning}", file=sys.stderr)
        return m
    except (KeyError, ValueError, IndexError, TypeError, OverflowError, BadZipFile, EOFError, OSError) as exc:
        raise ValueError(f"{record.get('id', 'clip')}: invalid human capture: {exc}") from exc
