"""Reflect a G1 joint trajectory across the world XZ plane and replay the other side of the model."""
import numpy as np

from ..quality.trajectory import canonical

REFLECT = np.array([1., -1., 1.])
SWAP = (1, 0, 3, 2)


def opposite(name):
    for old, new in (("left_", "right_"), ("right_", "left_")):
        if name.startswith(old):
            return new+name[len(old):]
    if not name.startswith("waist_"):
        raise ValueError(f"unexpected G1 hinge: {name}")
    return name


def poses(model, q):
    """Swap the actual corresponding axes. A hinge is an axial vector, so it transforms by -S."""
    source = canonical(q)
    if model.nq != 36 or source.shape[1] != model.nq or model.njnt != 30:
        raise ValueError("expected a 29-DoF G1 trajectory")
    out = source.copy()
    out[:, :3] *= REFLECT
    # q = (w, x, y, z) represents S R S after negating x and z.
    out[:, 4:7] *= -REFLECT
    for j in range(1, model.njnt):
        a = model.joint(j)
        b = model.joint(opposite(a.name))
        sign = (-REFLECT*a.axis) @ b.axis
        if abs(abs(sign)-1.) > 1.e-9 or a.qposadr.size != 1:
            raise ValueError(f"incompatible hinge axes: {a.name}")
        out[:, b.qposadr[0]] = np.sign(sign)*source[:, a.qposadr[0]]
    return out


def reflect_points(points):
    """Reflect the four ordered wrist/ankle origins and exchange anatomical sides."""
    if points.ndim != 3 or points.shape[1:] != (4, 3):
        raise ValueError("expected two wrists and two ankles")
    return points[:, SWAP]*REFLECT


def replay(geometry, q, time):
    """Use the full MJCF and visual meshes. Reflecting already-measured distances hides asymmetry."""
    from . import doccheck

    return doccheck.replay(geometry, poses(geometry.model, q), time)


def reflect_reference(target, pelvis, rotation):
    S = np.diag(REFLECT)
    return reflect_points(target), pelvis*REFLECT, S @ rotation @ S


def both_directions(original, mirrored):
    """A frame criterion fails if either orientation violates it. Keep the two witnesses separate."""
    return dict(accepted=original["accepted"] and mirrored["accepted"],
                clean=original["clean"] and mirrored["clean"],
                failures=sorted(set(original["failures"]) | set(mirrored["failures"])),
                warnings=sorted(set(original["warnings"]) | set(mirrored["warnings"])),
                strict_accepted=original["strict_accepted"] and mirrored["strict_accepted"],
                pooled_jump=original["pooled_jump"] or mirrored["pooled_jump"])
