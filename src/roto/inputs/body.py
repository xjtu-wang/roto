"""Shape-dependent 22-joint SMPL, SMPL-H and SMPL-X FK from numeric body arrays."""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from ..quality.source import JOINTS, PARENTS, file_hash
from .arrays import arrays
from .config import UNITS, axis_matrix
from .geometry import Capture, numeric


@lru_cache(maxsize=2)
def regression(path, expected_sha256):
    """The cache key includes the bytes. Read only dense, non-object body data."""
    with np.load(path, allow_pickle=False) as z:
        required = {"kintree_table", "v_template", "J_regressor", "shapedirs"}
        if required - set(z.files):
            raise ValueError(f"model is missing {sorted(required-set(z.files))}")
        tree = z["kintree_table"]
        if (tree.ndim != 2 or tree.shape[0] != 2 or tuple(tree[0, 1:22]) != PARENTS[1:]
                or not np.array_equal(tree[1, :22], np.arange(22))):
            raise ValueError("unexpected body model kinematic tree")
        weights = numeric(z["J_regressor"][:22], "J_regressor")
        verts = numeric(z["v_template"], "v_template")
        modes = numeric(z["shapedirs"][..., :16], "shapedirs")
    if (verts.ndim != 2 or verts.shape[1] != 3 or modes.ndim != 3 or modes.shape[:2] != verts.shape
            or weights.shape != (22, len(verts))):
        raise ValueError("expected v_template (V,3), J_regressor (J,V), shapedirs (V,3,B)")
    if file_hash(path) != expected_sha256:
        raise ValueError("body model changed while reading")
    directions = (weights @ modes.reshape(len(verts), -1)).reshape(22, 3, -1)
    return weights @ verts, directions, verts[:, 1].copy(), modes[:, 1].copy()


def load_body(adapter, record, output_fps):
    c = adapter.config
    if np.linalg.det(axis_matrix(c["axes"])) < 0:
        raise ValueError("SMPL family world axes must be right-handed")
    with arrays(adapter) as fields:
        if "gender" in fields.aliases:
            fields.get("gender", required=True)  # already validated during resolve
        translation = numeric(fields.get("translation", "trans", required=True), "translation")
        if translation.ndim != 2 or translation.shape[1] != 3:
            raise ValueError("translation must have shape (frames, 3)")
        n = len(translation)
        span, tau, meta = fields.clock(n, record, output_fps)
        packed = None if {"root_orient", "pose_body"} & fields.aliases.keys() else fields.get("poses")
        if packed is not None:
            if packed.ndim == 3 and packed.shape[-1] == 3:
                packed = packed.reshape(len(packed), -1)
            if packed.ndim != 2 or packed.shape[0] != n or packed.shape[1] < 66 or packed.shape[1] % 3:
                raise ValueError("poses must include at least 22 axis-angle rotations per frame")
            pose = numeric(packed[span, :66], "poses")
        else:
            root = numeric(fields.get("root_orient", required=True), "root_orient")
            body = numeric(fields.get("pose_body", required=True), "pose_body")
            if root.shape != (n, 3) or body.ndim != 2 or body.shape[0] != n or body.shape[1] < 63 or body.shape[1]%3:
                raise ValueError("expected root_orient (T,3) and pose_body (T,63 or more)")
            pose = np.column_stack([root[span], body[span, :63]])
        raw = fields.get("betas", required="betas" not in c)
        if raw is None:
            raw = c["betas"]
        elif "betas" in c:
            raise ValueError("provide betas in either the config or the recording")
        betas = numeric(raw, "betas")
        if betas.ndim == 2 and len(betas) in (1, n) and np.all(betas == betas[0]):
            betas = betas[0]
        if betas.ndim != 1:
            raise ValueError("betas must describe one fixed body shape")
    rest, directions, verts_y, modes_y = regression(adapter.model, adapter.fingerprint["model_sha256"])
    count = c.get("beta_count", len(betas))
    if type(count) is not int or count < 0 or count > min(len(betas), directions.shape[-1]):
        raise ValueError("beta_count must fit both the model (up to 16) and supplied betas")
    betas = betas[:count]
    rest = rest + directions[..., :count] @ betas
    height = float(np.ptp(verts_y + modes_y[..., :count] @ betas))
    r = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    p = np.tile(rest - rest[list(PARENTS)], (len(pose), 1, 1))
    p[:, 0] = translation[span] * UNITS[c["units"]]
    if c.get("translation_origin", "model") == "model":
        p[:, 0] += rest[0]
    meta.update(identity=adapter.gender, model_sha256=adapter.fingerprint["model_sha256"], beta_count=count)
    return Capture(p, r, meta, tau, list(range(22)), list(PARENTS), True, True, height, names=list(JOINTS))
