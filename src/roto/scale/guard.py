"""Optional evidence-weighted proximity to the seed branch, without imposing angle wrap or discrete labels."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..quality.verify import CHAINS, angle, validate_g1
from .local import body_poses, source_chain

LIMBS = ("left_arm", "right_arm", "left_leg", "right_leg")
ENDS = (12, 13, 6, 7)


def confidence(robot, mapping, human, candidate):
    """Return smooth confidence per limited hinge. Low-trust seeds should be easy for SQP to abandon.

    Pose mismatch and rapid articulation unsupported by the moving source reduce confidence. No verifier
    window, label, pass/fail or comparison with another solved trajectory enters this calculation.
    """
    from .. import kin
    validate_g1(kin.load_model(robot.model_path))
    p, R = body_poses(robot, candidate)
    pos = np.linalg.norm(p[:, ENDS] - mapping.ends, axis=2)
    rot = angle(R[:, ENDS], mapping.filtered_rotations(.05)[:, ENDS])
    fps = human.source.fps
    trust = np.zeros_like(candidate[:, 7:])
    for k, limb in enumerate(LIMBS):
        js = np.array(CHAINS[limb][0])
        # Use one weight for the whole chain, including compensating wrist axes.
        joint = np.abs(np.diff(candidate[:, js+7], axis=0)).max(1) * fps
        human_rate = np.diff(source_chain(human, limb).arc()[:, 3:], axis=0).max(1) * fps
        unsupported = np.maximum(0., joint - 1.5 * human_rate)
        burst = maximum_filter1d(np.r_[0., unsupported], size=2*round(.07*fps)+1)
        c = 1. / (1. + (pos[:, k]/.024)**2 + (rot[:, k]/.6)**2 + (burst/8.)**4)
        trust[:, js] = gaussian_filter1d(c, .04*fps, mode="nearest")[:, None]
    return trust
