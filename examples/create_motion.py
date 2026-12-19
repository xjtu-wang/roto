"""Write one small, synthetic human motion in four different layouts without any external data."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from roto.inputs import JOINTS, save_motion
from roto.quality.source import LAFAN, PARENTS


def write_bvh(path, offsets, root, local, fps):
    """Example for configs/inputs/bvh.toml. The source uses centimetres and Y up."""
    axes = np.eye(3)[[2, 0, 1]]
    angles = Rotation.from_matrix((axes.T @ local @ axes).reshape(-1, 3, 3)).as_euler("ZXY", degrees=True)
    angles = angles.reshape(len(root), len(JOINTS), 3)
    header, columns = ["HIERARCHY"], [root @ axes * 100.]

    def joint(i, indent):
        header.extend([indent+("ROOT " if i == 0 else "JOINT ")+JOINTS[i], indent+"{"])
        delta = offsets[i] @ axes * 100.
        header.append(indent+"  OFFSET "+" ".join(f"{v:.12g}" for v in delta))
        channels = "6 Xposition Yposition Zposition " if i == 0 else "3 "
        header.append(indent+"  CHANNELS "+channels+"Zrotation Xrotation Yrotation")
        columns.append(angles[:, i])
        children = [j for j, parent in enumerate(PARENTS) if parent == i]
        for child in children:
            joint(child, indent+"  ")
        if not children:
            header.extend([indent+"  End Site", indent+"  {", indent+"    OFFSET 0 0 0", indent+"  }"])
        header.append(indent+"}")

    joint(0, "")
    header.extend(["MOTION", f"Frames: {len(root)}", f"Frame Time: {1./fps}"])
    with path.open("x") as f:
        f.write("\n".join(header)+"\n")
        np.savetxt(f, np.column_stack(columns), fmt="%.12g")


def make(folder):
    folder.mkdir(exist_ok=True, parents=True)
    fps = 30
    # Metres in parent coordinates, in the 22-joint order of roto.inputs.JOINTS.
    offsets = np.array([
        [0, 0, 0], [0, .09, -.08], [0, -.09, -.08], [0, 0, .12], [0, 0, -.43], [0, 0, -.43],
        [0, 0, .12], [0, 0, -.41], [0, 0, -.41], [0, 0, .12], [.16, 0, -.06], [.16, 0, -.06],
        [0, 0, .14], [0, .08, .10], [0, -.08, .10], [0, 0, .12], [0, .11, 0], [0, -.11, 0],
        [0, .29, 0], [0, -.29, 0], [0, .26, 0], [0, -.26, 0],
    ])
    t = np.arange(fps+1) / fps
    root = np.tile([0., 0., 1.], (len(t), 1))
    angles = np.zeros((len(t), len(offsets), 3))
    # Lift one arm from the side and return. Use an independent world FK for the first two encodings.
    angles[:, 16, 0] = -1.35 + .7*np.sin(np.pi*t)**2
    angles[:, 17, 0] = 1.35
    angles[:, 18, 2] = -.38
    angles[:, 19, 2] = .38
    r = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(len(t), -1, 3, 3)
    write_bvh(folder/"lift.bvh", offsets, root, r, fps)
    p = np.zeros_like(angles)
    p[:, 0] = root
    for j in range(1, len(offsets)):
        parent = PARENTS[j]
        p[:, j] = p[:, parent] + r[:, parent] @ offsets[j]
        r[:, j] = r[:, parent] @ r[:, j]
    save_motion(folder/"motion.npz", p, r, fps=fps)
    # Encode the same measured positions and orientations for a different coordinate system.
    a = np.eye(3)[[2, 0, 1]]
    order = np.arange(len(JOINTS))[::-1]
    other = a.T @ r[:, order] @ a
    wxyz = Rotation.from_matrix(other.reshape(-1, 3, 3)).as_quat(scalar_first=True)
    with (folder/"capture.npz").open("xb") as f:
        np.savez_compressed(f, labels=np.array(["Body:"+n for n in LAFAN])[order], xyz=p[:, order] @ a * 1000.,
                            orientation=wxyz.reshape(len(t), -1, 4), t_ms=t*1000.)
    with (folder/"local.npz").open("xb") as f:
        np.savez_compressed(f, local_rotvec=angles, root_xyz=root, parents=PARENTS, offsets=offsets,
                            fps=fps, joint_names=JOINTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
