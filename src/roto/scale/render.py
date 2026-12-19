"""Render a synchronized human/G1/G1 window on the original 120 Hz study clock.

MUJOCO_GL=egl python -m roto.scale.render human.npz a.npz b.npz video --start 216 --stop 324 \
    --labels DAMPED ARC --view front --metric left_upper
MUJOCO_GL=egl python -m roto.scale.render --batch windows.json

Example windows.json (relative paths resolve beside the manifest, both bounds are inclusive):
[
  {"human":"x/human.npz", "first":"x/team/order.npz", "second":"x/team/relation.npz",
   "out":"clips/arms", "start":24, "stop":144, "metric":"overlap", "view":"front"},
  {"human":"y/human.npz", "first":"y/team/damped.npz", "second":"y/team/arc.npz",
   "out":"clips/stretch", "start":216, "stop":324, "metric":"right_upper", "view":"side"}
]
The overlap curve is the signed interior crossing margin in mm. left_upper and right_upper show
direction relative to the initial human upper arm in chest coordinates. The _upper_error curves
compare each world direction to the simultaneous human pose. _upper_arc shows local rotational travel.
left_swivel and right_swivel measure elbow direction error after shoulder-wrist axis alignment.
Gaps mark unobservable samples. metric.npz includes both valid and strict visibility masks for these.
left_twist and right_twist accumulate signed chest-relative arm rotation in degrees from the window start.
left_knee and right_knee compare human hip-knee-ankle bend with the signed G1 hinge in degrees.
G1's landmark angle is nonzero at neutral, so only the hinge reliably shows negative joint angles.
--follow translates all three cameras by the human pelvis XY displacement. Orientation, distance
and world grid stay fixed. A manual --camera specifies the first frame. The default camera is static.
"""
import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import ImageDraw

from .. import kin, load_robot
from ..quality.evidence import chest_axes, spans, unit
from ..quality.files import dump
from ..quality.render import NAVY, VIEWS, Panels
from ..quality.replay import read_export, sole_samples, source_soles
from ..quality.source import Motion, file_hash
from ..retarget.clip import write_npz
from . import axial
from .linkcheck import yaw_frames
from .local import body_poses, robot_chain, source_chain
from .overlap import project
from .swivel import trace as swivel_trace
from .targets import JOINT_IDS

SOURCE_FPS = 120
OUTPUT_FPS = 30
STRIDES = {"normal": 4, "quarter": 1}
CROSS = {"overlap": (2, "CROSSING MARGIN"), "cross_depth": (1, "L-R DEPTH"), "cross_gap": (0, "PROJECTED GAP")}
SIDES = ("left", "right")
LIMB = ("upper", "upper_error", "upper_arc", "reach", "hand", "bend", "foot", "swivel", "twist", "knee")
METRICS = (*CROSS, "wrists", *(f"{s}_{k}" for s in SIDES for k in LIMB))


def samples(n, start, stop, speed="both"):
    """No interpolation or duplicate last frame. A non-aligned stop appears only in the quarter-speed film."""
    if (not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start <= stop < n
            or speed not in ("both", *STRIDES)):
        raise ValueError("invalid inclusive frame interval or playback speed")
    return {mode: list(range(start, stop+1, step)) for mode, step in STRIDES.items()
            if mode == speed or speed == "both"}


def _angle(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(-1)))


def _swivel(human, points, side):
    rows = []
    for p in points:
        xyz = np.zeros_like(human.joints)
        xyz[:, JOINT_IDS] = p
        rows.append(swivel_trace(human.joints, xyz, side+"_arm"))
    return dict(title=side.upper()+" SWIVEL ERROR", unit="deg",
                values=np.stack([r["angle_deg"] for r in rows]),
                valid=np.stack([r["valid"] for r in rows]),
                strict=np.stack([r["strict"] for r in rows]))


def _twist(human, robot, poses, fk, side, start, stop):
    # Use the shoulder yaw frame, after the last shoulder hinge, but keep the roll-to-elbow
    # direction used by axial.measure. A singularity on another limb or outside the window is irrelevant.
    w = slice(start, stop+1)
    f = SIDES.index(side)
    model = kin.load_model(robot.model_path)
    p, r = human.joints[w], human.frames[w]
    src = axial.trace(r[:, 16+f:17+f], p[:, 18+f:19+f]-p[:, 16+f:17+f], r[:, 9])
    delta = [src[:, 0]]
    for q, (points, rot) in zip(poses, fk):
        yaw = yaw_frames(model, q[w], rot[w])
        segment = points[w, 10+f:11+f]-points[w, 8+f:9+f]
        delta.append(axial.trace(yaw[:, 8+f:9+f], segment, rot[w, 1])[:, 0])
    values = np.full((3, len(human.time)), np.nan)
    values[:, start] = 0.
    values[:, start+1:stop+1] = np.rad2deg(np.cumsum(delta, axis=1))
    values[np.abs(values) < 1.e-10] = 0.  # suppress roundoff from a pure whole-body turn
    return values


def _knee(human, robot, poses, side, start, stop):
    f = SIDES.index(side)
    x = human.joints
    thigh, shin = x[:, 4+f]-x[:, 1+f], x[:, 7+f]-x[:, 4+f]
    if np.min(np.linalg.norm([thigh[start:stop+1], shin[start:stop+1]], axis=2)) < 1.e-9:
        raise ValueError("unobservable human knee angle")
    model = kin.load_model(robot.model_path)
    hinge = int(model.joint(side+"_knee_joint").qposadr[0])
    return np.stack([_angle(thigh, shin), *(np.rad2deg(q[:, hinge]) for q in poses)])


def signal(human, robot, poses, metric, start, stop=None):
    """All three curves use the same units, physical clock and vertical scale."""
    if metric not in METRICS or len(poses) != 2:
        raise ValueError("expected a supported metric and two robot trajectories")
    stop = len(human.time)-1 if stop is None else stop
    if not 0 <= start <= stop < len(human.time):
        raise ValueError("invalid metric window")
    if metric.endswith("_knee"):
        side = metric.split("_")[0]
        title = side.upper()+" KNEE"
        values = _knee(human, robot, poses, side, start, stop)
        if values.shape != (3, len(human.time)) or not np.isfinite(values).all():
            raise ValueError("invalid knee angles")
        return dict(title=title, unit="deg", values=values,
                    titles=[title+" GEOMETRY", title+" HINGE", title+" HINGE"])
    fk = [body_poses(robot, q) for q in poses]
    points = [human.joints[:, JOINT_IDS], *(p for p, _ in fk)]
    unit_name = "mm"
    if metric in CROSS:
        col, title = CROSS[metric]
        values = np.stack([project(p, human=False)[:, col] for p in points])
    elif metric == "wrists":
        title = "WRIST DISTANCE"
        values = 1000.*np.stack([np.linalg.norm(p[:, 12]-p[:, 13], axis=1) for p in points])
    else:
        side, kind = metric.split("_", 1)
        if kind == "swivel":
            return _swivel(human, points, side)
        f = SIDES.index(side)
        a = np.stack([p[:, 10+f]-p[:, 8+f] for p in points])
        b = np.stack([p[:, 12+f]-p[:, 10+f] for p in points])
        label = side.upper() + " "
        if kind == "reach":
            title, values = label+"REACH", 1000.*np.linalg.norm(a+b, axis=2)
        elif kind == "hand":
            title, values = label+"HAND VS SHOULDER", 1000.*(a+b)[:, :, 2]
        elif kind == "foot":
            soles = sole_samples(robot)[f]
            feet = [source_soles(human, robot)[:, f]]
            feet.extend(p[:, 6+f, None]+soles @ rot[:, 6+f].transpose(0, 2, 1) for p, rot in fk)
            title, values = label+"SOLE HEIGHT", 1000.*np.stack(feet)[..., 2].min(2)
        elif kind == "bend":
            title, unit_name, values = label+"ELBOW BEND", "deg", _angle(a, b)
        elif kind == "twist":
            title, unit_name = label+"ARM TWIST", "deg"
            values = _twist(human, robot, poses, fk, side, start, stop)
        elif kind == "upper_arc":
            part = side+"_arm"
            chains = [source_chain(human, part), *(robot_chain(p, rot, part) for p, rot in fk)]
            arcs = np.stack([c.arc()[:, 3] for c in chains])
            title, unit_name = label+"UPPER ARM TURN", "deg"
            values = np.rad2deg(arcs-arcs[:, start:start+1])
        elif kind == "upper_error":
            title, unit_name, values = label+"ARM VS HUMAN", "deg", _angle(a, a[0])
        else:
            # Angle of each upper-arm direction relative to the same initial human direction in chest axes.
            axes = np.stack([chest_axes(p[:, 8:10], p[:, 2:4].mean(1)) for p in points])
            local = unit(np.einsum("sti,stij->stj", a, axes))
            title, unit_name, values = label+f"ARM VS HUMAN F{start}", "deg", _angle(local, local[0, start])
    if values.shape != (3, len(human.time)) or not np.isfinite(values[:, start:stop+1]).all():
        raise ValueError("invalid metric values")
    return dict(title=title, unit=unit_name, values=values)


class _Panels(Panels):
    """One camera per physical instant, shared across the three columns and both playback rates."""
    def fix(self, view, camera, *, follow=False):
        self.fixed = super().camera(view)
        self.lookat = None
        if camera is not None:
            if len(camera) != 6 or not np.isfinite(camera).all() or camera[3] <= 0:
                raise ValueError("camera requires lookat XYZ, distance, azimuth and elevation")
            self.fixed.lookat[:] = camera[:3]
            self.fixed.distance, self.fixed.azimuth, self.fixed.elevation = camera[3:]
        if follow:
            offsets = np.zeros((len(self.base), 3))
            offsets[:, :2] = self.base[:, 0, :2]-self.base[0, 0, :2]
            if camera is None:
                self._fit_follow(view, offsets)
            self.lookat = self.fixed.lookat+offsets
        if self.signal:
            values = self.signal["values"][:, self.start:self.stop]
            lo, hi = (0., 180.) if "valid" in self.signal else self.limits
            hi = max(hi, 0.)
            self.limits = lo, hi
            self.graph = (values-lo)/(hi-lo)
        c = self.fixed
        return [*c.lookat.tolist(), c.distance, c.azimuth, c.elevation]

    def _fit_follow(self, view, offsets):
        """Fit the whole window once in translating coordinates, including drift in either G1 export."""
        feet = view == "feet"
        points = [self.base[:, [7, 8, 10, 11]] if feet else self.base]
        if feet:
            soles = sole_samples(load_robot("unitree_g1"))
            ids = [self.model.body(s+"_ankle_roll_link").id for s in SIDES]
        for q in self.poses:
            positions = []
            for pose in q[self.start:self.stop]:
                kin.forward(self.model, self.data, pose)
                if feet:
                    axes = self.data.xmat[ids].reshape(2, 3, 3)
                    p = self.data.xpos[ids, None]+soles @ axes.transpose(0, 2, 1)
                    positions.append(p.reshape(-1, 3))
                else:
                    positions.append(self.data.xpos[1:].copy())  # never include the fixed world body
            points.append(np.stack(positions))
        cloud = (np.concatenate(points, axis=1)-offsets[:, None]).reshape(-1, 3)
        lo, hi = cloud.min(0), cloud.max(0)
        lo[2] = min(lo[2], 0.)
        hi[2] += .08 if feet else .18
        cam = self.fixed
        cam.lookat[:] = .5*(lo+hi)
        # Project the moving cloud onto the fixed camera axes. Include depth so a near hand or
        # foot is still in view. Using the world-space run length would shrink every frame.
        a, e = np.deg2rad([cam.azimuth, cam.elevation])
        front = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        right = np.array([np.sin(a), -np.cos(a), 0.])
        up = np.cross(right, front)
        relative = cloud-cam.lookat
        pad = .09 if feet else .16
        span = np.maximum((np.abs(relative @ right)+pad)*self.h/self.w, np.abs(relative @ up)+pad)
        tangent = np.tan(np.deg2rad(self.model.vis.global_.fovy/2))
        cam.distance = max((.34 if feet else .88)/tangent, np.max(span/tangent-relative @ front))

    def camera(self, view):
        return self.fixed

    def frame(self, t, view):
        if self.lookat is not None:
            self.fixed.lookat[:] = self.lookat[t-self.start]
        image = super().frame(t, view)
        if self.lookat is not None:
            # The parent renderer anchors the 20 cm floor lines to integral world metres.
            draw = ImageDraw.Draw(image)
            y = image.height-35
            text = "FOLLOW CAMERA     0.20 m GRID     30 fps"
            x = image.width-16
            draw.rectangle((x-draw.textlength(text, self.fonts[1])-5, y-2, x+2, y+23), fill=NAVY)
            draw.text((x, y), text, "#BBD0DA", self.fonts[1], anchor="ra")
        return image

    def chart(self, draw, i, t):
        if "valid" in self.signal:
            self._swivel_chart(draw, i, t)
            return
        signal = self.signal
        if "titles" in signal:
            self.signal = dict(signal, title=signal["titles"][i])
        try:
            super().chart(draw, i, t)
        finally:
            self.signal = signal
        lo, hi = self.limits
        if lo < 0. < hi:
            # Distinguish a sign reversal from movement that stays on one side of zero.
            y = self.h+48+86-48*(-lo)/(hi-lo)
            x0, x1 = i*self.w+60, (i+1)*self.w-18
            k = x0+(x1-x0)*(t-self.start)/max(1, self.stop-self.start-1)
            for x in range(x0, x1-3, 8):
                if abs(x-k) > 7:
                    draw.line((x, y, x+3, y), "#88A1B7")

    def _swivel_chart(self, draw, i, t):
        """Keep the physical time cursor even when the elbow is straight. Never fill or connect a gap."""
        y = self.h+48
        x0, x1 = i*self.w+60, (i+1)*self.w-18
        valid = self.signal["valid"][i, self.start:self.stop]
        j = t-self.start
        value = f"{self.signal['values'][i, t]:.1f} deg" if valid[j] else ""
        draw.rectangle((x0-60, y, x1+17, y+self.chart_height-1), fill="#20354A")
        draw.text((x0-42, y+9), self.signal["title"], "#D3E5F0", self.fonts[2])
        draw.text((x1, y+7), value, "#FFFFFF", self.fonts[4], anchor="ra")
        for v, h in ((0, y+86), (90, y+62), (180, y+38)):
            draw.text((x0-7, h-1), str(v), "#98B7CD", self.fonts[3], anchor="rm")
            draw.line((x0, h, x1, h), "#58728B" if v == 90 else "#38536A")
        xs = np.linspace(x0, x1, len(valid))
        ys = y+86-48*self.graph[i]
        for a, b in spans(valid):
            if a == b:
                draw.ellipse((xs[a]-1, ys[a]-1, xs[a]+1, ys[a]+1), fill="#31E1CA" if a <= j else "#92C9CA")
                continue
            curve = list(zip(xs[a:b+1].tolist(), ys[a:b+1].tolist()))
            draw.line(curve, fill="#92C9CA", width=2)
            if j > a:
                draw.line(curve[:j-a+1], fill="#31E1CA", width=3)
        draw.line((xs[j], y+33, xs[j], y+91), "#FDB76F", 2)
        if valid[j]:
            draw.ellipse((xs[j]-4, ys[j]-4, xs[j]+4, ys[j]+4), fill="#FFF2D9")
        if i:
            draw.line((x0-60, y, x0-60, y+self.chart_height), NAVY, 2)

    def stamp(self, image, mode):
        draw = ImageDraw.Draw(image)
        x, y = image.width//2-50, image.height-27
        draw.rectangle((x-80, y-15, x+80, y+15), fill=NAVY)
        draw.text((x, y), "1x  NORMAL" if mode == "normal" else "0.25x  SLOW",
                  fill="#FDB76F", font=self.fonts[4], anchor="mm")


def _encode(panels, indices, folder, view):
    # Render the union only once. Normal playback reads every fourth synchronized quarter-speed frame.
    frames = sorted(set().union(*indices.values()))
    preview = frames[len(frames)//2]
    with ExitStack() as stack:
        encoders = {}
        for mode in indices:
            path = folder/(mode+".mp4")
            cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{3*panels.w}x{panels.total_height}", "-framerate", str(OUTPUT_FPS), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "2", "-crf", "16", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(path)]
            encoders[mode] = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for t in frames:
            image = panels.frame(t, view)
            for mode, proc in encoders.items():
                if (t-frames[0]) % STRIDES[mode] == 0:
                    panels.stamp(image, mode)
                    proc.stdin.write(image.tobytes())
            if t == preview:
                image.save(folder/"preview.png")
        for proc in encoders.values():
            proc.stdin.close()
        for mode, proc in encoders.items():
            if proc.wait():
                raise RuntimeError(f"ffmpeg failed on {mode} playback")
    return preview


def render(human, first, second, out, *, start=0, stop=None, view="front", labels=None, metric=None, speed="both",
           size=(480, 512), camera=None, follow=False):
    """Write 30 fps MP4s, one preview and a replay key. The optional curve is also saved at 120 Hz."""
    human, first, second, out = map(Path, (human, first, second, out))
    motion = Motion.load(human)
    n = len(motion.time)
    if motion.source.fps != SOURCE_FPS:
        raise ValueError("expected a 120 Hz study trajectory")
    stop = n-1 if stop is None else stop
    indices = samples(n, start, stop, speed)
    if labels is None:
        labels = [p.stem.upper() if first.stem != second.stem else f"{p.parent.name} / {p.stem}".upper()
                  for p in (first, second)]
    if (view not in VIEWS or isinstance(labels, str) or len(labels) != 2 or not all(isinstance(s, str) for s in labels)
            or len(size) != 2 or size[0] < 320 or size[1] < 240
            or not all(isinstance(v, int) and v % 2 == 0 for v in size)):
        raise ValueError("expected a named view, two labels and even panel dimensions >= 320 by 240")
    labels = list(labels)
    if metric is not None and metric not in METRICS:
        raise ValueError("unknown curve")
    if not isinstance(follow, bool):
        raise ValueError("follow must be a boolean")
    inputs = [human, first, second]
    config = dict(paths=[str(p.resolve()) for p in inputs], hashes=[file_hash(p) for p in inputs],
                  start=start, stop=stop, labels=labels, view=view, metric=metric, speed=speed, size=list(size),
                  camera=list(camera) if camera is not None else None)
    if follow:
        config["follow"] = True  # static films retain their existing replay keys
    key = out/"key.json"
    if key.exists():
        prior = json.loads(key.read_text())
        if (prior["config"] == config and all(file_hash(out/p) == sha for p, sha in prior["files"].items())):
            return prior
        raise FileExistsError("different or modified replay in output directory")
    out.mkdir(exist_ok=True, parents=True)
    trace = None
    if metric is not None:
        robot = load_robot("unitree_g1")
        model = kin.load_model(robot.model_path)
        poses = [read_export(path, model, motion)[0] for path in inputs[1:]]
        trace = signal(motion, robot, poses, metric, start, stop)
    with TemporaryDirectory(dir=out) as work:
        folder = Path(work)
        panels = _Panels(motion, inputs[1:], start, stop+1, size, labels, trace)
        try:
            fixed = panels.fix(view, camera, follow=follow)
            preview = _encode(panels, indices, folder, view)
            if follow:
                frames = np.arange(start, stop+1)
                write_npz(folder/"camera.npz", frames=frames, time=motion.time[frames],
                          source_frame=motion.source_frame[frames], lookat=panels.lookat,
                          distance=fixed[3], azimuth=fixed[4], elevation=fixed[5])
        finally:
            panels.close()
        if trace:
            frames = np.arange(start, stop+1)
            write_npz(folder/"metric.npz", frames=frames, source_frame=motion.source_frame[frames],
                      time=motion.time[frames], values=trace["values"][:, frames], unit=trace["unit"],
                      title=trace["title"], labels=np.array(["HUMAN", *labels]),
                      **({"titles": np.asarray(trace["titles"])} if "titles" in trace else {}),
                      **{k: trace[k][:, frames] for k in ("valid", "strict") if k in trace})
        files = {p.name: file_hash(p) for p in folder.iterdir()}
        result = dict(config=config, input_fps=SOURCE_FPS, output_fps=OUTPUT_FPS, frames=indices,
                      camera=fixed, preview_frame=preview, files=files)
        for name in files:
            (folder/name).replace(out/name)
        dump(key, result)
    return result



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", type=Path, help="HUMAN FIRST SECOND OUT")
    p.add_argument("--batch", type=Path, help="JSON list of replay windows")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, help="last included source frame, zero-based")
    p.add_argument("--view", choices=VIEWS, default="front")
    p.add_argument("--labels", nargs=2)
    p.add_argument("--size", type=int, nargs=2, default=(480, 512))
    p.add_argument("--camera", type=float, nargs=6, metavar=("X", "Y", "Z", "DIST", "AZ", "EL"))
    p.add_argument("--follow", action="store_true", help="follow human pelvis XY with one common camera")
    p.add_argument("--metric", choices=METRICS)
    p.add_argument("--speed", choices=(*STRIDES, "both"), default="both")
    args = vars(p.parse_args())
    files, batch = args.pop("files"), args.pop("batch")
    fields = ("human", "first", "second", "out")
    if batch is None and len(files) == 4:
        jobs = [dict(zip(fields, files))]
    elif batch is not None and not files:
        jobs = json.loads(batch.read_text())
        if not isinstance(jobs, list) or not jobs:
            p.error("batch must be a nonempty JSON list")
        for row in jobs:
            if not isinstance(row, dict) or not set(fields).issubset(row) or row.keys() - set(fields) - args.keys():
                p.error("expected human, first, second, out and known options in each batch record")
            for k in fields:
                row[k] = batch.parent/row[k]
    else:
        p.error("provide HUMAN FIRST SECOND OUT or --batch windows.json")
    for row in jobs:
        result = render(**(args | row))
        print(json.dumps(dict(out=str(row["out"]), frames={k: len(v) for k, v in result["frames"].items()})),
              flush=True)


if __name__ == "__main__":
    main()
