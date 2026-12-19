"""Synchronized human / G1 / G1 diagnostic films, fixed world grid, optional blinded column order."""
import argparse
import hashlib
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import kin
from ..retarget import load_robot
from .files import dump
from .replay import read_export
from .source import PARENTS, Motion

TEAL, ORANGE = (.04, .55, .56, 1.), (.99, .36, .14, 1.)
INK, GREY = (.12, .21, .31, 1.), (.62, .68, .72, 1.)
NAVY = "#152536"
FONTS = "/usr/share/fonts/truetype/dejavu/"
VIEWS = {"front": (180., -13.), "side": (90., -13.), "back": (-35., -17.), "top": (180., -78.),
         "feet": (140., -12.)}


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONTS + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSansMono.ttf"), size)
    except OSError:
        return ImageFont.load_default(size=size)


def geom(scene, shape, size, position, color):
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g, shape, np.asarray(size, dtype=float), np.asarray(position, dtype=float),
                    np.eye(3).ravel(), np.asarray(color, np.float32))
    scene.ngeom += 1
    return g


def line(scene, a, b, radius, color, thin=False):
    kind = mj.mjtGeom.mjGEOM_LINE if thin else mj.mjtGeom.mjGEOM_CAPSULE
    g = geom(scene, kind, np.zeros(3), np.zeros(3), color)
    mj.mjv_connector(g, kind, radius, np.asarray(a, float), np.asarray(b, float))


def skeleton(scene, p):
    for i, j in enumerate(PARENTS):
        left = i in (1, 4, 7, 10, 13, 16, 18, 20)
        right = i in (2, 5, 8, 11, 14, 17, 19, 21)
        color = TEAL if left else ORANGE if right else INK
        if j >= 0:
            line(scene, p[i], p[j], .021 if i < 10 else .015, color)
        radius = .067 if i == 15 else .024
        geom(scene, mj.mjtGeom.mjGEOM_SPHERE, [radius] * 3, p[i], color)


def floor(scene, center):
    box = mj.mjtGeom.mjGEOM_BOX
    x, y = np.round(center[:2])
    geom(scene, box, [55., 55., .01], [x, y, -.0102], (.88, .91, .93, 1.))
    for i in range(-32, 33):
        c = (.48, .55, .60, 1.) if i % 5 == 0 else (.69, .75, .78, 1.)
        line(scene, [x + i * .2, y - 7, 0], [x + i * .2, y + 7, 0], 1., c, True)
        line(scene, [x - 7, y + i * .2, 0], [x + 7, y + i * .2, 0], 1., c, True)


class Panels:
    def __init__(self, human, paths, start, stop, size, labels, signal=None):
        self.motion, self.start, self.stop = human, start, stop
        self.w, self.h = size
        self.labels = ["HUMAN"] + labels
        self.signal = signal
        self.chart_height = 100 if signal else 0
        self.total_height = self.h + 96 + self.chart_height
        self.model = m = kin.load_model(load_robot("unitree_g1").model_path)
        self.poses = [read_export(path, m, human)[0] for path in paths]
        self.data = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = self.w, self.h
        m.vis.global_.fovy = 23.
        m.vis.quality.offsamples = 4
        m.vis.headlight.ambient[:] = .59
        m.vis.headlight.diffuse[:] = .52
        m.vis.headlight.specular[:] = .12
        self.renderer = mj.Renderer(m, height=self.h, width=self.w, max_geom=500)
        p = human.joints[start:stop]
        yz = (p[:, 16] - p[:, 17])[:, :2]
        heading = np.unwrap(np.arctan2(-yz[:, 0], yz[:, 1]))
        self.heading = float(np.rad2deg(heading[0]))
        self.base = p
        self.fonts = font(19, True), font(15), font(14, True), font(14), font(16, True)
        if self.signal:
            values = signal["values"][:, start:stop]
            low = min(np.min(values), 0.)
            high = max(np.max(values), low + .01)
            self.graph = (values - low) / (high - low)
            self.limits = low, high

    def camera(self, view):
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, cam)
        a, e = VIEWS[view]
        cam.azimuth, cam.elevation = self.heading + a, e
        p = self.base
        if view == "feet":
            p = p[:, [7, 8, 10, 11]]
            if self.signal and "markers" in self.signal:
                p = self.signal["markers"][:, self.start:self.stop].transpose(1, 0, 2)
        lo, hi = p.min((0, 1)), p.max((0, 1))
        lo[2] = min(lo[2] - .07, -.11)
        hi[2] += .24
        center = (hi + lo) / 2
        cam.lookat[:] = center
        extent = np.linalg.norm(hi[:2] - lo[:2])
        span = max(hi[2] - lo[2], extent * self.h / self.w + .22, .68 if view == "feet" else 1.76)
        cam.distance = 1.12 * span / (2 * np.tan(np.deg2rad(self.model.vis.global_.fovy / 2)))
        return cam

    def chart(self, draw, i, t):
        """A shared physical scale across columns. The cursor follows the exact pose shown in this frame."""
        y = self.h + 48
        x0, x1 = i * self.w + 18, (i + 1) * self.w - 18
        values = self.signal["values"]
        value = f"{values[i, t]:.1f} {self.signal['unit']}"
        draw.rectangle((x0 - 18, y, x1 + 17, y + self.chart_height - 1), fill="#20354A")
        draw.text((x0, y + 9), self.signal["title"], "#D3E5F0", self.fonts[2])
        draw.text((x1, y + 7), value, "#FFFFFF", self.fonts[4], anchor="ra")
        x0 += 42
        for v, h in zip(self.limits, (y + 86, y + 38)):
            draw.text((x0 - 7, h - 1), f"{v:.0f}", "#98B7CD", self.fonts[3], anchor="rm")
            draw.line((x0, h, x1, h), "#38536A", 1)
        count = self.stop - self.start
        axis = np.linspace(x0, x1, count)
        pts = list(zip(axis.tolist(), (y + 86 - self.graph[i] * 48).tolist()))
        draw.line(pts, fill="#92C9CA", width=2)
        u, v = pts[t - self.start]
        draw.line(pts[:t - self.start + 1], fill="#31E1CA", width=3)
        draw.line((u, y + 33, u, y + 91), "#FDB76F", 2)
        draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill="#FFF2D9")
        if i:
            draw.line((x0 - 60, y, x0 - 60, y + self.chart_height), NAVY, 2)

    def frame(self, t, view):
        cam = self.camera(view)
        image = Image.new("RGB", (3 * self.w, self.total_height), NAVY)
        draw = ImageDraw.Draw(image)
        info = self.motion.meta["record"]
        title = f"{info['dataset'].upper()}   /   {info['id'].upper()}   /   {view.upper()}"
        draw.text((18, 12), title, "#EDFAFF", self.fonts[0])
        counter = f"FRAME  {t:04d}    {self.motion.time[t]:06.2f} s    SOURCE  {self.motion.source_frame[t]:07.2f}"
        draw.text((image.width - 16, 14), counter, "#BCE7DF", self.fonts[1], anchor="ra")
        for i, label in enumerate(self.labels):
            self.data.qpos[:] = self.poses[max(i - 1, 0)][t]
            mj.mj_forward(self.model, self.data)
            self.renderer.update_scene(self.data, camera=cam)
            scene = self.renderer.scene
            if i == 0:
                scene.ngeom = 0
                skeleton(scene, self.motion.joints[t])
            else:
                for j in range(scene.ngeom):
                    g = scene.geoms[j]
                    if g.objtype != mj.mjtObj.mjOBJ_GEOM or g.objid < 0:
                        continue
                    name = self.model.body(int(self.model.geom_bodyid[g.objid])).name
                    if any(k in name for k in ("wrist_yaw", "ankle_roll")):
                        g.rgba[:] = TEAL if name.startswith("left") else ORANGE
                    else:
                        g.rgba[:] = INK if any(k in name for k in ("knee", "hip", "elbow", "pitch")) else GREY
            floor(scene, cam.lookat)
            if self.signal and "markers" in self.signal:
                p = self.signal["markers"][i, t]
                geom(scene, mj.mjtGeom.mjGEOM_SPHERE, [.012] * 3, p, (1., .69, .04, 1.))
                if view == "feet":
                    ref = p * [1., 1., 0.]
                    line(scene, ref, p, .003, (1., .69, .04, 1.))
            im = Image.fromarray(self.renderer.render())
            x = i * self.w
            image.paste(im, (x, 48))
            draw.rectangle((x + 12, 60, x + 33 + draw.textlength(label, self.fonts[2]), 87), fill=NAVY)
            draw.text((x + 22, 65), label, "white", self.fonts[2])
            if i:
                draw.line((x, 48, x, self.h + 48), NAVY, width=2)
            if self.signal:
                self.chart(draw, i, t)
        y = self.total_height - 29
        draw.ellipse((20, y - 3, 30, y + 7), "#10B6B7")
        draw.text((38, y - 6), "LEFT", "#EEF5F9", self.fonts[1])
        draw.ellipse((102, y - 3, 112, y + 7), "#FF6B38")
        draw.text((120, y - 6), "RIGHT", "#EEF5F9", self.fonts[1])
        draw.text((image.width - 16, y - 6), "FIXED CAMERA     0.20 m GRID     30 fps", "#BBD0DA",
                  self.fonts[1], anchor="ra")
        fraction = (t - self.start + 1) / (self.stop - self.start)
        draw.rectangle((0, self.total_height - 5, round(fraction * image.width), self.total_height), fill="#14B6B3")
        return image

    def close(self):
        self.renderer.close()


def render(human, first, second, out, *, peak=None, seconds=1., view="front", blind=False, seed=13,
           labels=None, size=(480, 512), still=False, signal=None):
    motion = Motion.load(human)
    n, fps = len(motion.time), motion.source.fps
    if peak is not None and not 0 <= peak < n:
        raise ValueError("peak outside clip")
    if seconds <= 0:
        raise ValueError("duration must be positive")
    radius = round(seconds * fps)
    start, stop = (0, n) if peak is None else (max(0, peak - radius), min(n, peak + radius + 1))
    peak = (start + stop) // 2 if peak is None else peak
    out.mkdir(parents=True, exist_ok=True)
    paths = [first, second]
    order = labels or [p.stem.upper() for p in paths]
    if blind:
        if hashlib.sha256(f"{seed}/{human.parent.name}".encode()).digest()[0] % 2:
            paths, order = paths[::-1], order[::-1]
            if signal:
                signal = {k: a[[0, 2, 1]] if k in ("markers", "values") else a for k, a in signal.items()}
        labels = ["A", "B"]
    else:
        labels = order
    panels = Panels(motion, paths, start, stop, size, labels, signal)
    frames = np.clip([peak - 6, peak - 1, peak, peak + 6], start, stop - 1)
    views = ["front", "side", "top" if view != "feet" else "feet"]
    try:
        if not still:
            command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{3 * size[0]}x{panels.total_height}", "-r", str(fps), "-i", "-", "-an",
                       "-c:v", "libx264", "-threads", "3", "-pix_fmt", "yuv420p", "-crf", "16",
                       "-movflags", "+faststart", str(out / "compare.mp4")]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
                for t in range(start, stop):
                    enc.stdin.write(panels.frame(t, view).tobytes())
                enc.stdin.close()
                if enc.wait():
                    raise RuntimeError("ffmpeg failed")
        w, h = 3 * size[0] // 2, panels.total_height // 2
        if view not in views:
            panels.frame(peak, view).save(out / "peak.png")
        sheet = Image.new("RGB", (w * len(views), h * len(frames)))
        for i, t in enumerate(frames):
            for j, angle in enumerate(views):
                frame = panels.frame(t, angle)
                if i == 2 and angle == view:
                    frame.save(out / "peak.png")
                sheet.paste(frame.resize((w, h), Image.Resampling.LANCZOS), (w * j, h * i))
        sheet.save(out / "views.png")
    finally:
        panels.close()
    dump(out / "key.json", dict(order=order, paths=[str(p) for p in paths], first=start, stop=stop,
                                frames=frames, angles=views, view=view, peak=peak, fps=fps, seed=seed, blind=blind))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("human", "first", "second", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--peak", type=int)
    p.add_argument("--seconds", type=float, default=1.)
    p.add_argument("--view", choices=VIEWS, default="front")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--labels", nargs=2)
    p.add_argument("--still", action="store_true")
    p.add_argument("--seed", type=int, default=13)
    render(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
