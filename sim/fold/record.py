"""Offscreen video recording with a caption and an optional top-down inset."""

from __future__ import annotations

import pathlib

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for f in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Recorder:
    def __init__(self, m, d, path, fps=30, size=(720, 960), inset=True, lookat=(0.0, -0.36, 0.80),
                 distance=1.75, azimuth=200.0, elevation=-32.0):
        self.m, self.d = m, d
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.every = max(1, round(1.0 / fps / m.opt.timestep))
        self.h, self.w = size
        self.r = mujoco.Renderer(m, self.h, self.w)
        self.r_top = mujoco.Renderer(m, self.h // 3, self.w // 3) if inset else None
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "topdown")
        self.writer = imageio.get_writer(str(self.path), fps=fps, codec="libx264", quality=7, macro_block_size=8)
        self.caption = ""
        self.font, self.small = _font(26), _font(18)
        self.n = 0
        self.stats = ""

    def __call__(self):
        self.n += 1
        if self.n % self.every:
            return
        self.frame()

    def frame(self):
        self.r.update_scene(self.d, self.cam)
        img = Image.fromarray(self.r.render())
        if self.r_top is not None:
            self.r_top.update_scene(self.d, self.top)
            ins = Image.fromarray(self.r_top.render())
            img.paste(ins, (self.w - ins.width - 12, 12))
            ImageDraw.Draw(img).rectangle([self.w - ins.width - 12, 12, self.w - 12, 12 + ins.height], outline=(255, 255, 255), width=2)
        dr = ImageDraw.Draw(img)
        if self.caption:
            dr.rectangle([0, self.h - 52, self.w, self.h], fill=(0, 0, 0))
            dr.text((16, self.h - 44), self.caption, fill=(255, 255, 255), font=self.font)
        dr.text((16, 12), f"t = {self.d.time:5.1f} s (sim)  {self.stats}", fill=(255, 255, 255), font=self.small)
        self.writer.append_data(np.asarray(img))

    def hold(self, seconds=1.0):
        for _ in range(int(seconds * self.fps)):
            self.frame()

    def snapshot(self, path, camera=None):
        r = mujoco.Renderer(self.m, self.h, self.w)
        r.update_scene(self.d, self.cam if camera is None else camera)
        imageio.imwrite(str(path), r.render())

    def close(self):
        self.writer.close()
