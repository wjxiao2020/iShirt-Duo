"""Scene construction: Stretch + a legged table + optional rigid objects / cloth.

The Stretch MJCF comes from stretch_mujoco. We copy it with an absolute asset
path so our generated scene can live anywhere.
"""

from __future__ import annotations

import os
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np  # mujoco is imported inside build_scene so perception works without it

ROOT = pathlib.Path(__file__).resolve().parents[2]
STRETCH_MODELS = ROOT / "stretch_mujoco" / "stretch_mujoco" / "models"
BUILD = ROOT / "sim" / "build"

# Table: top surface height and footprint (world frame). The robot base sits at the
# origin and its arm extends toward -y, so the table's near edge is placed just past
# the lift carriage (y ~ -0.06). The base can roll *under* the tabletop.
TABLE_Z = 0.74
TABLE_NEAR_Y = -0.08
TABLE_DEPTH = 0.75
TABLE_HALF_X = 1.0
TABLE_THICK = 0.03
N_GRASP_SLOTS = 16  # cloth vertices one grasp can hold (layers, or a wide bar fingertip)

# Collision groups. Cloth collides with the table (and itself) but not the robot:
# the grasp is a constraint, so finger/cloth contacts would only fight it.
GROUP_ROBOT = 1
GROUP_CLOTH = 2


def _stretch_xml() -> pathlib.Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    src = (STRETCH_MODELS / "stretch.xml").read_text()
    src = src.replace('assetdir="assets"', f'assetdir="{STRETCH_MODELS / "assets"}"')
    # The lidar is ~360 rangefinder sensors and costs ~95% of each physics step.
    src = re.sub(r"<sensor>.*?</sensor>", "", src, flags=re.S)
    out = BUILD / f"stretch_abs_{os.getpid()}.xml"
    out.write_text(src)
    return out


def table_xml(friction: float = 0.6) -> str:
    y_c = TABLE_NEAR_Y - TABLE_DEPTH / 2
    top_z = TABLE_Z - TABLE_THICK / 2
    leg_h = (TABLE_Z - TABLE_THICK) / 2
    legs = ""
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx = sx * (TABLE_HALF_X - 0.04)
            ly = y_c + sy * (TABLE_DEPTH / 2 - 0.04)
            legs += f'<geom type="box" size=".02 .02 {leg_h:.3f}" pos="{lx:.3f} {ly:.3f} {leg_h:.3f}" material="wood"/>\n'
    return f"""
    <body name="table" pos="0 0 0">
      <geom name="table_top" type="box" size="{TABLE_HALF_X} {TABLE_DEPTH/2} {TABLE_THICK/2}"
            pos="0 {y_c:.3f} {top_z:.3f}" material="tabletop" friction="{friction} 0.005 0.0001"
            contype="{GROUP_ROBOT | GROUP_CLOTH}" conaffinity="{GROUP_ROBOT | GROUP_CLOTH}"/>
      {legs}
    </body>"""


@dataclass
class Cloth:
    """A 2D flex given as vertices (N,3 world) and triangles (M,3)."""

    name: str
    verts: np.ndarray
    tris: np.ndarray
    mass: float = 0.15
    rgba: str = "0.15 0.35 0.85 1"
    radius: float = 0.004
    young: float = 4e3  # membrane (in-plane stretch) stiffness; also edge equality keeps it inextensible
    bend_young: float = 30.0  # shell plugin bending stiffness (0 disables)
    selfcollide: str = "auto"
    friction: float = 0.7
    solref: str = "0.02 1"  # cloth contact softness (timeconst, dampratio); 0.004 exploded 1 in 5 towel folds
    edge_equality: bool = True
    landmarks: dict[str, int] = field(default_factory=dict)  # name -> vertex index

    def xml(self) -> str:
        pts = " ".join(f"{v:.5f}" for v in self.verts.reshape(-1))
        els = " ".join(str(i) for i in self.tris.reshape(-1))
        # 3.2.6 allows edge-length constraints OR membrane elasticity, not both.
        membrane = "" if self.edge_equality else (
            f'<elasticity young="{self.young}" poisson="0.2" thickness="0.002" damping="0.0005"/>')
        shell = ""
        if self.bend_young > 0:
            shell = f"""<plugin plugin="mujoco.elasticity.shell">
          <config key="young" value="{self.bend_young}"/><config key="poisson" value="0.0"/>
          <config key="thickness" value="0.002"/></plugin>"""
        return f"""
    <flexcomp name="{self.name}" type="direct" dim="2" radius="{self.radius}" mass="{self.mass}"
              rgba="{self.rgba}" point="{pts}" element="{els}">
      <contact selfcollide="{self.selfcollide}" internal="false" condim="3" friction="{self.friction} 0.005 0.0001"
               solref="{self.solref}" solimp="0.95 0.99 0.0005" contype="{GROUP_CLOTH}" conaffinity="{GROUP_CLOTH}"/>
      <edge equality="{str(self.edge_equality).lower()}" damping="0.002"/>
      {membrane}
      {shell}
    </flexcomp>"""


def build_scene(
    cloth: Cloth | None = None,
    objects_xml: str = "",
    extra_world_xml: str = "",
    timestep: float = 0.002,
    path: str | os.PathLike | None = None,
    table_friction: float = 0.6,  # bare tabletop; a rubber mat is ~1.2
) -> mujoco.MjModel:
    stretch = _stretch_xml()
    cloth_xml = cloth.xml() if cloth else ""
    grasp_eq = ""
    if cloth is not None:
        # One reusable point constraint; its target vertex is retargeted at grasp time.
        # Extra slots grasp_1.. let one pinch hold every layer of a folded stack.
        eqs = "".join(f'<connect name="{n}" body1="link_grasp_center" body2="{cloth.name}_0" anchor="0 0 0" active="false" solref="0.01 1"/>'
                      for n in ["grasp"] + [f"grasp_{i}" for i in range(1, N_GRASP_SLOTS)])
        grasp_eq = f"<equality>{eqs}</equality>"
    shell_ext = '<extension><plugin plugin="mujoco.elasticity.shell"/></extension>' if (cloth and cloth.bend_young > 0) else ""
    xml = f"""
<mujoco model="stretch_fold">
  <include file="{stretch}"/>
  <size memory="400M"/>
  <option timestep="{timestep}" solver="CG" tolerance="1e-6" iterations="80"/>
  <statistic center="0 -0.45 0.75" extent="1.0" meansize="0.05"/>
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
    <global offwidth="1280" offheight="960" azimuth="-60" elevation="-35"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.85 0.9 0.95" rgb2="0.4 0.5 0.6" width="256" height="1536"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1=".32 .32 .34" rgb2=".26 .26 .28" width="300" height="300"/>
    <material name="floor" texture="floor_tex" texrepeat="8 8" reflectance="0.05"/>
    <texture name="wood" type="2d" file="{STRETCH_MODELS / 'assets' / 'wood.png'}"/>
    <material name="wood" texture="wood"/>
    <material name="tabletop" rgba="0.93 0.93 0.9 1"/>
  </asset>
  {shell_ext}
  <worldbody>
    <light pos="0.3 -0.4 2.2" dir="-0.1 0.1 -1" directional="false" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <light pos="-1 1 2" dir="0.4 -0.4 -1" directional="true" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="floor"/>
    <camera name="overview" pos="1.15 0.75 1.75" xyaxes="-0.55 0.83 0 -0.5 -0.33 0.8" fovy="50"/>
    <camera name="topdown" pos="0 -0.42 2.05" xyaxes="1 0 0 0 1 0" fovy="42"/>
    {table_xml(table_friction)}
    {objects_xml}
    {cloth_xml}
    {extra_world_xml}
  </worldbody>
  {grasp_eq}
</mujoco>"""
    # Per-process default file so parallel trials (benchmark.py) do not overwrite each other.
    out = pathlib.Path(path) if path else BUILD / f"scene_{os.getpid()}.xml"
    out.write_text(xml)
    import mujoco

    return mujoco.MjModel.from_xml_path(str(out))
