"""Port of MuJoCo's engine_collision_driver_test PinchingSucceeds (commit a54c9f1d7, shipped 3.5.0)."""
import sys, time, mujoco, numpy as np
XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="gripper" pos="0 0 0.5">
      <joint name="lift" type="slide" axis="0 0 1" damping="50"/>
      <geom type="box" size="0.2 0.05 0.02"/>
      <body name="left_finger" pos="-0.1 0 -0.1">
        <joint name="left_slide" type="slide" axis="1 0 0" damping="10"/>
        <geom type="FINGER" size="0.02 0.1 0.1"/>
      </body>
      <body name="right_finger" pos="0.1 0 -0.1">
        <joint name="right_slide" type="slide" axis="-1 0 0" damping="10"/>
        <geom type="FINGER" size="0.02 0.1 0.1"/>
      </body>
    </body>
    <flexcomp name="cloth" type="grid" dim="2" count="9 9 1" spacing="0.05 0.05 0.05" pos="0 0 0.1" radius="0.01">
      <edge equality="true"/>
    </flexcomp>
  </worldbody>
  <equality><joint joint1="right_slide" joint2="left_slide"/></equality>
  <tendon><fixed name="grasp"><joint joint="right_slide" coef="1"/><joint joint="left_slide" coef="1"/></fixed></tendon>
  <actuator>
    <position name="lift" joint="lift" kp="600" ctrlrange="-1 1"/>
    <position name="grasp" tendon="grasp" kp="200" ctrlrange="0 1"/>
  </actuator>
</mujoco>"""
for finger in ("box", "capsule" if False else "box"):
    pass
finger = sys.argv[1] if len(sys.argv) > 1 else "box"
xml = XML.replace("FINGER", finger)
if finger == "capsule":
    xml = xml.replace('type="capsule" size="0.02 0.1 0.1"', 'type="capsule" size="0.02 0.08"')
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
t = time.perf_counter()
for ph, (lift, grasp, n) in enumerate([(-0.35, 0, 1000), (-0.35, 0.8, 1000), (0.5, 0.8, 2000)]):
    for i in range(n):
        d.ctrl[:] = [lift, grasp]; mujoco.mj_step(m, d)
z = d.flexvert_xpos[:, 2]
print(f"{mujoco.__version__} finger={finger}: avg cloth z after lift = {z.mean():.3f} (test expects > 0.2); "
      f"frac verts > 3cm = {np.mean(z > 0.03 + 0.01):.2f}; {1e3*(time.perf_counter()-t)/4000:.2f} ms/step")
