"""Stage 1: pick a rigid block and place it at a target point, using a real friction grasp.

Validates the scene, Stretch's reach on the table, the top-down IK and base control.
Run:  pixi run python sim/stage1_rigid.py
"""

import json

import numpy as np

from fold.scene import TABLE_Z
from fold.sim import OUT, make, say

START = np.array([-0.15, -0.30])
GOAL = np.array([0.20, -0.52])
H = 0.06  # block height

objects = f"""
<body name="block" pos="{START[0]} {START[1]} {TABLE_Z + H/2 + 0.001}">
  <freejoint/>
  <geom type="box" size="0.022 0.022 {H/2}" mass="0.12" rgba="0.1 0.5 0.9 1" friction="1.0 0.01 0.001" condim="4"/>
</body>
<site name="goal" pos="{GOAL[0]} {GOAL[1]} {TABLE_Z + 0.0005}" size="0.03 0.0005" type="cylinder" rgba="0.1 0.8 0.2 0.6"/>
"""


def main():
    # Rigid grasping wants elliptic friction cones + Newton (stretch_mujoco's defaults).
    m, d, bot, rec = make(objects_xml=objects, video="stage1_rigid.mp4", cone="elliptic", solver="Newton")
    block = m.body("block").id
    grasp_z = TABLE_Z + 0.032
    above = 0.14

    say(rec, "Stage 1: rigid pick-and-place (real friction grasp)")
    bot.settle(0.8)
    say(rec, "Move above the block")
    bot.move_to(np.r_[START, grasp_z + above], duration=2.0)
    say(rec, "Descend")
    bot.move_to(np.r_[START, grasp_z], duration=1.2)
    say(rec, "Close gripper")
    bot.gripper(True, duration=0.8)
    bot.settle(0.4)
    say(rec, "Lift")
    bot.move_to(np.r_[START, grasp_z + above], duration=1.2)
    lifted = d.xpos[block][2] - (TABLE_Z + H / 2)
    say(rec, "Carry to goal (base drives along x, arm extends in y)")
    bot.move_to(np.r_[GOAL, grasp_z + above], duration=3.0)
    say(rec, "Lower and release")
    bot.move_to(np.r_[GOAL, grasp_z + 0.004], duration=1.2)
    bot.gripper(False, duration=0.6)
    bot.settle(0.4)
    say(rec, "Retract")
    bot.move_to(np.r_[GOAL, grasp_z + above], duration=1.0)
    bot.settle(0.5)

    err = float(np.linalg.norm(d.xpos[block][:2] - GOAL))
    result = {"block_lifted_m": round(float(lifted), 3), "final_xy_error_m": round(err, 4), "sim_time_s": round(d.time, 2),
              "success": bool(lifted > 0.08 and err < 0.03)}
    say(rec, f"Done: placed {err*100:.1f} cm from goal  ({'SUCCESS' if result['success'] else 'FAIL'})")
    if rec:
        rec.hold(1.5)
        rec.snapshot(OUT / "stage1_final.png")
        rec.close()
    print(json.dumps(result, indent=2))
    (OUT / "stage1_result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
