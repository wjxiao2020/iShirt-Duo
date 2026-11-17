# Physical towel pinch from the edge, stock gripper — `sim/stage2_stretch_pinch.py`

Pinch and lift only, no fold. Stock Stretch SG3 gripper and nothing else: no attachments, no
weld/connect constraint, no magic grasp, no emulation. The rubber fingertip pads collide with the
flex towel, and only contact and friction lift it. Sequence:
1. **Open part-way.** Open the gripper about 4 cm between the pads, not fully.
2. **Hover.** Hover so the grasp centre is 5 mm inside the towel's edge, with the pads closing
   straight across the edge. The outer pad is over bare table and the inner pad over the towel.
3. **Descend.** Come down until the pads touch (measured contact force).
4. **Press.** Press down firmly. The lift is servoed on the measured pad force (`--press`, N).
5. **Close.** Close fully while still pressing. The inner pad drags the edge strip into the outer
   pad. Feed-forward on the lift cancels the SG3 tips swinging up as they close.
6. **Lift.** Lift 15 cm, hold, optionally shake ±6 cm.

**Why it used to grab the middle.** Fully open, the SG3 pads are 18 cm apart. Centred on the edge,
the inner pad landed about 10 cm into the towel and dragged a big fold out of the towel's middle.
Opening only about 4 cm keeps the pinch on the edge. The output field `grip_from_edge_cm` shows
where the gripped cloth started: 0–2 cm from the edge, i.e. the first one or two mesh rows.

**Speed.** One trial now takes about 40 s instead of about 3.5 min:
- **Coarser cloth mesh:** 15×15 instead of 21×21. Most of the step cost is the cloth's degrees of
  freedom and its roughly 2400 table contacts.
- **Shorter motions:** 8.5 s of sim instead of 13.6 s.
- **Looser solver tolerance:** 1e-6.

For a finer mesh, use `--set '{"n":21,"dt":0.002}'` (about 60 s per trial).

**Needs MuJoCo ≥ 3.5.** Flex friction pinching landed in 3.5.0. This runs on 4.0.1 in a second venv
(`.venv-mj`) using `stretch_mj_3.3.0.xml`. The rest of the sim stays on the pinned 3.2.6. The pad
collision flags must be set in the XML: MuJoCo's broad phase uses per-body masks computed at
compile time, so setting them after the model is compiled leaves pads and cloth not colliding.

**Is it a real pinch?** Two checks, from Sean's pinch study:
- **No punch-through:** count cloth vertices inside a pad's volume.
- **Friction carries the weight:** how much of the upward support comes from pad friction rather
  than contact normals.

A clean hold has no vertex inside a pad and more than 70 % of its support from friction. Forces
are averaged over 0.3 s of still holding.

Results (towel 30 cm, 0.13 kg, 4 mm thick, pad μ 2.0, table μ 0.6). Each cell is the friction
share of the support; ✅ means a clean friction hold. Every run held the towel up, and no run
punched through.

| pinch point | press | 15×15 still | 15×15 shaken | 21×21 @ 2 ms still | 21×21 @ 2 ms shaken |
|---|---|---|---|---|---|
| edge | 3 N | ⚠️ 25 % | ⚠️ 0 % | – | – |
| edge | 5 N | ✅ 100 % | ⚠️ 63 % | ✅ 100 % | ✅ 100 % |
| edge | **8 N** | ✅ 100 % | ✅ 100 % | ✅ 100 % | ✅ 100 % |
| corner | 3 N | not picked up | not picked up | – | – |
| corner | 5 N | ✅ 100 % | ✅ 100 % | ✅ 100 % | ⚠️ 52 % |
| corner | **8 N** | ✅ 100 % | ✅ 100 % | ✅ 100 % | ✅ 100 % |

- **8 N is the default.** It is the only press force that gives a clean friction hold at the edge
  and the corner, still and shaken, on both meshes.
- **Lighter presses fail.** At 3–5 N the pads gather too little cloth, so it ends up draped over
  a pad, or isn't picked up at all at the corner.
- **Landing tolerance.** Landing 0–10 mm inside the edge still holds. At 10 mm and shaken, the
  cloth ends up draped over a pad instead of pinched, so the default is 5 mm.
- **How much comes up.** An edge pinch lifts 40–48 % of the towel and a corner pinch 25–35 %,
  hanging from the pinched point.

Videos: `videos/stretch_pinch_edge.mp4` (edge, 8 N) and `videos/stretch_pinch_corner_shake.mp4`
(corner, 8 N, ±6 cm shake).

```
.venv-mj/bin/python sim/stage2_stretch_pinch.py --video                    # -> sim/out/stretch_pinch_edge_p8.mp4
FOLD_VIEW=1 .venv-mj/bin/mjpython sim/stage2_stretch_pinch.py --view       # live viewer
.venv-mj/bin/python sim/stage2_stretch_pinch.py --where corner --shake 0.06
```

Other flags:
- `--where edge|corner|interior`
- `--press N`
- `--inset m`: how far inside the edge the grasp centre lands
- `--shake m`
- `--set '{"open":0.0,"n":21}'`: any other setting. `open` is the gripper slide target before
  descending.

What this model can't tell you: the real SG3 pad is a compliant dome, modelled here as the stock
box with soft contact, and real towels are thicker and fluffier. Check the press forces and the
4 cm opening on the robot.

---

# Towel pinch (emulated) — `anish/towel-grasp`

Pinch a flat 30 cm towel with the Stretch SG3 fingertips, lift it 15 cm, hold, shake.
Code: `sim/fold/pinch.py` (grasp model), `sim/stage2_towel_pinch.py` (trials + sweep).

## Why emulate
`pinch_study/aids_summary.md` shows that MuJoCo flex cloth can't be held by pad friction:
every "hold" is the pad tunnelling through the sheet. The fold pipeline's magic grasp glues
the nearest vertex whenever the gripper closes, even if the fingers missed. This model
sits between the two.

## Model
- **Contact:** this was meant to make the fingertip pads collide with the cloth, but the
  collision flags are changed after the model is compiled. MuJoCo's broad phase filters on
  per-body masks computed at compile time, so pad/cloth contacts never actually happen in this
  model. The gate is purely geometric. The physical pinch (`stage2_stretch_pinch.py`, top of
  this file) sets the flags in the XML.
- **Gate:** the towel is pinched only if all four hold:
  1. the pads have closed (inner-face gap ≤ 12 mm);
  2. the cloth surface lies on the closing line across the 4 cm pad width (tested against the
     triangles, because the mesh is coarser than the pad gap);
  3. the tips are down at that surface (≤ 4 mm above it), not hovering;
  4. pad-on-cloth μ is higher than cloth-on-table μ, so the pads drag the cloth into a fold.
- **Hold:** the vertices under the pad footprint are tied to the hand with point constraints.
- **Slip:** a pinch has two friction faces, so it holds at most `F_max = 2·μ·F_grip`.
  - Load is the net constraint force in the plane of the pad faces. Force along the closing axis
    is carried by the pad normals.
  - Load isn't counted while the tips are within 1 cm of the table, because the table carries
    the cloth there.
  - If the load stays above F_max for 20 ms, the most loaded vertex is let go. Repeated
    overloads peel the towel out.
- **Release:** opening the fingers releases the towel.
- **Motion:** the SG3 tips swing up about 4 cm as they close, so the lift servoes the tips onto
  the table while closing ("press while closing").

## Results (towel 0.13 kg, μ = 0.8, lift 15 cm, 2 s hold, then ±8 cm arm shake)
Smallest squeeze force `F_grip` that still holds the towel at the end:

| pinch point | still | shaken | towel lifted | peak load |
|---|---|---|---|---|
| corner | 0.4 N | 0.5 N | 14–17 % | 0.57 N still / 0.70 N shaken |
| edge (fingers straddle it) | 0.5 N | 0.5 N | 27 % | 0.68 N |
| 2 cm inside edge | 0.5 N | 0.5 N | 31–33 % | 0.73 N |
| centre | 0.75 N | 0.75 N | 46–48 % | 0.91 N |
| 6 cm off the towel | never pinches | never pinches | 0 | – |

Raw rows: `sim/out/towel_pinch/sweep_shake{0,0.08}.jsonl`.

## How to read this
- In this model, the squeeze force needed is small, below 1 N. On the real robot the hard part
  is getting cloth between the tips, which the gate stands in for. The fingertip-holding force
  is much less likely to be the problem.
- What to measure on the real robot to calibrate: the squeeze at the SG3 pads (N) and
  towel-on-rubber μ. These are the `grip_force` and `mu` arguments.
- Condition 4 is the real failure mode to test. On a high-friction mat (μ_table > μ_pad) the
  model refuses every pinch.

## Run
```
pixi run pinch                     # one corner trial with video -> sim/out/towel_pinch_corner_g5.mp4
pixi run pinch-sweep               # 5 pinch points x grip forces, still
python sim/stage2_towel_pinch.py --where interior --grip 0.4 --shake 0.08 --video
```

---

# Edge grasp + fold, LeRobot style — `sim/stage2_towel_edge_fold.py`

## What LeRobot does
Source: huggingface.co/spaces/lerobot/robot-folding (bimanual OpenArm, 100 % on laid-out shirts).
From the Level 1 video:
- Custom wide claw jaws ("larger surface area… to grip, pinch, and slide fabric") come straight
  down, opened about 10 cm.
- The jaws straddle the cloth edge: one lands on the table just past the edge, the other on the
  cloth. They slide closed and gather the edge between them.
- Both arms grab the same edge about 30 cm apart, so the edge stays straight while it's lifted and
  laid over the fold line.

## Single-arm version on Stretch
Stretch has one arm, so a long jaw stands in for the second hand (Sean's 15 cm bar fingertips are
the same idea).
- **Jaw length:** `PinchGrasp(jaw_len=…)` lengthens the rubber pads along the edge. They render
  orange.
- **Straddle the edge:** `edge_fold()` rolls the wrist so the closing axis runs along the edge's
  outward normal. The closing point sits 1 cm inside the edge, with the outer jaw on the table.
- **Hold:** the same gated, friction-limited pinch as above. It holds the strip of edge under the
  jaws.
- **Carry:** a gravity-fold arc to the edge's mirror image, aiming 1 cm short of it.
- **Release:** lower until the stack under the cloth carries 70 % of the hanging load, then open.

## Results
Fold: left half of the 30 cm towel onto the right half. Six towel placements (±1.2 cm), grip 5 N.

| grasp | IoU vs ideal | vertex error | folded-edge spread |
|---|---|---|---|
| magic grasp (one vertex) | **0.934 ± 0.009** | 1.73 ± 0.03 cm | 5.65 ± 0.48 cm |
| stock SG3 pad (4 cm) | 0.859 ± 0.042 | 2.08 ± 0.34 cm | 4.73 ± 0.16 cm |
| 8 cm jaw | 0.892 ± 0.005 | 1.37 ± 0.02 cm | 4.86 ± 0.19 cm |
| 12 cm jaw | 0.861 ± 0.006 | 1.45 ± 0.01 cm | 4.03 ± 0.53 cm |
| 16 cm jaw | 0.839 ± 0.004 | **1.15 ± 0.03 cm** | 1.41 ± 0.52 cm |
| 24 cm jaw | 0.839 ± 0.009 | 1.22 ± 0.02 cm | **0.75 ± 0.16 cm** |

Every grasp held through the carry: 36 of 36 pinch runs and 6 of 6 magic runs. The near-edge fold
(wrist rolled 90°, 16 cm jaw) gives vertex error 1.35 cm and edge spread 0.26 cm.

- **Vertex error is the better score.** Footprint IoU only compares outlines. The magic grasp
  crumples the flap's edge into the middle (13 of 30 cm), which stays inside the outline, so its
  IoU looks best. Vertex error is how far each point of the towel ends up from the ideal fold, and
  edge spread is how straight the folded edge lies. On both, 16–24 cm jaws beat the magic grasp
  and the stock 4 cm pad.
- **Two fixes made folds repeatable.** Both apply to the real robot too.
  1. Don't place at a fixed height. Pressing the held edge into the layer below made the flex
     layers interpenetrate, and they sprang apart on release (IoU dropped to 0.16 in one run in
     three). Lowering until the load is taken over fixed it; on the robot, watch the lift effort.
  2. Don't overshoot the mirror point. A held edge doesn't spring back the way a single held
     point does, so overshoot drags the whole towel.

## Run
```
pixi run edge-fold          # 24 cm jaw, video -> sim/out/towel_edge_fold_left_pinch_jaw24cm.mp4
pixi run edge-fold-sweep    # the table above
python sim/stage2_towel_edge_fold.py --mode magic --video     # baseline
python sim/stage2_towel_edge_fold.py --edge near --jaw 0.16   # wrist rolled 90 degrees
```
