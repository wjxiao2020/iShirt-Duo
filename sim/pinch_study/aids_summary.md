# Pinch aids study (fingertip x approach x surface), MuJoCo 3.17

**Bottom line: the model can't rank the three aids.** Every simulated flat-table "hold" I could
check is a contact artifact, not a friction pinch. That includes the existing
`best_cfg_30cm.json` result. The pads punch through the flex sheet during the press, and the
cloth is then lifted hooked over the pad tops or wedged inside the thin nail. The hold rates
below measure how easily each combination produces that artifact, not how well it would grip
a real shirt.

## Setup
- `pinch.py` has new options; the defaults reproduce the old behaviour bit-for-bit (checked
  against the old W run). Strategy `c` with tilt 0 and slide 0 is identical to `b`.
  - `pad_tip`: `box` (old sim pad) | `round` (ellipsoid, Stretch stock rubber solimp) |
    `nail` | `nail_grip` (1 mm hard lip, mu 0.35, 4 mm below the pad, flush with the inner face;
    `_grip` adds a 1 mm mu-2 rubber layer on the lip's inner face that stops 1 mm above the edge).
  - strategy `c`: SpeedFolding-style. The hand is tilted 8 deg about the finger-width axis
    (fingertips 14 mm apart in height), uses the same press/close-while-rising schedule as `b`,
    and slides 1 cm toward the high finger while closing.
  - `surface="mat"`: priority-2 table with solref 0.03 and mu 1.1. Measured tip sink is 3/5/7/10 mm
    at 10/20/30/50 N, against 1/2/2.5/3.5 mm on the "hard" table. The hard table already lets the
    pad sit about 2.5 mm below its surface at 30 N.
  - `mu_scale` multiplies every friction (cloth 0.49/0.70/0.91); `pinch_mode` is `interior`
    (old) or `edge` (closing across the hem, outer finger on bare table and the low finger in `c`).
  - `layers=2` stacks a second cloth.
  - Tunnelling metric `pad_verts` / `tunnelled_*` / `held_clean`: cloth vertices inside a pad's
    footprint that sit inside or above the pad. That can only happen if the pad passed through the sheet.
- Main sweep: 20 cm / n=14 cloth (same 1.5 cm mesh as the 30 cm project cloth). 12 cells x 24
  perturbations: press 10/20/30/50 N (spring, measured 8-49 N) x mu_scale 0.7/1.0/1.3 x
  {interior, edge}. Rise = press depth.
- Extra runs: timing (rise/depth = 0.5 and 1.5 at 30 N, 48 runs), 40 N (8), jitter (8), doubled
  cloth (4), 30 cm confirmation (6), and a search for a tunnel-free regime (8).
- Verification: all 69 runs that held before the metric existed were re-run deterministically.
  They reproduced exactly (0 mismatches) and were then classified.

## Hold rate per cell (main sweep, n=24 each)
| tip | approach | surface | held | 95% CI | no-tunnel holds | mean frac lifted |
|---|---|---|---|---|---|---|
| box (old sim pad) | b straight | table | 8/24 | 0.18-0.53 | 0 | 0.18 |
| box | b | mat | 9/24 | 0.21-0.57 | 0 | 0.18 |
| box | c tilt+slide | table | 1/24 | 0.01-0.20 | 0 | 0.01 |
| box | c | mat | 1/24 | 0.01-0.20 | 0 | 0.01 |
| nail_grip | b | table | 9/24 | 0.21-0.57 | 1 | 0.20 |
| nail_grip | b | mat | 7/24 | 0.15-0.49 | 0 | 0.15 |
| nail_grip | c | table | 4/24 | 0.07-0.36 | 1 | 0.10 |
| nail_grip | c | mat | 6/24 | 0.12-0.45 | 2 | 0.13 |
| round (stock-like) | b | table | 0/24 | 0-0.14 | 0 | 0 |
| round | b | mat | 0/24 | 0-0.14 | 0 | 0 |
| round | c | table | 1/24 | 0.01-0.20 | 0 | 0.01 |
| round | c | mat | 0/24 | 0-0.14 | 0 | 0 |

Effect of each factor on raw holds:

| factor | holds |
|---|---|
| press 10 / 20 / 30 / 50 N | 0/72, 1/72, 11/72, 34/72; at 40 N, 8/8 b-cells hold |
| friction scale 0.7 / 1.0 / 1.3 | 20, 15, 11 of 96 |
| interior / edge | 30, 16 of 144 |
| table / mat | 23, 23 of 144 |
| rise/depth 0.5 / 1.0 / 1.5 (at 30 N) | 4, 4, 4 of 24 |

When a run holds, it lifts about 50% of the cloth.

## Why the holds are artifacts
1. **Tunnelling.** 74 of the 80 holds that carry the metric had pad-through-sheet tunnelling,
   and most of those had it before closing even started. The 20 N runs don't tunnel and
   essentially never hold. Every regime that stopped tunnelling (dt 1 ms + pad solref 3 ms at
   30 and 50 N; dt 1 ms or pad solref 5 ms at 30 N) also stopped holding. A finer, thinner cloth
   (n=27, r=2 mm) still tunnelled, and so did the 30 cm `best_cfg` (6 cloth vertices above the
   pad tops before closing).
2. **Support-force breakdown.** I split the vertical force between cloth and gripper at the end
   of the hold. Every hold I checked, tunnelled or "clean", is carried by contact normals while
   friction pushes the cloth down. A real pinch has horizontal normals with friction carrying
   the weight; that never appears.
   - The 6 "clean" nail_grip holds show about +160 N of normal force on the 1 mm nail and about
     -95 N on the grip layer, for a 0.5 N cloth. The sheet is wedged inside the thin lip, a
     penetration artifact my pad-box classifier can't see.
3. **Chaos.** Moving the pinch point 2-5 mm flips holds at 30 N (box/b) and at 50 N (nail_grip/c/mat).

## What the sim can and cannot say
- None of the three aids can be ranked from this model: fingertip, SpeedFolding approach, or
  mat. The mat makes no difference even to the artifact rate (23 vs 23). Timing makes no
  difference. Friction trends are within noise.
- "Press harder" is not a real-robot lesson; it is the tunnelling threshold.
- The round, compliant stock-like pad never tunnels, so it never "holds". That says nothing about the real SG3 pad.
- Doubled cloth: the box at 30 N lifted only the top layer (top 0.61 / bottom 0.00). Every other
  doubled-cloth hold lifted both layers. All of these runs tunnelled, so this tells you nothing
  about layer selectivity.
- MuJoCo limits behind this:
  - flex-geom contact is per element (inflated triangles, r=4 mm, so the "cloth" is 8 mm thick)
    and has no continuous collision for flex;
  - soft constraints let pads sink mm-deep into the cloth and table, and contact stiffness doesn't
    scale with contact area, so the nail and the box sink alike;
  - the finger shaft above each pad has no collision;
  - noslip isn't supported with flex plus the discrete integrator.
  This model can't reproduce friction pinching of a flat sheet, and in 3.2.6 it doesn't "hold" at all.

## Real-robot recipe: untested by this sim, from the literature and mechanics
- **Approach (SpeedFolding).** Point the wrist straight down (pitch -90 deg) and roll it so the
  fingers close across the hem. Then add about 8 deg of tilt so the outer finger is about 1 cm
  lower. Start 4 cm above, descend until the lift effort shows contact, then close while moving
  about 1 cm toward the high finger and raising slowly. One complication: tilting about the
  finger-width axis needs a DW3 yaw/roll combination, not pitch alone.
- **Press.** Gentle, just enough to keep fingertip contact (a few N, or 2-5 mm of mat
  compression). Lighten it as the fingers close, as in strategy b. Don't read 50 N off this sim.
- **Fingertip.** A thin, stiff, slightly tapered nail (0.5-1 mm PETG/steel shim) proud of the
  rubber by 2-4 mm, with grippy tape on the inner face only. Keep the outer and bottom faces
  smooth so the tip slides along the mat.
- **Surface.** A 6-12 mm EVA/rubber mat is cheap to try. Its real benefit, the nail sinking under
  the cloth, depends on pressure (force per area) and can't be modelled here.
- **Validation.** Do an A/B on the robot instead: 20 grasps per cell (stock vs nail, straight vs
  tilt, table vs mat). Count successes and single- vs double-layer grasps on a folded shirt.

## Files
- `pinch.py` (new options and metrics), `sweep_aids.py` (plans main, timing, verify, custom),
  `analyze_aids.py`, `diag_tunnel.py`, `diag_support.py`
- `res_aids.jsonl` holds all runs. Tags: `tv:` = re-run of a hold with the tunnelling metric;
  `jit:`, `f40:`, `dbl:`, `30cm:`, `clean_*:` = the extra runs.
- No video: there is no genuine hold to show.
