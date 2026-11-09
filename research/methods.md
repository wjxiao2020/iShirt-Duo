# Cloth folding methods: literature and open-source review for one-arm Stretch 3 shirt folding

Compiled 2026-11-03. Every claim has a URL. "Read" means I pulled the PDF and read the cited passage. "Unverified" means I only saw an abstract, a snippet, or a secondary source.

---

## 0. Summary

- **The biggest real-robot failure in the literature is the grasp, not the fold plan.** Several sources say so directly:
  - Ganapathi et al.: "the most frequent failure mode is an unsuccessful grasp of the fabric which is compounded for tasks that require more actions" ([arXiv 2003.12698](https://arxiv.org/abs/2003.12698), read).
  - PR2 g-fold: every shirt failure happened when grasping previously folded cloth: "Either the robot did not reach far enough and grasped nothing, or reached too far and heavily bunched the cloth" ([WAFR 2010 PDF](https://people.eecs.berkeley.edu/~pabbeel/papers/vandenBergMillerGoldbergAbbeel_WAFR2010.pdf), read).
- **Folds land short or drag the stack mainly because of the carry trajectory.** Holding a fixed carry height and then releasing causes it. The evidence:
  - Petrík et al. measured real strips. A triangular (g-fold-style) path landed short by 36.8 mm on average. A circular arc overshot by 62.7 mm. A path that first lifts the flap until the on-table part already matches the folded state, then rotates it over, was accurate ([arXiv 1904.01298](https://arxiv.org/abs/1904.01298), [arXiv 1902.11021](https://arxiv.org/abs/1902.11021), read).
  - Li et al. (Baxter): "if the moving trajectory is too low and close to the garment, the folded part will fall down, pull the rest, and cause drift of the whole garment"; too high "will cause extra wrinkles or even piling up" ([IROS 2015 PDF](https://www.cs.columbia.edu/~allen/PAPERS/iros_2015_yli.pdf), read). This is your second-side-fold symptom.
- **One-arm T-shirt folding sets a modest ceiling.** On a UR5 the best published one-arm result is mean IoU 0.69 for scripted shape-matching, against 0.74 for a human teleoperator. The scorer gives a perfectly folded goal 0.98 ([arXiv 2204.10297](https://arxiv.org/abs/2204.10297), read). Your simulated 0.43 should be compared against that range, measured the same way (section 6).
- **No published Stretch cloth-folding work exists that I could find.** The closest Stretch cloth work is blanket pick-and-place on a Stretch RE1 (Bodies Uncovered). It gives a Stretch-native grasp recipe, covered in section 3.
- **Learning methods (diffusion policy, ACT, pi0) are not a sensible primary path in 5 weeks.** The one-arm benchmark paper found that a policy learned from 2 demos matched a scripted policy (0.68 vs 0.69 IoU). Its conclusion: "Further progress on the folding subtask will likely benefit more from the design of manipulation primitives than from algorithmic innovations" ([arXiv 2204.10297](https://arxiv.org/abs/2204.10297), read).

---

## 1. Folding sequences and primitives

### 1.1 Gravity-based folding ("g-fold"): van den Berg, Miller, Goldberg, Abbeel, WAFR 2010; Miller et al., IJRR 2011

Sources: [WAFR PDF](https://people.eecs.berkeley.edu/~pabbeel/papers/vandenBergMillerGoldbergAbbeel_WAFR2010.pdf) and [IJRR PDF](https://goldberg.berkeley.edu/pubs/miller-folding-IJRR-2011.pdf) (both read); project page [rll.berkeley.edu/IJRR2011](https://rll.berkeley.edu/IJRR2011).

**Model.** At all times, part of the cloth lies flat on the table and part hangs vertically from the grippers. Points on the table are held by friction and gravity and need no grasp. The hanging part is immobilized only if every convex vertex is held, except vertices where gravity points into the cloth.

**Trajectory.** The fold line becomes a moving "baseline". For a held vertex at distance y_v from the fold line, the gripper follows `x = x_v`, `y = y_b`, `z = y_v - |y_b|`, with y_b sweeping from y_v to -y_v. The gripper therefore rises while moving toward the crease, peaks at height y_v directly above the fold line, then descends while moving outward to the mirror point. The flap is supported the whole time. It never drops onto the stack from a fixed carry height.

**Rules for one gripper:**
- One gripper grasps all layers, so vertices that coincide after earlier folds need one grasp. Example: a folded sleeve tip sitting on a shoulder corner.
- A vertex "fully covered" by cloth above and below is pinned by inter-layer friction and need not be held ("sandwiching").
- Gripper size is modelled as a radius. Grip points inside one radius are clustered into a single grasp at the cluster centre.

**Practical setup:**
- "We used a soft working surface, so the relatively thick grippers can easily get underneath the cloth."
- The robot moved slowly, both to avoid cloth dynamics and to improve arm accuracy.

**Results.** Towels 9/9, short-sleeve shirts 7/9, long-sleeve shirts 5/9, pants 7/9.

**Failure cause.** Open loop, the folded-vertex location is derived geometrically, so errors compound.

**Fix (IJRR 2011).** After each fold, the robot re-images the garment. It re-fits a folded model, seeding the parameters with the intended fold. Landmarks are "relocated to their nearest neighbor on the observed contour" to avoid grasping virtual points. With this, failing to grasp previously folded cloth "is virtually eradicated". The paper also notes:
- Fold tracking worked best with a stationary camera, so the robot stayed put.
- "grasp imprecision ... remains a substantial issue: particularly on smaller articles, where the error relative to the size is often fairly high." This is directly relevant to a small T-shirt.

**Why it matters for you.** Your side fold in two grasps is g-fold-infeasible for one gripper. The side flap has at least two convex vertices that need support at once (the shoulder or armpit end and the hem corner). Folding half, releasing, then folding the other half leaves the first half's crease unsupported while the second grasp drags across it.

The g-fold remedies:
- Choose fold lines so the flap's required grip points fall within one gripper radius. Short or narrow flaps, or flaps whose corners already coincide after earlier folds, qualify.
- Use a single grasp at the centre of the flap's outer edge, so the remaining corners are carried by cloth stiffness. Lips et al. fold towels with one arm this way: grasp the middle of the side and fold in an arc ([repo](https://github.com/tlpss/workshop-icra-2022-cloth-keypoints), [arXiv 2205.06714](https://arxiv.org/abs/2205.06714); unverified detail from search snippet).

Inference: test in sim whether one mid-edge grasp with a g-fold trajectory beats two sequential grasps on the side fold.

### 1.2 Maitin-Shepard et al., ICRA 2010 (PR2 towel folding)

Source: [project page](https://rll.eecs.berkeley.edu/pr/icra10/), [PDF](https://rll.berkeley.edu/pr/icra10/cloth-grasp-geometric-towel-folding-icra2010.pdf) (read).

The folds are bimanual and partly in the air: the towel is held taut and pulled across the table edge. That part does not transfer to one arm.

The transferable idea is closed-loop placement. Before release, the robot estimates the on-table corners and aligns the held corners to them, then releases.

### 1.3 Folding trajectory studies (answers "why folds land short")

**Petrík, Smutný, Kyrki: static instability ([arXiv 1902.11021](https://arxiv.org/abs/1902.11021), read).** Strip folding contains a static instability, a snap-through:
- The triangular (g-fold) path makes the strip touch itself earlier than planned, so the fold lands short.
- The circular path makes it touch later than planned, so the fold overshoots.
- The "R-path" first raises the strip "until the part of the strip which lies on the ground is same as in the folded state; the rest of the path does not change the amount of the strip which lies on the ground". It is statically stable for real fabrics, which have internal friction.

The paper names "a collapse of a single arm rectangular garment folding" as a target application. Single-arm garment path generation is in Petrík et al., *Advanced Robotics* 2017 ([figshare video and abstract](https://figshare.com/articles/Single_arm_robotic_garment_folding_path_generation/5374987/1); abstract only, unverified). The abstract says the paths "prevent the garment from slipping while folding on a low friction surface".

**Petrík & Kyrki: feedback-based strip folding ([arXiv 1904.01298](https://arxiv.org/abs/1904.01298), read).** Measured layer displacement on real fabric:
- Triangular path: -36.8 mm (lands short).
- Circular path: +62.7 mm (overshoots).
- Closed-loop feedback controller: within ±20 mm on all strips.
- An earlier physics-model path: under 10 mm.

**Li et al., IROS 2015 ([PDF](https://www.cs.columbia.edu/~allen/PAPERS/iros_2015_yli.pdf), read).** Bézier fold trajectories were optimized in simulation using measured cloth-table friction (a tilt-the-table test) and shear. They report 9.3/10 average success on a Baxter. The failure modes are quoted in section 0: low and flat trajectories drag the garment; too-high ones pile it up.

**De Gusseme & wyffels, Frontiers in Neurorobotics 2022 ([PMC9493483](https://pmc.ncbi.nlm.nih.gov/articles/PMC9493483/), read).** A two-parameter quadratic Bézier trajectory:
- **Height ratio:** peak height as a fraction of half the start-to-end distance.
- **Tilt:** rotation about the start-to-end line, 0-60°.
- **End pose:** the start pose rotated 175° about the fold line, so it deliberately stops 5° short of a full flip, at 5 cm height.

Findings:
- Sleeve folds work well at height ratio 0.4-0.8 and tilt 15-45°.
- Side folds want "high, straight trajectories"; tilting is "universally bad".
- Very low trajectories cause large wrinkles. Thick cloth slides once horizontal gripper force exceeds static friction.
- 1 s folds "almost always move too far due to inertia". The default fold took 4 s.
- "adapting the trajectory to ... the folding step is crucial."
- Limitations: simulation only, single layer.

**Synthesis for you:**
- Lift the grasped edge so the flap hangs and the crease forms on the fold line.
- Translate across with the gripper roughly above the moving crease (g-fold height profile, or the R-path variant).
- Fold slowly, a few seconds per fold.
- End slightly short of the mirror point, low, before opening.
- Tune height per fold step. The side folds want a high, untilted path.

A low, fixed-height carry is the documented cause of "folded part falls, pulls the rest" (Li 2015).

### 1.4 SpeedFolding: Avigal et al., IROS 2022

Sources: [arXiv 2208.10552](https://arxiv.org/abs/2208.10552) (read), [project](https://pantor.github.io/speedfolding), [code](https://github.com/pantor/speedfolding).

**System.** Bimanual ABB YuMi. BiMaMa-Net predicts primitives (fling, drag, pick-and-place, fold, move) from overhead RGBD. Results: 93% fold success, under 120 s per fold, trained on 4,300 actions.

**Folding.** A template is registered by particle-swarm optimization. For each fold line, two pick points on the flap contour are chosen to maximize the quadrilateral (entry point, p1, p2, exit point). Place poses mirror the pick poses across the fold line.

**Grasp recipe (directly reusable).** "Each gripper moves 4 cm above the grasp pose, rotates 8° so that one fingertip is below the other, and moves 1 cm towards the direction of the higher fingertip. This motion improves the success for grasping in particular at the edge of the garment."

**Hardware:**
- "fingertips are extended by small 3D printed teeth to improve grasping."
- "A thin sponge mattress is placed on the workspace to allow the grippers to reach below the garment."

**Single-arm pick-and-place.** "the second arm presses down the garment at a point on a line extending the pick from the place pose." This is their fix for the stack-dragging problem. One arm cannot replicate it at the same time (see Rec. 4).

**Limitations.** "frequent failure case during top-down grasps ... may require different gripper jaws that are better suited for top-down grasps."

**Metric.** Success means the majority vote of three reviewers judges the garment folded, within at most 10 actions. Grasp success means "the gripper holds the garment after an executed action". Grasp success was over 96%.

### 1.5 FabricFlowNet: Weng et al., CoRL 2021

Source: [arXiv 2111.05623](https://arxiv.org/abs/2111.05623) (read).

**Method.** A goal-conditioned policy predicts pick points. Place points come from optical flow between the current and goal depth images, `q = p + f(p)`. The policy switches to single-arm when the two picks or places nearly coincide. It is trained in SoftGym and pickers lift to a fixed 7.5 cm.

**Real results.** 0.80 mean IoU over 3 trials on a square cloth, 0.53 for the no-flow ablation. The authors say IoU "serves as a reasonable proxy metric" because real particle error is unobservable. T-shirt generalization was shown qualitatively.

**Relevance.** Low. It needs sim training, depth sim-to-real alignment, and a goal image per sub-fold. You would gain little over your scripted folds.

### 1.6 Cloth Funnels: Canberk et al., ICRA 2023

Sources: [arXiv 2210.09347](https://arxiv.org/abs/2210.09347) (read), [project](https://clothfunnels.cs.columbia.edu).

**Contribution.** Mainly canonicalization from crumpled states. Your shirt starts flat, so that part is less relevant.

**Folding heuristic.** Only two bimanual steps:
1. Sleeves to the 1/4 and 3/4 points of the waist line. Place points are clamped to "an arm's length distance away from the shoulder keypoints", so short sleeves are not stretched.
2. Shoulders to waist.

On one arm, that is about four grasps, against your seven.

**Metric.** Folding success is a "thresholded R_Unf ... where the boundary is chosen qualitatively". They also report IoU and coverage against the goal mask.

### 1.7 FlingBot and single-arm flinging

- **FlingBot** ([arXiv 2105.03655](https://arxiv.org/abs/2105.03655), [project](https://flingbot.cs.columbia.edu/)) uses two UR5s with a pick, stretch, and fling primitive. It reaches over 80% coverage within 3 actions. In simulation, fling improved coverage by 63.1%, against 29.2% for pick-and-place and 24.2% for pick-and-drag.
- **Single-arm fling** (Chen et al., ISRR 2022, [arXiv 2206.08921](https://arxiv.org/abs/2206.08921), read): a UR5 reaches 60-94% coverage. The authors say single-arm flings "are very sensitive to trajectory parameters". Their trajectory parameter ranges include 1-3 m/s end-effector speeds.
- **RotateIt!** ([arXiv 2609.19817](https://arxiv.org/pdf/2609.19817)) proposes single-arm dynamic rotation for unfolding. Unverified, not read.
- **Feasibility on Stretch: no.**
  - Your shirt starts flat, so smoothing is not your bottleneck.
  - Stretch 3 speeds are well below the 1-3 m/s that single-arm fling uses. I found no official Stretch 3 speed figure. The Stretch 4 datasheet lists lift 50 cm/s and arm 70 cm/s ([datasheet](https://hello-robot.com/wp-content/uploads/2026/05/HelloRobot-DataSheet-Stretch-4-Rev5_AsLaunched.pdf)), and a forum post says Stretch 4 is about 2x faster than Stretch 3 ([forum](https://forum.hello-robot.com/t/introducing-stretch-4/1505)). Unverified.
  - Quasi-static drag, as in SpeedFolding's drag and FlingBot's pick-and-drag, is feasible. It is effectively what your "inspect-and-fix" tried, which gave no gain.

### 1.8 UniFolding: Xue et al., CoRL 2023

Sources: [arXiv 2311.01267](https://arxiv.org/abs/2311.01267) (read), [project](https://unifolding.robotflow.ai).

**Method.** Dual Flexiv arms. A point-cloud policy (UFONet) is trained from VR demonstrations, then human-in-the-loop fine-tuned. Out of scope for 5 weeks.

**Useful metric caveat.** Short-sleeve shirts had a lower fold success rate "despite having higher IoU and Coverage", because "if the sleeves are curled up or covered, they may not affect the IoU or Coverage significantly". IoU alone hides sleeve defects.

### 1.9 Seita, Hoque, Ganapathi (Berkeley fabric line)

- **Seita et al., fabric smoothing by imitation from an algorithmic supervisor** ([arXiv 1910.04854](https://arxiv.org/abs/1910.04854)): runs on a dVRK and uses coverage as the metric. Episodes terminate at ≥92% coverage (per [VSF arXiv 2003.09044](https://arxiv.org/abs/2003.09044), read).
- **VisuoSpatial Foresight** ([arXiv 2003.09044](https://arxiv.org/abs/2003.09044), [site](https://sites.google.com/view/fabric-vsf)): a video-prediction model plus MPC. Training it is far too heavy for 5 weeks.
- **Ganapathi et al., dense correspondences** ([arXiv 2003.12698](https://arxiv.org/abs/2003.12698), read):
  - Uses a single YuMi arm on fabric up to 12" × 12".
  - "we place a layer of 1 inch foam rubber below the fabric".
  - Fold success means the result is "visually consistent with the goal image".
  - Smoothing followed by a double-triangle fold succeeded 6/10 on the YuMi.
  - The main failure was unsuccessful grasps, compounding with more actions.
- **Hoque et al., "Learning to Fold Real Garments with One Arm"** ([arXiv 2204.10297](https://arxiv.org/abs/2204.10297), read; [site](https://sites.google.com/berkeley.edu/cloudfolding)). The most directly comparable paper to yours:
  - UR5 with one arm, a soft 3-jaw vacuum gripper, and a pink silicone mat. The shirt is folded in 4 pick-and-place actions from a flattened start.
  - **Scripted shape matching (ASM):** IoU 0.69 ± 0.08. A single human demo is transformed by the best-fit rotation and translation of a template.
  - **Human teleop:** 0.74 ± 0.06.
  - **Learned pick and place (2 demos ×20 augmentation):** 0.68.
  - **Full pipeline from crumpled:** 0.62. The perfect folded goal scores 0.98.
  - Folding primitive details: lower to "at most 0.1 m below z1 (but not below the worksurface)", which presses into the compliant gripper. Then close, raise 0.1 m, translate at 1/4 speed, lower back to the pick height before opening, and raise. Pick and place points are "projected onto the shirt mask to avoid missed grasps".
  - Their diagnosis: "the single-arm pick-and-place primitive is not well-suited for the precise manipulation required for crisp garment folding."
- **Lee et al., one hour of real experience** ([arXiv 2010.03209](https://arxiv.org/abs/2010.03209), read):
  - Franka arm with a 30 cm square towel. Uses "simple force sensing" for top-down grasps and a straight-line fold.
  - Success means "visually consistent with the target image". They reject IoU for success because it "is particularly sensitive to the initial state of the fabric and requires registration".
  - Multi-layer folds suffered from "the challenges of grasping multiple layers".

### 1.10 Other references

- **Doumanoglou et al., "Folding Clothes Autonomously: A Complete Pipeline"**, IEEE T-RO 2016. Dual-arm, gravity-based unfolding plus folding; part of the same CloPeMa project as Petrík. Coverage: [Nextgov](https://www.nextgov.com/artificial-intelligence/2016/12/researchers-are-pushing-limits-machine-learning-programming-robot-fold-laundry/134042). I could not retrieve the T-RO page, so venue details are unverified.
- **Surveys:**
  - Longhini et al., "Unfolding the Literature: A Review of Robotic Cloth Manipulation", Annual Review of Control, Robotics, and Autonomous Systems 2025 ([arXiv 2407.01361](https://arxiv.org/abs/2407.01361), read section 6). It says cloth benchmarking "is limited due to the absence of objective and consistent evaluation processes".
  - Borràs et al., "A Grasping-centered Analysis for Cloth Manipulation" ([arXiv 1906.08202](https://arxiv.org/abs/1906.08202)). Most cloth work uses parallel grippers with small flat fingertips doing pinch grasps. "flat and thin fingertips are required to clamp a flat cloth on a table from an edge" (snippet, unverified).

---

## 2. Grasping thin cloth from a flat surface

**Press-and-pinch (Fiedler, Wiese, Zhang, Univ. Hamburg; [PDF](https://tams.informatik.uni-hamburg.de/people/fiedler/publications/grasping.pdf), read):**
- With no existing fold, the robot presses "at least two fingers of a gripper down on the fabric while closing it", which creates and grasps a fold.
- Needs "relatively high friction on the fingertips and low friction on the table surface". Downward pressure "needs to be maintained throughout the grasping procedure", using a control loop on pressure.
- Results: 98.7% success over 450 grasps on three fabrics. On paper, 19/25, with failures from fingertip friction, fixed by "a rubberized surface to the fingertips".
- When a fold or wrinkle exists, grasping the highest point in the cropped point cloud, oriented along the fold, succeeded 25/25.
- Earlier work: Fiedler, Jonetzko, Zhang, ROBIO 2023, "A multimodal pipeline for grasping fabrics from flat surfaces with tactile slip and fall detection". Listing only, not read.

**Tension to note.** Press-and-pinch wants a low-friction table. G-fold stability wants high cloth-table friction (WAFR 2010: "the friction between the cloth and the table far outweighs this tension, the cloth remained static"). Thin foam or felt is the compromise used by SpeedFolding (sponge), PR2 (soft surface), Ganapathi (1" foam rubber) and Hoque (silicone mat). It lets fingertips sink below the cloth edge without needing a slippery table. Inference: run a quick A/B on your surface.

**Edge-scoop grasp (SpeedFolding, [arXiv 2208.10552](https://arxiv.org/abs/2208.10552), read).** Tilt 8° so one fingertip is lower, then slide 1 cm toward the higher fingertip. Combine with 3D-printed fingertip teeth and a sponge mat.

**Grasp height matters at the millimetre level (Tirumala et al., IROS 2022, [arXiv 2207.11196](https://arxiv.org/abs/2207.11196), read; [site](https://sites.google.com/view/reskin-cloth)):**
- ReSkin magnetic tactile sensor on one fingertip of a Franka. A classifier estimates 0, 1, or 2 layers grasped. Grasp height is adjusted in ±2 mm steps and the robot re-grasps.
- Outperformed fixed-height open loop and image classifiers over 180 trials.
- Takeaway for you: height error of a few mm decides whether you get 0, 1, or 2 layers.
- Adding ReSkin in 5 weeks: possible but risky. Inference.

**Visuotactile edge grasp and slide** (Sunil et al., CoRL 2022, [arXiv 2212.05108](https://arxiv.org/abs/2212.05108)). GelSight fingertips, edge-grasp affordance about 90%. The authors note flat corners on a table "would require modifications to our gripper design". Hardware is out of scope.

**Projecting picks onto the observed cloth.** Hoque 2022 projects pick points onto the current mask. Miller 2011 snaps landmarks to the nearest observed contour point. Both avoid "virtual" grasp points that fall off the cloth.

---

## 3. Hello Robot Stretch: cloth work and platform tips

**No published Stretch folding.** I found no paper, blog, or repo where a Stretch folds cloth. Searches covered arXiv, hello-robot.com, the forum, and GitHub. Trade press calls laundry folding an aspiration ([Automated Warehouse](https://www.automatedwarehouseonline.com/?p=447)).

**Stretch cloth grasp recipe (Bodies Uncovered).** Puthuveetil, Kemp, Erickson, RA-L 2022, on a Stretch RE1 ([arXiv 2109.04930](https://arxiv.org/abs/2109.04930), read):

> "moves its end effector to the grasp location with its gripper closed. The robot lowers its end effector until it detects contact with the bed via effort sensing in its actuators. It lifts up by 2cm to open its gripper before completing the grasp by lowering to the cloth while closing its gripper."

The robot then raised the blanket 40 cm, moved linearly to the release point, and released. This is a contact-referenced press-and-close on Stretch hardware.

**Guarded contact / effort.**
- Lift and arm use effort-threshold guarded contacts, configurable per `move_to` via `contact_thresh_pos/neg` in `effort_pct` units. There is a calibration tool, `REx_calibrate_guarded_contact.py --lift` ([contact tutorial](https://docs.hello-robot.com/0.2/stretch-tutorials/stretch_body/tutorial_contact_models/), [forum guide](https://forum.hello-robot.com/t/practical-guide-to-guarded-contacts/654), [units change](https://forum.hello-robot.com/t/stretch-body-release-0-4-and-new-contact-model-units/476)).
- No documented "guarded contact fired" flag was found. A forum user asked and got no answer in the results. Unverified for Stretch 3.

**Empty-grasp detection.**
- Hello Robot staff suggest watching gripper motor current in the `effort` field of `/stretch/joint_states` for spikes during closing. The RE1 grasp demo was open loop ([forum](https://forum.hello-robot.com/t/detecting-contact-on-the-gripper-for-stretch-re1/1013)).
- Inference: with 1-2 mm cloth between compliant fingers, the effort and position difference versus an empty close may be small. Calibrate both "empty close" and "cloth close" distributions on your shirt before trusting either.

**D405 wrist camera.**
- Stretch 3's gripper has a D405 "pointed at the fingertips", and the fingertips carry ArUco markers for fingertip pose estimation ([hardware guide](https://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/), read).
- [hello-robot/stretch_visual_servoing](https://github.com/hello-robot/stretch_visual_servoing) is the reference closed-loop grasping demo. It servos the fingertip midpoint onto a target before closing.
- Inference: the same loop can align the fingertips to the observed cloth edge just before closing, and can check after a small lift whether cloth is between the fingertips. The D405's minimum depth is roughly 7 cm per Intel's spec (not checked here), so verify cloth-in-gripper visibility at your lift height.

**Arm lash.** The telescoping arm has "a small amount of play (lash) in the X, Y, Z, and theta directions", with good repeatability because gravity loading is constant ([hardware guide](https://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/), read). Combined with base odometry for motion along the table edge, open-loop grasps of a few-cm-wide flap edge will miss sometimes. That supports wrist-camera alignment. Inference.

**Camera stability.** Miller 2011 found fold tracking worked best with a stationary camera. On Stretch, the head camera moves with the base, so re-image after every base move. Inference.

**Learning tooling on Stretch:**
- LeRobot has a Stretch 3 integration (a fork copy of the tutorial is at [8_use_stretch.md](https://gitea.d-robotics.cc/chao.wu/Lerobot/src/commit/a774af2eaba690a7a82f110e6f5c3f176ddf4286/examples/8_use_stretch.md); check the official repo).
- Hello Robot published a Stretch 3 diffusion-policy model for cabinet opening ([HF card](https://huggingface.co/hellorobotinc/diffusion_kitchen_cabinet_diagonal/blob/main/README.md)).
- Stretch AI supports ACT, Diffusion, and VQ-BeT training ([forum](https://forum.hello-robot.com/t/introducing-stretch-ai/1175)).
- Dobb-E (NYU) reports 81% across 109 simple household tasks with about 5 minutes of demos per task on Stretch ([arXiv 2311.16098](https://arxiv.org/abs/2311.16098), [repo](https://github.com/notmahi/dobb-e)). No cloth folding was reported.

**Gripper fingertip material.** I could not confirm it for Stretch 3; the hardware guide does not say. Check yours. Domed or soft rubber tips are poor at pinching flat cloth, and rubberized flat tips or teeth help (Fiedler; SpeedFolding).

---

## 4. Learning approaches: realistic assessment

| Approach | Data / compute in literature | 5-week, one-arm verdict |
|---|---|---|
| pi0 VLA | Post-training per task ranges from 5 h to "100 or more hours"; laundry folding is among the complex tasks and runs on bimanual robots ([arXiv 2410.24164](https://arxiv.org/abs/2410.24164), read) | No |
| Diffusion policy / ACT | A towel-fold diffusion policy used 300 demos ([arXiv 2503.10966](https://arxiv.org/abs/2503.10966), snippet). A shirt-folding result in the Diffusion Policy line was reported in a snippet (284 demos, 75%), but I could not find it in the arXiv text, so it is unverified. Hello Robot says DP is "very slow" on the robot CPU (snippet). | No as main path. Teleop data collection for a 7-step fold on Stretch would eat your robot hours. |
| Learned pick/place from a few demos | Hoque 2022: 2 demos ×20 augmentation gives IoU 0.68, equal to scripted 0.69 | No gain over your classical pipeline |
| Dobb-E-style BC | Works for short, simple tasks in about 5 min of demos | Possibly for one sub-skill, such as a single edge grasp, but untested on cloth |
| Sim-trained (FFN, VSF, SpeedFolding) | SoftGym training plus sim-to-real alignment, or 4,300 real actions | No |

**Bottom line.** Keep the classical pipeline. Put the hours into primitives: the grasp, the fold trajectory, and verification. That is the conclusion of the closest comparable study ([arXiv 2204.10297](https://arxiv.org/abs/2204.10297)).

---

## 5. Ranked changes most likely to raise real-robot success in 5 weeks

### 1. Make the grasp contact-referenced and compliant: foam mat, press-and-close, rubber tips

This attacks the collapse failures (grasps closing on nothing).

**Mechanism.** Use a Bodies Uncovered style grasp, adapted:
1. Lower the closed gripper with lift guarded contact until table contact. This measures true table height under the cloth at that spot, removing mm-scale height error (Tirumala).
2. Lift about 1-2 cm and open.
3. Lower while closing, keeping slight downward pressure. That is a lift move to contact height, or a few mm below on foam, while the gripper closes (Fiedler).

Add three things:
- A 5-25 mm foam or felt mat so the fingertips get under the edge.
- Rubber or toothed fingertip pads.
- An edge-scoop variant: approach from outside the cloth edge, fingertips straddling it, with an 8° tilt and a 1 cm slide inward, as in SpeedFolding. The Stretch wrist pitch and roll allow it. Inference.

Pick points: always snap to the freshly observed mask contour and inset by a fixed few mm (Miller 2011; Hoque 2022).

**Sources:** [2109.04930](https://arxiv.org/abs/2109.04930), [Hamburg PDF](https://tams.informatik.uni-hamburg.de/people/fiedler/publications/grasping.pdf), [2208.10552](https://arxiv.org/abs/2208.10552), [WAFR](https://people.eecs.berkeley.edu/~pabbeel/papers/vandenBergMillerGoldbergAbbeel_WAFR2010.pdf), [2003.12698](https://arxiv.org/abs/2003.12698), [2207.11196](https://arxiv.org/abs/2207.11196), [2204.10297](https://arxiv.org/abs/2204.10297).

### 2. Verify the grasp after a small lift, not before closing; retry from a re-perceived point

**Mechanism.** After closing:
1. Lift 2-4 cm.
2. Check with the D405 that cloth occupies the region between the fingertips, using depth closer than the table at the fingertip midpoint from the ArUco-estimated fingertip frames. Or check the head-camera cloth mask near the gripper.
3. As secondary signals, check gripper position after close against a calibrated empty-close value, and gripper effort.
4. On failure, re-image, re-snap to the contour, re-grasp. Your behavior tree already retries once; move the check to after the lift.

SpeedFolding defines grasp success exactly as "gripper holds the garment after an executed action". Ganapathi and the g-fold paper identify missed grasps as the dominant, compounding failure.

**Sources:** [2208.10552](https://arxiv.org/abs/2208.10552), [2003.12698](https://arxiv.org/abs/2003.12698), [stretch_visual_servoing](https://github.com/hello-robot/stretch_visual_servoing), [forum effort](https://forum.hello-robot.com/t/detecting-contact-on-the-gripper-for-stretch-re1/1013).

### 3. Replace pinch-carry-release with a supported fold trajectory, tuned per fold step

This attacks folds landing short and the dragged stack.

**Mechanism:**
1. Raise the grasped edge until the hanging flap length equals the flap's width, so the crease sits on the fold line (R-path).
2. Move across with the gripper height tracking the distance to the moving crease (g-fold profile), so the hanging part stays vertical and puts no horizontal pull on the base or stack.
3. Descend to near-table height at a point about 5° or a few mm short of the mirror point (De Gusseme's 175° end pose), and open low. Hoque lowers back to pick height before opening.
4. Run each fold over about 3-4 s, not about 1 s.

Tune the height ratio separately per step: high and straight for side folds; moderate height with 15-45° tilt for sleeves (De Gusseme). You can sweep these two numbers in your MuJoCo sim cheaply before robot time.

Documented effects:
- Triangular paths land short by about 37 mm and circular arcs overshoot by about 63 mm on real fabric (Petrík).
- Low trajectories make "the folded part fall down, pull the rest" (Li 2015).

**Sources:** [WAFR](https://people.eecs.berkeley.edu/~pabbeel/papers/vandenBergMillerGoldbergAbbeel_WAFR2010.pdf), [1902.11021](https://arxiv.org/abs/1902.11021), [1904.01298](https://arxiv.org/abs/1904.01298), [Li IROS 2015](https://www.cs.columbia.edu/~allen/PAPERS/iros_2015_yli.pdf), [PMC9493483](https://pmc.ncbi.nlm.nih.gov/articles/PMC9493483/).

### 4. Shorten the fold sequence and make each fold g-fold-feasible for one gripper

**Mechanism.** Every grasp is a chance to miss, and errors compound (Ganapathi; Miller). Published one-arm and two-arm T-shirt sequences use about 4 actions (Hoque 4 pick-and-places; Cloth Funnels 2 bimanual steps). Yours uses 7.

Candidates to test in sim:
- **Mid-edge grasp for the side fold.** Fold each side with one grasp at the flap's outer-edge midpoint on a high g-fold trajectory, instead of two sequential grasps. Two sequential grasps leave the first half unsupported while the second drags over it, which g-fold theory flags as infeasible for one gripper.
- **Hem-first ordering.** Fold the hem first so the side flaps are half as long. This brings their required grip points within one "gripper radius" in g-fold terms.
- **Cloth Funnels place clamp.** Clamp sleeve place points to the sleeve's reach from the shoulder so you never pull the flap taut and drag the base.

Your own sim already showed that holding all layers, shoulder-first order, and a two-grasp hem gave no gain. The specific idea here, one grasp per side fold combined with Rec. 3's trajectory, is a hypothesis to test, not a published result for Stretch.

SpeedFolding's real fix for one-arm pick-and-place is a second arm pressing the base. If one-grasp side folds still drag, a one-arm stand-in might be pressing the stack with the closed gripper, then re-grasping. Untested idea, and it costs an extra action.

**Sources:** [WAFR](https://people.eecs.berkeley.edu/~pabbeel/papers/vandenBergMillerGoldbergAbbeel_WAFR2010.pdf), [2204.10297](https://arxiv.org/abs/2204.10297), [2210.09347](https://arxiv.org/abs/2210.09347), [2208.10552](https://arxiv.org/abs/2208.10552), [2003.12698](https://arxiv.org/abs/2003.12698).

### 5. Re-fit the shirt model after every fold, and use the wrist camera for final alignment

**Mechanism.** After each fold, re-image from a fixed head pose with the base stationary. Fit the expected folded model, seeded with the intended fold, to the observed contour. Compute the next grasp from the observed geometry, not the predicted one. Miller 2011 reports this "virtually eradicated" failures to grasp previously folded cloth.

Then, just before closing, servo the fingertip midpoint onto the observed edge with the D405 and the fingertip ArUco markers. This absorbs the telescoping arm's lash and base odometry error, which matter most on a small shirt (Miller: grasp imprecision is worst "on smaller articles").

You already re-check the grasp point with a fresh look. The additions are the model re-fit after each fold and wrist-camera servoing.

**Sources:** [IJRR PDF](https://goldberg.berkeley.edu/pubs/miller-folding-IJRR-2011.pdf), [stretch_visual_servoing](https://github.com/hello-robot/stretch_visual_servoing), [hardware guide](https://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/).

### Not recommended in this window

- Flinging: speed-limited, and the shirt already starts flat.
- Learned policies: see section 4.
- New tactile hardware such as ReSkin or GelSight: an integration risk for small gain in 5 weeks.

---

## 6. Evaluation metrics, so the Nov 9 progress report matches common practice

**Primary metric: mask IoU against a goal template after best-fit rigid alignment.** This is the most common quantitative metric for real folding.
- Hoque 2022 rotates and translates the goal to best match the shirt mask. They report GOAL 0.98, human 0.74, scripted 0.69 ([2204.10297](https://arxiv.org/abs/2204.10297)).
- FabricFlowNet reports 0.80 on a square cloth ([2111.05623](https://arxiv.org/abs/2111.05623)).
- Cloth Funnels and UniFolding also report IoU.

Report:
- **The alignment used.** State whether yours is the same "footprint IoU against ideal fold".
- **A GOAL ceiling.** Run a hand-folded shirt through the same camera and scorer. Normalized scores are then comparable, as in Hoque's "84% of human-level".

**Binary success rate**, from at least two of these sources:
- Majority vote of 3 reviewers within N actions (SpeedFolding, [2208.10552](https://arxiv.org/abs/2208.10552)).
- "Visually consistent with the goal" (Ganapathi [2003.12698](https://arxiv.org/abs/2003.12698); Lee [2010.03209](https://arxiv.org/abs/2010.03209)).
- A threshold on a continuous score, with the threshold "chosen qualitatively" (Cloth Funnels).

Pre-register the threshold, for example IoU ≥ X after alignment, and a reviewer rubric.

**Per-fold area error.** Garcia-Camacho et al.'s towel benchmark defines `E_f = 100 · |A_f/A_i − 0.5| / 0.5` for each halving fold. A fold counts as successful only if the corners match pairwise ([RA-L 2020 PDF](https://www.iri.upc.edu/download/scidoc/2270), read). For non-halving folds, use expected area ratios. This localizes which fold fails, matching your finding that "the second side fold loses most".

**Grasp success rate per grasp**, defined as "holds the garment after the action" (SpeedFolding). Also report actions per fold and time per fold (Hoque; SpeedFolding).

**Caveats to state in the report:**
- IoU misses curled or covered sleeves (UniFolding, [2311.01267](https://arxiv.org/abs/2311.01267)).
- IoU depends on the initial state and needs registration (Lee 2020).
- The field lacks "objective and consistent evaluation processes" (Longhini, [2407.01361](https://arxiv.org/abs/2407.01361)).

**Trial counts in the literature:** 5 trials per method (Hoque), 10 (Lee, UniFolding, Ganapathi), 15 (SpeedFolding). About 10 real trials for the final configuration matches common practice.

---

## 7. Unverified items

- RotateIt! ([arXiv 2609.19817](https://arxiv.org/pdf/2609.19817)): not opened.
- Stretch 3 joint speeds: no official figure found; inferred from Stretch 4 docs.
- Diffusion Policy shirt-folding numbers: snippet only.
- pi0 laundry-specific post-training hours: the paper gives only the 5 to 100+ hour range across tasks.
- Doumanoglou T-RO details.
- Stretch 3 fingertip material.
- D405 minimum range: from Intel's spec, not checked here.
- Lips et al. "grasp the middle of the side and fold in an arc": search snippet.
- Petrík et al. 2017 Advanced Robotics single-arm paths: abstract only.
- Fiedler ROBIO 2023: listing only.
