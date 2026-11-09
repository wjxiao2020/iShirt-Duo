# How industry and research handle flat textiles: mechanical options for Stretch 3 shirt folding

Research date: 2026-11-03. Scope: web research only. Every claim has a URL. Where I could not confirm something from a primary source, it is marked **[unverified]**.

Problems this note is aimed at:

- **P1:** Top-down pinching of thin cloth lying flat on a hard table.
- **P2:** On the second side fold, the flap lands 2-6 cm short because the stack slides, and some grasps close on nothing after the cloth has shifted.

---

## 0. What the stock Stretch 3 hardware actually is (this matters for every fit judgement)

- **SG3 fingers:** The SG3 is driven by one Dynamixel XL430-W250-T servo through a spring grasper mechanism. It weighs 240 g, has ArUco markers on each fingertip, and has a D405 camera aimed at the fingertips. It comes off the wrist through a quick-disconnect ("depress the quick-disconnect button, and slide the gripper upwards"). Source: https://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/
- **The fingertips are suction-cup-shaped rubber on spring-steel flexures.** Hello Robot's own lab describes the earlier version of this gripper as having "rubber suction-cuplike fingertips which are supported by spring steel flexures… the rubber fingertips are soft, and parts of the gripper may conform to the object". Source: https://arxiv.org/pdf/2210.00051 (Sec. III). The current docs still call the standard gripper one "with suction cup fingertips": https://docs.hello-robot.com/llms-full.txt (End Effector Tools section).
  - Implication: a blunt, rounded, soft tip is about the worst geometry for getting under a single knit layer on a hard surface. It explains why the sim needed "press hard, close while rising".
  - Caution: anything that covers the fingertip ArUco tags will break Hello Robot's visual fingertip tracking.
- **DW3 wrist:** yaw XC430 (+256/-76°), pitch XM540 (+20/-90°), roll XM430 (±172.5°). Arm reach is 0.52 m, with a recommended max payload of 2 kg. Source: https://docs-arch.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/
- **Custom grippers on Stretch 3 have been done.** An ALOHA 2 gripper was mounted on the Stretch 3 quick-release using a 3D-printed mount. The STL is shared on the forum, and there is a `feature/aloha_gripper` branch of stretch_body with `robot.tool = eoa_wrist_dw3_aloha_gripper`. The servo is an XM430-W350 on the 3-pin port behind the roll joint, re-ID'd to 17. Source: https://forum.hello-robot.com/t/aloha-2-gripper-on-stretch-3/960
  - Hello Robot staff point to that PR as the template for adding any new gripper: https://forum.hello-robot.com/t/best-way-to-add-new-gripper-for-se3/1162
- **Stretch Tool Share** (https://github.com/hello-robot/stretch_tool_share): mostly RE1/RE2-era tools (puller hook, Swiffer mount, tray, etc.). **Nothing for cloth and no alternative fingertips.** The puller attaches to the 6-32 stud on the side of the older compliant gripper: https://docs.hello-robot.com/0.2/stretch-tool-share/tool_share/puller_v1
- **The closest Stretch cloth precedent is blankets, not shirts.**
  - Bodies Uncovered and RoBE (Kemp/Erickson labs) used Stretch RE1 with the stock gripper. The routine: lower with the gripper closed until effort sensing detects contact, lift 2 cm (3 cm in RoBE), open, then "complete the grasp by lowering to the cloth while closing its gripper". Then raise 40 cm, move, release.
  - Note this was done on a **hospital mattress**, i.e. a compliant surface.
  - Sources: https://arxiv.org/pdf/2109.04930 (Sec. IV-E), https://arxiv.org/pdf/2304.04822
  - A follow-up got 10/10 blanket grasps by lowering until a vertical force threshold, again on a bed: https://arxiv.org/pdf/2210.00051
- **I found no paper, forum thread or Hello Robot demo of Stretch folding a shirt or towel [searched; none found].** Your team appears to be early on this.

---

## 1. Industrial textile and garment gripping technologies

| Tech | What it is / who | Source | Student-buildable in 5 wks? | Fits SG3 / table? |
|---|---|---|---|---|
| **Needle grippers** | Pneumatic needles shoot out at about 30° in crossed pairs and hook into the fabric. Schmalz SNG-M (0.8 mm needles, 3 mm stroke; for composite textiles, fleece, carbon fiber), SNG-AP (3-20 mm stroke, for "non-rigid, highly porous primary textiles"), SNG-V (6/10 needles, 0-25 mm stroke), SNG-BV (needles plus Bernoulli floating cup, 42 N). AGS needle grippers (4-32 needles) are distributed in the US by Schunk. | https://pimmedia.schmalz.com/MAM_Library/Dokumente/Datenblatt_Produktfamilie/0_/038/03853/Datasheet_Needle%20Grippers%20SNG-M_en-EN.pdf ; https://www.schmalz.com/en/automation-743270/other-gripping-technologies-746237/needle-grippers-306131/needle-grippers-sng-v-306144 ; https://www.schmalz.com/en/vacuum-technology-for-automation/vacuum-components/special-grippers/needle-grippers/needle-grippers-sng-bv ; https://www.plasticsmachinerymanufacturing.com/injection-molding/article/21221057/ags-needle-grippers-available-in-new-sizes | Buying: no. They need compressed air (Stretch has none) and cost hundreds of dollars or more each **[price unverified]**. A DIY passive version is possible (see §4, "pins/teeth"). Needles over 3 mm into a thin tee would also go through both layers. | No air on Stretch. Poor fit. |
| **Zimmer needle grippers** | I found only 1990s KUKA-assigned needle-gripper patents with a Zimmer inventor. I could not find Zimmer Group's current needle product. | https://patents.google.com/patent/EP0421167A2/en | **[unverified]** | n/a |
| **Electroadhesion (Grabit)** | Interdigitated electrodes at high voltage induce charge in the fabric. Grabit (an SRI spinout, Nike-backed) made the "Stackit" auto-layering cell for shoe uppers and claimed single-ply de-stacking. Its current company status is contradictory (Craft lists it "Closed", CB Insights "Alive"). | https://techcrunch.com/2017/05/31/nike-backed-grabit-has-quietly-raised-25-million-for-robots-that-handle-what-others-cant-grasp/ ; https://www.newequipment.com/product-directory/automation/robots/grippers/product/55096876/3151-electroadhesion-based-robotic-grippers ; https://craft.co/grabit | DIY is possible in principle (kV supply plus printed electrodes), but **not recommended**: it is a high-voltage safety and course-safety issue, and adhesion to loose knit cotton is weak and humidity-dependent **[unverified for jersey knit]**. | Would replace the fingertips. Poor fit. |
| **Roller electroadhesion (HKRITA)** | A roller covered in alternating electrodes rolls onto a fabric edge and lifts the top ply. It won a 2023 Geneva gold medal. A research project, not a product. | https://www.hkrita.com/en/our-innovation-tech/projects/compact-electro-adhesion-gripper-fabric-handling | No | No |
| **Vacuum / low-vacuum foam area grippers** | Schmalz FXP/FMP foam-sealed area grippers (e.g. 149 N at -250 mbar), mainly for sheet goods. SoftWear Automation's Sewbot used a vacuum gripper on a 4-axis arm plus a table with spherical rollers to slide panels. Its earlier handling system "LOWRY" used vacuum grip. | https://www.schmalz.com/en/products/automation-743270/vacuum-grippers-746238/gripping-systems-and-end-of-arm-tooling-eoat-746240/vacuum-area-gripping-system-fxp-fmp-306396/area-gripping-systems-fxp-60fmp-60-368640 ; https://spectrum.ieee.org/your-next-tshirt-will-be-made-by-a-robot ; https://robohub.org/sewing-a-mechanical-future/ | Gripper: a small pump plus a cup is buildable, but porous jersey leaks and lifts through to the layer below **[physics argument, unverified for your shirt]**. Vacuum table: see §3. | Would need tubing along the arm. Medium-poor fit. |
| **Bernoulli** | The Schmalz SBS floating cup, combined with needles in the SNG-BV, separates plies "without compressed air consumption" in that variant's mode. | https://www.schmalz.com/en/vacuum-technology-for-automation/vacuum-components/special-grippers/needle-grippers/needle-grippers-sng-bv | No (needs an air supply) | No |
| **Freeze (cryo) grippers** | A cold plate freezes a water film onto the ply, then thaws it to release. Used in research on garment handling. A shirt-loading patent uses chilled contact points so the gripper picks up only the outer layer. | https://www.bib.irb.hr/46998 ; https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11851300 ; https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4968018 ; https://grimsby.ac.uk/documents/frperc/projects/freeze_grippers.pdf | No: it wets the shirt, needs a Peltier or chiller, and release is slow. | No |
| **Pick-roller / "Clupicker"** | A spinning picker (Jet Sew, Barneveld NY) wipes between the top ply and the next. Old needle-plus-air-blast pickup patents hold the lower plies down with an air jet while the top ply lifts. | https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5167406 ; https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4679784 ; https://www.emerald.com/insight/content/doi/10.1108/eb003020/full/html | No (motorised and stack-specific) | No |
| **Rolling-fingertip grippers (research)** | One finger has an active roller that rolls the cloth up off a flat table into a wrinkle, then pinches it. Variants exist with PVC vs rubber rollers (PVC gripped better). RoTipBot uses rotating tactile tips that feed layers between the fingers. | https://ieeexplore.ieee.org/abstract/document/10260468 ; https://ms.copernicus.org/articles/14/111/2023/ ; https://arxiv.org/abs/2406.09332 | Hard: a second motor in the fingertip. Too much for 5 weeks. | Would replace the SG3 |
| **Passive "press-to-pick" (PALGRIP)** | An actuator-less gripper picks one fabric piece from a stack "by simply pressing the fingertips of the gripper against the stack" (IEEE/ASME TMech 2025). Same physics as your sim recipe: pressing into the surface creates the cusp that gets pinched. | https://repository.hku.hk/handle/10722/367008 (abstract only; I could not load the full text) | Concept only | n/a |
| **Fabric stiffening (Sewbo; Siemens/ARM Institute)** | Soak the fabric in water-soluble PVA so it handles like sheet metal, then wash the PVA out. The Siemens + Bluewater + Sewbo + UC Berkeley ARM project (finished 2020) laminated fabric with water-soluble thermoplastic. | https://techxplore.com/news/2016-09-sewbo-robot-t-shirt-stiffened-fabric.amp ; https://arminstitute.org/projects/robotic-assembly-of-garments/ | Trivially buildable | **High course-rule risk**: it changes the task to folding cardboard |
| **Robotextile (DE)** | Grippers and cells that "grasp the top layer of textile sheets" for sewing, printing and laminating. I could not confirm the mechanism (needles? clamps?). | https://onlineclothingstudy.com/?p=6210 | **[unverified]** | n/a |
| **Gecko dry adhesive (OnRobot)** | Needs "highly polished" clean surfaces, with matte as the roughness limit. Fabric falls at the soft end of their hardness scale. | https://onrobot.com/storage/datasheets/gecko/datasheet_gecko_gripper_v1.5_en.pdf | Buyable, but it won't stick to knit. **Skip.** | No |

**Takeaway:** Industrial single-ply handling relies on air (needles, Bernoulli, vacuum), high voltage (electroadhesion), or a motorised picker. None of that ports to an air-less 240 g servo gripper in 5 weeks. The industrial ideas that *do* port are passive: hooks/pins, a hold-down, and a table surface that holds the lower layers.

---

## 2. Laundry-folding companies and robots: what hardware they use

| System | Hardware approach | Source |
|---|---|---|
| **FoldiMate** (US, defunct 2021) | A human clips each garment onto a rack. Inside, a conveyor, "robotic arms" and a tray fold it. $850 target price. The company folded before shipping. | https://inverse.com/article/16718-stop-folding-your-laundry-with-this-850-laundry-folding-machine ; https://en.wikipedia.org/wiki/Laundry-folding_machine |
| **Laundroid** (Seven Dreamers, JP, bankrupt 2019) | A wardrobe-sized box with cameras and arms. It took 3-10 min per item. I found no public detail of the end effectors. **[mechanism unverified]** | https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/ ; https://en.wikipedia.org/wiki/Laundroid |
| **"FoldMate"** | I found nothing distinct from FoldiMate. **[unverified]** | n/a |
| **"Jeeves"** | I found no laundry-folding robot by this name. **[unverified]** | n/a |
| **Weave Robotics, Isaac 0 / Isaac 1** (SF) | A tabletop-height dual-arm folder (~$8k or $450/mo). It is partly teleoperated. Isaac 1 adds a mobile base. "Orange-tipped claws" were seen at a demo, but no gripper spec is public. Physical Intelligence's π0.6 laundry video was shot at a Weave customer site. | https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/ ; https://newatlas.com/robotics/weave-robot-isaac1-laundry-bed/ ; https://pi.website/blog/partner |
| **Physical Intelligence π0** | Parallel-jaw grippers on bimanual ARX, AgileX and Trossen ViperX (ALOHA-style) arms, plus a mobile Fibocom base. A flat shirt is folded on Bi-ARX and Bi-Trossen. Nothing exotic in the fingers: the capability is in the policy. | https://arxiv.org/pdf/2410.24164 (Sec. V, robot platforms; shirt-folding eval) |
| **Dyna Robotics DYNA-1** | Dual stationary arms. It folded 850-900+ napkins in 24 h at about 99% success (company claim). No gripper spec found. | https://thelettertwo.com/2025/04/29/dyna-robotics-unveils-dyna-1-a-robot-model-promising-performance-out-of-the-box/ |
| **Figure 02 / Helix** | Five-finger humanoid hands folding towels (Aug 2025 company demo). | https://mikekalil.com/blog/figure-ai-laundry-robot/ |
| **Tesla Optimus** | The Jan 2024 shirt-fold video was teleoperated, as Musk acknowledged. | https://mezha.media/en/2024/01/16/humanoid-robot-optimus-has-learned-to-fold-clothes-but-it-doesn-t-do-it-autonomously |
| **1X NEO** | Marketed as folding laundry ($20k preorder, Oct 2025). Harder tasks use a supervised "expert mode" (teleop). No autonomous fold demo was verified. | https://www.techeblog.com/1x-neo-launch-humanoid-robot/ |
| **TRI** | Diffusion Policy (Chi et al., RSS 2023) and Large Behavior Models. TRI showed teaching shirt folding via handheld "manual graspers" (TechCrunch). I could not confirm specific fingertip hardware. | https://techcrunch.com/?p=2940350 ; https://arxiv.org/abs/2303.04137 |
| **Everyday Robots** | I found no cloth-folding work. **[unverified]** | n/a |
| **Jensen Butterfly (industrial towel folder)** | The operator feeds the towel onto a conveyor. A photocell measures length. An **air blast pushes the towel across an adjustable metal template** for the lateral fold. Cross folds come from reversing conveyors. | https://www.jensen-group.com/products/flatwork-finishing-technology/towel-folding/butterfly-classic ; https://www.jensen-group.com/fileadmin/user_upload/JENSEN_Butterfly_Classic_brochure_EN.pdf |
| **Chicago Dryer "Air Chicago"** | The towel rides on conveyor ribbons with the centre panel passing *under fixed runners* that set the fold lines. Timed air bars flip each side panel over against an air-permeable grid. No blades. | https://patents.google.com/patent/US5435802 ; https://westernstatedesign.com/chicago-dryer/commercial-laundry-folding-machines.asp |

**Takeaway:** Commercial folders handle "cloth won't stay put" with *fixtures that define and hold the fold line*: Jensen's metal template, Chicago's runners, FoldiMate's clips. Learning-based companies instead use plain parallel jaws, often two arms (one effectively holds while the other folds). With one arm, you need the fixture.

---

## 3. Research hardware tricks that directly target P1 and P2

### 3a. Compliant / soft workspace (the most consistent trick in the literature)
- **FlingBot (Columbia):** "To help with pinch grasp success in real, we used a 2-inch rubber mat as the workspace and added sponge tips to the gripper fingers." Their appendix adds: "Soft Workspace: a successful pinch grasp should apply the right amount of pressure between the cloth and the workspace… we found that using a firm and thin rubber mattress was sufficient." It also says that adding a rubber fingertip to the metal-tipped WSG50 "improved its grasp successes significantly". https://arxiv.org/pdf/2105.03655 (Sec. 5 and Appendix)
- **SpeedFolding (Berkeley, YuMi):** "The gripper's fingertips are extended by small 3D printed teeth to improve grasping. A thin sponge mattress is placed on the workspace to allow the grippers to reach below the garment without colliding." https://arxiv.org/pdf/2208.10552 (Sec. V-A)
- **Learning Fabric Manipulation from Human Videos (Franka):** "The workspace is 40x40cm square of PVA foam." https://arxiv.org/pdf/2211.02832 (Sec. V-A)
- **Stretch blanket work** grasped on a hospital mattress (see §0).
- Why it helps P1: the fingertips can go *below* the cloth surface without stalling on a hard table, so depth error stops mattering. The cloth is pressed into a cusp that the closing fingers catch. It is the physical version of your "press down firmly, close while rising" recipe.
- Why it helps P2: rubber, neoprene or EVA foam has much higher friction against cotton than a laminate table, so the bottom layer of the stack resists being dragged **[friction values not measured; test it]**.

### 3b. Approach motion
- **SpeedFolding grasp primitive:** "Each gripper moves 4 cm above the grasp pose, rotates 8° so that one fingertip is below the other, and moves 1 cm towards the direction of the higher fingertip. This motion improves the success for grasping in particular at the edge of the garment." https://arxiv.org/pdf/2208.10552 (Sec. IV-A)
  - On Stretch, set the wrist roll so the finger-closing direction lies in the pitch plane, then pitch to about -82° instead of -90°. **[geometry untested on DW3]**
- **Side approach for layers (CMU, ReSkin):** lower, then slide horizontally toward the cloth, then close. This gave 10/10 single-layer grasps with tactile feedback vs 6/10 open-loop. https://arxiv.org/abs/2207.11196 ; https://ar5iv.labs.arxiv.org/html/2207.11196

### 3c. Fingertip shape
- **Survey (Borràs, Alenyà, Torras):**
  - Doumanoglou et al. used "a very thin finger to slide under flat clothes".
  - Koustoumpardis et al. built a gripper "specially designed for pinching and clamping edges and corners of a flat cloth laying on a table", and noted the trick of bringing cloth to the **table edge** to clamp it.
  - "Flat and thin fingertips are required to clamp a flat cloth on a table from an edge" (Donaire et al.).
  - https://ar5iv.labs.arxiv.org/html/1906.08202
- **Fingernail patents/papers:**
  - A thin rigid "fingernail" plate that slides under a flat object pressed against the table: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9327412
  - Babin & Gosselin (Laval) on grasping flat objects on hard surfaces with a passive fingertip joint: https://espace2.etsmtl.ca/id/eprint/18899/
  - A pneumatic soft gripper with a "unilateral fingernail" is reported to improve grasps of objects lying flush on tables. **[I saw this only in a search snippet and could not pin down its URL or whether cloth was tested]**
- **G.O.G. (Imperial, RA-L 2024):** a single-arm "gripper-on-gripper" with a variable-friction module (firm vs sliding grasp), explicitly to do bimanual cloth tasks with one arm. Too complex for 5 weeks, but the closest research analog to your one-arm problem. https://arxiv.org/abs/2401.10702

### 3d. Holding the stack / fold line (P2)
- **Industrial folding-line hold-downs:**
  - Chicago Dryer runners: https://patents.google.com/patent/US5435802
  - Jensen template: https://www.jensen-group.com/products/flatwork-finishing-technology/towel-folding/butterfly-classic
  - A sewing-line hold-down bar with a low-friction face so cloth can slide under it when shifted: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6196147
  - A folding machine with a "retractable tape used to hold a portion of the article firm" while a rod folds: https://patents.google.com/patent/US4601695
- **Vacuum tables** (Gerber/Lectra cutters): an air-permeable bed under vacuum holds and compresses the fabric plies. A plastic overlay seals the top so the vacuum isn't lost through porous cloth. Newer models skip the overlay. https://patents.google.com/patent/US6050164 ; https://www.lectra.com/sites/default/files/2023-02/Technical%20datasheet%20Gerber%20DCS%20(3).pdf
- **Fold-trajectory stability:** Petrík et al. show a static instability in folding paths where the cloth slides. The landing error depends on the trajectory shape, not only on hold-down. https://arxiv.org/abs/1902.11021 This is a software lever worth pairing with any fixture.

---

## 4. Fixtures and aids: build or buy assessment

| Idea | What / precedent | Cost | Effort (3D printer + hardware store) | Fit | Course-rule risk |
|---|---|---|---|---|---|
| **Soft, high-friction table mat** (1/4"-1/2" closed-cell EVA/neoprene/rubber mat or anti-fatigue mat; optionally non-slip shelf liner on top) | FlingBot, SpeedFolding, PVA foam, Stretch blanket work (§3a) | $15-40 | 1 hour. Re-tune press depth and the effort threshold. Add a compliant plane in MuJoCo. | Table: yes. SG3: yes (it helps the stock tips). | Low. It is a work surface, not a folding aid. |
| **Thin rigid "nail" fingertip caps** that slip or clip over the SG3 rubber tips, ending in a 0.5-1 mm tapered lip (PETG/nylon, or a printed body with a bonded 0.3-0.5 mm brass/steel shim), with grip tape or the existing rubber on the inside face | Thin-finger and nail precedents (§3c); ALOHA uses grip tape on its fingers (https://aloha-2.github.io/) | <$15 | 2-5 days of print iterations | **[fit unverified]**: no SG3 fingertip CAD is public. You must measure the tips and design a press-fit or zip-tie cap. Leave the ArUco tags uncovered or accept losing visual fingertip tracking. Don't overload the spring-steel flexures. | Low |
| **3D-printed "teeth" / serrated tip, or a strip of hook-side hook-and-loop tape on ONE fingertip** | SpeedFolding's 3D-printed teeth (§3a). An old textile-industry picker was "full of hook-pins, like Velcro" **[only via a proxy mirror; original not verified]**. Needle grippers are the industrial version. | <$10 | 1 day | Same cap as above | Low. Test release: hooks can keep the shirt stuck on drop, and can snag jersey. |
| **Robot-placed hold-down weight** (e.g. a 0.5-1 kg flat steel bar or a sand/rice bag, with a printed handle the SG3 can grasp) placed on the part of the stack the incoming flap will NOT cover, then removed | Industrial hold-down bars, runners and templates (§3d). Two-arm systems use the second arm as the "weight". | $10-20 | 1-2 days plus 2 extra pick/place primitives | Table: yes. SG3: a handle sized to the SG3 aperture. | Low **if the robot places and removes it itself**. Medium if a human pre-places it. |
| **Thin "fold-line bar"** (a ruler-like 2-3 mm aluminium or acrylic strip laid along the fold line, folded over, then pulled out sideways) | Jensen metal template; Chicago runners (§2) | $10 | 1 day | Pulling it out may drag the top layer, so the bar needs a low-friction face (cf. US6196147). | Medium |
| **DIY vacuum table** (pegboard or perforated hardboard over a sealed box, plus a shop vac) | Gerber/Lectra cutting tables (§3d) | $40-80 (shop vac you may already have) | 2-3 days | Table: yes. Jersey is porous, so it holds all layers weakly and doesn't seal. It is loud. It may fight P1, because it pulls the cloth down while you try to lift. | Low to medium. Novel but "the table does the holding". |
| **Slotted or grooved table** (slots under the expected sleeve and hem positions so fingertips get under the cloth) | Same function as SpeedFolding's sponge "reach below the garment" | $20 | 1-2 days with a router or a slat layout | It only works if the shirt lands where the slots are. The foam mat does the same thing everywhere. | Medium (the shirt placement is engineered) |
| **Lay a sleeve or hem over the table edge** | Table-edge clamping in the survey (§3c) | $0 | 0 | Stretch's lift can grasp from the side at the edge | Medium, because it engineers the initial state |
| **FlipFold-style hinged folding board** | FlipFold Adult: $29.50, about 24"x27" open, folds to a 9"x12" rectangle. Kids/"Jr" versions exist. https://mclogan.com/products/flip-fold ; https://eddies.com/flipfold-jr-shirt-folder.html | $17-30 | Buy. The robot pushes or lifts the panel edges (easy for Stretch). | The open board is wider than one arm sweep; the base would have to move. | **High**: the board does the folding and the robot only presses levers. Likely fails a "robot folds the shirt" rubric. Check with the instructor first. |
| **Swap in an ALOHA 2 parallel gripper** (thin parallel fingers with grip tape) | A proven mount and code branch exist for Stretch 3 (§0). ALOHA/Trossen grippers fold shirts in π0 (https://arxiv.org/pdf/2410.24164). ALOHA build files: https://github.com/tonyzhaozh/aloha/tree/main/aloha2 | XM430-W350-T about $310 (https://www.robotshop.com/products/robotis-dynamixel-xm430-w350-t-smart-servo-actuator) plus prints, bearings/rails, and a Dynamixel cable | 1-2 weeks including calibration (zero/range ticks via `REx_dynamixel_jog.py`) and integrating the custom tool into your stack. You also lose the D405-on-gripper setup unless you remount it. | Replaces the SG3 via the quick-release | Low |
| **Electroadhesive pads (DIY)** | Grabit / HKRITA (§1) | $50-150 | Weeks, plus a kV safety review | Poor | Safety risk. **Skip.** |
| **Fabric stiffener (starch/PVA spray)** | Sewbo (§1) | $5 | Minutes | n/a | **High**: it changes the object. Only use it as a debugging aid. |
| **Sticky gel pads (Tippi/"gel grip" type)** | Generic product: https://shop3duniverse.com/products/gel-grips | $10 | Minutes | They foul with lint quickly and make release unreliable **[untested]** | Low |

---

## 5. Things I could not verify

- SG3 fingertip dimensions or CAD, and whether an over-cap fits without disturbing the flexure kinematics or the ArUco tags. There is no public source; ask support@hello-robot.com or measure the tips yourself.
- Whether the DW3 can do the SpeedFolding 8° tilt-and-slide without self-collision of the D405.
- Laundroid's and Weave's end-effector designs, Jeeves, FoldMate, Everyday Robots cloth work, and Zimmer's current needle line. All searched; nothing primary found.
- Friction coefficients of jersey on EVA, neoprene or rubber vs your table. Measure them with a tilt test (5 minutes with a phone inclinometer).
- Whether hook tape releases a cotton jersey reliably.
- Your actual course rules. Rule-risk ratings above are my guesses about a typical "the robot must do the manipulation" rubric.

---

## 6. Ranked shortlist: what I'd actually try (in this order)

1. **Soft, high-friction mat on the table** (about 6-12 mm EVA, neoprene or rubber; $15-40, 1 hour). It is the most-replicated real-world cloth trick: FlingBot, SpeedFolding, PVA foam, and Stretch's own blanket grasps on a mattress. It hits both P1 (tips can sink under the cloth) and P2 (the stack resists sliding) for almost no cost or rule risk.
2. **Thin "nail" caps with grip tape (or printed teeth) over the SG3 tips, plus the SpeedFolding 8° tilt-and-slide approach.** The stock suction-cup rubber tip is the wrong shape for getting under thin cloth. Every flat-cloth gripper in the survey uses thin or hard tips, and SpeedFolding added printed teeth. Cost is under $15 and it is reversible.
3. **A robot-placed hold-down weight with a grasp handle** for the second side fold. One-armed industrial folders (Jensen template, Chicago runners) and two-armed robots all hold the stack with *something*. Having Stretch place and remove the weight keeps the work on the robot.
4. **Fallback only if 1-2 fail by about week 2: the ALOHA 2 parallel gripper on Stretch 3.** A known mount STL and stretch_body branch exist, and ALOHA-class parallel jaws fold shirts in π0. It costs about $310 plus 1-2 weeks of integration and risk, too much to start with.
5. **(Optional) a hook-tape strip on one fingertip.** It is a 10-minute, $5 test of the passive "needle gripper" idea. Keep it only if release onto the stack stays reliable.

Avoid: FlipFold-style boards (the rubric is likely to object), fabric stiffener, electroadhesion, freeze grippers, and vacuum/Bernoulli/needle products (they need air or high voltage, or don't fit the timeline).
