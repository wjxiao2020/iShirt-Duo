"""The fold node's parameters and their defaults: the real robot's floor setup, so `ros2 run
stretch_fold fold_node` alone folds the same way as fold_robot.launch.py. FoldNode declares every
field as a ROS parameter; the launch file takes the TUNABLE ones on its command line."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields

TUNE = {"tunable": True}  # field metadata: overridable from fold_robot.launch.py's command line


@dataclass(frozen=True)
class FoldConfig:
    # ---- frames and topics (stretch_driver, d435i, d405)
    plan_frame: str = "odom"
    base_frame: str = "base_link"
    grasp_frame: str = "link_grasp_center"
    joint_states_topic: str = "/stretch/joint_states"
    odom_topic: str = "/odom"
    imu_topic: str = "/imu_mobile_base"
    mode_topic: str = "/mode"
    homed_topic: str = "/is_homed"
    runstop_topic: str = "/is_runstopped"
    image_topic: str = "/camera/color/image_raw"
    camera_info_topic: str = "/camera/color/camera_info"
    aligned_depth_topic: str = "/camera/aligned_depth_to_color/image_raw"
    gripper_depth_topic: str = "/gripper_camera/depth/image_rect_raw"
    gripper_depth_info_topic: str = "/gripper_camera/depth/camera_info"
    driver_state_wait: float = 3.0  # s to wait for the driver's state flags before the first goal
    # Reposition's turns: "imu" closes them on the base gyro (odometry's heading misses the
    # wheels' slip on carpet) and falls back to odometry without one | "odom"
    turn_heading: str = "imu"
    # ---- robot
    arm_extension_max: float = 0.52
    lift_range: list = field(default_factory=lambda: [0.1, 1.09])
    gripper_joint: str = "joint_gripper_finger_left"
    gripper_open: float = 0.5
    gripper_closed: float = -0.3
    # Wrist pitch (rad) for steps beyond the wrist-down reach (grasp centre 0.12-0.64 m out from
    # the base centre; -1.05 reaches 0.25-0.77 m). -1.57 = wrist down only.
    reach_pitch: float = field(default=-1.05, metadata=TUNE)
    # Without a URDF only: base centre to its side, and the radius its corner sweeps turning in
    # place (base_geom reads both from the URDF's base_link collision mesh: 0.18 / 0.34 m).
    base_half_width: float = 0.18
    base_turn_radius: float = 0.34
    # m between the base top and the gripper's lowest point when the wrist turns down with the arm
    # pulled in (floor looks); the lift for it comes from the URDF and TF (measure_base_clear_lift)
    base_clearance: float = 0.05
    # ---- surface and cloth
    table_z: float = field(default=0.0, metadata=TUNE)  # surface height (m): the floor
    layer_thickness: float = field(default=0.002, metadata=TUNE)  # one t-shirt layer
    shirt_min_iou: float = 0.6  # reject landmark sets whose template fit is worse
    # m: each look's cloth mask has gaps up to twice this bridged and its holes filled (white cloth
    # reads as floor in patches), once something is folded; then only the largest piece is the shirt
    # (G.cloth_components)
    cloth_close_m: float = 0.02
    # ---- looks
    front_look_target_y: float = -0.52  # aim point (plan y) of the front look
    # Lift height for the front look: the arm hangs in the camera's view, and the lower it is, the
    # less of the cloth near the robot it hides (0.35 hid the hem on 2026-12-01).
    front_look_lift: float = field(default=0.20, metadata=TUNE)
    # ---- plan and stances
    max_steps: int = field(default=8, metadata=TUNE)
    # Steps out of reach from the front: "bottom" (drive around to beyond the hem; a fold may be
    # split across the move) or "side" (the shirt's -x side; a fold moves as a whole).
    far_stance: str = field(default="bottom", metadata=TUNE)
    # far_stance:=bottom: which end of the shirt to drive around: "forward" (ahead of the base; in
    # the lab the robot's cables trail behind/right of it, operator 2026-12-02) | "backward" | "auto"
    bottom_route: str = field(default="forward", metadata=TUNE)
    # m from the base centre to the nearest cloth at the side / bottom stance: at least the base's
    # side (0.18) + base_cloth_clearance; a smaller value is raised to that (side_standoff_min)
    side_standoff: float = field(default=0.28, metadata=TUNE)
    # m: the gap every stance, route and carry drive keeps between the base's side (or its corner
    # while turning) and the cloth; a plan that cannot keep it stops and says what to move. The
    # side stance kept 4 cm and the base drove onto the shirt after Reposition (run 20261202-111505).
    base_cloth_clearance: float = field(default=0.08, metadata=TUNE)
    # m: the least gap a correction drive onto an arrived-at stance may leave (0: not over the cloth)
    base_cloth_margin: float = 0.0
    # Shirt laid past the arm's reach from where the robot parked: drive toward it, just enough.
    approach: bool = field(default=True, metadata=TUNE)
    # Before each grasp after a fold, re-find the step's anchor, target and fold line on the cloth as
    # it looks now (refind.py) instead of trusting the fold model's prediction of the folded shape
    refind: bool = field(default=True, metadata=TUNE)
    # ---- grasp, carry, place
    # Roll the wrist so the jaws close across the edge (geometry.plan_triangle close_dir), checked
    # at start-up (StretchIO.measure_jaw); false: roll 0, the jaws close along the base heading
    jaw_roll: bool = field(default=True, metadata=TUNE)
    jaw_roll_max_forward: float = field(default=20.0, metadata=TUNE)  # deg: |roll| limit at the forward wrist pitch (a fingertip hangs low)
    grasp_dz: float = field(default=0.0, metadata=TUNE)  # grasp-centre height above the cloth top (m); -0.005 rammed the floor
    # m: step 1 (the first sleeve) grasps this much farther out toward its cuff than the edge snap
    # (EDGE_INSET) puts it, first attempt only, never past the cuff point less 5 mm. Run
    # 20261208-124827 grasped it 1.9 cm in from the cuff: too far in (operator); step 2 was fine.
    first_grasp_out: float = field(default=0.01, metadata=TUNE)
    grasp_miss_m: float = 0.02
    hover_floor: float = 0.06  # m: grasp-centre height above the floor for approaching and leaving a grasp/place
    overshoot: float = 0.02
    place_height: float = 0.025
    pickup_lift: float = field(default=0.02, metadata=TUNE)  # m straight up after the pinch, before the carry
    lay_height_ratio: float = field(default=0.3, metadata=TUNE)  # carry peak / half the carry distance (lower = flatter folds)
    lift_frac: float = 0.55  # carry height / travel when the wrist pitch turns mid-carry (flat path)
    # ---- grasp check (off by default: ~8-10 s a grasp)
    # "gripper_pos": lift grasp_check_lift after the pinch and check (grasp_vision); a miss lets go,
    # re-perceives and retries | "none"
    grasp_check: str = field(default="none", metadata=TUNE)
    grasp_check_lift: float = field(default=0.10, metadata=TUNE)  # 5 cm left the fingertips too close to the floor for the camera
    grasp_held_margin: float = field(default=0.005, metadata=TUNE)  # finger-joint units above empty close that count as cloth
    pinch_calibration: bool = field(default=True, metadata=TUNE)  # the first held grasp sets the threshold (else grasp_held_margin)
    pinch_margin_frac: float = 0.5  # calibrated threshold = this fraction of the first held grasp's reading
    pinch_min_delta: float = 0.002  # rad: threshold before calibration, and the floor after it
    # "require": the gripper camera decides (cloth hides the surface under the fingers) | "log" | "none"
    grasp_vision: str = field(default="none", metadata=TUNE)
    vision_radius: float = 0.06  # m around the grasp centre (horizontal): the surface looked at under the gripper
    # Surface area (of the ~113 cm2 looked at) hidden after the lift that counts as held. Held
    # sleeves hide much more (cloth bunched at the fingers); depth noise on an empty lift a few cm2.
    vision_min_area_cm2: float = 10.0
    # ---- run record (runlog.py); meta_* describe the physical setup
    out_dir: str = ""
    record: bool = True
    meta_shirt: str = ""
    meta_surface: str = ""
    meta_operator: str = ""
    meta_notes: str = ""


def defaults():
    """{parameter name: default} for every FoldConfig field, in declaration order."""
    return {f.name: f.default if f.default is not MISSING else f.default_factory() for f in fields(FoldConfig)}


def tunable():
    """{parameter name: default} of the fields the launch file passes through."""
    d = defaults()
    return {f.name: d[f.name] for f in fields(FoldConfig) if f.metadata.get("tunable")}
