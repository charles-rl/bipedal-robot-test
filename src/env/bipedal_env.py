from typing import Optional
import numpy as np
import mujoco
import mujoco.viewer
import gymnasium


def _require_named_id(model, obj_type, name, label):
    """Resolve a MuJoCo object by name and fail immediately on typos/missing objects."""
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    assert obj_id >= 0, f"Missing {label} '{name}' in model"
    return obj_id


class BipedalEnv(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    FRAME_SKIP = 10  # 200 Hz with 0.0005 update rate
    MAX_EPISODE_STEPS = 4000  # 20 seconds

    # Actuated joints & actuators (exact order)
    ACTUATOR_NAMES = [
        "right_hip_roll",
        "right_hip_pitch",
        "right_knee_pitch",
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee_pitch",
    ]
    BACKLASH_NAMES = [f"backlash_{name}" for name in ACTUATOR_NAMES]

    # Passive linkage joints (for privileged_obs)
    PASSIVE_JOINT_NAMES = [
        "right_knee2linkage_wheel",
        "right_knee_wheel",
        "left_knee2linkage_wheel",
        "left_knee_wheel",
    ]

    def __init__(self, render_mode=None, xml_path='./bipedal-robot-2/scene.xml', print_info=False, joint_limit_weight_scale=1.0):
        self.render_mode = render_mode
        self.print_info = print_info
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Resolve all entity names explicitly so typos fail immediately
        self.act_ids = np.array(
            [_require_named_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n, "actuator") for n in self.ACTUATOR_NAMES],
            dtype=np.int32,
        )
        self.act_jnt_ids = np.array(
            [_require_named_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n, "joint") for n in self.ACTUATOR_NAMES],
            dtype=np.int32,
        )
        self.bl_jnt_ids = np.array(
            [_require_named_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n, "joint") for n in self.BACKLASH_NAMES],
            dtype=np.int32,
        )
        self.passive_jnt_ids = np.array(
            [_require_named_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n, "joint") for n in self.PASSIVE_JOINT_NAMES],
            dtype=np.int32,
        )

        self.act_qpos_adrs = self.model.jnt_qposadr[self.act_jnt_ids]
        self.act_dof_adrs = self.model.jnt_dofadr[self.act_jnt_ids]
        self.bl_qpos_adrs = self.model.jnt_qposadr[self.bl_jnt_ids]
        self.bl_dof_adrs = self.model.jnt_dofadr[self.bl_jnt_ids]
        self.passive_qpos_adrs = self.model.jnt_qposadr[self.passive_jnt_ids]
        self.passive_dof_adrs = self.model.jnt_dofadr[self.passive_jnt_ids]

        self.jnt_range_low = self.model.jnt_range[self.act_jnt_ids, 0].copy()
        self.jnt_range_high = self.model.jnt_range[self.act_jnt_ids, 1].copy()

        self.torso_body_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_battery_platform", "body"
        )
        self.freejoint_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "torso_battery_platform_freejoint", "joint"
        )
        self.freejoint_qpos_adr = int(self.model.jnt_qposadr[self.freejoint_id])
        self.freejoint_dof_adr = int(self.model.jnt_dofadr[self.freejoint_id])

        # Cache default torso CoM so repeated resets with com_offset never drift
        self.default_torso_ipos = self.model.body_ipos[self.torso_body_id].copy()

        # Sites & geoms
        self.imu_site_id = _require_named_id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu", "site")
        self.right_foot_site_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_contact", "site"
        )
        self.left_foot_site_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_contact", "site"
        )

        self.floor_geom_id = _require_named_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor", "geom")
        self.right_foot_geom_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision", "geom"
        )
        self.left_foot_geom_id = _require_named_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision", "geom"
        )
        self.foot_geom_ids = np.array([self.right_foot_geom_id, self.left_foot_geom_id], dtype=np.int32)
        self.floor_z = float(self.model.geom_pos[self.floor_geom_id, 2])

        # Sensors
        self.imu_gyro_id = _require_named_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro", "sensor")
        self.imu_accel_id = _require_named_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel", "sensor")
        self.imu_quat_id = _require_named_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat", "sensor")
        self.imu_gyro_adr = int(self.model.sensor_adr[self.imu_gyro_id])
        self.imu_gyro_dim = int(self.model.sensor_dim[self.imu_gyro_id])
        self.imu_accel_adr = int(self.model.sensor_adr[self.imu_accel_id])
        self.imu_accel_dim = int(self.model.sensor_dim[self.imu_accel_id])
        self.imu_quat_adr = int(self.model.sensor_adr[self.imu_quat_id])
        self.imu_quat_dim = int(self.model.sensor_dim[self.imu_quat_id])

        # Gets default system parameters from the model, including actuator and backlash properties
        self.parameters = self._get_system_parameters()

        self.viewer = None
        self.renderer = None
        self.render_width = 640
        self.render_height = 480
        self.track_cam = mujoco.MjvCamera()
        self._configure_tracking_camera(self.track_cam)

        self.timesteps = 0
        # Standing home pose & action scale (configurable attributes for tuning a bent-knee stand later).
        # NOTE: If q_home becomes non-zero, verify the closed knee linkage <equality><connect> sites stay
        # aligned (the knees are closed-loop), and add settle steps here if needed.
        self.q_home = np.zeros(len(self.ACTUATOR_NAMES), dtype=np.float64)
        # NOTE: Do not default to np.pi: right_hip_roll range is only [-0.192, 0.349] rad
        self.actuator_scale = np.full(len(self.ACTUATOR_NAMES), 0.5, dtype=np.float64)
        self.spawn_clearance = 0.005  # m between lowest foot contact site and floor after reset

        # Joint soft-limit penalty settings
        self.soft_limit_factor = 0.9

        # Control timestep (dt = 0.0005 * 10 = 0.005 s at 200 Hz)
        self.dt = float(self.model.opt.timestep * self.FRAME_SKIP)
        # Joint soft-limit penalty multiplier (1.0 = historical default). Persisted in
        # checkpoints via the saved train args so evals reproduce the trained reward exactly.
        self.joint_limit_weight_scale = float(joint_limit_weight_scale)
        self.joint_limit_weight = 10.0 * self.joint_limit_weight_scale * self.dt

        # Standard exponential tracking kernel width (m^2/s^2 and rad^2/s^2)
        self.tracking_sigma = 0.25
        self.reward_weights = {
            "tracking_lin_vel": 1.0 * self.dt,
            "tracking_ang_vel": 0.5 * self.dt,
            "lin_vel_z": -4.0 * self.dt,
            "ang_vel_xy": -0.05 * self.dt,
            # "joint_motion": -0.001 * self.dt,  # disabled: q̈/Δt amplifier made falling optimal (evals/v4_reward_proposal.md)
            "torques": -0.0005 * self.dt,
            "action_rate": -0.25 * self.dt,
            "collision": -0.05 * self.dt,
            "feet_air_time": 4.0 * self.dt,
            "single_foot_contact": 0.25 * self.dt,
        }
        self.air_time_target = 0.1  # the last robot had only 0.099s max lift time

        # State trackers for joint_motion and feet_air_time
        self.prev_v_out = np.zeros(len(self.ACTUATOR_NAMES), dtype=np.float64)
        self.feet_air_time = np.zeros(2, dtype=np.float64)       # [right, left]
        self.last_foot_contacts = np.zeros(2, dtype=bool)        # [right, left]

        # External push state & walking command (zeros for standing MVP)
        self.push_force = np.zeros(3, dtype=np.float64)
        self.push_duration_steps = 0
        self.push_start_step = 0
        self.cmd_vel = np.zeros(3, dtype=np.float64)

        self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(33,), dtype=np.float64)
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float64)
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float64)  # Used to track action smoothness

    def _configure_tracking_camera(self, cam):
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self.torso_body_id
        cam.distance = 0.9
        cam.azimuth = 140.0
        cam.elevation = -15.0

    @staticmethod
    def _as_vector(value, length, name):
        """Accept either a scalar (broadcast across all joints) or a vector of the given length."""
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(length, float(arr), dtype=np.float64)
        if arr.shape != (length,):
            raise ValueError(f"Parameter '{name}' must be a scalar or shape ({length},), got {arr.shape}")
        return arr

    def _apply_floor_and_foot_parameters(self, p):
        # Floor
        if "floor_friction" in p:
            fric = np.asarray(p["floor_friction"], dtype=np.float64)
            if fric.shape != (3,):
                raise ValueError(f"floor_friction must have shape (3,), got {fric.shape}")
            self.model.geom_friction[self.floor_geom_id, :3] = fric
        if "floor_solref" in p:
            solref = np.asarray(p["floor_solref"], dtype=np.float64)
            if solref.shape != (2,):
                raise ValueError(f"floor_solref must have shape (2,), got {solref.shape}")
            self.model.geom_solref[self.floor_geom_id, :2] = solref
        if "floor_solimp" in p:
            imp = np.asarray(p["floor_solimp"], dtype=np.float64)
            if imp.ndim != 1 or imp.shape[0] not in (3, 5):
                raise ValueError(f"floor_solimp must have shape (3,) or (5,), got {imp.shape}")
            self.model.geom_solimp[self.floor_geom_id, : imp.shape[0]] = imp

        # Both silicone feet
        if "foot_friction" in p:
            fric = np.asarray(p["foot_friction"], dtype=np.float64)
            if fric.shape != (3,):
                raise ValueError(f"foot_friction must have shape (3,), got {fric.shape}")
            self.model.geom_friction[self.foot_geom_ids, :3] = fric
        if "foot_solref" in p:
            solref = np.asarray(p["foot_solref"], dtype=np.float64)
            if solref.shape != (2,):
                raise ValueError(f"foot_solref must have shape (2,), got {solref.shape}")
            self.model.geom_solref[self.foot_geom_ids, :2] = solref
        if "foot_solimp" in p:
            imp = np.asarray(p["foot_solimp"], dtype=np.float64)
            if imp.ndim != 1 or imp.shape[0] not in (3, 5):
                raise ValueError(f"foot_solimp must have shape (3,) or (5,), got {imp.shape}")
            # geom_solimp has 5 columns; assign via slice to support 3- or 5-element inputs
            self.model.geom_solimp[self.foot_geom_ids, : imp.shape[0]] = imp

    def _apply_parameters(self, p):
        """
        Apply only keys present in p. Motor + backlash parameters may be scalars (broadcast across all 6
        actuated joints) or length-6 arrays.
        """
        n = len(self.ACTUATOR_NAMES)

        # Shared motor + backlash (applied across all 6 joints)
        if "kp" in p:
            kp = self._as_vector(p["kp"], n, "kp")
            self.model.actuator_gainprm[self.act_ids, 0] = kp
            self.model.actuator_biasprm[self.act_ids, 1] = -kp
        if "kv" in p:
            kv = self._as_vector(p["kv"], n, "kv")
            self.model.actuator_biasprm[self.act_ids, 2] = -kv
        if "max_torque" in p:
            max_torque = self._as_vector(p["max_torque"], n, "max_torque")
            self.model.actuator_forcerange[self.act_ids, 0] = -max_torque
            self.model.actuator_forcerange[self.act_ids, 1] = max_torque
        if "frictionloss" in p:
            self.model.dof_frictionloss[self.act_dof_adrs] = self._as_vector(p["frictionloss"], n, "frictionloss")
        if "damping" in p:
            self.model.dof_damping[self.act_dof_adrs] = self._as_vector(p["damping"], n, "damping")
        if "armature" in p:
            self.model.dof_armature[self.act_dof_adrs] = self._as_vector(p["armature"], n, "armature")

        if "backlash_min_deg" in p or "backlash_max_deg" in p:
            # NOTE: Separated just in case we want to make asymmetric backlash limits in the future
            bl_low = self.model.jnt_range[self.bl_jnt_ids, 0].copy()
            bl_high = self.model.jnt_range[self.bl_jnt_ids, 1].copy()
            if "backlash_min_deg" in p:
                bl_low = np.deg2rad(self._as_vector(p["backlash_min_deg"], n, "backlash_min_deg"))
            if "backlash_max_deg" in p:
                bl_high = np.deg2rad(self._as_vector(p["backlash_max_deg"], n, "backlash_max_deg"))
            self.model.jnt_range[self.bl_jnt_ids, 0] = bl_low
            self.model.jnt_range[self.bl_jnt_ids, 1] = bl_high
        if "backlash_damping" in p:
            self.model.dof_damping[self.bl_dof_adrs] = self._as_vector(
                p["backlash_damping"], n, "backlash_damping"
            )
        if "backlash_armature" in p:
            self.model.dof_armature[self.bl_dof_adrs] = self._as_vector(
                p["backlash_armature"], n, "backlash_armature"
            )

        # Floor + silicone feet
        self._apply_floor_and_foot_parameters(p)

        # CoM offset is relative to the cached default torso ipos (never cumulative)
        if "com_offset" in p:
            com_offset = np.asarray(p["com_offset"], dtype=np.float64)
            if com_offset.shape != (3,):
                raise ValueError(f"com_offset must have shape (3,), got {com_offset.shape}")
            self.model.body_ipos[self.torso_body_id] = self.default_torso_ipos + com_offset

    def _parse_push(self, options, p):
        push_force = p.get("push_force", None)
        push_duration_steps = p.get("push_duration_steps", 0)
        push_start_step = p.get("push_start_step", 0)

        push = options.get("push")
        if push is not None:
            if isinstance(push, dict):
                for key in ("push_force", "force"):
                    if key in push:
                        push_force = push[key]
                for key in ("push_duration_steps", "duration_steps"):
                    if key in push:
                        push_duration_steps = push[key]
                for key in ("push_start_step", "start_step"):
                    if key in push:
                        push_start_step = push[key]
            else:
                push_force = push

        if push_force is None:
            force_vec = np.zeros(3, dtype=np.float64)
        else:
            force_vec = np.asarray(push_force, dtype=np.float64)
            if force_vec.shape != (3,):
                raise ValueError(f"push force must have shape (3,), got {force_vec.shape}")

        self.push_force = force_vec
        self.push_duration_steps = max(0, int(push_duration_steps))
        self.push_start_step = max(0, int(push_start_step))

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """
        options takes in parameters:
        kp, kv, max_torque, frictionloss, damping, armature,
        backlash_max_deg, backlash_min_deg, backlash_damping, backlash_armature,
        floor_friction, floor_solref, floor_solimp, foot_friction, foot_solref, foot_solimp,
        com_offset,
        push_force, push_duration_steps, push_start_step

        options may also contain:
        "push": {"force": [fx, fy, fz], "duration_steps": N, "start_step": M}
        "command": [vx, vy, wz] (defaults to [0, 0, 0] for standing)
        "initial_state": {"base_pos", "base_quat", "qpos", "qvel", "backlash_qpos", "backlash_qvel"}
        """
        super().reset(seed=seed)
        self.timesteps = 0
        options = options or {}
        p = options.get("parameters", {}) or {}

        self._apply_parameters(p)
        self.parameters = self._get_system_parameters()  # Update parameters after changing model

        # Walking command interface (fixed to zeros for standing MVP)
        self.cmd_vel = np.asarray(options.get("command", [0.0, 0.0, 0.0]), dtype=np.float64)
        if self.cmd_vel.shape != (3,):
            raise ValueError(f"command must have shape (3,), got {self.cmd_vel.shape}")

        self._parse_push(options, p)

        n = len(self.ACTUATOR_NAMES)
        base_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        init_state = options.get("initial_state")
        if init_state is not None:
            base_pos = np.asarray(init_state.get("base_pos", base_pos), dtype=np.float64)
            base_quat = np.asarray(init_state.get("base_quat", base_quat), dtype=np.float64)
            init_q = np.asarray(init_state.get("qpos", self.q_home), dtype=np.float64)
            init_v = np.asarray(init_state.get("qvel", np.zeros(n)), dtype=np.float64)
            init_bl_q = np.asarray(init_state.get("backlash_qpos", np.zeros(n)), dtype=np.float64)
            init_bl_v = np.asarray(init_state.get("backlash_qvel", np.zeros(n)), dtype=np.float64)
            for arr, length, name in (
                (base_pos, 3, "base_pos"),
                (base_quat, 4, "base_quat"),
                (init_q, n, "qpos"),
                (init_v, n, "qvel"),
                (init_bl_q, n, "backlash_qpos"),
                (init_bl_v, n, "backlash_qvel"),
            ):
                if arr.shape != (length,):
                    raise ValueError(f"initial_state['{name}'] must have shape ({length},), got {arr.shape}")
            if self.print_info:
                print(f"Starting State Provided: base_pos={base_pos}, qpos={init_q}, qvel={init_v}")
        else:
            # Small randomization around the home pose; use self.np_random (seeded by super().reset)
            init_q = self.q_home + self.np_random.uniform(-0.02, 0.02, size=n)
            init_v = self.np_random.uniform(-0.02, 0.02, size=n)
            init_bl_q = self.np_random.uniform(-0.001, 0.001, size=n)
            init_bl_v = self.np_random.uniform(-0.01, 0.01, size=n)

        # Reset Physics
        mujoco.mj_resetData(self.model, self.data)
        # Base pose: upright at origin
        self.data.qpos[self.freejoint_qpos_adr : self.freejoint_qpos_adr + 7] = np.concatenate(
            [base_pos, base_quat]
        )
        self.data.qpos[self.act_qpos_adrs] = init_q
        self.data.qvel[self.act_dof_adrs] = init_v
        self.data.qpos[self.bl_qpos_adrs] = init_bl_q
        self.data.qvel[self.bl_dof_adrs] = init_bl_v

        # First forward pass to compute foot site world Z
        mujoco.mj_forward(self.model, self.data)
        right_z = self.data.site_xpos[self.right_foot_site_id, 2]
        left_z = self.data.site_xpos[self.left_foot_site_id, 2]
        min_foot_z = min(right_z, left_z)
        # Auto-lift qpos[2] so the lowest foot contact site sits spawn_clearance above the floor
        self.data.qpos[self.freejoint_qpos_adr + 2] += (self.floor_z - min_foot_z) + self.spawn_clearance

        # Initialize control to starting joint targets and recompute kinematics/sensors
        self.data.ctrl[self.act_ids] = np.clip(
            self.data.qpos[self.act_qpos_adrs], self.jnt_range_low, self.jnt_range_high
        )
        init_norm_act = np.clip(
            (self.data.ctrl[self.act_ids] - self.q_home) / self.actuator_scale, -1.0, 1.0
        )
        self.prev_action = init_norm_act.astype(np.float64)
        self.prev_v_out = (
            self.data.qvel[self.act_dof_adrs] + self.data.qvel[self.bl_dof_adrs]
        ).copy()
        self.feet_air_time.fill(0.0)
        right_c, left_c, _, _ = self._check_contacts()
        self.last_foot_contacts = np.array([right_c, left_c], dtype=bool)
        mujoco.mj_forward(self.model, self.data)

        if self.print_info:
            print(
                f"Initial State: base_pos={self.data.qpos[self.freejoint_qpos_adr : self.freejoint_qpos_adr + 3]}, "
                f"qpos={init_q}, qvel={init_v}, backlash_qpos={init_bl_q}, backlash_qvel={init_bl_v}"
            )
            print(
                f"Foot site Z: right={self.data.site_xpos[self.right_foot_site_id, 2]:.4f}, "
                f"left={self.data.site_xpos[self.left_foot_site_id, 2]:.4f}, "
                f"floor_z={self.floor_z:.4f}, spawn_clearance={self.spawn_clearance:.4f}"
            )
            print(f"Action Control: {self.data.ctrl[self.act_ids]}")
            if self.push_duration_steps > 0:
                print(
                    f"Push: force={self.push_force}, start_step={self.push_start_step}, "
                    f"duration_steps={self.push_duration_steps}"
                )
            print(f"Command Velocity: {self.cmd_vel}")

        return self._get_obs_info()

    def _get_system_parameters(self):
        foot_friction = self.model.geom_friction[self.right_foot_geom_id].copy()
        foot_solref = self.model.geom_solref[self.right_foot_geom_id].copy()
        foot_solimp = self.model.geom_solimp[self.right_foot_geom_id].copy()
        return {
            "kp": self.model.actuator_gainprm[self.act_ids, 0].copy(),
            "kv": -self.model.actuator_biasprm[self.act_ids, 2].copy(),  # kv is stored as negative in biasprm[2]
            "max_torque": self.model.actuator_forcerange[self.act_ids, 1].copy(),
            "frictionloss": self.model.dof_frictionloss[self.act_dof_adrs].copy(),
            "damping": self.model.dof_damping[self.act_dof_adrs].copy(),
            "armature": self.model.dof_armature[self.act_dof_adrs].copy(),
            "backlash_max_deg": np.rad2deg(self.model.jnt_range[self.bl_jnt_ids, 1]).copy(),
            "backlash_min_deg": np.rad2deg(self.model.jnt_range[self.bl_jnt_ids, 0]).copy(),
            "backlash_armature": self.model.dof_armature[self.bl_dof_adrs].copy(),
            "backlash_damping": self.model.dof_damping[self.bl_dof_adrs].copy(),
            "floor_friction": self.model.geom_friction[self.floor_geom_id].copy(),
            "floor_solref": self.model.geom_solref[self.floor_geom_id].copy(),
            "floor_solimp": self.model.geom_solimp[self.floor_geom_id].copy(),
            "foot_friction": foot_friction,
            "foot_solref": foot_solref,
            "foot_solimp": foot_solimp,
            "com_offset": (self.model.body_ipos[self.torso_body_id] - self.default_torso_ipos).copy(),
        }

    def _get_imu_readings(self):
        imu_gyro = self.data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + self.imu_gyro_dim].copy()
        imu_accel = self.data.sensordata[self.imu_accel_adr : self.imu_accel_adr + self.imu_accel_dim].copy()
        R_world_imu = self.data.site_xmat[self.imu_site_id].reshape(3, 3)
        projected_gravity = R_world_imu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return projected_gravity, imu_gyro, imu_accel

    def _check_contacts(self):
        right_contact = False
        left_contact = False
        non_foot_ground_contact = False
        colliding_pairs = set()

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.dist > 0.0:  # ignore speculative contacts inside margin
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self.floor_geom_id or g2 == self.floor_geom_id:
                other = g2 if g1 == self.floor_geom_id else g1
                if other == self.right_foot_geom_id:
                    right_contact = True
                elif other == self.left_foot_geom_id:
                    left_contact = True
                else:
                    non_foot_ground_contact = True
                    colliding_pairs.add((min(g1, g2), max(g1, g2)))
            else:
                # Self-collision between non-floor geoms
                colliding_pairs.add((min(g1, g2), max(g1, g2)))

        return right_contact, left_contact, non_foot_ground_contact, len(colliding_pairs)

    def _get_obs_info(self):
        """
        Calculate TRUE mechanical positions by summing motor and backlash elements.
        For STS3215 motors, the encoder is mounted at the FINAL output shaft, so it measures the
        combined effect of the motor joint and the backlash joint.
        Outputs raw (unscaled) values; external wrappers handle scaling/noise/quantization.
        """
        q_actuator = self.data.qpos[self.act_qpos_adrs].copy()
        q_backlash = self.data.qpos[self.bl_qpos_adrs].copy()
        q_out = q_actuator + q_backlash

        v_actuator = self.data.qvel[self.act_dof_adrs].copy()
        v_backlash = self.data.qvel[self.bl_dof_adrs].copy()
        v_out = v_actuator + v_backlash

        tau_actuator = self.data.actuator_force[self.act_ids].copy()

        q_passive = self.data.qpos[self.passive_qpos_adrs].copy()
        v_passive = self.data.qvel[self.passive_dof_adrs].copy()

        projected_gravity, imu_gyro, imu_accel = self._get_imu_readings()
        right_contact, left_contact, non_foot_ground_contact, n_collisions = self._check_contacts()
        foot_contacts = np.array([right_contact, left_contact], dtype=np.float64)

        free_qpos = self.freejoint_qpos_adr
        free_dof = self.freejoint_dof_adr
        base_pos = self.data.qpos[free_qpos : free_qpos + 3].copy()
        base_quat = self.data.qpos[free_qpos + 3 : free_qpos + 7].copy()
        base_lin_vel = self.data.qvel[free_dof : free_dof + 3].copy()
        base_ang_vel = self.data.qvel[free_dof + 3 : free_dof + 6].copy()

        info = {
            "privileged_obs": {
                "q_actuator": q_actuator,
                "q_backlash": q_backlash,
                "v_actuator": v_actuator,
                "v_backlash": v_backlash,
                "tau_actuator": tau_actuator,
                "q_passive": q_passive,
                "v_passive": v_passive,
                "foot_contacts": foot_contacts,
                "imu_accel": imu_accel,
                "base_pos": base_pos,
                "base_quat": base_quat,
                "base_lin_vel": base_lin_vel,
                "base_ang_vel": base_ang_vel,
            },
            "parameters": self.parameters,
            "non_foot_ground_contact": bool(non_foot_ground_contact),
            "n_collisions": int(n_collisions),
        }

        # NOTE: Removed scaling and it will be handled by another wrapper instead.
        # Realism wrapper should reduce this to 32 bits as well.
        obs = np.concatenate(
            [
                q_out,  # 6: output encoder readings (rad)
                v_out,  # 6: output velocities (rad/s)
                tau_actuator,  # 6: actuator torques (N*m)
                projected_gravity,  # 3: unit gravity vector in IMU site frame
                imu_gyro,  # 3: IMU angular velocity (rad/s)
                self.prev_action,  # 6: previous normalized action in [-1, 1]
                self.cmd_vel,  # 3: target [vx, vy, wz] (zeros for standing MVP)
            ]
        ).astype(np.float64)
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}"
            )
        action = np.clip(action, self.action_space.low, self.action_space.high)
        q_target = self.q_home + action * self.actuator_scale
        q_target = np.clip(q_target, self.jnt_range_low, self.jnt_range_high)
        self.data.ctrl[self.act_ids] = q_target

        # Optional external push in world frame during [push_start_step, push_start_step + push_duration_steps)
        applying_push = (
            self.push_duration_steps > 0
            and self.push_start_step <= self.timesteps < self.push_start_step + self.push_duration_steps
        )
        if applying_push:
            self.data.xfrc_applied[self.torso_body_id, :3] = self.push_force
        else:
            self.data.xfrc_applied[self.torso_body_id, :3] = 0.0

        # NOTE: Motor torque-speed curve is not modeled here because damping is close enough according to here: https://github.com/google-deepmind/mujoco/discussions/2367
        for _ in range(self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)

        if applying_push:
            # Zero the applied force once the physics substeps for this control step are done
            self.data.xfrc_applied[self.torso_body_id, :3] = 0.0

        self.timesteps += 1

        truncated = bool(self.timesteps >= self.MAX_EPISODE_STEPS)
        obs, info = self._get_obs_info()
        terminated = bool(info["non_foot_ground_contact"])

        # Joint-limit penalty (soft limits inside the hard joint range, using output positions q_act + q_bl)
        q_out = obs[:6]
        center = 0.5 * (self.jnt_range_low + self.jnt_range_high)
        half_span = 0.5 * (self.jnt_range_high - self.jnt_range_low) * self.soft_limit_factor
        soft_low = center - half_span
        soft_high = center + half_span
        out_of_limits = np.maximum(soft_low - q_out, 0.0) + np.maximum(q_out - soft_high, 0.0)
        r_joint_limit = -self.joint_limit_weight * float(np.sum(np.square(out_of_limits)))

        priv = info["privileged_obs"]
        base_lin_vel_world = priv["base_lin_vel"]
        base_ang_vel_body = priv["base_ang_vel"]  # freejoint qvel[3:6] is already in body frame
        tau_actuator = priv["tau_actuator"]

        # Convert world-frame freejoint linear velocity into torso body frame
        R_world_body = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_world_body, priv["base_quat"])
        lin_vel_body = R_world_body.reshape(3, 3).T @ base_lin_vel_world

        # Tracking rewards (Gaussian kernel; handles both standing cmd=0 and walking)
        lin_vel_error = float(np.sum(np.square(self.cmd_vel[:2] - lin_vel_body[:2])))
        ang_vel_error = float(np.square(self.cmd_vel[2] - base_ang_vel_body[2]))
        r_tracking_lin_vel = self.reward_weights["tracking_lin_vel"] * float(
            np.exp(-lin_vel_error / self.tracking_sigma)
        )
        r_tracking_ang_vel = self.reward_weights["tracking_ang_vel"] * float(
            np.exp(-ang_vel_error / self.tracking_sigma)
        )

        # Velocity, torque, and collision penalties (signs are baked into reward_weights)
        r_lin_vel_z = self.reward_weights["lin_vel_z"] * float(np.square(base_lin_vel_world[2]))
        r_ang_vel_xy = self.reward_weights["ang_vel_xy"] * float(np.sum(np.square(base_ang_vel_body[:2])))
        r_torques = self.reward_weights["torques"] * float(np.sum(np.square(tau_actuator)))
        r_collision = self.reward_weights["collision"] * float(info["n_collisions"])

        # Joint-limit penalty (soft limits inside hard joint range, using output positions q_act + q_bl)
        q_out = obs[:6]
        center = 0.5 * (self.jnt_range_low + self.jnt_range_high)
        half_span = 0.5 * (self.jnt_range_high - self.jnt_range_low) * self.soft_limit_factor
        soft_low = center - half_span
        soft_high = center + half_span
        out_of_limits = np.maximum(soft_low - q_out, 0.0) + np.maximum(q_out - soft_high, 0.0)
        r_joint_limit = -self.joint_limit_weight * float(np.sum(np.square(out_of_limits)))
        
        # Joint motion: -||q_ddot||^2 - ||q_dot||^2
        v_out = obs[6:12]
        q_ddot = (v_out - self.prev_v_out) / self.dt
        r_joint_motion = self.reward_weights.get("joint_motion", 0.0) * float(
            np.sum(np.square(q_ddot)) + np.sum(np.square(v_out))
        )

        # Action rate: -||action - prev_action||^2
        r_action_rate = self.reward_weights["action_rate"] * float(
            np.sum(np.square(action - self.prev_action))
        )

        # Feet air time (2 feet for biped, not 4): only fires on touchdown
        foot_contacts = priv["foot_contacts"].astype(bool)
        first_contact = foot_contacts & (~self.last_foot_contacts)
        self.feet_air_time += self.dt
        r_feet_air_time = self.reward_weights["feet_air_time"] * float(
            np.sum((self.feet_air_time - self.air_time_target) * first_contact)
        )
        self.feet_air_time *= ~foot_contacts
        self.last_foot_contacts = foot_contacts.copy()
        
        # Single-foot contact: +1 when exactly one foot is on the floor
        single_contact = float(np.sum(foot_contacts) == 1)
        r_single_foot_contact = self.reward_weights["single_foot_contact"] * single_contact

        reward_terms = {
            "tracking_lin_vel": r_tracking_lin_vel,
            "tracking_ang_vel": r_tracking_ang_vel,
            "lin_vel_z": r_lin_vel_z,
            "ang_vel_xy": r_ang_vel_xy,
            "joint_motion": r_joint_motion,
            "torques": r_torques,
            "action_rate": r_action_rate,
            "collision": r_collision,
            "feet_air_time": r_feet_air_time,
            "single_foot_contact": r_single_foot_contact,
            "joint_limit": r_joint_limit,
        }
        reward = float(sum(reward_terms.values()))
        info["reward_terms"] = reward_terms

        if self.print_info:
            terms_str = ", ".join(f"{k}: {v:.6f}" for k, v in reward_terms.items())
            print(
                f"Step: {self.timesteps}, {terms_str}, Total Reward: {reward:.6f}, "
                f"foot_contacts={priv['foot_contacts']}, "
                f"n_collisions={info['n_collisions']}, "
                f"non_foot_ground_contact={info['non_foot_ground_contact']}"
            )

        # Store prev action (normalized) for action smoothness calculation / observation
        self.prev_action = action.copy()
        self.prev_v_out = v_out.copy()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            # 1. Launch Viewer if it doesn't exist yet
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data, show_left_ui=False, show_right_ui=False
                )
                self._configure_tracking_camera(self.viewer.cam)

            if self.viewer.is_running():
                self.viewer.sync()
        elif self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(
                    self.model, height=self.render_height, width=self.render_width
                )

            self.renderer.update_scene(self.data, camera=self.track_cam)
            return self.renderer.render()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if __name__ == "__main__":
    import time

    env = BipedalEnv(render_mode="human", print_info=False)
    obs, info = env.reset(seed=42)

    action = np.zeros(env.action_space.shape, dtype=np.float64)
    done = False

    try:
        while not done:
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            env.render()
            if env.viewer is not None and not env.viewer.is_running():
                break

            time.sleep(env.model.opt.timestep * env.FRAME_SKIP)
    finally:
        env.close()
