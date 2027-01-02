"""Scripted march-in-place policy for `BipedalEnv` (hand-coded, deterministic, no RL).

STATUS (worker-2 checkpoint; gait-activation wording corrected per review round 1): TIER 3
honest fallback. The balance + gait structure below is implemented and runs clean, but the
robot CANNOT be stood by any hand-coded controller tried here: every configuration falls at
~0.7-1.2 s (see TIER ASSESSMENT below). The gait is gated behind SETTLE_TIME=1.0 s and the
fall usually precedes it, but on a subset of seeds (5/12 exceed the gate) it activates for
the final <=0.25 s of the fall — never long enough to be measured. This file is shipped as
the best-effort artifact with the calibrated sign table and the evidence for why TIER 1/2
are out of reach for hand-coded control.

WHY STANDING FAILS (physics, measured — not guessed):
- The robot is a ~0.75 kg inverted pendulum (CoM height 0.216 m) on BALL silicone feet with
  NO ankles. Both feet sit at the SAME y (0.052 m), so the roll support "polygon" is a line:
  the static roll margin is ~0. The CoM starts +2 mm off that line (y=0.0543), so roll is
  dynamically unstable with an inverted-pendulum time constant sqrt(L/g) ~= 0.15 s; the lean
  grows e-fold every ~0.15 s and the robot tips over in ~0.9 s from spawn.
- Control-authority test (lean to pg[1]=0.15, then apply each mode 0.25 s): NO hip/knee mode
  can arrest the fall. The best (differential hip-pitch R-,L+) only SLOWS it (dpg1 +0.37 vs
  +0.61 free-fall); the opposite sign accelerates it (+0.82). Ball feet slip under hip torque,
  so hip actions translate/roll the whole support instead of generating a clean restoring moment.
- Ruled out empirically (all fall <=1.5 s, multiple seeds): quasi-static roll PD (both sign
  conventions, gains 0.2-6), pure gyro rate-damping, bang-bang max-authority, constant foot-brace
  feedforward, knee-assisted roll, crouch/CoM-lowering (0-0.8 rad knee bend), and high-frequency
  dither (4-20 Hz). A 150-sample random search over the hip+knee+pitch parameter space caps at
  ~1.1-1.2 s survival.
- The trained RL policy (used OFFLINE as reference only; this file has NO RL dependency) is the
  only thing that stands, and only via a seed-specific, state-dependent saturated feedback law
  (~8.5 Hz action oscillation). Open-loop replay of its actions stands 20 s on ITS seed but falls
  on every other seed, so there is no universal feedforward pattern to imitate; linear imitation
  of its actions gives R^2 ~= 0.15. Notably the RL "stand" lifts NEITHER foot (foot z < 5 mm
  throughout) — even the trained policy never marches, so TIER 2 exceeds the RL reference too.

TIER ASSESSMENT: TIER 1 (balance-only stand >=15 s) is NOT met — physically out of reach for
hand-coded control on this platform. TIER 2 (alternating foot lifts) is NOT met (the gait
activates only in the final <=0.25 s of the fall on a subset of seeds, never long enough to
be measured; and even RL is balance-only). Delivered here is the best-effort controller +
honest metrics.

CALIBRATED SIGN TABLE (measured open-loop from spawn, 0.2 s, and the leaned-state authority test):
- Roll (world-x tilt, the critical direction; pg[1] ~= -theta_x, pg[1]>0 = leaning +y):
    * differential hip-pitch  right_hip_pitch(-), left_hip_pitch(+)  -> dpg1 < 0  (SLOWS a +y fall)
    * differential hip-pitch  right_hip_pitch(+), left_hip_pitch(-)  -> dpg1 > 0  (ACCELERATES a +y fall)
      => corrective law for a +y lean is right_hip_pitch NEGATIVE, left_hip_pitch POSITIVE.
      (The previous v1 used the opposite sign, which amplified the fall. Fixed below.)
    * each single hip-pitch action also slides that ball foot ~0.04 m in y, so the differential
      mode translates BOTH feet together — this slip is why it slows but cannot stop the fall.
- Pitch (world-y tilt; feet spread along x give ~15 deg margin; pg[0] ~= theta_y):
    * common-mode hip-roll  both(+)  -> dx<0, dpg0<0 ;  both(-) -> dx>0, dpg0>0.
      => v1's pitch sign (both hip-roll += kp*pg[0]) was already correct; kept.
- Joint world axes at spawn: hip_pitch/knee ~ +x (right) / -x (left); hip_roll ~ -y (both legs).
- Foot sites at spawn: right (0.057, 0.052), left (-0.060, 0.052); floor z = 0.
- `env.step` maps action -> q_target = q_home + action * actuator_scale (q_home = 0, scale 0.5),
  so rad amplitudes below are converted to action units via 1/actuator_scale.

Usage:
    uv run python scripts/scripted_policy.py                 # validate; video only if march criteria met
    uv run python scripts/scripted_policy.py --no-video      # quick headless check
    uv run python scripts/scripted_policy.py --force-video   # render the video anyway (diagnostics)
    uv run python scripts/scripted_policy.py --episodes 5 --seed 7

Exit codes: 0 = march criteria met, or nothing to validate; 1 = validation ran, criteria not met.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Headless GL must be selected before mujoco is imported. train_rl.py / eval_rl.py assign this
# unconditionally; setdefault is deliberate here so an explicit user override (e.g. MUJOCO_GL=
# glfw or osmesa) wins.
os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402

# ---------------------------------------------------------------------------
# Controller constants (tuned empirically against the env; see module docstring)
# ---------------------------------------------------------------------------
SETTLE_TIME = 1.0          # s of balance-only settling before the gait starts (the fall usually
                           # precedes this, but on 5/12 seeds the gait runs the final <=0.25 s)
GAIT_FREQ = 0.8            # Hz gait cycle (0.5 s per leg swing)
KNEE_AMP_RAD = 0.30        # swing-leg knee bend amplitude (rad)
HIP_LIFT_RAD = 0.12        # swing-leg hip-pitch lift assist (rad)
# Roll balance gains (calibrated sign: right_hip_pitch NEG / left_hip_pitch POS for a +y lean).
# NOTE: these gains are the best of many swept, but NO gain stopped the ~0.9 s roll fall
# (see TIER ASSESSMENT in the module docstring). Kept modest to avoid a saturating limit cycle.
BAL_KP_ROLL = 2.0          # action per unit pg[1] (roll, differential hip pitch)
BAL_KD_ROLL = 0.5         # action per rad/s gyro[0] (roll-rate damping)
BAL_KP_PITCH = 1.0         # action per unit pg[0] (pitch, common-mode hip roll; sign already correct)
BAL_KD_PITCH = 0.15        # action per rad/s gyro[1]
LIFT_METRIC_Z = 0.02       # m: foot-site height above floor that counts as a lift
OFFGROUND_Z = 0.01         # m: foot-site height above floor that counts as off-ground
TIER2_MIN_SURVIVAL_S = 15.0  # s: minimum survival for the TIER-2 march criteria
TIER2_MAX_DRIFT_M = 0.15     # m: max horizontal torso drift for the TIER-2 march criteria

# obs slice indices (env layout: q 0:6, v 6:12, tau 12:18, projected_gravity 18:21,
# gyro 21:24, prev_action 24:30, cmd_vel 30:33)
_PG = slice(18, 21)
_GYRO = slice(21, 24)


@dataclass
class MarchPolicy:
    """Hand-coded deterministic march-in-place policy.

    State: nothing but the episode clock `t` (the gait phase is a pure function of
    time, so the policy is deterministic given the env reset seed).
    """

    settle_time: float = SETTLE_TIME
    gait_freq: float = GAIT_FREQ
    knee_amp: float = KNEE_AMP_RAD
    hip_lift: float = HIP_LIFT_RAD
    kp_roll: float = BAL_KP_ROLL
    kd_roll: float = BAL_KD_ROLL
    kp_pitch: float = BAL_KP_PITCH
    kd_pitch: float = BAL_KD_PITCH
    actuator_scale: np.ndarray = field(default_factory=lambda: np.full(6, 0.5))

    def action(self, obs: np.ndarray, t: float) -> np.ndarray:
        pg = obs[_PG]
        gyro = obs[_GYRO]
        a = np.zeros(6, dtype=np.float64)

        # --- balance (runs for the whole episode) ---
        # Roll over the foot line (world-x tilt): pg[1] > 0 means leaning +y.
        # CALIBRATED corrective direction for a +y lean (slows the fall; see docstring sign
        # table): right_hip_pitch NEGATIVE, left_hip_pitch POSITIVE. v1 used the opposite sign,
        # which amplified the lean. Roll-rate term adds damping in the same corrective direction.
        roll = self.kp_roll * pg[1] - self.kd_roll * gyro[0]
        a[1] += -roll                      # right_hip_pitch (NEG for a +y lean)
        a[4] += roll                       # left_hip_pitch (POS for a +y lean; mirrored axis)
        # Pitch (world-y tilt): pg[0] > 0 means leaning +x; feet are spread along x.
        # Recovery accelerates the body toward -x: both hip-roll joints positive (v1 sign correct).
        pitch = self.kp_pitch * pg[0] + self.kd_pitch * gyro[1]
        a[0] += pitch                      # right_hip_roll
        a[3] += pitch                      # left_hip_roll

        # --- gait: alternating foot lifts (amplitudes in rad, converted to action units) ---
        if t >= self.settle_time:
            phase = ((t - self.settle_time) * self.gait_freq) % 1.0
            # Right leg swings on phase [0, 0.5), left leg on [0.5, 1.0).
            if phase < 0.5:
                lift = np.sin(2.0 * np.pi * phase)  # 0 -> 1 -> 0 over the swing
                a[2] += -self.knee_amp * lift / self.actuator_scale[2]  # right knee bends NEGATIVE
                a[1] += -self.hip_lift * lift / self.actuator_scale[1]  # small hip assist (right)
            else:
                lift = np.sin(2.0 * np.pi * (phase - 0.5))
                a[5] += self.knee_amp * lift / self.actuator_scale[5]   # left knee bends POSITIVE
                a[4] += self.hip_lift * lift / self.actuator_scale[4]   # small hip assist (left)

        return np.clip(a, -1.0, 1.0)


def run_episode(env: BipedalEnv, policy: MarchPolicy, seed: int) -> dict:
    """Roll out one episode; collect the acceptance metrics from obs/info only."""
    obs, info = env.reset(seed=seed)
    base0 = info["privileged_obs"]["base_pos"].copy()
    n_steps = env.MAX_EPISODE_STEPS
    fell = False
    steps_done = 0
    max_lift_r = max_lift_l = 0.0
    off_r = off_l = 0
    abs_action_sum = 0.0
    # Per-foot lift measured only while that foot is commanded to swing.
    swing_lift_r = swing_lift_l = 0.0

    for t in range(n_steps):
        time_s = t * env.dt
        action = policy.action(obs, time_s)
        obs, _, terminated, truncated, info = env.step(action)
        steps_done += 1
        abs_action_sum += float(np.abs(action).mean())

        rz = float(env.data.site_xpos[env.right_foot_site_id, 2] - env.floor_z)
        lz = float(env.data.site_xpos[env.left_foot_site_id, 2] - env.floor_z)
        max_lift_r = max(max_lift_r, rz)
        max_lift_l = max(max_lift_l, lz)
        off_r += int(rz > OFFGROUND_Z)
        off_l += int(lz > OFFGROUND_Z)

        if time_s >= policy.settle_time:
            phase = ((time_s - policy.settle_time) * policy.gait_freq) % 1.0
            if phase < 0.5:
                swing_lift_r = max(swing_lift_r, rz)
            else:
                swing_lift_l = max(swing_lift_l, lz)

        if terminated:
            fell = True
            break
        if truncated:
            break

    n = max(steps_done, 1)
    drift = info["privileged_obs"]["base_pos"][:2] - base0[:2]
    return {
        "seed": seed,
        "survival_s": n * env.dt,
        "fell": fell,
        "max_lift_right_m": max_lift_r,
        "max_lift_left_m": max_lift_l,
        "swing_lift_right_m": swing_lift_r,
        "swing_lift_left_m": swing_lift_l,
        "offground_frac_right": off_r / n,
        "offground_frac_left": off_l / n,
        "drift_x_m": float(drift[0]),
        "drift_y_m": float(drift[1]),
        "mean_abs_action": abs_action_sum / n,
    }


def march_results(results: list[dict]) -> list[dict]:
    """Subset of episodes meeting the TIER-2 march criteria: survived, both feet lifted in
    their swing windows, torso stayed in place."""
    return [
        r for r in results
        if not r["fell"]
        and r["survival_s"] >= TIER2_MIN_SURVIVAL_S
        and r["swing_lift_right_m"] >= LIFT_METRIC_Z
        and r["swing_lift_left_m"] >= LIFT_METRIC_Z
        and max(abs(r["drift_x_m"]), abs(r["drift_y_m"])) <= TIER2_MAX_DRIFT_M
    ]


def validate(args) -> list[dict]:
    """Headless validation across seeds; prints a metrics table."""
    policy = MarchPolicy()
    env = BipedalEnv(xml_path=args.xml_path)
    policy.actuator_scale = env.actuator_scale.copy()
    results = []
    seeds = [args.seed + i for i in range(args.episodes)]
    for seed in seeds:
        r = run_episode(env, policy, seed)
        results.append(r)
        status = "FELL" if r["fell"] else "ok  "
        print(
            f"seed={r['seed']:>3} {status} survival={r['survival_s']:5.2f}s "
            f"lift R/L={r['max_lift_right_m']:.3f}/{r['max_lift_left_m']:.3f} m "
            f"(swing {r['swing_lift_right_m']:.3f}/{r['swing_lift_left_m']:.3f}) "
            f"offgnd R/L={r['offground_frac_right']:.2f}/{r['offground_frac_left']:.2f} "
            f"drift=({r['drift_x_m']:+.3f},{r['drift_y_m']:+.3f}) m "
            f"|a|={r['mean_abs_action']:.2f}"
        )
    env.close()

    survived = [r for r in results if not r["fell"]]
    marching = march_results(results)
    print(
        f"\nSUMMARY: {len(results)} episodes | survived={len(survived)} | "
        f"march-criteria met={len(marching)}"
    )
    return results


def render_video(args) -> Path | None:
    """Render one episode to mp4 by piping rgb24 frames to ffmpeg (train_rl.py pattern)."""
    env = BipedalEnv(render_mode="rgb_array", xml_path=args.xml_path)
    env.render_width = args.render_width
    env.render_height = args.render_height
    policy = MarchPolicy(actuator_scale=env.actuator_scale.copy())
    out_path = Path(args.video)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    try:
        obs, _ = env.reset(seed=args.seed)
        stride = max(1, int(round(1.0 / (args.render_fps * env.dt))))
        n_rendered = 0
        max_frames = int(args.video_seconds / env.dt / stride)
        for t in range(env.MAX_EPISODE_STEPS):
            action = policy.action(obs, t * env.dt)
            if n_rendered < max_frames and t % stride == 0:
                frames.append(env.render())
                n_rendered += 1
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    finally:
        env.close()

    if not frames:
        print("WARNING: no frames rendered; skipping video")
        return None

    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(args.render_fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "30",
        str(out_path),
    ]
    proc = subprocess.run(cmd, input=np.stack(frames).tobytes(), capture_output=True)
    if proc.returncode != 0 or not out_path.is_file():
        print(f"WARNING: ffmpeg encode failed: {proc.stderr.decode()[:300]}")
        return None
    duration = len(frames) / args.render_fps
    size_mb = out_path.stat().st_size / 1e6
    print(f"VIDEO: {out_path} ({duration:.1f}s, {args.render_fps} fps, {size_mb:.1f} MB, {len(frames)} frames)")
    return out_path


def _positive_int(value: str) -> int:
    """argparse type: positive integer (guards --render-fps 0 -> ZeroDivisionError)."""
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {ivalue}")
    return ivalue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="base seed (episode i uses seed+i)")
    parser.add_argument("--episodes", type=int, default=3, help="validation episode count")
    parser.add_argument("--xml-path", type=str, default="./bipedal-robot-2/scene.xml")
    parser.add_argument("--video", type=str, default="evals/scripted_march.mp4",
                        help="output mp4 path; pass 'none' to skip")
    parser.add_argument("--no-video", action="store_true", help="headless validation only")
    parser.add_argument("--force-video", action="store_true",
                        help="render the video even when the march criteria are not met (diagnostics)")
    parser.add_argument("--video-seconds", type=float, default=20.0, help="max episode time to record")
    parser.add_argument("--render-fps", type=_positive_int, default=30, help="video fps (positive)")
    parser.add_argument("--render-width", type=int, default=640)
    parser.add_argument("--render-height", type=int, default=480)
    args = parser.parse_args()

    results = validate(args)
    marching = march_results(results)

    want_video = not args.no_video and args.video.lower() not in ("none", "")
    if want_video:
        if results and not marching and not args.force_video:
            print(
                "VIDEO SKIPPED: march criteria not met; refusing to render a fall as a "
                "march video (use --force-video to render anyway for diagnostics)"
            )
        else:
            render_video(args)

    if results and not marching:
        sys.exit(1)


if __name__ == "__main__":
    main()
