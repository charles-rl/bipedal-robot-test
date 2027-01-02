"""Render the demo suite (2-push recovery x2 cameras + no-push normal/slowmo).

Why this exists: scripts/render_push.py makes a single-push multi-angle suite.
This produces the four-clip deliverable in ONE folder:

  push_hero.mp4       two world-+x shoves in ONE episode, hero 3/4 camera, slow-mo
  push_hero_back.mp4  the SAME episode, camera rotated 90 deg to show the back
  normal_20s.mp4      no push, full 20 s episode (MAX_EPISODE_STEPS=4000), REAL-TIME
  slowmo_no_push.mp4  no push, full 20 s episode, slow-motion playback

The env supports only one push window per episode (step() reads a single
push_force/push_start_step/push_duration_steps and zeroes xfrc_applied every
other step), so the 2-push episode mutates those three attrs mid-rollout once
push 1's window elapses. Each camera pass re-resets the same seed, so every
angle shows the identical trajectory. Policy/scene/joint-limit scale come from
the checkpoint's saved training args (same path as render_push.py).

Usage:
    uv run python scripts/render_suite.py --check-only  # headless 2-push survival check
    uv run python scripts/render_suite.py --preview-only  # candidate cameras -> PNGs
    uv run python scripts/render_suite.py --back-az 230   # full suite
    uv run python scripts/render_suite.py --cmds-only   # command-tracking clips (merged into results.json)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_rl  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from render_push import encode, save_png, tilt_deg  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402

# (azimuth deg, elevation deg, distance m) around the tracked torso body.
HERO = (140.0, -15.0, 0.9)  # the env's default standing / 3-4 view
# hero +/- 90 candidates for the "back" view; confirm with --preview.
BACK_CANDIDATES: dict[str, tuple[float, float, float]] = {
    "hero": HERO,
    "hero_p90": (230.0, -15.0, 0.9),
    "hero_m90": (50.0, -15.0, 0.9),
}


@dataclass
class Args:
    checkpoint: Path = ROOT / "models/BipedalStand-v0__robot-v4__1_latest.pt"
    """checkpoint to render (saved training args supply xml + joint-limit scale)"""
    seed: int = 12346
    """rollout seed (same as the push-robustness probe / render_push default)"""
    width: int = 640
    height: int = 480
    output_dir: str | None = None
    """default: evals/suite_<checkpoint-stem>_<UTC timestamp>"""
    # --- two-push config (world +x shoves on the torso) ---
    push_force: float = 2.5
    """N per push (2 N ~ gentle tap; ~6 N topples this 0.75 kg robot)"""
    push_duration: int = 20
    """steps per push (20 steps = 0.1 s)"""
    push1_start: int = 700
    push2_start: int = 1500
    """push onset steps; push2 must start after push1's window ends"""
    push_steps: int = 2400
    """episode length for the two push videos"""
    push_stride: int = 2
    push_fps: int = 30
    """slow-motion playback (3.3x vs sim time at stride 2, dt 0.005)"""
    # --- no-push config ---
    normal_steps: int = 4000
    """full episode = MAX_EPISODE_STEPS = 20 s of sim time"""
    normal_stride: int = 4
    normal_fps: int = 50
    """REAL-TIME: 1/(stride*dt) = 1/(4*0.005) = 50 fps -> 1000 frames = 20 s"""
    slowmo_stride: int = 2
    slowmo_fps: int = 30
    """slow-motion no-push playback (3.3x)"""
    # --- command-tracking clips (--cmds-only) ---
    cmds_only: bool = False
    """render forward/backward/sideways/rotate command clips only, then exit"""
    cmd_vx: float = 0.3
    """forward/backward command speed magnitude (m/s); sign picks direction"""
    cmd_vy: float = 0.15
    """sideways command speed magnitude (m/s)"""
    cmd_wz: float = 0.4
    """yaw-rate command magnitude (rad/s)"""
    # --- camera / modes ---
    back_az: float = 230.0
    """azimuth for push_hero_back; confirm with --preview which +/-90 shows the back"""
    check_only: bool = False
    """headless 2-push survival check (no rendering), then exit"""
    preview_only: bool = False
    """render one standing pose from each candidate camera -> PNGs, then exit"""


def _tracking_errors(
    command: list[float], priv: dict[str, Any]
) -> tuple[float, float]:
    """(lin_se, ang_se) for one step — same math as the env's tracking reward:
    world linear velocity rotated into the torso frame, plus body-frame yaw rate."""
    rot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, priv["base_quat"])
    lvb = rot.reshape(3, 3).T @ priv["base_lin_vel"]
    lin_se = float(np.sum((np.asarray(command[:2]) - lvb[:2]) ** 2))
    ang_se = float((command[2] - priv["base_ang_vel"][2]) ** 2)
    return lin_se, ang_se


def render_episode(
    env: BipedalEnv,
    actor: Any,
    obs_norm: Any,
    device: torch.device,
    cam: tuple[float, float, float],
    *,
    seed: int,
    pushes: list[tuple[float, int, int]],
    total_steps: int,
    stride: int,
    name: str,
    out_dir: Path,
    command: list[float] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """One episode pass; returns (frames, metrics).

    ``pushes`` is a list of (force_n, start_step, duration_steps). The env applies
    only one push window at a time, so once push k's window has elapsed we mutate
    the env's push attrs to push k+1 before the next step().
    ``command`` is an optional [vx, vy, wz] target fed to the env at reset (used by
    the --cmds-only clips); when set, per-step tracking errors are accumulated.
    """
    az, el, dist = cam
    c = env.track_cam
    c.distance = dist
    c.azimuth = az
    c.elevation = el

    opts: dict[str, Any] = {}
    if pushes:
        f, s, d = pushes[0]
        opts["push"] = {"force": [f, 0.0, 0.0], "duration_steps": d, "start_step": s}
    if command is not None:
        opts["command"] = command
    obs, _ = env.reset(seed=seed, options=opts)
    pos0 = env.data.qpos[env.freejoint_qpos_adr : env.freejoint_qpos_adr + 3].copy()

    next_push = 1
    frames: list[np.ndarray] = []
    max_tilt = 0.0
    push_active_steps = 0
    terminated = False
    length = 0
    lin_se_sum = 0.0
    ang_se_sum = 0.0
    n_track = 0
    for t in range(total_steps):
        # Activate the next push once the previous push's window has fully elapsed.
        if next_push < len(pushes):
            _pf, ps, pd = pushes[next_push - 1]
            if t >= ps + pd:
                nf, ns, nd = pushes[next_push]
                env.push_force = np.array([nf, 0.0, 0.0], dtype=np.float64)
                env.push_start_step = ns
                env.push_duration_steps = nd
                next_push += 1
        # Count steps where a push window is active (verifies both pushes fired).
        if (
            env.push_duration_steps > 0
            and env.push_start_step
            <= env.timesteps
            < env.push_start_step + env.push_duration_steps
        ):
            push_active_steps += 1
        action = eval_rl.policy_actions(
            obs[None, :], actor, obs_norm, device, amp_enabled=False
        )[0]
        obs, _, term, trunc, _info = env.step(action)
        length = t + 1
        terminated = bool(term)
        if command is not None:
            lin_se, ang_se = _tracking_errors(command, _info["privileged_obs"])
            lin_se_sum += lin_se
            ang_se_sum += ang_se
            n_track += 1
        if not terminated:
            max_tilt = max(max_tilt, tilt_deg(env))
        if t % stride == 0:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        if terminated or trunc:
            break

    pos = env.data.qpos[env.freejoint_qpos_adr : env.freejoint_qpos_adr + 3]
    metrics = {
        "survived": not terminated,
        "length": length,
        "max_tilt_deg": round(max_tilt, 1),
        "final_drift_m": round(float(np.hypot(pos[0] - pos0[0], pos[1] - pos0[1])), 3),
        "final_z": round(float(pos[2]), 3),
        "push_active_steps": push_active_steps,
        "frames": len(frames),
    }
    if command is not None and n_track > 0:
        metrics["rms_lin_vel_err_m_s"] = round(float(np.sqrt(lin_se_sum / n_track)), 3)
        metrics["rms_ang_vel_err_rad_s"] = round(float(np.sqrt(ang_se_sum / n_track)), 3)
    return frames, metrics


def preview_cameras(
    env: BipedalEnv,
    actor: Any,
    obs_norm: Any,
    device: torch.device,
    *,
    seed: int,
    step_to: int,
    candidates: list[tuple[str, tuple[float, float, float]]],
    out_dir: Path,
    name: str,
) -> list[Path]:
    """Step a (push-free) episode to ``step_to`` without rendering, then render
    that same standing pose from each candidate camera. update_scene re-aims the
    tracking camera on every render() call, so one rollout serves all angles."""
    env.track_cam.distance = candidates[0][1][2]
    env.track_cam.azimuth = candidates[0][1][0]
    env.track_cam.elevation = candidates[0][1][1]
    obs, _ = env.reset(seed=seed)
    for _t in range(step_to):
        action = eval_rl.policy_actions(
            obs[None, :], actor, obs_norm, device, amp_enabled=False
        )[0]
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    outs: list[Path] = []
    for label, (az, el, dist) in candidates:
        env.track_cam.distance = dist
        env.track_cam.azimuth = az
        env.track_cam.elevation = el
        frame = env.render()
        if frame is None:
            continue
        path = out_dir / f"preview_{name}_{label}_t{step_to}.png"
        save_png(frame, path)
        outs.append(path)
    return outs


def render_cmd_clips(
    args: Args,
    actor: Any,
    obs_norm: Any,
    device: torch.device,
    out_dir: Path,
    step: int | None,
    xml_path: str,
    jlw_scale: float,
) -> None:
    """Render forward/backward/sideways/rotate command-tracking clips (hero cam,
    real-time), then merge their metrics into results.json under ``cmd_clips``."""
    env = BipedalEnv(
        render_mode="rgb_array", xml_path=xml_path, joint_limit_weight_scale=jlw_scale
    )
    env.render_width = args.width
    env.render_height = args.height
    cmd_clips = {
        "cmd_forward": [args.cmd_vx, 0.0, 0.0],
        "cmd_backward": [-args.cmd_vx, 0.0, 0.0],
        "cmd_sideways": [0.0, args.cmd_vy, 0.0],
        "cmd_rotate": [0.0, 0.0, args.cmd_wz],
    }
    cmd_results: dict[str, Any] = {}
    try:
        for vid_name, cmd in cmd_clips.items():
            frames, m = render_episode(
                env, actor, obs_norm, device, HERO,
                seed=args.seed, pushes=[], total_steps=args.normal_steps,
                stride=args.normal_stride, name=vid_name, out_dir=out_dir,
                command=cmd,
            )
            encode(frames, args.normal_fps, out_dir / f"{vid_name}.mp4")
            m["command_vx_vy_wz"] = cmd
            m["playback_s"] = round(m["frames"] / args.normal_fps, 1)
            m["realtime"] = True
            cmd_results[vid_name] = m
            print(
                f"  {vid_name:>13}: cmd={cmd} -> {vid_name}.mp4 "
                f"(survived={m['survived']}, "
                f"rms_lin_err={m.get('rms_lin_vel_err_m_s')} m/s, "
                f"rms_ang_err={m.get('rms_ang_vel_err_rad_s')} rad/s, "
                f"playback={m['playback_s']}s REAL-TIME)"
            )
            del frames
    finally:
        env.close()

    results_path = out_dir / "results.json"
    doc: dict[str, Any] = {}
    if results_path.is_file():
        try:
            doc = json.loads(results_path.read_text())
        except (json.JSONDecodeError, OSError):
            doc = {}
    if not doc:
        doc = {
            "checkpoint": str(args.checkpoint),
            "global_step": step,
            "xml": xml_path,
            "joint_limit_weight_scale": jlw_scale,
            "seed": args.seed,
        }
    doc["cmd_clips"] = {
        "playback": "real-time (stride 4 @ 50 fps)",
        "camera_az_el_dist": list(HERO),
        "videos": cmd_results,
    }
    results_path.write_text(json.dumps(doc, indent=2))
    print(f"\nWrote {len(cmd_results)} command clips; merged results.json in {out_dir}")


def main() -> None:
    args = tyro.cli(Args)
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    device = torch.device("cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args: dict[str, Any] = dict(ckpt.get("args") or {})
    xml_path = train_args.get("xml_path")
    if not xml_path:
        raise SystemExit(f"{args.checkpoint}: no xml_path in saved args")
    xml_path = (
        str((ROOT / xml_path).resolve()) if not os.path.isabs(xml_path) else xml_path
    )
    jlw_scale = float(train_args.get("joint_limit_weight_scale", 1.0))

    probe = BipedalEnv(render_mode=None, xml_path=xml_path)
    obs_shape = probe.observation_space.shape
    act_shape = probe.action_space.shape
    assert obs_shape is not None and act_shape is not None
    n_obs = int(np.prod(obs_shape))
    n_act = int(np.prod(act_shape))
    total_mass = float(probe.model.body_mass.sum())
    torso_mass = float(probe.model.body_mass[probe.torso_body_id])
    probe.close()

    actor, obs_norm, meta = eval_rl.load_policy(args.checkpoint, n_obs, n_act, device)
    step = meta.get("_global_step")
    dv = args.push_force * args.push_duration * 0.005 / torso_mass
    print(
        f"suite: {args.checkpoint.name} (global_step={step})\n"
        f"  2 pushes x {args.push_force:g} N world +x, {args.push_duration} steps each "
        f"@ steps {args.push1_start} & {args.push2_start} (dv_torso ~ {dv:.2f} m/s each; "
        f"robot {total_mass:.2f} kg, torso {torso_mass:.2f} kg)"
    )

    pushes2 = [
        (args.push_force, args.push1_start, args.push_duration),
        (args.push_force, args.push2_start, args.push_duration),
    ]

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "evals" / f"suite_{args.checkpoint.stem}_{ts}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        env = BipedalEnv(
            render_mode=None, xml_path=xml_path, joint_limit_weight_scale=jlw_scale
        )
        _frames, m = render_episode(
            env, actor, obs_norm, device, HERO,
            seed=args.seed, pushes=pushes2, total_steps=args.push_steps,
            stride=args.push_stride, name="check", out_dir=out_dir,
        )
        env.close()
        expected = 2 * args.push_duration
        ok = m["survived"] and m["push_active_steps"] == expected
        print(f"  headless 2-push check: {m}")
        print(
            f"  survived={m['survived']}  push_steps={m['push_active_steps']}/{expected}"
            f"  max_tilt={m['max_tilt_deg']} deg  -> {'OK' if ok else 'ADJUST FORCE'}"
        )
        return

    if args.preview_only:
        env = BipedalEnv(
            render_mode="rgb_array", xml_path=xml_path, joint_limit_weight_scale=jlw_scale
        )
        env.render_width = args.width
        env.render_height = args.height
        step_to = min(200, args.push1_start - 1)
        outs = preview_cameras(
            env, actor, obs_norm, device,
            seed=args.seed, step_to=step_to,
            candidates=list(BACK_CANDIDATES.items()), out_dir=out_dir, name="cam",
        )
        env.close()
        print(f"  wrote candidate-camera previews (standing pose, t={step_to}):")
        for p in outs:
            print(f"    {p}")
        print("  -> pick which azimuth shows the BACK, then re-run with --back-az <az>")
        return

    if args.cmds_only:
        render_cmd_clips(args, actor, obs_norm, device, out_dir, step, xml_path, jlw_scale)
        return

    env = BipedalEnv(
        render_mode="rgb_array", xml_path=xml_path, joint_limit_weight_scale=jlw_scale
    )
    env.render_width = args.width
    env.render_height = args.height
    results: dict[str, Any] = {}
    try:
        # 1 + 2: two-push recovery from hero and back cameras (same episode/seed).
        for vid_name, cam in (
            ("push_hero", HERO),
            ("push_hero_back", (args.back_az, -15.0, 0.9)),
        ):
            frames, m = render_episode(
                env, actor, obs_norm, device, cam,
                seed=args.seed, pushes=pushes2, total_steps=args.push_steps,
                stride=args.push_stride, name=vid_name, out_dir=out_dir,
            )
            encode(frames, args.push_fps, out_dir / f"{vid_name}.mp4")
            results[vid_name] = {
                **m,
                "camera_az_el_dist": list(cam),
                "fps": args.push_fps,
                "playback_s": round(m["frames"] / args.push_fps, 1),
                "slowmo_factor": round((1 / args.push_fps) / (args.push_stride * 0.005), 2),
            }
            print(
                f"  {vid_name:>15}: {m['frames']} frames -> {vid_name}.mp4 "
                f"(survived={m['survived']}, tilt={m['max_tilt_deg']} deg, "
                f"push_steps={m['push_active_steps']}, "
                f"playback={results[vid_name]['playback_s']}s)"
            )
            del frames

        # 3: no-push, full 20 s, REAL-TIME.
        frames, m = render_episode(
            env, actor, obs_norm, device, HERO,
            seed=args.seed, pushes=[], total_steps=args.normal_steps,
            stride=args.normal_stride, name="normal_20s", out_dir=out_dir,
        )
        encode(frames, args.normal_fps, out_dir / "normal_20s.mp4")
        results["normal_20s"] = {
            **m,
            "camera_az_el_dist": list(HERO),
            "fps": args.normal_fps,
            "playback_s": round(m["frames"] / args.normal_fps, 1),
            "realtime": True,
        }
        print(
            f"  {'normal_20s':>15}: {m['frames']} frames -> normal_20s.mp4 "
            f"(survived={m['survived']}, "
            f"playback={results['normal_20s']['playback_s']}s REAL-TIME)"
        )
        del frames

        # 4: no-push, full 20 s, slow motion.
        frames, m = render_episode(
            env, actor, obs_norm, device, HERO,
            seed=args.seed, pushes=[], total_steps=args.normal_steps,
            stride=args.slowmo_stride, name="slowmo_no_push", out_dir=out_dir,
        )
        encode(frames, args.slowmo_fps, out_dir / "slowmo_no_push.mp4")
        results["slowmo_no_push"] = {
            **m,
            "camera_az_el_dist": list(HERO),
            "fps": args.slowmo_fps,
            "playback_s": round(m["frames"] / args.slowmo_fps, 1),
            "slowmo_factor": round((1 / args.slowmo_fps) / (args.slowmo_stride * 0.005), 2),
        }
        print(
            f"  {'slowmo_no_push':>15}: {m['frames']} frames -> slowmo_no_push.mp4 "
            f"(survived={m['survived']}, "
            f"playback={results['slowmo_no_push']['playback_s']}s)"
        )
        del frames
    finally:
        env.close()

    results_doc = {
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "xml": xml_path,
        "joint_limit_weight_scale": jlw_scale,
        "seed": args.seed,
        "pushes": {
            "force_n_world_each": [args.push_force, 0.0, 0.0],
            "duration_steps_each": args.push_duration,
            "start_steps": [args.push1_start, args.push2_start],
            "dv_torso_m_s_each": round(dv, 3),
            "robot_total_mass_kg": round(total_mass, 3),
            "torso_mass_kg": round(torso_mass, 3),
        },
        "video": {"size": [args.width, args.height]},
        "camera_hero_az_el_dist": list(HERO),
        "back_camera_az_el_dist": [args.back_az, -15.0, 0.9],
        "videos": results,
    }
    (out_dir / "results.json").write_text(json.dumps(results_doc, indent=2))
    print(f"\nWrote 4 videos + results.json to {out_dir}")


if __name__ == "__main__":
    main()
