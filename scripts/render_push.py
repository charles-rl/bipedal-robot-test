"""Render push-recovery episodes from multiple camera angles.

Why this exists: scripts/render_eval.py renders plain standing episodes; this
script applies a world-frame shove to the torso mid-episode (same mechanics as
the push-robustness probe) and encodes one mp4 per camera preset into a single
output folder, plus preview PNGs at key moments and a results.json with the
recovery metrics (survival, max tilt, drift, post-push stepping activity).

The policy, scene XML, and joint-limit scale are taken from the checkpoint's
saved training args (same path as scripts/render_eval.py). Each camera pass
re-resets the same seed, so every angle shows the identical trajectory.

Usage:
    uv run python scripts/render_push.py \
        --checkpoint models/BipedalStand-v0__robot-v4__1_latest.pt \
        --push-force 2.0
"""

from __future__ import annotations

import json
import os
import subprocess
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

import eval_rl  # noqa: E402  (load_policy / policy_actions)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402


@dataclass
class Args:
    checkpoint: Path = ROOT / "models/BipedalStand-v0__robot-v4__1_latest.pt"
    """checkpoint to render"""
    push_force: float = 2.0
    """shove magnitude in N, world +x, applied to the torso (2 N ~ gentle tap
    for this 0.75 kg robot; 6 N topples it)"""
    push_duration: int = 20
    """push length in steps (20 steps = 0.1 s)"""
    push_start: int = 800
    """step at which the push begins"""
    total_steps: int = 2200
    """episode length to simulate/render"""
    seed: int = 12346
    """rollout seed (same seed as the push-robustness probe)"""
    fps: int = 30
    """output video frame rate (slow motion vs sim time)"""
    stride: int = 2
    """render every Nth sim step"""
    width: int = 640
    height: int = 480
    output_dir: str | None = None
    """default: evals/push_<force>N_<checkpoint-stem>_<UTC timestamp>"""
    write_previews: bool = True
    """also save PNG previews pre-push / mid-push / mid-recovery per angle"""


# (azimuth deg, elevation deg, distance m) around the tracked torso body.
# Neutral azXXX names on purpose: the azimuth->world-direction mapping is
# verified visually from the preview frames, then documented in README.md.
CAMERA_PRESETS: dict[str, tuple[float, float, float]] = {
    "az000": (0.0, -12.0, 1.1),
    "az090": (90.0, -12.0, 1.1),
    "az180": (180.0, -12.0, 1.1),
    "az270": (270.0, -12.0, 1.1),
    "hero": (140.0, -15.0, 0.9),  # the env's default standing-view angle
}


def tilt_deg(env: BipedalEnv) -> float:
    """Torso tilt from vertical in degrees (quaternion w-first)."""
    q = env.data.qpos[env.freejoint_qpos_adr + 3 : env.freejoint_qpos_adr + 7]
    _, x, y, _ = q
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(abs(r22), 0.0, 1.0))))


def encode(frames: list[np.ndarray], fps: int, out: Path) -> None:
    h, w = frames[0].shape[:2]
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
            str(out),
        ],
        input=np.stack(frames).tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg encode failed for {out.name}: {proc.stderr.decode()[:400]}")


def save_png(frame: np.ndarray, out: Path) -> None:
    """Write one frame as PNG via an ffmpeg rawvideo pipe (no image lib needed)."""
    h, w = frame.shape[:2]
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1", str(out),
        ],
        input=frame.tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg preview failed for {out.name}: {proc.stderr.decode()[:200]}")


def render_pass(
    env: BipedalEnv,
    actor: Any,
    obs_norm: Any,
    device: torch.device,
    preset: tuple[float, float, float],
    args: Args,
    out_dir: Path,
    name: str,
) -> tuple[list, dict[str, Any]]:
    """One camera pass over the identical push episode; returns frames+metrics."""
    az, el, dist = preset
    cam = env.track_cam  # already mjCAMERA_TRACKING on the torso (_configure_tracking_camera)
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el

    obs, _ = env.reset(
        seed=args.seed,
        options={
            "push": {
                "force": [args.push_force, 0.0, 0.0],
                "duration_steps": args.push_duration,
                "start_step": args.push_start,
            }
        },
    )
    pos0 = env.data.qpos[env.freejoint_qpos_adr : env.freejoint_qpos_adr + 3].copy()
    preview_steps = {
        args.push_start - 100: "pre",
        args.push_start + args.push_duration // 2: "mid",
        args.push_start + 400: "rec",
    }
    frames: list[np.ndarray] = []
    prev_fc: np.ndarray | None = None
    max_tilt = 0.0
    air_events = 0
    terminated = False
    length = 0
    for t in range(args.total_steps):
        action = eval_rl.policy_actions(
            obs[None, :], actor, obs_norm, device, amp_enabled=False
        )[0]
        obs, _, term, trunc, info = env.step(action)
        length = t + 1
        terminated = bool(term)
        if not terminated:
            max_tilt = max(max_tilt, tilt_deg(env))
            fc = info["privileged_obs"]["foot_contacts"].astype(bool)
            if prev_fc is not None and int(fc.sum()) != int(prev_fc.sum()):
                air_events += 1
            prev_fc = fc
        if t % args.stride == 0:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
                if args.write_previews and t in preview_steps:
                    save_png(frame, out_dir / f"preview_{name}_{preview_steps[t]}_t{t}.png")
        if terminated or trunc:
            break

    pos = env.data.qpos[env.freejoint_qpos_adr : env.freejoint_qpos_adr + 3]
    metrics = {
        "survived": not terminated,
        "length": length,
        "max_tilt_deg": round(max_tilt, 1),
        "final_drift_m": round(
            float(np.hypot(pos[0] - pos0[0], pos[1] - pos0[1])), 3
        ),
        "final_z": round(float(pos[2]), 3),
        "air_events_total": air_events,
        "frames": len(frames),
    }
    return frames, metrics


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
    print(
        f"Rendering push recovery: {args.checkpoint.name} (global_step={step})\n"
        f"  push {args.push_force:g} N world +x for {args.push_duration} steps "
        f"from step {args.push_start} (robot {total_mass:.2f} kg total, "
        f"torso {torso_mass:.2f} kg -> dv_torso ~ "
        f"{args.push_force * args.push_duration * 0.005 / torso_mass:.2f} m/s)"
    )

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT
        / "evals"
        / f"push_{args.push_force:g}N_{args.checkpoint.stem}_{ts}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    env = BipedalEnv(
        render_mode="rgb_array", xml_path=xml_path, joint_limit_weight_scale=jlw_scale
    )
    env.render_width = args.width
    env.render_height = args.height

    all_metrics: dict[str, Any] = {}
    try:
        for name, preset in CAMERA_PRESETS.items():
            frames, metrics = render_pass(
                env, actor, obs_norm, device, preset, args, out_dir, name
            )
            video = out_dir / f"push_{name}.mp4"
            encode(frames, args.fps, video)
            all_metrics[name] = metrics
            print(
                f"  {name:>6} az={preset[0]:5.0f} el={preset[1]:5.0f} "
                f"d={preset[2]:.1f}: {metrics['frames']} frames -> {video.name} "
                f"(survived={metrics['survived']}, tilt={metrics['max_tilt_deg']} deg, "
                f"drift={metrics['final_drift_m']} m)"
            )
            del frames
    finally:
        env.close()

    results = {
        "checkpoint": str(args.checkpoint),
        "global_step": step,
        "xml": xml_path,
        "joint_limit_weight_scale": jlw_scale,
        "seed": args.seed,
        "push": {
            "force_n_world": [args.push_force, 0.0, 0.0],
            "duration_steps": args.push_duration,
            "start_step": args.push_start,
            "robot_total_mass_kg": round(total_mass, 3),
            "torso_mass_kg": round(torso_mass, 3),
        },
        "video": {"fps": args.fps, "stride": args.stride, "size": [args.width, args.height]},
        "camera_presets_az_el_dist": CAMERA_PRESETS,
        "metrics": all_metrics,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {len(CAMERA_PRESETS)} videos + results.json to {out_dir}")


if __name__ == "__main__":
    main()
