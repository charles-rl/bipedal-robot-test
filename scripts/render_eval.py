"""Render an evaluation video from a trained checkpoint.

Why this exists: train_rl.py's wandb video (``render_eval_video``) rolls out a
single seed and stops at the first termination, so an early-training policy
that falls within the first few control steps produces a one-frame "video".
This script rolls out several seeds in a rendered env, keeps the longest
episode (tie-break: higher return), and encodes an mp4 with ffmpeg.

The actor and obs normalizer are rebuilt from the checkpoint's saved training
args (same path as ``scripts/eval_rl.py``), so no hyperparameters are
duplicated here.

Usage:
    uv run python scripts/render_eval.py \
        --checkpoint models/BipedalStand-v0__robot-v3__1_latest.pt

After the slow-motion mp4, a second video at 1x real-time speed is written to
<output-stem>_realtime.mp4 (disable with --no-write-realtime). Its frame rate
is 1/(stride*dt) so the playback duration equals the simulated episode time.
"""

from __future__ import annotations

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
    checkpoint: Path = ROOT / "models/BipedalStand-v0__robot-v3__1_latest.pt"
    """checkpoint to render (e.g. ..._best.pt for the best-eval policy)"""
    xml_path: str | None = None
    """MuJoCo scene; default = the checkpoint's saved training XML"""
    joint_limit_weight_scale: float | None = None
    """default = the checkpoint's saved value (reward-only; does not affect rendering)"""
    num_seeds: int = 8
    """independent rollout seeds; the longest episode is kept"""
    base_seed: int = 12346
    """first rollout seed (train_rl's wandb videos use args.seed + 12345)"""
    max_frames: int = 300
    """frame budget per video (stride = episode_steps // max_frames)"""
    fps: int = 30
    """output video frame rate (slow motion vs. sim time)"""
    width: int = 640
    height: int = 480
    output: str | None = None
    """default: evals/render_<checkpoint-stem>_<UTC timestamp>.mp4"""
    write_realtime: bool = True
    """also encode a 1x-real-time version at <output-stem>_realtime.mp4"""
    cuda: bool = False
    """run the policy on CUDA (default CPU: avoids contending with training)"""
    device_rank: int = 0
    """CUDA device index when --cuda"""


def render_episode(
    actor: Any,
    obs_normalizer: Any,
    xml_path: str,
    jlw_scale: float,
    seed: int,
    args: Args,
    device: torch.device,
) -> dict[str, Any]:
    """One deterministic rollout in a rendered env; returns frames + stats."""
    env = BipedalEnv(
        render_mode="rgb_array",
        xml_path=xml_path,
        joint_limit_weight_scale=jlw_scale,
    )
    env.render_width = args.width
    env.render_height = args.height
    frames: list[np.ndarray] = []
    ret = 0.0
    length = 0
    ended = "max_steps"
    try:
        obs, _ = env.reset(seed=seed)
        stride = max(1, env.MAX_EPISODE_STEPS // args.max_frames)
        for t in range(env.MAX_EPISODE_STEPS):
            action = eval_rl.policy_actions(
                obs[None, :], actor, obs_normalizer, device, amp_enabled=False
            )[0]
            if t % stride == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            obs, r, terminated, truncated, _ = env.step(action)
            ret += float(r)
            length = t + 1
            if terminated or truncated:
                ended = "terminated" if terminated else "truncated"
                break
    finally:
        env.close()
    return {
        "seed": seed,
        "frames": frames,
        "return": ret,
        "length": length,
        "ended": ended,
    }


def main() -> None:
    args = tyro.cli(Args)
    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    device = torch.device("cpu")
    if args.cuda:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        device = torch.device(f"cuda:{args.device_rank}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args: dict[str, Any] = dict(ckpt.get("args") or {})

    xml_path = args.xml_path or train_args.get("xml_path")
    if not xml_path:
        raise SystemExit(
            f"{args.checkpoint}: no xml_path in saved args and no --xml-path override"
        )
    xml_path = (
        str((ROOT / xml_path).resolve()) if not os.path.isabs(xml_path) else xml_path
    )
    jlw_scale = (
        args.joint_limit_weight_scale
        if args.joint_limit_weight_scale is not None
        else float(train_args.get("joint_limit_weight_scale", 1.0))
    )

    probe = BipedalEnv(render_mode=None, xml_path=xml_path)
    probe_dt = float(probe.dt)
    obs_shape = probe.observation_space.shape
    act_shape = probe.action_space.shape
    assert obs_shape is not None and act_shape is not None
    n_obs = int(np.prod(obs_shape))
    n_act = int(np.prod(act_shape))
    probe.close()

    actor, obs_normalizer, meta = eval_rl.load_policy(
        args.checkpoint, n_obs, n_act, device
    )
    step = meta.get("_global_step")
    print(
        f"Rendering {args.checkpoint.name} (global_step={step}) "
        f"on {xml_path} with {args.num_seeds} seeds on {device}"
    )

    episodes = [
        render_episode(
            actor, obs_normalizer, xml_path, jlw_scale, args.base_seed + i, args, device
        )
        for i in range(args.num_seeds)
    ]
    best = max(episodes, key=lambda e: (len(e["frames"]), e["return"]))

    print(f"\n{'seed':>7} {'length':>7} {'frames':>7} {'return':>10}  ended")
    for e in episodes:
        print(
            f"{e['seed']:>7} {e['length']:>7} {len(e['frames']):>7} "
            f"{e['return']:>10.2f}  {e['ended']}"
        )
    print(
        f"\nKeeping seed {best['seed']}: {best['length']} steps, "
        f"{len(best['frames'])} frames, return {best['return']:.2f} ({best['ended']})"
    )
    if best["ended"] == "terminated" and best["length"] < 100:
        print(
            f"WARNING: best policy falls within {best['length']} steps — this is an "
            f"early-training checkpoint (step {step}); re-render after more training."
        )

    out = args.output
    if out is None:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out = str(ROOT / "evals" / f"render_{args.checkpoint.stem}_{ts}.mp4")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    h, w = best["frames"][0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",
        out,
    ]
    proc = subprocess.run(
        cmd, input=np.stack(best["frames"]).tobytes(), capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg encode failed: {proc.stderr.decode()[:400]}")
    print(f"Wrote video: {out}")

    if args.write_realtime:
        # Convert the slow-motion encode to 1x real time: each frame covers
        # stride*dt seconds of sim, so PTS must scale by stride*dt*fps and the
        # output rate becomes 1/(stride*dt) -> duration == episode sim time.
        stride = max(1, probe.MAX_EPISODE_STEPS // args.max_frames)
        pts_mult = stride * probe_dt * args.fps
        rt_fps = max(1, round(1.0 / (stride * probe_dt)))
        rt_out = str(Path(out).with_name(Path(out).stem + "_realtime.mp4"))
        if abs(pts_mult - 1.0) < 1e-9:
            print(
                f"Realtime video skipped: fps={args.fps} stride={stride} "
                f"is already 1x sim speed"
            )
        else:
            rt = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    out,
                    "-filter:v",
                    f"setpts=PTS*{pts_mult}",
                    "-an",
                    "-r",
                    str(rt_fps),
                    rt_out,
                ],
                capture_output=True,
                check=False,
            )
            if rt.returncode != 0:
                raise SystemExit(
                    f"ffmpeg realtime encode failed: {rt.stderr.decode()[:400]}"
                )
            print(f"Wrote realtime video: {rt_out} ({rt_fps} fps, 1x sim speed)")


if __name__ == "__main__":
    main()
