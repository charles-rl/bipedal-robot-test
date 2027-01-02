"""Train FastTD3 + SimbaV2 on `BipedalEnv` (standing MVP).

Run with:
    uv run python scripts/train_rl.py

Defaults:
- GPU 0 (override with --device_rank / CUDA_VISIBLE_DEVICES)
- 128 CPU MuJoCo envs stepped sequentially, transitions moved to GPU
- FastTD3 + SimbaV2 hyperparameters from the FastTD3 README for humanoid tasks
- Logs metrics + small rollout videos to wandb (WANDB_API_KEY from env or .env)
- Checkpoints are local only: models/<run>_latest.pt and models/<run>_best.pt
  (best = highest eval_avg_return; never uploaded to wandb)
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MUJOCO_GL"] = "egl"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.optim as optim  # noqa: E402
import tqdm  # noqa: E402
import tyro  # noqa: E402
from fast_td3.fast_td3_simbav2 import Actor, Critic  # noqa: E402
from fast_td3.fast_td3_utils import (  # noqa: E402
    EmpiricalNormalization,
    RewardNormalizer,
    SimpleReplayBuffer,
    mark_step,
    save_params,
)
from tensordict import TensorDict, from_module  # noqa: E402
from torch.amp import GradScaler, autocast  # noqa: E402

from src.env.fasttd3_venv import FastTD3BipedalVecEnv  # noqa: E402

torch.set_float32_matmul_precision("high")


def _load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE lines from .env into os.environ (does not override existing vars)."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


@dataclass
class Args:
    # ---- experiment ----
    env_name: str = "BipedalStand-v0"
    """environment id (must start with 'Bipedal')"""
    exp_name: str = "FastTD3SimbaV2"
    """experiment name"""
    seed: int = 1
    """random seed"""
    torch_deterministic: bool = True
    """whether cudnn should be deterministic"""
    cuda: bool = True
    """enable CUDA"""
    device_rank: int = 0
    """CUDA device index to use (default: GPU 0)"""
    project: str = "FastTD3-Bipedal"
    """wandb project name"""
    wandb_entity: str | None = None
    """wandb entity (username or team); None uses the API key's default entity"""
    use_wandb: bool = True
    """log metrics/media to wandb (API key read from WANDB_API_KEY or .env)"""
    checkpoint_path: str | None = None
    """path to a checkpoint to resume from"""
    models_dir: str = "models"
    """local directory for best/latest checkpoints (never uploaded to wandb)"""
    xml_path: str = str(ROOT / "bipedal-robot" / "scene.xml")
    """path to the MuJoCo scene XML"""
    joint_limit_weight_scale: float = 1.0
    """multiplier on the joint soft-limit penalty weight (1.0 = historical 10.0*dt default)"""
    cmd_vx_range: float = 0.0
    """half-range of sampled forward velocity commands in m/s (0 disables command sampling)"""
    cmd_vy_range: float = 0.0
    """half-range of sampled lateral velocity commands in m/s"""
    cmd_wz_range: float = 0.0
    """half-range of sampled yaw-rate commands in rad/s"""
    cmd_warmup_steps: int = 0
    """ramp command ranges linearly from 0 to full over this many vector steps (training envs only)"""

    # ---- vectorized env ----
    num_envs: int = 128
    """number of parallel MuJoCo environments (CPU)"""
    num_eval_envs: int = 16
    """number of evaluation environments"""
    eval_interval: int = 5000
    """evaluate every N steps (0 disables)"""
    render_interval: int = 5000
    """render and upload a short evaluation rollout video every N steps (0 disables)"""
    render_fps: int = 30
    """fps of the uploaded rollout video"""
    render_max_frames: int = 150
    """maximum frames per uploaded video (keeps wandb media small)"""
    render_width: int = 320
    """video frame width"""
    render_height: int = 240
    """video frame height"""
    save_interval: int = 5000
    """refresh the local latest checkpoint every N steps (0 disables)"""
    max_vram_fraction: float = 0.5
    """cap process VRAM usage to this fraction of total GPU memory"""
    empty_cache_interval: int = 0
    """torch.cuda.empty_cache() every N steps (0 disables)"""

    # ---- training ----
    total_timesteps: int = 150000
    """total vectorized environment steps"""
    learning_starts: int = 10
    """step at which learning starts"""
    num_updates: int = 2
    """gradient updates per environment step"""
    policy_frequency: int = 2
    """actor update delay"""
    batch_size: int = 8192
    """replay batch size (total transitions per update)"""
    buffer_size: int = 1024 * 50
    """replay buffer size (per env, in steps)"""
    num_steps: int = 1
    """multi-step return length"""
    gamma: float = 0.99
    """discount factor"""
    tau: float = 0.1
    """target network smoothing coefficient"""
    policy_noise: float = 0.001
    """target policy smoothing noise scale"""
    noise_clip: float = 0.5
    """target policy smoothing noise clip"""
    std_min: float = 0.001
    """minimum exploration noise scale (FastTD3 + SimbaV2)"""
    std_max: float = 0.4
    """maximum exploration noise scale (FastTD3 + SimbaV2)"""
    critic_learning_rate: float = 3e-4
    """initial critic learning rate"""
    actor_learning_rate: float = 3e-4
    """initial actor learning rate"""
    critic_learning_rate_end: float = 3e-5
    """final critic learning rate (cosine)"""
    actor_learning_rate_end: float = 3e-5
    """final actor learning rate (cosine)"""
    weight_decay: float = 0.0
    """AdamW weight decay"""
    use_cdq: bool = True
    """clipped double Q-learning"""
    disable_bootstrap: bool = False
    """disable bootstrapping on termination"""
    obs_normalization: bool = True
    """empirical observation normalization"""
    reward_normalization: bool = False
    """reward normalization"""
    use_grad_norm_clipping: bool = False
    """clip gradient norm"""
    max_grad_norm: float = 0.0
    """maximum gradient norm"""
    amp: bool = True
    """automatic mixed precision"""
    amp_dtype: str = "bf16"
    """amp dtype: bf16 or fp16"""
    compile: bool = True
    """use torch.compile"""
    compile_mode: str = "reduce-overhead"
    """torch.compile mode"""

    # ---- networks ----
    critic_hidden_dim: int = 512
    """critic hidden dimension"""
    critic_num_blocks: int = 2
    """critic SimbaV2 blocks"""
    actor_hidden_dim: int = 256
    """actor hidden dimension"""
    actor_num_blocks: int = 1
    """actor SimbaV2 blocks"""
    num_atoms: int = 101
    """critic distributional atoms"""
    v_min: float = -250.0
    """minimum support value"""
    v_max: float = 250.0
    """maximum support value"""

    # ---- bookkeeping ----
    measure_burnin: int = 3
    """burn-in steps before measuring speed"""


def get_args() -> Args:
    args = tyro.cli(Args)
    return args


def main() -> None:
    args = get_args()
    print(args)

    wandb: Any = None
    if args.use_wandb:
        import wandb as _wandb

        wandb = _wandb
        _load_env_file(ROOT / ".env")
        api_key = os.environ.get("WANDB_API_KEY")
        if not api_key:
            print(
                "WARNING: WANDB_API_KEY not set (env or .env); attempting existing wandb login"
            )
        run_name = f"{args.env_name}__{args.exp_name}__{args.seed}"
        wandb.init(
            project=args.project,
            entity=args.wandb_entity,
            name=run_name,
            config=vars(args),
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # Device selection: use only the requested GPU (default GPU 2).
    if not args.cuda:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        device_rank = args.device_rank
        if device_rank >= torch.cuda.device_count():
            if visible is not None and torch.cuda.device_count() == 1:
                print(
                    f"CUDA_VISIBLE_DEVICES={visible!r} hides GPU {device_rank}; "
                    f"using the single visible device as cuda:0"
                )
                device_rank = 0
            else:
                raise ValueError(
                    f"Requested GPU {device_rank} but only {torch.cuda.device_count()} available"
                )
        device = torch.device(f"cuda:{device_rank}")
    else:
        raise ValueError("CUDA requested but not available")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(device)}")

    # Cap VRAM usage to a fraction of total GPU memory.
    if device.type == "cuda" and args.max_vram_fraction > 0:
        torch.cuda.set_device(device)
        total_vram = torch.cuda.get_device_properties(device).total_memory
        cap_bytes = int(total_vram * args.max_vram_fraction)
        try:
            torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction, device)
            print(
                f"VRAM cap: {args.max_vram_fraction:.0%} of {total_vram / 2**30:.1f} GiB "
                f"({cap_bytes / 2**30:.1f} GiB)"
            )
        except Exception as exc:  # pragma: no cover - depends on CUDA runtime
            print(f"Warning: could not set VRAM fraction: {exc}")

    amp_enabled = args.amp and device.type == "cuda"
    amp_device_type = "cuda" if device.type == "cuda" else "cpu"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)

    # ---- environments ----
    if args.env_name.startswith("Bipedal"):
        cmd_range = (
            (args.cmd_vx_range, args.cmd_vy_range, args.cmd_wz_range)
            if max(args.cmd_vx_range, args.cmd_vy_range, args.cmd_wz_range) > 0.0
            else None
        )
        envs = FastTD3BipedalVecEnv(
            env_name=args.env_name,
            num_envs=args.num_envs,
            device=device,
            seed=args.seed,
            xml_path=args.xml_path,
            joint_limit_weight_scale=args.joint_limit_weight_scale,
            cmd_range=cmd_range,
            cmd_warmup_steps=args.cmd_warmup_steps,
        )
        eval_envs = (
            FastTD3BipedalVecEnv(
                env_name=args.env_name,
                num_envs=args.num_eval_envs,
                device=device,
                seed=args.seed + 10000,
                xml_path=args.xml_path,
                joint_limit_weight_scale=args.joint_limit_weight_scale,
                # Eval measures steady-state tracking: full command range, no warmup.
                cmd_range=cmd_range,
                cmd_warmup_steps=0,
            )
            if args.eval_interval > 0
            else None
        )
    else:
        raise ValueError(
            f"Unsupported env_name {args.env_name!r}; use an id starting with 'Bipedal'"
        )

    n_act = envs.num_actions
    n_obs = envs.num_obs
    n_critic_obs = n_obs  # symmetric observations
    action_low, action_high = -1.0, 1.0

    if args.obs_normalization:
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
    else:
        obs_normalizer = torch.nn.Identity()
    critic_obs_normalizer = torch.nn.Identity()

    if args.reward_normalization:
        reward_normalizer = RewardNormalizer(
            gamma=args.gamma, device=device, g_max=min(abs(args.v_min), abs(args.v_max))
        )
    else:
        reward_normalizer = torch.nn.Identity()

    # ---- SimbaV2 actor / critic (matches FastTD3 fasttd3_simbav2 config) ----
    actor_kwargs: dict[str, Any] = {
        "n_obs": n_obs,
        "n_act": n_act,
        "num_envs": args.num_envs,
        "device": device,
        "hidden_dim": args.actor_hidden_dim,
        "std_min": args.std_min,
        "std_max": args.std_max,
        "scaler_init": math.sqrt(2.0 / args.actor_hidden_dim),
        "scaler_scale": math.sqrt(2.0 / args.actor_hidden_dim),
        "alpha_init": 1.0 / (args.actor_num_blocks + 1),
        "alpha_scale": 1.0 / math.sqrt(args.actor_hidden_dim),
        "expansion": 4,
        "c_shift": 3.0,
        "num_blocks": args.actor_num_blocks,
    }
    critic_kwargs: dict[str, Any] = {
        "n_obs": n_critic_obs,
        "n_act": n_act,
        "num_atoms": args.num_atoms,
        "v_min": args.v_min,
        "v_max": args.v_max,
        "hidden_dim": args.critic_hidden_dim,
        "device": device,
        "scaler_init": math.sqrt(2.0 / args.critic_hidden_dim),
        "scaler_scale": math.sqrt(2.0 / args.critic_hidden_dim),
        "alpha_init": 1.0 / (args.critic_num_blocks + 1),
        "alpha_scale": 1.0 / math.sqrt(args.critic_hidden_dim),
        "num_blocks": args.critic_num_blocks,
        "expansion": 4,
        "c_shift": 3.0,
    }
    print("Using FastTD3 + SimbaV2")

    actor = Actor(**actor_kwargs)
    actor_detach = Actor(**actor_kwargs)
    from_module(actor).data.to_module(actor_detach)
    policy = actor_detach.explore

    qnet = Critic(**critic_kwargs)
    qnet_target = Critic(**critic_kwargs)
    qnet_target.load_state_dict(qnet.state_dict())

    q_optimizer = optim.AdamW(
        list(qnet.parameters()),
        lr=torch.tensor(args.critic_learning_rate, device=device),
        weight_decay=args.weight_decay,
    )
    actor_optimizer = optim.AdamW(
        list(actor.parameters()),
        lr=torch.tensor(args.actor_learning_rate, device=device),
        weight_decay=args.weight_decay,
    )
    q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        q_optimizer,
        T_max=args.total_timesteps,
        # pi-lens-ignore: Pyright:reportArgumentType
        eta_min=torch.tensor(args.critic_learning_rate_end, device=device),
    )
    actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        actor_optimizer,
        T_max=args.total_timesteps,
        # pi-lens-ignore: Pyright:reportArgumentType
        eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
    )

    rb = SimpleReplayBuffer(
        n_env=args.num_envs,
        buffer_size=args.buffer_size,
        n_obs=n_obs,
        n_act=n_act,
        n_critic_obs=n_critic_obs,
        asymmetric_obs=False,
        playground_mode=False,
        n_steps=args.num_steps,
        gamma=args.gamma,
        device=device,
    )

    policy_noise = args.policy_noise
    noise_clip = args.noise_clip

    def evaluate() -> tuple[float, float]:
        assert eval_envs is not None
        episode_returns = torch.zeros(eval_envs.num_envs, device=device)
        episode_lengths = torch.zeros(eval_envs.num_envs, device=device)
        done_masks = torch.zeros(eval_envs.num_envs, dtype=torch.bool, device=device)
        obs = eval_envs.reset()
        for _ in range(eval_envs.max_episode_steps):
            with torch.no_grad(), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                obs = obs_normalizer.forward(obs, update=False)
                actions = actor(obs)
            next_obs, rewards, dones, _ = eval_envs.step(actions.float())
            episode_returns = torch.where(
                ~done_masks, episode_returns + rewards, episode_returns
            )
            episode_lengths = torch.where(
                ~done_masks, episode_lengths + 1, episode_lengths
            )
            done_masks = torch.logical_or(done_masks, dones)
            if done_masks.all():
                break
            obs = next_obs
        return episode_returns.mean().item(), episode_lengths.mean().item()

    def render_eval_video(step: int):
        """Roll out the deterministic policy in one rendered env and return an mp4 path."""
        from src.env.bipedal_env import BipedalEnv

        render_env = BipedalEnv(render_mode="rgb_array", xml_path=args.xml_path)
        render_env.render_width = args.render_width
        render_env.render_height = args.render_height
        try:
            obs, _ = render_env.reset(seed=args.seed + 12345)
            stride = max(1, render_env.MAX_EPISODE_STEPS // args.render_max_frames)
            frames = []
            for t in range(render_env.MAX_EPISODE_STEPS):
                with torch.no_grad():
                    obs_t = torch.as_tensor(
                        obs[None, :], dtype=torch.float32, device=device
                    )
                    norm = obs_normalizer.forward(obs_t, update=False)
                    action = actor(norm)[0].cpu().numpy().astype(np.float64)
                if t % stride == 0:
                    frames.append(render_env.render())
                obs, _, terminated, truncated, _ = render_env.step(action)
                if terminated or truncated:
                    break
        finally:
            render_env.close()

        if not frames:
            return None
        # Encode to a small mp4 with ffmpeg (avoids heavy moviepy/imageio dependency).
        path = Path(tempfile.gettempdir()) / f"bipedal_eval_step{step}.mp4"
        h, w = frames[0].shape[:2]
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(args.render_fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "30",
            str(path),
        ]
        proc = subprocess.run(cmd, input=np.stack(frames).tobytes(), capture_output=True)
        if proc.returncode != 0 or not path.is_file():
            print(f"WARNING: ffmpeg video encode failed: {proc.stderr.decode()[:200]}")
            return None
        return str(path)

    def update_main(data: TensorDict, logs_dict: TensorDict) -> TensorDict:
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()

            clipped_noise = torch.randn_like(actions)
            clipped_noise = clipped_noise.mul(policy_noise).clamp(
                -noise_clip, noise_clip
            )

            next_state_actions = (actor(next_observations) + clipped_noise).clamp(
                action_low, action_high
            )
            discount = args.gamma ** data["next"]["effective_n_steps"]

            with torch.no_grad():
                qf1_next_target_projected, qf2_next_target_projected = (
                    qnet_target.projection(
                        next_observations,
                        next_state_actions,
                        rewards,
                        bootstrap,
                        discount,
                    )
                )
                qf1_next_target_value = qnet_target.get_value(qf1_next_target_projected)
                qf2_next_target_value = qnet_target.get_value(qf2_next_target_projected)
                if args.use_cdq:
                    qf_next_target_dist = torch.where(
                        qf1_next_target_value.unsqueeze(1)
                        < qf2_next_target_value.unsqueeze(1),
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )
                    qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
                else:
                    qf1_next_target_dist, qf2_next_target_dist = (
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )

            qf1, qf2 = qnet(observations, actions)
            qf1_loss = -torch.sum(
                qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1
            ).mean()
            qf2_loss = -torch.sum(
                qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1
            ).mean()
            qf_loss = qf1_loss + qf2_loss

        q_optimizer.zero_grad(set_to_none=True)
        scaler.scale(qf_loss).backward()
        scaler.unscale_(q_optimizer)
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                qnet.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=device)
        scaler.step(q_optimizer)
        scaler.update()

        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = qf1_next_target_value.max().detach()
        logs_dict["qf_min"] = qf1_next_target_value.min().detach()
        return logs_dict

    def update_pol(data: TensorDict, logs_dict: TensorDict) -> TensorDict:
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            qf1, qf2 = qnet(data["observations"], actor(data["observations"]))
            qf1_value = qnet.get_value(F.softmax(qf1, dim=1))
            qf2_value = qnet.get_value(F.softmax(qf2, dim=1))
            if args.use_cdq:
                qf_value = torch.minimum(qf1_value, qf2_value)
            else:
                qf_value = (qf1_value + qf2_value) / 2.0
            actor_loss = -qf_value.mean()

        actor_optimizer.zero_grad(set_to_none=True)
        scaler.scale(actor_loss).backward()
        scaler.unscale_(actor_optimizer)
        if args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.tensor(0.0, device=device)
        scaler.step(actor_optimizer)
        scaler.update()

        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        return logs_dict

    @torch.no_grad()
    def soft_update(src, tgt, tau: float) -> None:
        src_ps = [p.data for p in src.parameters()]
        tgt_ps = [p.data for p in tgt.parameters()]
        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

    if args.compile:
        compile_mode = args.compile_mode
        update_main = torch.compile(update_main, mode=compile_mode)  # type: ignore[assignment]
        update_pol = torch.compile(update_pol, mode=compile_mode)  # type: ignore[assignment]
        policy = torch.compile(policy, mode=None)  # type: ignore[assignment]
        normalize_obs = torch.compile(obs_normalizer.forward, mode=None)
        if args.reward_normalization:
            update_stats = torch.compile(reward_normalizer.update_stats, mode=None)
        normalize_reward = torch.compile(reward_normalizer.forward, mode=None)
    else:
        normalize_obs = obs_normalizer.forward
        if args.reward_normalization:
            update_stats = reward_normalizer.update_stats
        normalize_reward = reward_normalizer.forward

    obs = envs.reset()
    if args.checkpoint_path:
        torch_checkpoint = torch.load(
            args.checkpoint_path, map_location=device, weights_only=False
        )
        actor.load_state_dict(torch_checkpoint["actor_state_dict"])
        obs_normalizer.load_state_dict(torch_checkpoint["obs_normalizer_state"])
        critic_obs_normalizer.load_state_dict(
            torch_checkpoint["critic_obs_normalizer_state"]
        )
        qnet.load_state_dict(torch_checkpoint["qnet_state_dict"])
        qnet_target.load_state_dict(torch_checkpoint["qnet_target_state_dict"])
        global_step = torch_checkpoint["global_step"]
    else:
        global_step = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Local checkpoints only (never uploaded to wandb): keep the latest and the best.
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    run_base = f"{args.env_name}__{args.exp_name}__{args.seed}"
    latest_path = models_dir / f"{run_base}_latest.pt"
    best_path = models_dir / f"{run_base}_best.pt"
    video_dir = Path(tempfile.gettempdir()) / "bipedal_eval_videos" / run_base
    video_dir.mkdir(parents=True, exist_ok=True)
    best_eval_return = float("-inf")
    previous_video_path: str | None = None

    def save_checkpoint(step: int, path: Path) -> None:
        save_params(
            step,
            actor,
            qnet,
            qnet_target,
            obs_normalizer,
            critic_obs_normalizer,
            args,
            str(path),
        )

    dones = None
    pbar = tqdm.tqdm(total=args.total_timesteps, initial=global_step)
    start_time = None
    measure_burnin = global_step
    speed = 0.0
    desc = ""
    # Episode stats accumulated since the last 100-step log window.
    window_episode_returns: list[float] = []
    window_episode_lengths: list[int] = []

    try:
        while global_step < args.total_timesteps:
            mark_step()
            logs_dict = TensorDict()
            if (
                start_time is None
                and global_step >= args.measure_burnin + args.learning_starts
            ):
                start_time = time.time()
                measure_burnin = global_step

            with torch.no_grad(), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                norm_obs = normalize_obs(obs)
                # pi-lens-ignore: Pyright:reportArgumentType
                actions = policy(obs=norm_obs, dones=dones)

            next_obs, rewards, dones, infos = envs.step(actions.float())
            truncations = infos["time_outs"]
            if envs.completed_episode_returns:
                window_episode_returns.extend(envs.completed_episode_returns)
                window_episode_lengths.extend(envs.completed_episode_lengths)

            if args.reward_normalization:
                # pi-lens-ignore: Pyright:reportCallIssue, Pyright:reportPossiblyUnboundVariable
                update_stats(rewards, dones.float())

            true_next_obs = torch.where(
                dones[:, None] > 0, infos["observations"]["raw"]["obs"], next_obs
            )

            transition = TensorDict(
                {
                    "observations": obs,
                    "actions": torch.as_tensor(
                        actions, device=device, dtype=torch.float
                    ),
                    "next": {
                        "observations": true_next_obs,
                        "rewards": torch.as_tensor(
                            rewards, device=device, dtype=torch.float
                        ),
                        "truncations": truncations.long(),
                        "dones": dones.long(),
                    },
                },
                batch_size=(envs.num_envs,),
                device=device,
            )
            rb.extend(transition)
            obs = next_obs

            if global_step > args.learning_starts:
                for i in range(args.num_updates):
                    data = rb.sample(max(1, args.batch_size // args.num_envs))
                    data["observations"] = normalize_obs(data["observations"])
                    data["next"]["observations"] = normalize_obs(
                        data["next"]["observations"]
                    )
                    raw_rewards = data["next"]["rewards"]
                    if args.reward_normalization:
                        data["next"]["rewards"] = normalize_reward(raw_rewards)

                    logs_dict = update_main(data, logs_dict)
                    if args.num_updates > 1:
                        if i % args.policy_frequency == 1:
                            logs_dict = update_pol(data, logs_dict)
                    else:
                        if global_step % args.policy_frequency == 0:
                            logs_dict = update_pol(data, logs_dict)

                    soft_update(qnet, qnet_target, args.tau)

                if global_step % 100 == 0 and start_time is not None:
                    speed = (global_step - measure_burnin) / (
                        time.time() - start_time
                    )
                    pbar.set_description(f"{speed: 4.4f} sps, {desc}")
                    with torch.no_grad():
                        logs = {
                            "actor_loss": logs_dict["actor_loss"].mean(),
                            "qf_loss": logs_dict["qf_loss"].mean(),
                            "qf_max": logs_dict["qf_max"].mean(),
                            "qf_min": logs_dict["qf_min"].mean(),
                            "actor_grad_norm": logs_dict["actor_grad_norm"].mean(),
                            "critic_grad_norm": logs_dict["critic_grad_norm"].mean(),
                            "env_rewards": rewards.mean(),
                            # pi-lens-ignore: Pyright:reportPossiblyUnboundVariable
                            "buffer_rewards": raw_rewards.mean(),
                        }
                        if window_episode_returns:
                            logs["episode_return"] = float(
                                np.mean(window_episode_returns)
                            )
                            logs["episode_length"] = float(
                                np.mean(window_episode_lengths)
                            )
                            logs["episodes"] = len(window_episode_returns)
                        if (
                            eval_envs is not None
                            and args.eval_interval > 0
                            and global_step % args.eval_interval == 0
                        ):
                            print(f"Evaluating at global step {global_step}")
                            eval_avg_return, eval_avg_length = evaluate()
                            logs["eval_avg_return"] = eval_avg_return
                            logs["eval_avg_length"] = eval_avg_length
                            if eval_avg_return > best_eval_return:
                                best_eval_return = eval_avg_return
                                print(
                                    f"New best eval return {best_eval_return:.4f} "
                                    f"at step {global_step}; saving {best_path}"
                                )
                                save_checkpoint(global_step, best_path)
                    if args.use_wandb and (
                        args.render_interval > 0
                        and global_step % args.render_interval == 0
                    ):
                        print(f"Rendering evaluation video at step {global_step}")
                        video_path = render_eval_video(global_step)
                        if video_path is not None:
                            # Upload only the small video; checkpoints stay local.
                            logs["eval_video"] = wandb.Video(
                                video_path, fps=args.render_fps, format="mp4"
                            )
                            if previous_video_path and os.path.exists(
                                previous_video_path
                            ):
                                os.remove(previous_video_path)
                            previous_video_path = video_path
                    if args.use_wandb:
                        wandb.log(
                            {
                                "speed": speed,
                                "frame": global_step * args.num_envs,
                                "critic_lr": q_scheduler.get_last_lr()[0],
                                "actor_lr": actor_scheduler.get_last_lr()[0],
                                **logs,
                            },
                            step=global_step,
                        )
                        window_episode_returns.clear()
                        window_episode_lengths.clear()
                    elif global_step % 500 == 0:
                        log_str = ", ".join(
                            f"{k}={v.item():.4f}" if torch.is_tensor(v) else f"{k}={v:.4f}"
                            if isinstance(v, float)
                            else f"{k}={v}"
                            for k, v in logs.items()
                        )
                        print(
                            f"step={global_step} speed={speed:.2f}sps {log_str}",
                            flush=True,
                        )
                    if device.type == "cuda" and global_step % 500 == 0:
                        peak = torch.cuda.max_memory_allocated(device) / 2**30
                        reserved = torch.cuda.memory_reserved(device) / 2**30
                        desc = f"peakVRAM {peak:.2f}GiB reserved {reserved:.2f}GiB"

                if (
                    args.save_interval > 0
                    and global_step > 0
                    and global_step % args.save_interval == 0
                ):
                    print(f"Saving latest checkpoint at global step {global_step} -> {latest_path}")
                    save_checkpoint(global_step, latest_path)

                if (
                    device.type == "cuda"
                    and args.empty_cache_interval > 0
                    and global_step % args.empty_cache_interval == 0
                ):
                    torch.cuda.empty_cache()

            global_step += 1
            actor_scheduler.step()
            q_scheduler.step()
            pbar.update(1)
    finally:
        pbar.close()
        save_checkpoint(global_step, latest_path)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 2**30
            reserved = torch.cuda.memory_reserved(device) / 2**30
            print(
                f"Done. global_step={global_step} speed={speed:.2f} steps/s "
                f"peak_allocated={peak:.2f}GiB reserved={reserved:.2f}GiB "
                f"best_eval_return={best_eval_return:.4f}"
            )
        envs.close()
        if eval_envs is not None:
            eval_envs.close()
        if args.use_wandb and wandb is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
