"""Evaluate FastTD3 checkpoints on `BipedalEnv` under the CURRENT reward function.

Run with:
    uv run python scripts/eval_rl.py                      # default: the two best checkpoints
    uv run python scripts/eval_rl.py --num-eval-runs 5    # more episodes, tighter error bars
    uv run python scripts/eval_rl.py --xml-path bipedal-robot-2/scene.xml

Why this exists:
- `train_rl.py` picks `_best.pt` by eval_avg_return measured under the reward function
  that was active *during that run*. Comparing best-eval returns across runs with
  different reward weights is confounded. This script re-evaluates every checkpoint
  under the single, current reward function (working tree `src/env/bipedal_env.py`),
  so numbers are directly comparable across checkpoints.

Protocol (mirrors `train_rl.py`'s `evaluate()`):
- Deterministic actor forward (`actor(normalized_obs)`), bf16 autocast on CUDA.
- `num_eval_envs` episodes per run; run `r` seeds env `i` with
  `seed + 10000 + 1000*r + i` (run 0 reproduces the training-time eval seeds).
- Episodes end on termination (fall = non-foot ground contact) or truncation
  (MAX_EPISODE_STEPS = 4000). `eval_avg_return` averages ALL episodes, matching
  the wandb metric from training.
- No domain randomization, no pushes (defaults).

Robot / XML:
- By default each checkpoint is evaluated on the XML it was TRAINED on (read from
  the `args` saved inside the checkpoint). Both existing checkpoints were trained
  on `bipedal-robot/scene.xml`, so the default is a controlled comparison.
- Pass `--xml-path` to override for all checkpoints (e.g. evaluate transfer to the
  new COM-balanced robot `bipedal-robot-2/scene.xml`).

Outputs:
- Console table per checkpoint + a final comparison.
- JSON report in `--output-dir` (default `evals/eval_<UTC timestamp>.json`) with
  per-episode stats, reward-term breakdown (per-episode sums, averaged), and
  per-run details.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from fast_td3.fast_td3_simbav2 import Actor  # noqa: E402
from fast_td3.fast_td3_utils import EmpiricalNormalization  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402

torch.set_float32_matmul_precision("high")

# Fallbacks matching scripts/train_rl.py Args defaults (used if a checkpoint's
# saved args predate a field).
_DEFAULTS = {
    "actor_hidden_dim": 256,
    "actor_num_blocks": 1,
    "std_min": 0.001,
    "std_max": 0.4,
    "num_envs": 128,
}


@dataclass
class Args:
    checkpoint_paths: list[Path] = field(
        default_factory=lambda: [
            ROOT / "models/BipedalStand-v0__FastTD3SimbaV2__1_best.pt",
            ROOT / "models/BipedalStand-v0__reward-v2__1_best.pt",
        ]
    )
    """checkpoints to evaluate (default: the two completed runs' best checkpoints)"""
    xml_path: str | None = None
    """MuJoCo scene XML; default = each checkpoint's own training XML"""
    joint_limit_weight_scale: float | None = None
    """override the joint-limit penalty scale; default = the checkpoint's saved value (1.0 for old checkpoints)"""
    num_eval_envs: int = 16
    """episodes per eval run (mirrors train_rl --num-eval-envs)"""
    num_eval_runs: int = 3
    """independent eval runs (distinct seeds) averaged for stability"""
    seed: int = 1
    """base seed; eval run r uses seed + 10000 + 1000*r"""
    cuda: bool = True
    """use CUDA"""
    device_rank: int = 0
    """CUDA device index (default GPU 0)"""
    max_vram_fraction: float = 0.5
    """cap process VRAM to this fraction of total GPU memory (0 disables)"""
    amp: bool = True
    """bf16 autocast for the policy forward (mirrors training eval)"""
    torch_deterministic: bool = True
    """cudnn deterministic"""
    output_dir: str = "evals"
    """directory for the JSON report"""


def resolve_device(args: Args) -> torch.device:
    if not args.cuda:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    device_rank = args.device_rank
    if device_rank >= torch.cuda.device_count():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and torch.cuda.device_count() == 1:
            print(
                f"CUDA_VISIBLE_DEVICES={visible!r} hides GPU {device_rank}; "
                f"using the single visible device as cuda:0"
            )
            device_rank = 0
        else:
            raise ValueError(
                f"Requested GPU {device_rank} but only "
                f"{torch.cuda.device_count()} available"
            )
    return torch.device(f"cuda:{device_rank}")


def load_policy(
    ckpt_path: Path, n_obs: int, n_act: int, device: torch.device
) -> tuple[Actor, EmpiricalNormalization, dict[str, Any]]:
    """Rebuild the deterministic actor + obs normalizer from a checkpoint.

    Network hyperparameters are read from the `args` dict saved inside the
    checkpoint (via fast_td3's save_params), falling back to train_rl defaults.
    The Actor is built with the training-time `num_envs` because its
    `noise_scales` buffer (shape [num_envs, 1]) is part of the state dict;
    the deterministic forward never uses it.
    """
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta: dict[str, Any] = dict(ckpt.get("args") or {})

    hidden_dim = int(meta.get("actor_hidden_dim", _DEFAULTS["actor_hidden_dim"]))
    num_blocks = int(meta.get("actor_num_blocks", _DEFAULTS["actor_num_blocks"]))
    num_envs = int(meta.get("num_envs", _DEFAULTS["num_envs"]))

    actor = Actor(
        n_obs=n_obs,
        n_act=n_act,
        num_envs=num_envs,
        device=device,
        hidden_dim=hidden_dim,
        std_min=float(meta.get("std_min", _DEFAULTS["std_min"])),
        std_max=float(meta.get("std_max", _DEFAULTS["std_max"])),
        scaler_init=float(np.sqrt(2.0 / hidden_dim)),
        scaler_scale=float(np.sqrt(2.0 / hidden_dim)),
        alpha_init=1.0 / (num_blocks + 1),
        alpha_scale=1.0 / float(np.sqrt(hidden_dim)),
        expansion=4,
        c_shift=3.0,
        num_blocks=num_blocks,
    )
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()

    obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
    if ckpt.get("obs_normalizer_state") is not None:
        obs_normalizer.load_state_dict(ckpt["obs_normalizer_state"])
    else:
        print("WARNING: checkpoint has no obs_normalizer_state; using identity stats")

    meta["_global_step"] = ckpt.get("global_step")
    return actor, obs_normalizer, meta


@torch.no_grad()
def policy_actions(
    obs_np: np.ndarray,
    actor: Actor,
    obs_normalizer: EmpiricalNormalization,
    device: torch.device,
    amp_enabled: bool,
) -> np.ndarray:
    """Deterministic actions for a batch of raw (unnormalized) observations."""
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    with torch.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        dtype=torch.bfloat16,
        enabled=amp_enabled and device.type == "cuda",
    ):
        norm = obs_normalizer.forward(obs, update=False)
        actions = actor(norm)
    return actions.float().cpu().numpy().astype(np.float64)


def eval_one_run(
    actor: Actor,
    obs_normalizer: EmpiricalNormalization,
    xml_path: str,
    num_envs: int,
    run_seed: int,
    device: torch.device,
    amp_enabled: bool,
    joint_limit_weight_scale: float = 1.0,
) -> dict[str, Any]:
    """Roll out `num_envs` episodes; return per-episode stats + term breakdown."""
    envs = [
        BipedalEnv(
            render_mode=None, xml_path=xml_path, joint_limit_weight_scale=joint_limit_weight_scale
        )
        for _ in range(num_envs)
    ]
    max_steps = envs[0].MAX_EPISODE_STEPS
    try:
        obs_all = np.empty((num_envs,) + envs[0].observation_space.shape, dtype=np.float64)
        for i, env in enumerate(envs):
            obs_all[i], _ = env.reset(seed=run_seed + i)

        returns = np.zeros(num_envs)
        lengths = np.zeros(num_envs, dtype=np.int64)
        terminated = np.zeros(num_envs, dtype=bool)
        term_sums = [{} for _ in range(num_envs)]
        active = list(range(num_envs))

        while active:
            actions = policy_actions(
                obs_all[active], actor, obs_normalizer, device, amp_enabled
            )
            next_active = []
            for j, i in enumerate(active):
                obs, reward, term, trunc, info = envs[i].step(actions[j])
                returns[i] += float(reward)
                lengths[i] += 1
                for k, v in info.get("reward_terms", {}).items():
                    term_sums[i][k] = term_sums[i].get(k, 0.0) + float(v)
                if term or trunc or lengths[i] >= max_steps:
                    terminated[i] = bool(term)
                else:
                    obs_all[i] = obs
                    next_active.append(i)
            active = next_active

        n_falls = int(terminated.sum())
        all_terms: dict[str, list[float]] = {}
        for sums in term_sums:
            for k, v in sums.items():
                all_terms.setdefault(k, []).append(v)
        return {
            "run_seed": run_seed,
            "num_episodes": num_envs,
            "returns": returns.tolist(),
            "lengths": lengths.tolist(),
            "falls": n_falls,
            "truncations": num_envs - n_falls,
            "avg_return": float(returns.mean()),
            "avg_length": float(lengths.mean()),
            "reward_terms_per_episode": {
                k: float(np.mean(v)) for k, v in sorted(all_terms.items())
            },
        }
    finally:
        for env in envs:
            env.close()


def eval_checkpoint(
    ckpt_path: Path, args: Args, device: torch.device, xml_override: str | None
) -> dict[str, Any]:
    # Peek at the checkpoint's training XML to size the env (and default XML).
    probe = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_args: dict[str, Any] = dict(probe.get("args") or {})
    del probe
    xml_path = xml_override or train_args.get("xml_path")
    if not xml_path:
        raise ValueError(
            f"{ckpt_path}: no xml_path in saved args and no --xml-path override"
        )
    xml_path = str((ROOT / xml_path).resolve()) if not os.path.isabs(xml_path) else xml_path
    # Reward reproduction: explicit CLI override wins, else the checkpoint's saved
    # training value, else 1.0 (checkpoints that predate the knob).
    jlw_scale = args.joint_limit_weight_scale
    if jlw_scale is None:
        jlw_scale = float(train_args.get("joint_limit_weight_scale", 1.0))

    probe_env = BipedalEnv(
        render_mode=None, xml_path=xml_path, joint_limit_weight_scale=jlw_scale
    )
    n_obs = probe_env.observation_space.shape[0]
    n_act = probe_env.action_space.shape[0]
    probe_env.close()
    actor, obs_normalizer, meta = load_policy(ckpt_path, n_obs, n_act, device)

    amp_enabled = args.amp
    runs = []
    for r in range(args.num_eval_runs):
        run_seed = args.seed + 10000 + 1000 * r
        t0 = time.time()
        run = eval_one_run(
            actor,
            obs_normalizer,
            xml_path,
            args.num_eval_envs,
            run_seed,
            device,
            amp_enabled,
            jlw_scale,
        )
        runs.append(run)
        print(
            f"  run {r + 1}/{args.num_eval_runs} (seed {run_seed}): "
            f"avg_return={run['avg_return']:.3f} avg_length={run['avg_length']:.0f} "
            f"falls={run['falls']}/{args.num_eval_envs} ({time.time() - t0:.0f}s)"
        )

    all_returns = [x for run in runs for x in run["returns"]]
    all_lengths = [x for run in runs for x in run["lengths"]]
    episode_returns = all_returns
    all_falls = sum(run["falls"] for run in runs)
    total_eps = len(all_returns)

    terms_per_episode: dict[str, list[float]] = {}
    for run in runs:
        for k, v in run["reward_terms_per_episode"].items():
            terms_per_episode.setdefault(k, []).append(v)

    run_name = ckpt_path.stem.replace("_best", "").replace("_latest", "")
    return {
        "checkpoint": str(ckpt_path),
        "run_name": run_name,
        "global_step": meta.get("_global_step"),
        "xml_path": xml_path,
        "trained_on_xml": train_args.get("xml_path"),
        "joint_limit_weight_scale": jlw_scale,
        "num_episodes": total_eps,
        "episode_returns": [float(x) for x in episode_returns],
        "eval_avg_return": float(np.mean(all_returns)),
        "return_std": float(np.std(all_returns)),
        "return_median": float(np.median(all_returns)),
        "return_min": float(np.min(all_returns)),
        "return_max": float(np.max(all_returns)),
        "eval_avg_length": float(np.mean(all_lengths)),
        "falls": all_falls,
        "truncations": total_eps - all_falls,
        "fall_rate": all_falls / total_eps,
        "reward_terms_per_episode": {
            k: float(np.mean(v)) for k, v in sorted(terms_per_episode.items())
        },
        "per_run": [
            {
                "run_seed": run["run_seed"],
                "avg_return": run["avg_return"],
                "avg_length": run["avg_length"],
                "falls": run["falls"],
            }
            for run in runs
        ],
    }


def print_report(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 100)
    print("EVALUATION UNDER CURRENT REWARD FUNCTION")
    print("=" * 100)
    header = (
        f"{'checkpoint':<44}{'avg_ret':>9}{'std':>8}{'median':>9}{'min':>8}"
        f"{'max':>9}{'avg_len':>9}{'falls':>9}"
    )
    print(header)
    print("-" * 100)
    for r in results:
        print(
            f"{r['run_name']:<44}{r['eval_avg_return']:>9.2f}{r['return_std']:>8.2f}"
            f"{r['return_median']:>9.2f}{r['return_min']:>8.2f}{r['return_max']:>9.2f}"
            f"{r['eval_avg_length']:>9.0f}"
            f"{r['falls']:>5d}/{r['num_episodes']:<3d}"
        )
    print("-" * 100)
    term_keys = sorted({k for r in results for k in r["reward_terms_per_episode"]})
    if term_keys:
        print("\nReward terms (mean per-episode sum; total return = sum of terms):")
        print(f"{'term':<22}" + "".join(f"{r['run_name'][:36]:>38}" for r in results))
        for k in term_keys:
            row = "".join(
                f"{r['reward_terms_per_episode'].get(k, float('nan')):>38.3f}"
                for r in results
            )
            print(f"{k:<22}{row}")
    if len(results) >= 2:
        best = max(results, key=lambda r: r["eval_avg_return"])
        worst = min(results, key=lambda r: r["eval_avg_return"])
        gap = best["eval_avg_return"] - worst["eval_avg_return"]
        n1, n2 = best["num_episodes"], worst["num_episodes"]
        var1 = best["return_std"] ** 2
        var2 = worst["return_std"] ** 2
        se = math.sqrt(var1 / max(n1, 1) + var2 / max(n2, 1))
        print(
            f"\nWinner: {best['run_name']} (+{gap:.2f} avg return over {worst['run_name']}"
            f"{f', ~{se:.2f} stderr' if se > 0 else ''})"
        )


def main() -> None:
    args = tyro.cli(Args)
    if not args.checkpoint_paths:
        raise ValueError("No checkpoints to evaluate")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = resolve_device(args)
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.max_vram_fraction > 0:
            total_vram = torch.cuda.get_device_properties(device).total_memory
            try:
                torch.cuda.set_per_process_memory_fraction(args.max_vram_fraction, device)
                print(
                    f"VRAM cap: {args.max_vram_fraction:.0%} of "
                    f"{total_vram / 2**30:.1f} GiB"
                )
            except Exception as exc:  # pragma: no cover
                print(f"Warning: could not set VRAM fraction: {exc}")

    results = []
    for ckpt_path in args.checkpoint_paths:
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        results.append(eval_checkpoint(ckpt_path, args, device, args.xml_path))

    print_report(results)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"eval_{stamp}.json"
    report = {
        "timestamp_utc": stamp,
        "reward_function": "current working tree (src/env/bipedal_env.py)",
        "protocol": {
            "num_eval_envs": args.num_eval_envs,
            "num_eval_runs": args.num_eval_runs,
            "seed": args.seed,
            "amp_bf16": args.amp and device.type == "cuda",
            "xml_override": args.xml_path,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved JSON report: {out_path}")


if __name__ == "__main__":
    main()
