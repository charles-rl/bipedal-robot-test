"""Compare gait/contact statistics and per-term rewards across checkpoints.

Rolls out one or more checkpoints on their saved training scene and measures:
  * episode length / termination / return
  * foot-contact state fractions (both / one / no feet down)
  * per-foot air-time and contact-time run statistics (behavioral, measured
    independently of the env's internal reward trackers)
  * actuator torque magnitude, base height, vertical velocity
  * per-term reward sums (under the CURRENT env reward code — for checkpoints
    trained with an older reward this is "what the current reward gives this
    behavior", which is itself diagnostic)

Usage:
    uv run python scripts/eval_gait.py
    uv run python scripts/eval_gait.py --num-seeds 8 \
        --checkpoints models/A.pt models/B.pt
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "2")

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

DEFAULT_CHECKPOINTS = [
    ROOT / "models/BipedalStand-v0__robot-v2__1_latest.pt",
    ROOT / "models/BipedalStand-v0__robot-v3__1_latest.pt",
    ROOT / "models/BipedalStand-v0__reward-v2__1_latest.pt",
]

TERM_NAMES = [
    "tracking_lin_vel",
    "tracking_ang_vel",
    "lin_vel_z",
    "ang_vel_xy",
    "joint_motion",
    "torques",
    "action_rate",
    "collision",
    "feet_air_time",
    "single_foot_contact",
    "joint_limit",
]


@dataclass
class Args:
    checkpoints: list[Path] = field(default_factory=lambda: list(DEFAULT_CHECKPOINTS))
    """checkpoints to evaluate (each on its saved training scene)"""
    num_seeds: int = 8
    """independent rollout seeds per checkpoint"""
    base_seed: int = 12346
    """first rollout seed"""
    max_steps: int = 4000
    """episode cap (env.MAX_EPISODE_STEPS); 0 = use env default"""
    output: str | None = None
    """default: evals/gait_<UTC timestamp>.json"""
    cuda: bool = False
    """run policies on CUDA (default CPU: avoids contending with training)"""
    device_rank: int = 0
    """CUDA device index when --cuda"""


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def rollout_seed(
    env: BipedalEnv,
    actor: Any,
    obs_normalizer: Any,
    device: torch.device,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    """One rollout; returns behavioral + reward-term statistics for the episode."""
    obs, _ = env.reset(seed=seed)
    dt = env.dt
    z_adr = env.freejoint_qpos_adr + 2

    air_t = [0.0, 0.0]  # per-foot timers, seconds
    con_t = [0.0, 0.0]
    air_runs: list[tuple[int, float]] = []  # (foot, duration) closed on touchdown
    con_runs: list[tuple[int, float]] = []  # (foot, duration) closed on liftoff
    n_both = n_one = n_none = 0
    term_sums: dict[str, float] = defaultdict(float)
    tau2_sum = 0.0
    z_sum = 0.0
    z_min = float("inf")
    vz2_sum = 0.0
    ret = 0.0
    length = 0
    ended = "max_steps"

    for t in range(max_steps):
        action = eval_rl.policy_actions(
            obs[None, :], actor, obs_normalizer, device, amp_enabled=False
        )[0]
        obs, r, terminated, truncated, info = env.step(action)
        ret += float(r)
        length = t + 1

        fc = info["privileged_obs"]["foot_contacts"].astype(bool)
        n_contact = int(fc.sum())
        if n_contact == 2:
            n_both += 1
        elif n_contact == 1:
            n_one += 1
        else:
            n_none += 1
        for f in (0, 1):
            if fc[f]:
                if air_t[f] > 0.0:
                    air_runs.append((f, air_t[f]))
                    air_t[f] = 0.0
                con_t[f] += dt
            else:
                if con_t[f] > 0.0:
                    con_runs.append((f, con_t[f]))
                    con_t[f] = 0.0
                air_t[f] += dt

        for k, v in info["reward_terms"].items():
            term_sums[k] += float(v)
        tau = info["privileged_obs"]["tau_actuator"]
        tau2_sum += float(np.sum(np.square(tau)))
        z = float(env.data.qpos[z_adr])
        z_sum += z
        z_min = min(z_min, z)
        vz2_sum += float(info["privileged_obs"]["base_lin_vel"][2] ** 2)

        if terminated or truncated:
            ended = "terminated" if terminated else "truncated"
            break

    # close runs still open at episode end (e.g. a leg lifted and never put
    # back down — censored by termination, but it happened)
    for f in (0, 1):
        if air_t[f] > 0.0:
            air_runs.append((f, air_t[f]))
        if con_t[f] > 0.0:
            con_runs.append((f, con_t[f]))

    air_durs = [d for _, d in air_runs]
    con_durs = [d for _, d in con_runs]
    return {
        "seed": seed,
        "length": length,
        "ended": ended,
        "return": ret,
        "term_sums": dict(term_sums),
        "frac_both": n_both / max(length, 1),
        "frac_one": n_one / max(length, 1),
        "frac_none": n_none / max(length, 1),
        "air_runs": len(air_runs),
        "air_per_100_steps": 100.0 * len(air_runs) / max(length, 1),
        "air_mean": float(np.mean(air_durs)) if air_durs else float("nan"),
        "air_p50": pct(air_durs, 50),
        "air_p90": pct(air_durs, 90),
        "air_max": max(air_durs) if air_durs else float("nan"),
        "air_frac_gt_target": (
            float(np.mean([d > 0.2 for d in air_durs])) if air_durs else float("nan")
        ),
        "con_runs": len(con_runs),
        "con_mean": float(np.mean(con_durs)) if con_durs else float("nan"),
        "con_p50": pct(con_durs, 50),
        "con_max": max(con_durs) if con_durs else float("nan"),
        "tau2_per_step": tau2_sum / max(length, 1),
        "z_mean": z_sum / max(length, 1),
        "z_min": z_min,
        "vz2_mean": vz2_sum / max(length, 1),
    }


def evaluate_checkpoint(
    ckpt_path: Path, args: Args, device: torch.device
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_args: dict[str, Any] = dict(ckpt.get("args") or {})
    xml_path = train_args.get("xml_path")
    if not xml_path:
        raise SystemExit(f"{ckpt_path}: no xml_path in saved args")
    xml_path = str((ROOT / xml_path).resolve()) if not os.path.isabs(xml_path) else xml_path
    jlw_scale = float(train_args.get("joint_limit_weight_scale", 1.0))
    step = int(ckpt.get("global_step", -1))

    probe = BipedalEnv(render_mode=None, xml_path=xml_path)
    obs_shape = probe.observation_space.shape
    act_shape = probe.action_space.shape
    assert obs_shape is not None and act_shape is not None
    n_obs = int(np.prod(obs_shape))
    n_act = int(np.prod(act_shape))
    probe.close()

    actor, obs_normalizer, _ = eval_rl.load_policy(ckpt_path, n_obs, n_act, device)
    max_steps = args.max_steps or BipedalEnv(render_mode=None, xml_path=xml_path).MAX_EPISODE_STEPS

    env = BipedalEnv(render_mode=None, xml_path=xml_path, joint_limit_weight_scale=jlw_scale)
    episodes = [
        rollout_seed(env, actor, obs_normalizer, device, args.base_seed + i, max_steps)
        for i in range(args.num_seeds)
    ]
    env.close()

    lengths = [e["length"] for e in episodes]
    returns = [e["return"] for e in episodes]
    agg: dict[str, Any] = {
        "checkpoint": ckpt_path.name,
        "xml_path": xml_path,
        "global_step": step,
        "joint_limit_weight_scale": jlw_scale,
        "n_seeds": len(episodes),
        "terminated_frac": float(np.mean([e["ended"] == "terminated" for e in episodes])),
        "length_mean": float(np.mean(lengths)),
        "length_sem": float(np.std(lengths) / np.sqrt(len(lengths))),
        "return_mean": float(np.mean(returns)),
        "return_sem": float(np.std(returns) / np.sqrt(len(returns))),
        "net_per_step": float(np.mean([e["return"] / max(e["length"], 1) for e in episodes])),
        "term_per_step": {
            k: float(np.mean([e["term_sums"].get(k, 0.0) / max(e["length"], 1) for e in episodes]))
            for k in TERM_NAMES
        },
        "frac_both": float(np.mean([e["frac_both"] for e in episodes])),
        "frac_one": float(np.mean([e["frac_one"] for e in episodes])),
        "frac_none": float(np.mean([e["frac_none"] for e in episodes])),
        "air_per_100_steps": float(np.mean([e["air_per_100_steps"] for e in episodes])),
        "air_events_total": int(sum(e["air_runs"] for e in episodes)),
        "air_mean": float(np.nanmean([e["air_mean"] for e in episodes])),
        "air_max": float(np.nanmax([e["air_max"] for e in episodes])),
        "air_frac_gt_target": float(np.nanmean([e["air_frac_gt_target"] for e in episodes])),
        "con_mean": float(np.nanmean([e["con_mean"] for e in episodes])),
        "con_max": float(np.nanmax([e["con_max"] for e in episodes])),
        "tau2_per_step": float(np.mean([e["tau2_per_step"] for e in episodes])),
        "z_mean": float(np.mean([e["z_mean"] for e in episodes])),
        "z_min": float(np.min([e["z_min"] for e in episodes])),
        "vz2_mean": float(np.mean([e["vz2_mean"] for e in episodes])),
        "episodes": episodes,
    }
    # pooled air/contact run stats across seeds (percentiles need the raw runs;
    # approximate p50/p90 from per-seed means is misleading, so pool durations)
    return agg


def fmt(x: float, spec: str = ".4g") -> str:
    if x != x:  # NaN
        return "  --  "
    return format(x, spec)


def main() -> None:
    args = tyro.cli(Args)
    device = torch.device("cpu")
    if args.cuda:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        device = torch.device(f"cuda:{args.device_rank}")

    results = []
    for ckpt in args.checkpoints:
        if not ckpt.is_file():
            print(f"SKIP (not found): {ckpt}")
            continue
        print(f"Evaluating {ckpt.name} on {device} ...", flush=True)
        results.append(evaluate_checkpoint(ckpt, args, device))

    # ---- comparison table ----
    names = [r["checkpoint"].replace("BipedalStand-v0__", "").replace(".pt", "") for r in results]
    w = max(22, max((len(n) for n in names), default=10) + 2)
    rows: list[tuple[str, list[str]]] = []

    def add(label: str, vals: list[str]) -> None:
        rows.append((label, vals))

    add("global_step", [fmt(r["global_step"], "d") for r in results])
    add("xml", [Path(r["xml_path"]).parent.name for r in results])
    add("jlw_scale", [fmt(r["joint_limit_weight_scale"], ".2g") for r in results])
    add("terminated_frac", [fmt(r["terminated_frac"], ".2f") for r in results])
    add("length_mean", [f"{fmt(r['length_mean'], '.0f')}±{fmt(r['length_sem'], '.0f')}" for r in results])
    add("return_mean", [f"{fmt(r['return_mean'], '.2f')}±{fmt(r['return_sem'], '.2f')}" for r in results])
    add("net_reward/step", [fmt(r["net_per_step"]) for r in results])
    for term in TERM_NAMES:
        add(f"  {term}/step", [fmt(r["term_per_step"][term]) for r in results])
    add("frac_both_feet", [fmt(r["frac_both"], ".3f") for r in results])
    add("frac_one_foot", [fmt(r["frac_one"], ".3f") for r in results])
    add("frac_no_feet", [fmt(r["frac_none"], ".3f") for r in results])
    add("air_events/100st", [fmt(r["air_per_100_steps"], ".2f") for r in results])
    add("air_events_total", [fmt(r["air_events_total"], "d") for r in results])
    add("air_mean_s", [fmt(r["air_mean"]) for r in results])
    add("air_max_s", [fmt(r["air_max"]) for r in results])
    add("air>0.2s_frac", [fmt(r["air_frac_gt_target"], ".2f") for r in results])
    add("contact_mean_s", [fmt(r["con_mean"]) for r in results])
    add("contact_max_s", [fmt(r["con_max"]) for r in results])
    add("tau^2/step", [fmt(r["tau2_per_step"]) for r in results])
    add("base_z_mean_m", [fmt(r["z_mean"]) for r in results])
    add("base_z_min_m", [fmt(r["z_min"]) for r in results])
    add("|vz|_rms m/s", [fmt(np.sqrt(r["vz2_mean"])) for r in results])

    header = f"{'metric':<22}" + "".join(f"{n:>{w}}" for n in names)
    print("\n" + header)
    print("-" * len(header))
    for label, vals in rows:
        print(f"{label:<22}" + "".join(f"{v:>{w}}" for v in vals))

    out = args.output
    if out is None:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out = str(ROOT / "evals" / f"gait_{ts}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out, "w") as f:
            json.dump(
                {"args": {"num_seeds": args.num_seeds, "base_seed": args.base_seed}, "results": results},
                f,
                indent=2,
            )
    except OSError as exc:
        raise SystemExit(f"failed to write {out}: {exc}") from exc
    print(f"\nSaved detailed results: {out}")


if __name__ == "__main__":
    main()
