"""60 s actuator stress eval: march-in-place rollouts vs torque/velocity limits.

Eval-only helper. Modifies NO training configs, rewards, or MJCF XMLs:
- the 20 s episode cap is raised per instance (``env.MAX_EPISODE_STEPS``),
- the walking command is injected through the documented reset option
  (``options={"command": [vx, vy, wz]}``; defaults to [0, 0, 0], the only
  command v4/v4.1 ever saw since their cmd ranges default to 0).

Per control step (200 Hz, dt = 0.005 s) records:
- applied actuator torque ``data.actuator_force[act_ids]`` (N*m, after the
  forcerange clamp — what the servo actually outputs),
- actuated-joint velocity ``data.qvel[act_dof_adrs]`` (rad/s).

Per joint reports: peak |tau|, RMS tau (raw and x``--mass-scale``, default 1.3
for the ~960 g robot+electronics vs the ~738 g sim model), peak |qdot|, duty
cycle and longest continuous streak at scaled |tau| >= 2.35 N*m, with flags:

    scaled peak |tau| > 2.35 N*m   FAIL   (warn > 2.0 N*m, voltage sag)
    scaled RMS tau  > 1.5  N*m     FAIL   (thermal margin)
    peak |qdot|     > 5.4  rad/s   FAIL   (warn > 4.7 rad/s)
    streak > 0.5 s                FAIL   (margin vs 2.0 s overload trip)

Duty/streak are computed on the SCALED torque (same domain as the peak flag).
JSON results land in ``--output-dir`` (default ``evals/``).

Run:
    uv run python scripts/eval_actuator_stress.py
    uv run python scripts/eval_actuator_stress.py --duration-s 60 --seed 12346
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

import eval_rl  # noqa: E402  (load_policy / policy_actions)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402

torch.set_float32_matmul_precision("high")

# Hardware limits (user spec)
PEAK_LIMIT = 2.35  # N*m, scaled
PEAK_WARN = 2.0  # N*m, scaled (voltage sag)
RMS_LIMIT = 1.5  # N*m, scaled (thermal)
QDOT_LIMIT = 5.4  # rad/s
QDOT_WARN = 4.7  # rad/s
STREAK_LIMIT_S = 0.5  # s at scaled |tau| >= PEAK_LIMIT (vs 2.0 s overload trip)

DEFAULT_XML = "bipedal-robot-2/scene.xml"


@dataclass
class Args:
    checkpoints: list[Path] = None  # type: ignore[assignment]
    duration_s: float = 60.0
    seed: int = 12346
    cmd: list[float] = None  # type: ignore[assignment]
    mass_scale: float = 1.3
    xml_path: str | None = None
    output_dir: Path = Path("evals")


_DEFAULT_CKPTS = [
    Path("evals/ckpt_snapshots/stress_v4.pt"),
    Path("evals/ckpt_snapshots/stress_v4.1.pt"),
    Path("evals/ckpt_snapshots/stress_v5.pt"),
]
_DEFAULT_CMD = [0.0, 0.0, 0.0]


def longest_streak(mask: np.ndarray) -> int:
    """Longest run of True in a 1-D bool array."""
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def joint_flags(peak_s: float, rms_s: float, qd_p: float, streak_s: float) -> list[str]:
    f: list[str] = []
    if peak_s > PEAK_LIMIT:
        f.append(f"FAIL peak>{PEAK_LIMIT}")
    elif peak_s > PEAK_WARN:
        f.append(f"WARN peak>{PEAK_WARN}")
    if rms_s > RMS_LIMIT:
        f.append(f"FAIL rms>{RMS_LIMIT}")
    if qd_p > QDOT_LIMIT:
        f.append(f"FAIL qdot>{QDOT_LIMIT}")
    elif qd_p > QDOT_WARN:
        f.append(f"WARN qdot>{QDOT_WARN}")
    if streak_s > STREAK_LIMIT_S:
        f.append(f"FAIL streak>{STREAK_LIMIT_S}s")
    return f or ["PASS"]


def rollout(label: str, ckpt: Path, args: Args) -> dict[str, Any]:
    device = torch.device("cpu")
    actor, obs_norm, meta = eval_rl.load_policy(ckpt, n_obs=33, n_act=6, device=device)
    step = meta.get("_global_step")

    xml = args.xml_path or meta.get("xml_path") or DEFAULT_XML
    jlw = float(meta.get("joint_limit_weight_scale", 1.0))
    env = BipedalEnv(render_mode=None, xml_path=xml, joint_limit_weight_scale=jlw)
    env.MAX_EPISODE_STEPS = round(args.duration_s / env.dt)  # type: ignore[assignment]
    T = env.MAX_EPISODE_STEPS
    names = list(env.ACTUATOR_NAMES)

    cmd = list(args.cmd)
    obs, _ = env.reset(seed=args.seed, options={"command": cmd})
    adr = env.freejoint_qpos_adr
    x0, y0 = float(env.data.qpos[adr]), float(env.data.qpos[adr + 1])

    tau_log = np.empty((T, len(names)))
    qd_log = np.empty((T, len(names)))
    sanity_diff = 0.0
    t = 0
    fell = False
    while t < T:
        action = eval_rl.policy_actions(obs[None, :], actor, obs_norm, device, False)[0]
        obs, _rew, term, trunc, _info = env.step(action)
        tau_log[t] = env.data.actuator_force[env.act_ids]
        qd_log[t] = env.data.qvel[env.act_dof_adrs]
        if t == 0:  # one-off sanity: actuator_force vs generalized force (gear=1)
            sanity_diff = float(
                np.max(np.abs(env.data.actuator_force[env.act_ids]
                              - env.data.qfrc_actuator[env.act_dof_adrs]))
            )
        t += 1
        if term:
            fell = True
            break
        if trunc:
            break

    x1, y1 = float(env.data.qpos[adr]), float(env.data.qpos[adr + 1])
    tau = np.abs(tau_log[:t]) * args.mass_scale
    tau_raw = np.abs(tau_log[:t])
    qd = np.abs(qd_log[:t])
    dt = env.dt

    per_joint: dict[str, Any] = {}
    for j, name in enumerate(names):
        mask_s = tau[:, j] >= PEAK_LIMIT
        mask_r = tau_raw[:, j] >= PEAK_LIMIT
        streak_s = longest_streak(mask_s) * dt
        streak_r = longest_streak(mask_r) * dt
        peak_s = float(tau[:, j].max())
        rms_s = float(np.sqrt(np.mean(tau[:, j] ** 2)))
        qd_p = float(qd[:, j].max())
        per_joint[name] = {
            "peak_tau": float(tau_raw[:, j].max()),
            "scaled_peak_tau": peak_s,
            "rms_tau": float(np.sqrt(np.mean(tau_raw[:, j] ** 2))),
            "scaled_rms_tau": rms_s,
            "peak_qdot": qd_p,
            "duty_pct_scaled": float(mask_s.mean() * 100.0),
            "streak_s_scaled": streak_s,
            "duty_pct_raw": float(mask_r.mean() * 100.0),
            "streak_s_raw": streak_r,
            "flags": joint_flags(peak_s, rms_s, qd_p, streak_s),
        }

    worst_peak = max(names, key=lambda n: per_joint[n]["scaled_peak_tau"])
    worst_rms = max(names, key=lambda n: per_joint[n]["scaled_rms_tau"])
    worst_qd = max(names, key=lambda n: per_joint[n]["peak_qdot"])
    worst_streak = max(names, key=lambda n: per_joint[n]["streak_s_scaled"])

    print(f"\n=== {label}  (global_step {step}, {xml}, cmd={cmd}) ===")
    status = "FELL" if fell else "survived"
    print(
        f"{status} full {args.duration_s:.0f} s: recorded {t * dt:.2f} s | "
        f"drift x {x1 - x0:+.3f} m, y {y1 - y0:+.3f} m | "
        f"sanity |actuator_force - qfrc_actuator| max {sanity_diff:.2e}"
    )
    hdr = (
        f"{'joint':<17} {'peak τ':>7} {'×1.3':>7} {'RMS τ':>7} {'×1.3':>7} "
        f"{'pk|q̇|':>7} {'duty%':>7} {'streak':>8}  flags"
    )
    print(hdr)
    print("-" * len(hdr))
    for name in names:
        d = per_joint[name]
        print(
            f"{name:<17} {d['peak_tau']:>7.3f} {d['scaled_peak_tau']:>7.3f} "
            f"{d['rms_tau']:>7.3f} {d['scaled_rms_tau']:>7.3f} "
            f"{d['peak_qdot']:>7.2f} {d['duty_pct_scaled']:>6.2f}% "
            f"{d['streak_s_scaled']:>7.3f}s  {','.join(d['flags'])}"
        )
    print(
        f"worst: peak {per_joint[worst_peak]['scaled_peak_tau']:.3f} N*m ({worst_peak}) | "
        f"rms {per_joint[worst_rms]['scaled_rms_tau']:.3f} N*m ({worst_rms}) | "
        f"q̇ {per_joint[worst_qd]['peak_qdot']:.2f} rad/s ({worst_qd}) | "
        f"streak {per_joint[worst_streak]['streak_s_scaled']:.3f} s ({worst_streak})"
    )

    return {
        "checkpoint": str(ckpt),
        "global_step": step,
        "xml": xml,
        "cmd": cmd,
        "survived": not fell,
        "recorded_s": t * dt,
        "drift_m": [x1 - x0, y1 - y0],
        "sanity_force_vs_qfrc_max_abs_diff": sanity_diff,
        "per_joint": per_joint,
        "worst": {
            "peak_joint": worst_peak,
            "rms_joint": worst_rms,
            "qdot_joint": worst_qd,
            "streak_joint": worst_streak,
        },
    }


def main() -> None:
    args = tyro.cli(Args)
    if args.checkpoints is None:
        args.checkpoints = _DEFAULT_CKPTS
    if args.cmd is None:
        args.cmd = list(_DEFAULT_CMD)

    results: dict[str, Any] = {}
    for ckpt in args.checkpoints:
        label = ckpt.stem.removeprefix("stress_")
        results[label] = rollout(label, ckpt, args)

    # Side-by-side worst-case comparison
    labels = list(results)
    print("\n=== SIDE-BY-SIDE (worst-case joint per checkpoint) ===")
    rows = [
        ("survived 60 s", lambda r: "YES" if r["survived"] else f"NO ({r['recorded_s']:.1f} s)"),
        ("drift |xy| (m)", lambda r: f"{float(np.linalg.norm(r['drift_m'])):.3f}"),
        (
            "worst scaled peak τ (N*m)",
            lambda r: f"{max(d['scaled_peak_tau'] for d in r['per_joint'].values()):.3f}",
        ),
        (
            "worst scaled RMS τ (N*m)",
            lambda r: f"{max(d['scaled_rms_tau'] for d in r['per_joint'].values()):.3f}",
        ),
        (
            "worst peak |q̇| (rad/s)",
            lambda r: f"{max(d['peak_qdot'] for d in r['per_joint'].values()):.2f}",
        ),
        (
            "worst duty ≥2.35 (%, scaled)",
            lambda r: f"{max(d['duty_pct_scaled'] for d in r['per_joint'].values()):.2f}",
        ),
        (
            "worst streak ≥2.35 (s, scaled)",
            lambda r: f"{max(d['streak_s_scaled'] for d in r['per_joint'].values()):.3f}",
        ),
    ]
    width = max(22, *(len(lab) + 2 for lab in labels))
    print(f"{'metric':<30}" + "".join(f"{lab:>{width}}" for lab in labels))
    for name, fn in rows:
        print(f"{name:<30}" + "".join(f"{fn(results[lab]):>{width}}" for lab in labels))

    # Verdicts
    print("\nverdicts (limits: peak 2.35 / rms 1.5 / q̇ 5.4 / streak 0.5 s, scaled):")
    for lab in labels:
        r = results[lab]
        fails = sorted(
            {f for d in r["per_joint"].values() for f in d["flags"] if f.startswith("FAIL")}
        )
        warns = sorted(
            {f for d in r["per_joint"].values() for f in d["flags"] if f.startswith("WARN")}
        )
        verdict = "FAIL: " + ", ".join(fails) if fails else ("WARN: " + ", ".join(warns) if warns else "PASS")
        if not r["survived"]:
            verdict = "FAIL: fell before 60 s; " + verdict
        print(f"  {lab}: {verdict}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out = args.output_dir / f"actuator_stress_{ts}.json"
    out.write_text(
        json.dumps(
            {
                "timestamp_utc": ts,
                "protocol": {
                    "duration_s": args.duration_s,
                    "seed": args.seed,
                    "cmd": args.cmd,
                    "mass_scale": args.mass_scale,
                    "control_hz": 200,
                    "thresholds": {
                        "peak_limit": PEAK_LIMIT,
                        "peak_warn": PEAK_WARN,
                        "rms_limit": RMS_LIMIT,
                        "qdot_limit": QDOT_LIMIT,
                        "qdot_warn": QDOT_WARN,
                        "streak_limit_s": STREAK_LIMIT_S,
                    },
                    "note": "duty/streak computed on scaled (x mass_scale) torque",
                },
                "checkpoints": results,
            },
            indent=2,
        )
    )
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
