"""Read-only torque-demand diagnostic: true mechanical load vs PD gain saturation.

For each checkpoint, rolls out 60 s (cmd=[0, 0, 0], no pushes, deterministic actor)
and per control step (200 Hz) records:

1. Actuator definition (runtime values from the compiled model): type, kp/gainprm,
   kv/biasprm, forcerange, per-joint ctrlrange, joint damping/frictionloss/armature, series
   backlash range, and the policy's action mapping (absolute q_des vs delta).
2. TRUE required generalized force via ``mujoco.mj_inverse`` on the achieved
   acceleration (inertia + gravity + Coriolis; contact enters through the achieved
   qacc): per-joint Peak/RMS |tau_inv| (raw and x1.3 for ~960 g), duty cycle and
   longest streak at scaled |tau_inv| >= 2.35 N*m. Also verifies the identity
   ``qfrc_inverse ~= qfrc_actuator + qfrc_passive + qfrc_constraint + qfrc_applied``
   and reports the max residual, so the decomposition is auditable.
3. PD error |q_des - q| (median/p95/max, rad and deg), fraction of steps hitting
   the forcerange clamp exactly (0.000 margin), and fraction of steps where
   tau_pd and q_dot have opposite signs (kv actively braking).
4. sum(|tau|) mean/peak and instantaneous positive mechanical power
   sum_j max(tau_j * qdot_j, 0) mean/max in Watts -- for both tau_pd (servo
   output) and tau_inv (total mechanical load).

Modifies NO training configs, rewards, or XMLs. ``mj_inverse`` only writes
``data.qfrc_inverse`` (a diagnostic output field never fed back into the
integrator), so the rollout dynamics are untouched.

Run:
    uv run python scripts/diag_torque_decomposition.py
    uv run python scripts/diag_torque_decomposition.py --duration-s 60
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_rl  # noqa: E402  (load_policy / policy_actions)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

from src.env.bipedal_env import BipedalEnv  # noqa: E402

torch.set_float32_matmul_precision("high")

PEAK_LIMIT = 2.35  # N*m (same rating domain as the stress eval)
DEFAULT_XML = "bipedal-robot-2/scene.xml"
_CLAMP_EPS = 1e-6


@dataclass
class Args:
    checkpoints: list[Path] = field(
        default_factory=lambda: [
            Path("evals/ckpt_snapshots/stress_v4.pt"),
            Path("evals/ckpt_snapshots/stress_v5.pt"),
        ]
    )
    duration_s: float = 60.0
    seed: int = 12346
    cmd: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    mass_scale: float = 1.3
    output_dir: Path = Path("evals")


def longest_streak(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


def diagnose(label: str, ckpt: Path, args: Args) -> dict[str, Any]:
    device = torch.device("cpu")
    actor, obs_norm, meta = eval_rl.load_policy(ckpt, 33, 6, device=device)
    step = meta.get("_global_step")
    xml = meta.get("xml_path") or DEFAULT_XML
    jlw = float(meta.get("joint_limit_weight_scale", 1.0))

    env = BipedalEnv(render_mode=None, xml_path=xml, joint_limit_weight_scale=jlw)
    env.MAX_EPISODE_STEPS = round(args.duration_s / env.dt)  # type: ignore[assignment]
    m, d = env.model, env.data
    names = list(env.ACTUATOR_NAMES)
    n = len(names)
    T = env.MAX_EPISODE_STEPS

    # ---------------- item 1: actuator definition (runtime values) ----------------
    print(f"\n{'=' * 78}\n== {label}  (global_step {step}, {xml}, cmd={list(args.cmd)}, seed {args.seed})")
    print("-- item 1: actuator definition (runtime) --")
    def _enum_name(cls_name: str, val: int) -> str:
        cls = getattr(mujoco, cls_name, None)
        if cls is None:
            return f"int={val}"
        for name in dir(cls):
            if name.startswith("mj"):
                try:
                    if int(getattr(cls, name)) == val:
                        return name
                except (TypeError, ValueError):
                    pass
        return f"int={val}"

    types = {
        "gaintype": int(m.actuator_gaintype[env.act_ids[0]]),
        "biastype": int(m.actuator_biastype[env.act_ids[0]]),
        "dyntype": int(m.actuator_dyntype[env.act_ids[0]]),
        "trntype": int(m.actuator_trntype[env.act_ids[0]]),
    }
    type_names = {
        "gaintype": "mjtGain",
        "biastype": "mjtBias",
        "dyntype": "mjtDyn",
        "trntype": "mjtTrn",
    }
    print(
        "  type: <position> element (bipedal_robot.xml:465-470, class STS3215 :9-12) -> "
        + ", ".join(f"{k}={_enum_name(type_names[k], v)}" for k, v in types.items())
    )
    kp = m.actuator_gainprm[env.act_ids, 0]
    bias = m.actuator_biasprm[env.act_ids]
    fr = m.actuator_forcerange[env.act_ids]
    cr = m.actuator_ctrlrange[env.act_ids]
    cl = np.asarray(m.actuator_ctrllimited[env.act_ids], dtype=bool)
    uniform = bool(
        np.allclose(kp, kp[0]) and np.allclose(bias, bias[0]) and np.allclose(fr, fr[0])
    )
    print(
        f"  gainprm[0] (kp) = {kp[0]:.2f} N*m/rad | biasprm = [{bias[0, 0]:.2f}, {bias[0, 1]:.2f}, {bias[0, 2]:.2f}]"
        f" | forcerange = [{fr[0, 0]:.3f}, {fr[0, 1]:.3f}] N*m | transmission: unit (TRN_JOINT, no <gear> in XML)"
    )
    print(f"  -> tau_pd = kp*(q_des - q) + bias1*q + bias2*q_dot = {kp[0]:.1f}*(q_des - q) - {-bias[0, 2]:.3f}*q_dot, clipped")
    print(f"  identical across all 6 actuators (kp/bias/forcerange): {uniform}")
    print("  q_des saturation layer: ctrllimited per joint, ctrl clipped to ctrlrange (data.ctrl stores POST-clip target):")
    for j, name in enumerate(names):
        print(f"    {name:<17} limited={bool(cl[j])} ctrlrange=[{cr[j, 0]:.3f}, {cr[j, 1]:.3f}] rad")
    damp = m.dof_damping[env.act_dof_adrs]
    fric = m.dof_frictionloss[env.act_dof_adrs]
    arm = m.dof_armature[env.act_dof_adrs]
    print(
        f"  joint: damping = {damp[0]:.3f} N*m*s/rad | frictionloss = {fric[0]:.3f} N*m"
        f" | armature = {arm[0]:.4f} kg*m^2 (uniform: {bool(np.allclose(damp, damp[0]) and np.allclose(fric, fric[0]) and np.allclose(arm, arm[0]))})"
    )
    bl = m.jnt_range[env.bl_jnt_ids]
    print(f"  series backlash joints: range [{bl[0, 0]:.4f}, {bl[0, 1]:.4f}] rad (+/-{np.degrees(bl[0, 1]):.2f} deg)")
    print(
        f"  policy output: ABSOLUTE position target -- q_des = q_home + action * actuator_scale"
        f" (src/env/bipedal_env.py:560-562); q_home = {env.q_home[0]:.1f} rad, scale = {env.actuator_scale[0]:.1f} rad"
        f" -> q_des in [{-env.actuator_scale[0]:.1f}, {+env.actuator_scale[0]:.1f}] rad, NOT delta"
    )

    # ---------------- rollout ----------------
    obs, _ = env.reset(seed=args.seed, options={"command": list(args.cmd)})
    tau_pd_log = np.empty((T, n))
    tau_inv_log = np.empty((T, n))
    qerr_log = np.empty((T, n))
    qd_log = np.empty((T, n))
    resid_max = 0.0
    resid_sum = 0.0
    t = 0
    fell = False
    while t < T:
        action = eval_rl.policy_actions(obs[None, :], actor, obs_norm, device, False)[0]
        obs, _rew, term, trunc, _info = env.step(action)

        tau_pd_log[t] = d.qfrc_actuator[env.act_dof_adrs]
        qerr_log[t] = d.ctrl[env.act_ids] - d.qpos[env.act_qpos_adrs]
        qd_log[t] = d.qvel[env.act_dof_adrs]
        mujoco.mj_inverse(m, d)  # writes data.qfrc_inverse only
        tau_inv_log[t] = d.qfrc_inverse[env.act_dof_adrs]
        # identity audit: qfrc_inverse vs sum of force sources (actuated DOFs)
        resid = float(
            np.max(
                np.abs(
                    d.qfrc_inverse[env.act_dof_adrs]
                    - (
                        d.qfrc_actuator[env.act_dof_adrs]
                        + d.qfrc_passive[env.act_dof_adrs]
                        + d.qfrc_constraint[env.act_dof_adrs]
                        + d.qfrc_applied[env.act_dof_adrs]
                    )
                )
            )
        )
        resid_max = max(resid_max, resid)
        resid_sum += resid

        t += 1
        if term:
            fell = True
            break
        if trunc:
            break

    print(f"  rollout: recorded {t * env.dt:.2f} s, fell={fell}")
    print(f"  identity residual: max {resid_max:.2e}  mean {resid_sum / t:.2e} N*m (bulk holds; foot-strike spikes do not decompose)")

    tau_pd = tau_pd_log[:t]
    tau_inv = tau_inv_log[:t]
    qerr_signed = qerr_log[:t]
    qerr = np.abs(qerr_signed)
    qd = qd_log[:t]
    dt = env.dt
    s = args.mass_scale
    lo, hi = float(fr[0, 0]), float(fr[0, 1])
    kp0 = float(kp[0])
    b0, b1, b2 = (float(bias[0, 0]), float(bias[0, 1]), float(bias[0, 2]))

    # sanity: at unclamped steps tau_pd must equal kp*err + b0 + b1*q + b2*qdot
    # (with b1 = -kp this reduces to kp*err + b0 + b2*qdot; verify on stored forces)
    uncl_mask = np.abs(tau_pd) < hi - 1e-3
    tau_pred = kp0 * qerr_signed + b0 + b2 * qd
    formula_dev = float(np.max(np.abs(tau_pd[uncl_mask] - tau_pred[uncl_mask]))) if uncl_mask.any() else float("nan")
    print(
        f"  PD force formula check (unclamped steps, n={int(uncl_mask.sum())}):"
        f" max |tau_pd - (kp*err + b0 + b2*qdot)| = {formula_dev:.2e} N*m (b1 == -kp: {np.isclose(b1, -kp0)})"
    )

    # ---------------- item 2: true mechanical torque ----------------
    print("-- item 2: true required torque (mj_inverse), scaled = x1.3 --")
    hdr = f"  {'joint':<17} {'pk|t_inv|':>9} {'x1.3':>7} {'RMS t_inv':>9} {'x1.3':>7} {'duty%':>7} {'streak':>8}"
    print(hdr)
    item2: dict[str, Any] = {}
    for j, name in enumerate(names):
        raw = np.abs(tau_inv[:, j])
        sc = raw * s
        mask = sc >= PEAK_LIMIT
        streak = longest_streak(mask) * dt
        item2[name] = {
            "peak": float(raw.max()),
            "scaled_peak": float(sc.max()),
            "rms": float(np.sqrt(np.mean(tau_inv[:, j] ** 2))),
            "scaled_rms": float(np.sqrt(np.mean((tau_inv[:, j] * s) ** 2))),
            "duty_pct_scaled": float(mask.mean() * 100.0),
            "streak_s_scaled": streak,
            "duty_pct_raw": float((raw >= PEAK_LIMIT).mean() * 100.0),
            "streak_s_raw": float(longest_streak(raw >= PEAK_LIMIT) * dt),
        }
        print(
            f"  {name:<17} {item2[name]['peak']:>9.3f} {item2[name]['scaled_peak']:>7.3f}"
            f" {item2[name]['rms']:>9.3f} {item2[name]['scaled_rms']:>7.3f}"
            f" {item2[name]['duty_pct_scaled']:>6.2f}% {item2[name]['streak_s_scaled']:>7.3f}s"
        )

    # ---------------- item 3: PD error / clamp / braking ----------------
    print("-- item 3: PD error, clamp hits, kv braking --")
    hdr3 = (
        f"  {'joint':<17} {'err med':>8} {'err p95':>8} {'err max':>8} (rad) | {'max deg':>8} | {'clamp%':>7} | {'opp%':>7}"
    )
    print(hdr3)
    item3: dict[str, Any] = {}
    clamp_hits = (tau_pd >= hi - _CLAMP_EPS) | (tau_pd <= lo + _CLAMP_EPS)
    any_clamp = float(np.any(clamp_hits, axis=1).mean() * 100.0)
    for j, name in enumerate(names):
        e = qerr[:, j]
        clamp_frac = float(clamp_hits[:, j].mean() * 100.0)
        opp = float(np.mean(tau_pd[:, j] * qd[:, j] < 0.0) * 100.0)
        item3[name] = {
            "err_median_rad": pct(e, 50),
            "err_p95_rad": pct(e, 95),
            "err_max_rad": float(e.max()),
            "err_max_deg": float(np.degrees(e.max())),
            "clamp_pct": clamp_frac,
            "opposite_sign_pct": opp,
        }
        print(
            f"  {name:<17} {pct(e, 50):>8.4f} {pct(e, 95):>8.4f} {e.max():>8.4f} |"
            f" {np.degrees(e.max()):>8.2f} | {clamp_frac:>6.2f}% | {opp:>6.2f}%"
        )
    print(f"  steps with ANY joint clamped at forcerange: {any_clamp:.2f}%")

    # ---------------- item 3b: unclipped PD demand vs true mechanical demand ----------------
    tau_uncl = kp0 * qerr_signed + b2 * qd
    print("-- item 3b: PD demand (unclipped kp*err - kv*qdot) vs true mechanical demand --")
    print(f"  {'joint':<17} {'pk uncl':>9} {'RMS uncl':>9} {'x1.3 RMS':>9} {'RMS t_inv':>9} {'infl':>7}")
    item3b: dict[str, Any] = {}
    for j, name in enumerate(names):
        u = tau_uncl[:, j]
        rms_u = float(np.sqrt(np.mean(u**2)))
        rms_i = item2[name]["rms"]
        infl = rms_u / rms_i if rms_i > 0 else float("inf")
        item3b[name] = {
            "unclipped_peak": float(np.abs(u).max()),
            "unclipped_rms": rms_u,
            "unclipped_rms_scaled": rms_u * s,
            "inflation_vs_tau_inv_rms": infl,
        }
        print(
            f"  {name:<17} {np.abs(u).max():>9.1f} {rms_u:>9.2f} {rms_u * s:>9.2f}"
            f" {rms_i:>9.3f} {infl:>6.1f}x"
        )

    # ---------------- item 4: power ----------------
    print("-- item 4: sum|tau| and positive mechanical power --")
    item4: dict[str, Any] = {}
    for tag, tau in (("tau_pd", tau_pd), ("tau_inv", tau_inv)):
        sum_abs = np.sum(np.abs(tau), axis=1)
        p_pos = np.sum(np.maximum(tau * qd, 0.0), axis=1)
        item4[tag] = {
            "sum_abs_mean": float(sum_abs.mean()),
            "sum_abs_peak": float(sum_abs.max()),
            "pos_power_mean_W": float(p_pos.mean()),
            "pos_power_peak_W": float(p_pos.max()),
            "sum_abs_mean_scaled": float(sum_abs.mean() * s),
            "pos_power_mean_W_scaled": float(p_pos.mean() * s),
            "pos_power_peak_W_scaled": float(p_pos.max() * s),
        }
        v = item4[tag]
        print(
            f"  {tag:<8} sum|tau|: mean {v['sum_abs_mean']:>7.3f}  peak {v['sum_abs_peak']:>7.3f} N*m"
            f" | P+ : mean {v['pos_power_mean_W']:>8.2f}  peak {v['pos_power_peak_W']:>8.2f} W"
            f" | x1.3: P+ mean {v['pos_power_mean_W_scaled']:>8.2f}  peak {v['pos_power_peak_W_scaled']:>8.2f} W"
        )

    return {
        "checkpoint": str(ckpt),
        "global_step": step,
        "xml": xml,
        "cmd": list(args.cmd),
        "seed": args.seed,
        "recorded_s": t * dt,
        "fell": fell,
        "identity_residual_max": resid_max,
        "identity_residual_mean": resid_sum / t,
        "pd_formula_check_max_dev": formula_dev,
        "item1": {
            "types": types,
            "kp": float(kp[0]),
            "biasprm": [float(x) for x in bias[0]],
            "transmission": "unit (TRN_JOINT, no <gear> in XML)",
            "forcerange": [lo, hi],
            "ctrlrange_per_joint": {nm: [float(cr[j, 0]), float(cr[j, 1])] for j, nm in enumerate(names)},
            "ctrllimited_per_joint": {nm: bool(cl[j]) for j, nm in enumerate(names)},
            "damping": float(damp[0]),
            "frictionloss": float(fric[0]),
            "armature": float(arm[0]),
            "backlash_range_rad": [float(bl[0, 0]), float(bl[0, 1])],
            "policy_output": "absolute q_des = q_home + action * actuator_scale (bipedal_env.py:560-562)",
        },
        "item2_tau_inv": item2,
        "item3_pd": item3,
        "item3b_unclipped_pd": item3b,
        "item3_any_clamp_pct": any_clamp,
        "item4_power": item4,
    }


def main() -> None:
    args = tyro.cli(Args)
    results = {ckpt.stem.removeprefix("stress_"): diagnose(ckpt.stem.removeprefix("stress_"), ckpt, args) for ckpt in args.checkpoints}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out = args.output_dir / f"torque_decomposition_{ts}.json"
    out.write_text(
        json.dumps(
            {
                "timestamp_utc": ts,
                "protocol": {
                    "duration_s": args.duration_s,
                    "seed": args.seed,
                    "cmd": list(args.cmd),
                    "mass_scale": args.mass_scale,
                    "control_hz": 200,
                    "peak_limit": PEAK_LIMIT,
                },
                "checkpoints": results,
            },
            indent=2,
        )
    )
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
