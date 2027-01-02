"""Vectorized adapter exposing `BipedalEnv` with the environment interface used by FastTD3.

FastTD3's training loop expects a *batched* environment:

    envs.num_envs, envs.num_obs, envs.num_actions, envs.asymmetric_obs
    envs.reset() -> observations [num_envs, num_obs] on device
    envs.step(actions: torch.Tensor [num_envs, num_actions])
        -> next_obs, rewards, dones, infos
    infos["observations"]["raw"]["obs"] -> terminal next-obs used for bootstrapping
    infos["time_outs"] -> truncations [num_envs]

Per-env rollouts run on CPU (MuJoCo `MjModel`/`MjData` are not GPU/process
serializable); only the batched tensors move to the GPU. MuJoCo stepping is
single-threaded, so envs are stepped sequentially (threading was measured slower).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

try:
    from src.env.bipedal_env import BipedalEnv
except ImportError:  # when `src` itself is on sys.path
    from env.bipedal_env import BipedalEnv


class FastTD3BipedalVecEnv:
    """Batched adapter for `BipedalEnv` matching FastTD3's env API."""

    def __init__(
        self,
        env_name: str = "BipedalStand-v0",
        num_envs: int = 128,
        render_mode: str | None = None,
        device: torch.device | None = None,
        seed: int = 0,
        xml_path: str = "./bipedal-robot/scene.xml",
        joint_limit_weight_scale: float = 1.0,
        cmd_range: tuple[float, float, float] | None = None,
        cmd_warmup_steps: int = 0,
        **_: Any,
    ):
        self.env_name = env_name
        self.num_envs = int(num_envs)
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.render_mode = render_mode
        self.xml_path = xml_path

        self.envs = [
            BipedalEnv(
                render_mode=render_mode,
                xml_path=xml_path,
                joint_limit_weight_scale=joint_limit_weight_scale,
            )
            for _ in range(self.num_envs)
        ]
        self.asymmetric_obs = False
        # BipedalEnv spaces are Box; gymnasium's base Space types .shape as Optional,
        # so narrow once here (Box.shape is always a concrete tuple).
        obs_shape = self.envs[0].observation_space.shape
        act_shape = self.envs[0].action_space.shape
        assert obs_shape is not None and act_shape is not None
        self.num_obs = obs_shape[0]
        self.num_actions = act_shape[0]
        self.max_episode_steps = self.envs[0].MAX_EPISODE_STEPS

        self._next_seed = int(seed)
        # Number of auto-reset episodes completed (useful for logging).
        self.episode_count = 0
        self.last_episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self._non_foot_contacts = np.zeros(self.num_envs, dtype=bool)
        # Completed-episode statistics since the previous `step()` call (for logging).
        self.completed_episode_returns: list[float] = []
        self.completed_episode_lengths: list[int] = []

        # Optional domain randomization (0 disables). Set BIPEDAL_DR_SCALE=0.1 for 10%.
        self._dr_scale = float(os.environ.get("BIPEDAL_DR_SCALE", "0.0"))
        self._dr_rng = np.random.default_rng(int(seed) + 12345)
        self._dr_base = self.envs[0]._get_system_parameters()

        # Optional velocity-command sampling (None disables). cmd_range holds the
        # (vx, vy, wz) half-ranges; during warmup the range ramps linearly from zero
        # with the number of step() calls so finetunes adapt gradually.
        self._cmd_range = cmd_range
        self._cmd_warmup_steps = max(0, int(cmd_warmup_steps))
        self._cmd_steps = 0
        self._cmd_rng = np.random.default_rng(int(seed) + 54321)

    # ------------------------------------------------------------------ reset
    def _reset_one(self, idx: int) -> np.ndarray:
        seed = self._next_seed
        self._next_seed += 1
        options: dict[str, Any] = {}
        if self._dr_scale > 0.0:
            options["parameters"] = self._sample_dr_parameters()
        cmd_range = self._cmd_range
        if cmd_range is not None:
            options["command"] = self._sample_command(cmd_range)
        obs, _ = self.envs[idx].reset(seed=seed, options=options or None)
        self._episode_steps[idx] = 0
        self._episode_rewards[idx] = 0.0
        return obs

    def _sample_dr_parameters(self) -> dict[str, Any]:
        p = self._dr_base
        rng = self._dr_rng
        s = self._dr_scale

        def mul(v: Any) -> np.ndarray:
            arr = np.asarray(v, dtype=np.float64)
            return arr * (1.0 + rng.uniform(-s, s, size=arr.shape))

        def fric(v: Any) -> list[float]:
            arr = np.asarray(v, dtype=np.float64)
            return [
                float(np.clip(arr[0] * (1.0 + rng.uniform(-s, s)), 0.1, 2.0)),
                float(arr[1]),
                float(arr[2]),
            ]

        return {
            "kp": mul(p["kp"]),
            "kv": mul(p["kv"]),
            "damping": mul(p["damping"]),
            "frictionloss": mul(p["frictionloss"]),
            "floor_friction": fric(p["floor_friction"]),
            "foot_friction": fric(p["foot_friction"]),
            # CoM offset is applied relative to the cached default ipos, never cumulative.
            "com_offset": rng.uniform(-0.02 * s, 0.02 * s, size=3),
        }

    def _sample_command(self, cmd_range: tuple[float, float, float]) -> list[float]:
        vx_r, vy_r, wz_r = cmd_range
        scale = 1.0
        if self._cmd_warmup_steps > 0:
            scale = min(1.0, self._cmd_steps / self._cmd_warmup_steps)
        rng = self._cmd_rng
        return [
            float(rng.uniform(-scale * vx_r, scale * vx_r)),
            float(rng.uniform(-scale * vy_r, scale * vy_r)),
            float(rng.uniform(-scale * wz_r, scale * wz_r)),
        ]

    def reset(self) -> torch.Tensor:
        observations = np.stack(
            [self._reset_one(i) for i in range(self.num_envs)], axis=0
        )
        return torch.as_tensor(observations, dtype=torch.float32, device=self.device)

    def reset_with_critic_obs(self):
        raise NotImplementedError("asymmetric observations are not used for BipedalEnv")

    # ------------------------------------------------------------------- step
    def step(self, actions):
        self._cmd_steps += 1
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, device=self.device)
        actions_np = actions.detach().to("cpu", dtype=torch.float64).numpy()
        if actions_np.shape != (self.num_envs, self.num_actions):
            raise ValueError(
                f"Expected actions shape {(self.num_envs, self.num_actions)}, got {actions_np.shape}"
            )

        next_obs = np.empty((self.num_envs, self.num_obs), dtype=np.float64)
        # Observation *before* auto-reset, used as true next_obs for bootstrapping.
        raw_next_obs = np.empty((self.num_envs, self.num_obs), dtype=np.float64)
        rewards = np.empty(self.num_envs, dtype=np.float64)
        dones = np.zeros(self.num_envs, dtype=bool)
        truncations = np.zeros(self.num_envs, dtype=bool)
        self.completed_episode_returns = []
        self.completed_episode_lengths = []

        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(actions_np[i])
            self._episode_steps[i] += 1
            self._episode_rewards[i] += float(reward)
            next_obs[i] = obs
            raw_next_obs[i] = obs
            rewards[i] = reward
            self._non_foot_contacts[i] = bool(
                info.get("non_foot_ground_contact", terminated)
            )
            if terminated or truncated:
                dones[i] = True
                truncations[i] = bool(truncated)
                self.last_episode_lengths[i] = self._episode_steps[i]
                self.episode_count += 1
                self.completed_episode_returns.append(float(self._episode_rewards[i]))
                self.completed_episode_lengths.append(int(self._episode_steps[i]))
                # Auto-reset and return the fresh initial observation.
                next_obs[i] = self._reset_one(i)

        infos: dict[str, Any] = {
            "observations": {
                "raw": {
                    "obs": torch.as_tensor(
                        raw_next_obs, dtype=torch.float32, device=self.device
                    )
                }
            },
            "time_outs": torch.as_tensor(
                truncations, dtype=torch.bool, device=self.device
            ),
            "non_foot_ground_contact": torch.as_tensor(
                self._non_foot_contacts, dtype=torch.bool, device=self.device
            ),
            "episode_count": self.episode_count,
        }
        return (
            torch.as_tensor(next_obs, dtype=torch.float32, device=self.device),
            torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
            torch.as_tensor(dones, dtype=torch.bool, device=self.device),
            infos,
        )

    # ----------------------------------------------------------------- render
    def render(self):
        assert self.num_envs == 1, "Rendering is only supported with num_envs == 1"
        return self.envs[0].render()

    def close(self):
        for env in self.envs:
            env.close()
