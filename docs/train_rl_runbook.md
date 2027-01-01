# Runbook: `scripts/train_rl.py` (FastTD3 + SimbaV2 on `BipedalEnv`)

Short guide to launching, monitoring, resuming, and inspecting training runs.

## Prerequisites

```bash
cd /home/charles/bipedal-robot-test
uv sync                                   # installs torch (cu128), fast-td3, wandb, ...
nvidia-smi --query-gpu=index,name,memory.used --format=csv   # check GPU availability
```

- GPU with enough free VRAM (GPU 0 is the default `--device-rank`; VRAM capped at 50 % of total).
- `ffmpeg` on `PATH` for rollout videos (`sudo apt install ffmpeg` if missing).
- wandb auth: create a `.env` in the repo root (gitignored), or export `WANDB_API_KEY`:

  ```bash
  WANDB_API_KEY=wandb_v1_...
  WANDB_ENTITY=charlessosmena0-academia-sinica   # optional
  ```

  The script loads `.env` itself (`KEY=VALUE` lines) — no need to `source` it.

## Quick smoke test (~1–2 min)

```bash
uv run python scripts/train_rl.py \
  --total-timesteps 200 --num-envs 16 --device-rank 0 \
  --eval-interval 100 --render-interval 100 --render-max-frames 20 \
  --save-interval 100 --exp-name smoke
```

Expected: `Done. global_step=200 ... peak_allocated=~1.0GiB`, `models/..._best.pt` + `..._latest.pt`
created, 1 video uploaded, run visible in wandb.

## Full training run (defaults)

```bash
uv run python scripts/train_rl.py
```

Defaults (all overridable as `--flag value`; see `uv run python scripts/train_rl.py --help`):

| Area | Settings |
|---|---|
| Env | `--env-name BipedalStand-v0`, `--num-envs 128` (CPU MuJoCo, stepped sequentially), `--xml-path bipedal-robot/scene.xml` |
| Device | `--device-rank 0`, `--max-vram-fraction 0.5` (47.5 GiB cap on a 95 GiB card) |
| Algorithm | FastTD3 + SimbaV2: `--batch-size 8192`, `--num-updates 2`, `--policy-frequency 2`, `--gamma 0.99`, `--tau 0.1`, `--use-cdq`, `--obs-normalization`, `--amp` bf16, `--compile` reduce-overhead |
| Networks | `--critic-hidden-dim 512 --critic-num-blocks 2`, `--actor-hidden-dim 256 --actor-num-blocks 1`, `--num-atoms 101`, `--v-min -250 --v-max 250` |
| LR | `3e-4 -> 3e-5` cosine for actor and critic, `--weight-decay 0.0` |
| Length | `--total-timesteps 150000` (vector steps; × `num_envs` = env steps) |
| Eval / media | `--eval-interval 5000`, `--render-interval 5000` (320×240 mp4, ≤150 frames, `--render-fps 30`) |
| Checkpoints | `--save-interval 5000`, `--models-dir models` |
| Logging | `--use-wandb` on by default, `--project FastTD3-Bipedal`, `--wandb-entity` from `.env` or flag |

Common overrides:

```bash
# longer run on GPU 2, different seed, no wandb
uv run python scripts/train_rl.py --total-timesteps 1000000 --device-rank 2 --seed 2 --no-use-wandb

# disable compile (if torch.compile/dynamo issues) or AMP
uv run python scripts/train_rl.py --no-compile --no-amp

# resume from a local checkpoint
uv run python scripts/train_rl.py --checkpoint-path models/BipedalStand-v0__FastTD3SimbaV2__1_latest.pt

# domain randomization (applied at each env reset), e.g. 10% parameter jitter
BIPEDAL_DR_SCALE=0.1 uv run python scripts/train_rl.py

# pin the process to one GPU (the script falls back to cuda:0 when only one GPU is visible)
CUDA_VISIBLE_DEVICES=2 uv run python scripts/train_rl.py
```

## What gets written where

| Path | Contents | Uploaded to wandb? |
|---|---|---|
| `models/<env>__<exp>__<seed>_latest.pt` | most recent weights (every `save_interval` + at exit) | never |
| `models/<env>__<exp>__<seed>_best.pt` | weights at the highest `eval_avg_return` so far | never |
| `wandb/` (gitignored) | local wandb run cache/logs | — |
| `/tmp/bipedal_eval_videos/<run>/step<N>.mp4` | latest eval rollout video (previous deleted) | yes, as `eval_video` |

wandb logs every 100 steps: losses (`actor_loss`, `qf_loss`, `qf_max/min`), grad norms,
`env_rewards`, `buffer_rewards`, `speed`, `frame`, learning rates, plus `episode_return`,
`episode_length`, `episodes` (completed episodes since last log), and at eval points
`eval_avg_return`, `eval_avg_length`, `eval_video`.

## Monitoring & troubleshooting

- Console shows a `tqdm` bar with `sps` (vector steps/sec) and a peak/reserved VRAM readout;
  `--no-use-wandb` additionally prints a `step=... speed=...` line every 500 steps.
- Throughput is MuJoCo-CPU-bound: ~1900 env-steps/s per process, so ~8–30 vector steps/s
  depending on `num_envs`; GPU usage is low (~3 GiB peak). Raising `num_envs` raises env
  sampling per update but not vector steps/s beyond CPU limits.
- `CUDA_VISIBLE_DEVICES` set while `--device-rank` points at a hidden GPU: the script prints a
  note and uses `cuda:0`.
- `--render-interval > 0` requires `ffmpeg`; if encoding fails a warning is printed and the
  step's video is skipped (training continues).
- `MUJOCO_GL=egl` is set inside the script; rendering needs a working EGL driver.
- If `torch.compile` fails or stalls: rerun with `--no-compile`.
- Out-of-memory on the GPU: lower `--max-vram-fraction`, `--batch-size`, or `--num-envs`
  (replay buffer lives on the GPU: `num_envs × buffer_size × (2×33 + 6 + 2)` floats).
