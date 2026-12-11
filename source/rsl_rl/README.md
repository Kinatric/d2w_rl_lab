# RSL-RL for D2W

Vendored RSL-RL 3.3.0 retains PPO, MoE-CTS, symmetry, export and logging. Install this version with `python -m pip install --no-deps -e source/rsl_rl`.

The D2W task selects `d2w_rl_lab.tasks.d2w.runner:D2WRunner` with `rsl_rl.moe_cts.algorithm:MoECTS`. There is one active reward configuration and one training algorithm. Playback uses the same network in inference mode, without allocating training rollout storage or optimizers. See the root README for runtime and continuation commands. PPO remains available as shared implementation code but has no standalone registered task here.

RoboGauge is disabled by default. Enabling it requires an explicitly registered D2W-compatible server task.

Based on [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl).

## Kinatric modifications

Kinatric-owned modifications are GPL-3.0-or-later. Upstream license and copyright notices are included in LICENSE and licenses/. See [package coverage](LICENSING.md), [GPL text](COPYING), and [third-party notices](THIRD_PARTY_NOTICES.md).
