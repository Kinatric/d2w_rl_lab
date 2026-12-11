# D2W training code map

The registered task is `d2w-mixed-moe-cts`. Paths in the tables are relative
to `source/d2w_rl_lab/d2w_rl_lab/` unless noted otherwise.

## Environment and training

| Path | Responsibility |
| --- | --- |
| `tasks/d2w/__init__.py` | Register the task. |
| `assets/d2w.py`, `assets/d2w_metadata.py` | Load the robot and actuators, verify the asset identity, and define the joint order, control and export contracts. |
| `tasks/d2w/native_cfg.py`, `tasks/d2w/env_cfg.py`, `tasks/d2w/mdp.py` | Configure the physics backend, randomization, resets, 16 actions and policy/critic observations. |
| `tasks/d2w/native_command.py` | Sample velocity commands, transitions to a stop, slow turns, rolling arcs and stair commands. Limit commanded lateral acceleration. |
| `tasks/d2w/curriculum.py`, `tasks/d2w/friction.py` | Update terrain difficulty, sample wheel materials and restore curriculum and friction state. |
| `tasks/d2w/env/d2w_env.py`, `tasks/d2w/manager/observation_manager.py`, `tasks/d2w/observation_noise.py` | Check soft joint limits, apply joint observation noise, build term-major history and capture terminal observations before reset. |
| `tasks/d2w/runner.py`, `tasks/d2w/rsl_rl_cfg.py` | Configure MoE-CTS, schedule entropy, enforce update budgets and restore both optimizers, terrain, materials and teacher/student roles. |
| `tasks/d2w/symmetry.py` | Mirror actions and observations for training. |
| `utils/terrains/terrain.py`, `tasks/mixed/` | Classify terrain at the robot's position and provide shared terrain and environment settings. |

## Rewards and diagnostics

The files below are in `tasks/d2w/objectives/`.

| Files | What they compute |
| --- | --- |
| `config.py`, `rewards.py` | Active reward terms, weights and conditions for tracking, posture, stopping, turning and stair travel. |
| `wheel_geometry.py`, `leg_clearance.py`, `lateral_clearance.py` | Wheel positions and signed clearances between wheels, legs, hubs and hip motors. Lateral clearance metrics use `Metrics/base_velocity/lat_clear_*`. |
| `parked_support.py`, `rolling_support.py` | Wheel loading at rest and while rolling, parked wheel targets and loss of contact. |
| `turn_bank.py`, `turn_station.py`, `turn_participation.py`, `turn_relocation.py`, `gait_symmetry.py` | Inward lean, wheel position over time, per-leg unloading, touchdown and gait symmetry. Lean metrics use `Metrics/base_velocity/bank_*`. |
| `height_band.py`, `stair_support.py`, `stair_traction.py` | Local body height, wheel spin, support continuity and contact slip on stairs and slopes. |
| `stair_progress.py`, `stair_surge.py`, `stair_yaw.py` | Progress along the command, stalls, reverse motion, overspeed, pitch rate and heading drift. Surge metrics use `Metrics/base_velocity/surge_*`. |
| `motor_load.py`, `load_observer.py`, `traction_energy.py` | Applied torque over physics substeps, motor loading, mechanical power and tire friction utilization. |
| `wheel_impact.py`, `wheel_impact_newton.py`, `wheel_impact_physx.py` | Wheel contact impacts for each physics backend. |
| `zero_schedule.py` | Ramp selected terms from update 4,000 to 10,000 relative to the objective's origin. The runner logs `Policy/post_v40_ramp` and preserves the origin on resume. |

## Entry points and run records

From the repository root, `d2w_rl_lab.sh` checks project imports and launches
`scripts/rsl_rl/train.py` or `scripts/rsl_rl/play.py`.
`scripts/tools/verify_d2w_assets.py` checks the bundled asset manifest and
receipt. The shared actor, teacher/student encoders, PPO, distillation and
export are under `source/rsl_rl/rsl_rl/moe_cts/`.

For a particular run, inspect `params/env.yaml` and `params/agent.yaml` for
the resolved settings, `budget.json` for the update range, and
`source_inventory.json` for source hashes. The checkpoint contains the state
used for continuation.
