# D2W_rl_lab

D2W wheeled-legged reinforcement learning on Isaac Lab 3.0. The only registered task is `d2w-mixed-moe-cts`. One MoE-CTS policy learns stopping, straight/lateral motion, turning and stair locomotion. The only reward configuration is `tasks/d2w/objectives/config.py::RewardsCfg`.

This mainline integrates the source used by the current RTX 4090 training run. It replaces the historical stacked reward configurations, parking replay training and separate frozen-actor stair encoder entry. Those implementations remain available in Git history. There is no manual stop, wheel-lift or turn action correction, and no command-speed switch between policies.

## Setup

See the [training code map](docs/training_map.md) and the [tested RTX 4090 environment](docs/training_environment.md) for the simulator, driver and Python package versions.

Use Python 3.12 with an existing complete Isaac Lab 3.0 environment, including the selected physics plugin, PyTorch, Warp, MuJoCo and USD. Do not change the editable package installation of a running job.

```bash
git clone https://github.com/Kinatric/d2w_rl_lab.git
cd d2w_rl_lab
export PYTHON_EXE="$(command -v python)"
./d2w_rl_lab.sh --install
./d2w_rl_lab.sh --list
"${PYTHON_EXE}" scripts/tools/verify_d2w_assets.py
```

Git includes the source robot description in `resources/d2w_description/` and the matching USD, MuJoCo and validation files in `resources/d2w_runtime/`. Keep both directories from the same commit. No separate model download or URDF conversion is required. The installer does not provision the simulator stack.

The USD visual materials reference `OmniPBR.mdl`. A standalone USD dependency scan may flag this shader when the renderer’s MDL search path is unavailable.

If you previously copied a runtime into the checkout, move that directory outside the repository before pulling this update to avoid overwriting local files. Run the asset check above after updating. Historical runtime versions, checkpoints, logs, replay data and local tests stay out of Git.

To reuse an interpreter without changing its editable installation, set `PYTHON_EXE` explicitly and set `PYTHONPATH="$PWD/source/d2w_rl_lab:$PWD/source/rsl_rl"`. The launcher verifies that both packages resolve to this checkout.

## Training

Run the 512-environment smoke test from random initialization.

```bash
./d2w_rl_lab.sh --train --task d2w-mixed-moe-cts \
  --physics newton_mjwarp --viz none --livestream 0 \
  --num_envs 512 --max_iterations 10 --seed 42 --logger tensorboard
```

### v46 long run from random initialization

The RTX 4090 run used 10,240 environments and a budget of 36,000 updates. The main and student encoder optimizers both started at `0.001`, using the project’s `adaptive` schedule.

```bash
./d2w_rl_lab.sh --train --task d2w-mixed-moe-cts \
  --physics newton_mjwarp --viz none --livestream 0 \
  --num_envs 10240 --max_iterations 36000 --seed 42 --logger tensorboard \
  --run_name d2w_from_zero
```

### Continue from a mature checkpoint

The following example uses 10,240 environments and a fixed learning-rate configuration.

```bash
./d2w_rl_lab.sh --train --task d2w-mixed-moe-cts \
  --physics newton_mjwarp --viz none --livestream 0 \
  --num_envs 10240 --max_iterations 0 --seed 42 --logger tensorboard \
  --run_name d2w_single_policy_long \
  --resume --checkpoint /absolute/path/to/model.pt \
  agent.algorithm.schedule=fixed \
  agent.algorithm.learning_rate=0.00005 \
  agent.algorithm.student_encoder_learning_rate=0.0001
```

Zero iterations means open-ended training; a positive number counts additional updates. Each update samples 24 control steps, and checkpoints are saved every 200 updates. Logs default to `logs/rsl_rl/d2w_moe_cts_lab30/`; the local logs directory can be linked to an independent run group under `/var/lib/d2w-training/`.

Fresh initialization retains the existing 1e-3/1e-3 defaults and configured scheduling. The continuation settings above are not validated optimal settings for fresh training. Resume loads the learning rates in both saved optimizers; CLI overrides alone do not replace them. Objective/LR migrations must be explicit and retain the original checkpoint.

## Interfaces and objectives

The policy outputs 12 leg-position and four wheel-velocity actions. Inputs are 57 single-frame features, 570 term-major history features and 295 critic features. Physics runs at 200 Hz and control at 50 Hz. The nominal leg pose is hip=0, thigh=0.8, calf=-1.5 radians.

POLICY Kp/Kd values match the selected sim2sim setup: hip 25/2, thigh 30/2, calf 27/1.5 and wheels 0/0.6. Reset gain multipliers are one. Original motor limits and protection remain active.

All networks remain trainable. The student receives latent and action-consistency supervision from the concurrently trained teacher, without an external frozen policy. Inference uses the same student network and standard action scaling/limits.

The [reward configuration](source/d2w_rl_lab/d2w_rl_lab/tasks/d2w/objectives/config.py) defines the 45 active reward terms and their weights. Stair reach uses each wheel's gravity-horizontal displacement from its hip, an 8 cm deadband and a 12 cm scale. It permits vertical placement and pitch, activates during translation or after a 0.30–1.00 s zero-command settling interval, and excludes pure yaw. Parking separately scores planar/angular residual velocity without an unobserved position anchor. Turn posture uses support-load-weighted camber and lateral placement rather than instantaneous leg equality.

The checkpoint interface identifier is defined by [`D2W_TRAINING_CONTRACT`](source/d2w_rl_lab/d2w_rl_lab/assets/d2w_metadata.py). Objective identity: `learned_turn_window_contact_v46`. Full single-process continuation restores both optimizers and validated terrain/material/role state with matching environment layout. Physical simulation state, command/observation histories and general RNG restart. Different objectives require explicit migration; same-interface inference does not imply full-resume compatibility.

## Playback and export

```bash
./d2w_rl_lab.sh --play --task d2w-mixed-moe-cts \
  --checkpoint /absolute/path/model.pt --num_envs 1 \
  --physics newton_mjwarp --viz newton_gl
```

Playback supports student policy export and `--video` recording. Training checkpoints and exported student policies serve different purposes; exported policies require matching observation, action and motor settings.

This repository provides training and native playback. The independently maintained D2W MuJoCo sim2sim controller is not included. Behavior must be evaluated in specific standing, tracking and stair scenarios; source and loading checks do not replace behavioral validation.


## Rolling-arc posture, parked wheel targets and graded leg contact (v44)

Basis: the v43 continuation (v42r1 model_50000 -> model_58000), the user's report (fast turns, zero-command drift and fast stair climbs got worse; in fast turns the rear hips tilt and one rear leg sticks out from the body), its checkpoint gates and MuJoCo replays of model_54000/56000/58000 and v42r1 model_50000.

- Fast turns (flat, mu 0.8, 2 m/s at 0.5-1.25 rad/s): model_54000-58000 turned both rear hips 0.20-0.31 rad toward the turn centre (rear axle centre 6.5-8 cm inward, the inner rear wheel 5-8 cm outside its standing track) and let two to four wheels trail 12-16 cm behind their hip stations. The outer front wheel carried 88-112 N, the rear wheels 22-29 N, and the rear wheels lifted 6-7 times per second. Yaw tracking rose from 0.73 (model_50000) to 0.88-0.94.
- Cause: the stance, hip and turn-posture costs read the yaw command alone. Any |wz| >= 0.2 rad/s switched the wheelbase/station target off, kept a quarter of the hip weight and scaled turn_posture by the speed attenuation (0.2 at 2 m/s), so a 2 m/s arc had the slack meant for stepping turns.
- Zero command: every checkpoint rolled 6-11 cm in 5 s; the policy held wheel velocity targets of -0.10 to -0.26 rad/s with zero-friction wheel joints. parking_hold prices measured motion only.
- Stairs: all MuJoCo climbs finished, but the front thighs struck the stair edges at 306-1485 N (0.19 m risers, 1.5-2 m/s, mu 0.4 and 0.8). undesired_contacts counts any force above 110 N as 1.

Changes:
- rolling_turn_freedom = turn_activation x (1 - rolling_gate) replaces turn_activation in flat_rolling_stance and the yaw share of the hip_alignment slack on level support; turn_posture uses max(level_turn_strength, turn_activation x rolling_gate). Pivots, tight slow turns and lateral steps keep their slack; arcs inside the rolling gate (R >= 0.9 m at |vx| >= 0.3 m/s, or |vx| >= 1.2 m/s) keep the straight-line stance and hip targets and a full-strength turn_posture.
- parked_wheel_target (-0.5, new): wheel velocity targets under a settled zero command (0.60-1.20 s) on level support, x = max(|target| - 0.05 rad/s, 0)/0.25 rad/s, mean of 2x^2/(sqrt(1+x^2)+1). Metrics `parked_wheel_{exposure,target,biased}_s`.
- body_contact_force (-1.0, new): hips, thighs and calves, min(sum_i min((F_i - 110 N)/250 N, 4), 8) on the same contact history as undesired_contacts (unchanged).

v43 checkpoints need an explicit objective migration. Code checks show the change in reward pressure only.

## From-zero schedule for the v41-v44 additions (v44z)

Basis: v40 is the last objective trained from random initialization (36060 updates, 10240 envs, seed 42). In its log the terrain level reached 5.2 at update 2000 and 5.9 at 4000 (6.0 plateau), stairs-up 6.4 and low-friction stairs-up 5.0 at 4000; the command range opened to 1.5 m/s at 4000 and 2.6 m/s at 10000, and the entropy coefficient fell from 0.01 to 0.005 between updates 8000 and 10000. v41-v44 added reward pressure that was tuned and checked only by fine-tuning that run (v40 model_36000 -> v43 model_54000) and none of it ramps in; at update 10 of a from-zero smoke run rolling_support and arc_yaw_precision were already among the five largest costs.

Change (`objectives/zero_schedule.py`): on a run that starts from zero, the v41-v44 additions ramp linearly from their v40 value at update 4000 to their full value at update 10000, counted from the objective origin:
- parked_support, leg_clearance, rolling_support, arc_yaw_precision, rolling_turn_balance, parked_wheel_target, body_contact_force: 0 -> 1 times their cost;
- tire_proximity: 1.0/1.5 -> 1 (v40 weight -1.0, now -1.5);
- base_height rough/stair band: lower bound 0.34 -> 0.38 m and scale 0.10 -> 0.07 m;
- v44 rolling-arc posture: flat_rolling_stance and hip_alignment slack and the turn_posture strength blend from the v40 form to the v44 form.

The v42 stepping gate, the command changes (reverse stairs to -2 m/s, small stair yaw, the 2.5 m/s^2 lateral limit, v43 arcs) and the v42 tread variation are not ramped. Weights, observations, actions, networks and PD gains are unchanged. The runner binds the schedule before the first rollout and logs `Policy/post_v40_ramp`; an environment that was never bound uses the full objective. Term metrics are computed before the ramp.

A continuation keeps its saved origin: the v40 -> v44 lineage has origin 0 and is past update 54000, so every ramp is 1 and its rewards are unchanged; v44 checkpoints still need an explicit objective migration (identifier only, origin kept). A migration must not drop the origin, or the v41-v44 pressure would ramp in again from the first resumed update. Code checks show the schedule only; whether a from-zero run learns the existing behaviors is decided by checkpoint gates.

## Banked rolling turns (v45)

Basis (MuJoCo, flat ground, mu 0.8, constant arcs at 0.6-2 m/s and 1-1.6 rad/s): v40 model_10000/36000 and v44z model_4000/5400/5800 all rolled 1-4 degrees away from the turn centre, and the inner wheels carried 25-40% of the load at 1-2 m/s. v44z model_5800 also turned the outer rear hip 0.24-0.37 rad toward the turn centre (rear axle 7-16 cm inward, front axle 5-10 cm outward) and lifted every wheel 2-3 times per second by 1.5-3 cm; rolling straight it lifted none. In a steady arc the ground force on the wheels tilts by atan(a/g) toward the centre (a = vx wz, at most 2.5 m/s^2 = 14 degrees). Vertical legs carry that sideways force through the hip motors, and the lateral load-transfer ratio is (2h/w)(a/g cos(phi) - sin(phi)) for a lean phi into the turn (Eisman et al. 2026, active roll control; h 0.42 m, w 0.39 m here). Offsetting the calf/thigh targets of model_5800 to an 8-11 degree lean at 1.5 m/s and 1.6 rad/s, without retraining, raised the inner load share from 0.27 to 0.41 and the lightest wheel from 24 to 38 N, and the outer rear hip settled from 0.35 to 0.12 rad.

Change: lean into rolling arcs on level support, legs square to the body.
- Target (`rewards.turn_bank_target`): sin(min(0.6 atan(|vx wz|/g), 0.15 rad)) toward the arc centre (sign of vx wz, so reversing arcs lean the other way), times rolling_gate x turn_activation. 8.2 degrees at 1.5 m/s and 1.6 rad/s, 3.5 degrees at 1 m/s and 1 rad/s; level for pivots, tight slow turns, sideways steps and straight rolling. Command-based, never achieved motion.
- turn_bank (-0.25, new, `objectives/turn_bank.py`): x = (max(|g_y - target| - 0.025, 0)/0.08)^2, cost 2x/(sqrt(1+x)+1) on level support inside the same gate. About 0.6/s for a 2.5 degree outward roll at the 8.2 degree target, 0.4/s for a level body.
- upright: on flat support the roll reference is the target (level otherwise); turn_posture: the loaded-camber allowance 0.105 grows by |target|.
- All three ramp in with the v41-v44 pressure (`zero_schedule.post_v40_ramp`, updates 4000-10000 from the objective origin); ramp 0 is the v40 objective exactly.

Metrics `Metrics/base_velocity/bank_{exposure,lean,target,error}_s`: fully gated level arcs with |vx wz| >= 1 m/s^2; mean lean toward the centre = bank_lean_s / bank_exposure_s (target before the ramp). Observations, actions, networks, PD gains, commands and the other 42 reward terms are unchanged. v44z checkpoints need an explicit objective migration (identifier only, origin kept). Code checks show the change in reward pressure only; whether the policy leans, keeps four wheels loaded and its hips straight is decided by the MuJoCo gate.

## Left-right clearance, stair progress and stair surge (v46)

Basis (MuJoCo, v45 model_7400-18800, v40 model_36000):
- Slope descents (grade 0.3-0.4, 1.0-2.0 m/s): front hips 0.13-0.39 rad inward and the FL/FR calf hubs (wheel-motor housings) in contact (-0.2 to -1.2 mm). leg_clearance does not price left-right pairs and hip_alignment kept only 0.20 of its weight on slope tiles. model_18800 also touched the left and right hip motors on flat ground at 2.5 m/s and -1.5 m/s (hips splayed about 0.35-0.4 rad).
- Fast climbs (2.0 m/s, 2 m run-up, risers 0.10-0.22 m): 20/20 full climbs at v40 model_36000 and v45 model_8000, 12-14/20 at model_16000-18800, which hit the first riser, pitched 24-40 degrees and then held the wheels near zero speed for the rest of the replay. Training stall share of stair time rose from 2.0% to 3.9%.
- First riser at 0.5-1.0 m/s: speed surges to 1.25-1.50 (0.5 m/s) and 1.1-1.25 (1.0 m/s) times the command; first-step pitch grew from 16-26 degrees (model_7400) to 20-34 degrees (model_18800).

Change (all ramped with `zero_schedule.post_v40_ramp`, updates 4000-10000 from the objective origin; ramp 0 is the v40 objective exactly):
- lateral_clearance (-2.0, new, `objectives/lateral_clearance.py`): calf hub to calf hub (margin 50 mm, scale 25 mm) and hip motor to hip motor (6 mm, 4 mm) for the front and rear pairs, URDF cylinders from joint positions; pseudo-Huber per pair. Ordinary motion keeps >= 75 mm and >= 9.3 mm, so it is silent there.
- hip_alignment: slope tiles share the stair straight-translation weight 0.80 (grip-gated as on stairs).
- stair_progress: f(p) = p (1 + k)/(|p| + k), k = 0.20 (knee): odd, f(+-1) = +-1, 0.40 at p = 0.1, 0.72 at p = 0.3.
- stair_surge (-1.0, new, `objectives/stair_surge.py`): along-command speed above |c| + 0.10 m/s (scale 0.15) and pitch rate above 1.5 rad/s (scale 1.5, weight 0.5, faded out between 1.0 and 1.5 m/s commands) on stair and slope tiles.

Metrics `Metrics/base_velocity/lat_clear_{exposure,near,contact,front_hub_near,hip_contact}_s` and `Metrics/base_velocity/surge_{exposure,over,rate}_s`. Observations, actions, network, PD, commands and the other 43 terms are unchanged. v45 checkpoints need an explicit objective migration (identity only, origin kept). Code checks show only that the reward pressure changed; contacts, stalls and surges are judged by the MuJoCo gates.

## Licenses and local files

See [LICENSE](LICENSE) and `docs/licenses/`. Local tests, checkpoints, replay datasets and logs stay outside Git. The active simulation assets are included under `resources/d2w_runtime/`.

## License

Kinatric-owned software and firmware contributions are licensed under **GPL-3.0-or-later**. Kinatric-owned robot hardware designs and associated manufacturing documentation are licensed under **CERN-OHL-W-2.0**, subject to the file coverage in [LICENSING.md](LICENSING.md). Third-party material retains its original licenses and attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Both full license texts are included in [licenses/](licenses/). Kinatric-owned trained policy weights are also GPL-3.0-or-later; see the coverage table and provenance requirements.

PCB designs and PCB source files are proprietary and excluded from the hardware license grant. Native CAD part and assembly files remain private; published mechanical files are exports. See [LICENSING.md](LICENSING.md) for coverage.
