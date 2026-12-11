"""Four-wheel support once a zero command has settled (v41).

v40 MuJoCo replays (model_18000, 29600 and 36000; wheel mu 0.8, flat ground)
reproduced the hardware report that a diagonal pair (FR+RL) lifts when the
policy takes over from standing and when the command returns to zero after a
turn:

* turn 0.5 m/s + 1.0 rad/s for 3 s, then zero: RL stayed below 3 N of load
  for 3.6 s of the 4 s stop and FR unloaded every ~0.6 s; base height rose
  to 0.416 m (model_36000);
* turn 0 + 1.0 rad/s, then zero: FR and RL lifted 1.0-1.2 s (model_36000);
  after -1.0 rad/s FL kept stepping at ~2 Hz for 4 s (model_29600);
* standing start with +-0.1 rad joint offsets: RL lifted for 3.5 s
  (model_18000).

The turning gait is a diagonal trot; the stop freezes it with one pair up.
Nothing in the v40 objective prices an unloaded wheel at rest:
parking_hold prices base motion and flat_rolling_stance the horizontal
wheel geometry, both of which a three-wheel stance satisfies.

parked_support prices unloaded wheels under an exact-zero command after a
settling grace (0.25 s, full at 0.60 s), on every terrain:

    d_i = clamp((12 N - F_i) / 12 N, 0, 1),  cost = 0.5 mean(d) + 0.5 max(d)

F_i is the upward ground contact force of wheel i. One lifted wheel costs
0.625 per second before the reward weight, a diagonal pair 0.75 and flight
1.0 (0.94, 1.13 and 1.5 per second at weight -1.5). A re-centering step
inside the grace is free and a short one afterwards is cheap; holding a
wheel up is not. Reward-side only; no observation, action or network change.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, _wheel_contact_tensors
from .zero_schedule import post_v40_ramp

WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')


def parked_support_math(load, quiet, age, grace=.25, full=.60, threshold=12.):
    """Returns (cost [N], deficit [N,4], ramp [N]). load [N,4] newtons."""
    if not (0. <= grace < full) or threshold <= 0.:
        raise ValueError('Parked support needs 0 <= grace < full and threshold > 0')
    deficit = ((threshold - load) / threshold).clamp(0., 1.)
    per = .5 * deficit.mean(-1) + .5 * deficit.amax(-1)
    ramp = ((age - grace) / (full - grace)).clamp(0., 1.)
    ramp = torch.where(quiet, ramp, torch.zeros_like(ramp))
    return ramp * per, deficit, ramp


class ParkedSupport(ManagerTermBase):
    """Unloaded-wheel cost after a zero command settles, with exposure metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        self._sensor_names = tuple(cfg.params['sensor_names'])
        robot = env.scene[self._name]
        ids = (list(range(len(robot.body_names)))[asset.body_ids]
               if isinstance(asset.body_ids, slice) else list(asset.body_ids))
        self._body_names = tuple(robot.body_names[i] for i in ids)
        if self._body_names != WHEEL_BODIES:
            raise ValueError('Parked support requires the four canonical wheel bodies in order')
        params = cfg.params
        self._params = tuple(float(params.get(k, d)) for k, d in
                             (('grace', .25), ('full', .60), ('threshold', 12.)))
        grace, full, threshold = self._params
        if not all(math.isfinite(x) for x in self._params) or not (0. <= grace < full) or threshold <= 0.:
            raise ValueError('Parked support needs finite 0 <= grace < full and threshold > 0')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them. Share of settled parking
        # time with any wheel below 12 N = unloaded_s / exposure_s; mean
        # number of unloaded wheels = wheels_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        # v42: the v41 log held parked_unloaded at about 50% on all terrains
        # while flat MuJoCo stops were 0 s. The flat_* pair restricts the same
        # measure to level support (flat tiles and certified stair landings).
        for name in ('exposure_s', 'unloaded_s', 'wheels_s', 'flat_exposure_s', 'flat_unloaded_s'):
            key = f'parked_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, grace=.25, full=.60, threshold=12.):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or (float(grace), float(full), float(threshold)) != self._params):
            raise ValueError('Parked support parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        _, forces = _wheel_contact_tensors(env, self._body_names, self._sensor_names)
        finite = torch.isfinite(forces).all(dim=(1, 2, 3))
        load = torch.where(torch.isfinite(forces), forces, 0.)[..., 2].clamp_min(0.).sum(-1)
        quiet = _command(env).abs().amax(-1) < 1.e-6
        age = env.command_manager.get_term('base_velocity').quiet_age
        cost, deficit, ramp = parked_support_math(load, quiet, age, *self._params)
        # Nonfinite contact data propagates so the rollout finite-value checks see it.
        # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
        value = post_v40_ramp(env) * torch.where(finite, cost, torch.full_like(cost, torch.nan))
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            w = (finite & (ramp >= 1.)).to(cost.dtype) * self._dt
            low = (load < self._params[2]) & finite[:, None]
            self._metrics['parked_exposure_s'].add_(w)
            self._metrics['parked_unloaded_s'].add_(w * low.any(-1).to(cost.dtype))
            self._metrics['parked_wheels_s'].add_(w * low.sum(-1).to(cost.dtype))
            w_flat = w * env.command_manager.get_term('base_velocity').level_support.to(cost.dtype)
            self._metrics['parked_flat_exposure_s'].add_(w_flat)
            self._metrics['parked_flat_unloaded_s'].add_(w_flat * low.any(-1).to(cost.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


# v44: wheel velocity targets under a settled zero command on level support.
# MuJoCo replays of v42r1 model_50000 and v43 model_54000-58000 (flat, mu 0.8)
# rolled 6-11 cm in 5 s of zero command after standing or after 0.5-2 m/s:
# the policy held wheel targets of -0.10 to -0.26 rad/s on all four wheels
# (model_50000: +0.12/+0.32 front against -0.51/-0.45 rear). The wheel joints
# have no friction, so any target rolls the robot. parking_hold prices the
# measured base velocity (its Isaac log was still -0.29 per episode at v43
# update 58000); this term prices the command itself:
#
#     x_i = max(|5 a_i| - 0.05 rad/s, 0) / 0.25 rad/s,
#     cost = mean_i 2 x_i^2 / (sqrt(1 + x_i^2) + 1)
#
# ramped in between 0.60 s and 1.20 s of exact-zero command (braking from
# 2 m/s keeps its targets), only on level support: on stairs and slopes the
# wheels must hold torque (velocity control, KD 0.6 N m s/rad), which takes
# a nonzero target. model_58000 (-0.23, -0.26, -0.14, -0.15 rad/s) costs
# 0.33 before the weight; 0.1 rad/s on every wheel costs 0.04.
WHEEL_ACTION_COLUMNS = (3, 7, 11, 15)


def parked_wheel_target_math(target, quiet, age, level, grace=.60, full=1.20, deadband=.05, scale=.25):
    """Returns (cost [N], ramp [N]). target [N,4] wheel velocity targets in rad/s."""
    if not (0. <= grace < full) or deadband < 0. or scale <= 0.:
        raise ValueError('Parked wheel target needs 0 <= grace < full, deadband >= 0 and scale > 0')
    x = (target.abs() - deadband).clamp_min(0.) / scale
    per = (2. * x.square() / (torch.sqrt(1. + x.square()) + 1.)).mean(-1)
    ramp = ((age - grace) / (full - grace)).clamp(0., 1.)
    ramp = torch.where(quiet & level, ramp, torch.zeros_like(ramp))
    return ramp * per, ramp


class ParkedWheelTarget(ManagerTermBase):
    """Wheel velocity-target cost after a zero command settles on level support."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from d2w_rl_lab.assets.d2w_metadata import D2W_CANONICAL_JOINT_ORDER, D2W_WHEEL_INDICES
        if tuple(D2W_WHEEL_INDICES) != WHEEL_ACTION_COLUMNS or len(D2W_CANONICAL_JOINT_ORDER) != 16:
            raise ValueError('Parked wheel target requires the canonical 16-joint action with wheels at 3, 7, 11, 15')
        params = cfg.params
        self._term_name = str(params.get('action_term', 'joint_pos'))
        self._params = tuple(float(params.get(k, d)) for k, d in
                             (('grace', .60), ('full', 1.20), ('deadband', .05), ('scale', .25)))
        grace, full, deadband, scale = self._params
        if (not all(math.isfinite(x) for x in self._params) or not (0. <= grace < full)
                or deadband < 0. or scale <= 0.):
            raise ValueError('Parked wheel target needs finite 0 <= grace < full, deadband >= 0 and scale > 0')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums over settled level parking (ramp = 1): mean |target|
        # in rad/s = target_s / exposure_s; share of that time with any wheel
        # target above 0.10 rad/s = biased_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'target_s', 'biased_s'):
            key = f'parked_wheel_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    def _targets(self, env):
        term = env.action_manager.get_term(self._term_name)
        processed = term.processed_actions
        processed = getattr(processed, 'torch', processed)
        return processed[:, list(WHEEL_ACTION_COLUMNS)]

    @torch.no_grad()
    def __call__(self, env, action_term='joint_pos', grace=.60, full=1.20, deadband=.05, scale=.25):
        if (str(action_term) != self._term_name
                or (float(grace), float(full), float(deadband), float(scale)) != self._params):
            raise ValueError('Parked wheel target parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        target = self._targets(env)
        finite = torch.isfinite(target).all(-1)
        safe = torch.where(torch.isfinite(target), target, 0.)
        command = env.command_manager.get_term('base_velocity')
        quiet = _command(env).abs().amax(-1) < 1.e-6
        cost, ramp = parked_wheel_target_math(safe, quiet, command.quiet_age, command.level_support, *self._params)
        # Nonfinite actions propagate so the rollout finite-value checks see them.
        # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
        value = post_v40_ramp(env) * torch.where(finite, cost, torch.full_like(cost, torch.nan))
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            w = (finite & (ramp >= 1.)).to(cost.dtype) * self._dt
            self._metrics['parked_wheel_exposure_s'].add_(w)
            self._metrics['parked_wheel_target_s'].add_(w * safe.abs().mean(-1))
            self._metrics['parked_wheel_biased_s'].add_(w * (safe.abs() > .10).any(-1).to(cost.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['ParkedSupport', 'ParkedWheelTarget', 'parked_support_math', 'parked_wheel_target_math']
