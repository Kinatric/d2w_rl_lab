"""Yaw-rate precision while translating straight on stairs and slopes (v35).

The yaw tracking reward is lenient near zero error (std 0.5 rad/s), and the
planar tracking is evaluated in the current heading frame, so a slow heading
drift during a straight stair traversal is almost free. This term prices the
measured world-vertical yaw rate against the command only where that drift
matters and where no other term already governs it:

* stairs and slope tiles (the stair_rolling_station surface);
* a translation command (zero at rest, where parking_hold applies);
* no turn request (the complement of turn_activation, so every level-turn
  term keeps its full freedom to step and reposition).

It is a velocity-only cost: no pose, heading anchor, joint target or action
change. The gate uses commands, never achieved motion. A linear tail keeps
riser impacts and push recovery bounded. The weight is ramped in from the
first PPO update of the objective so a migrated policy is not jolted.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, terrain_masks, turn_activation

STAIR_SLOPE_TERRAINS = ('slope_up', 'slope_down', 'rough_slope')


def stair_slope_surface(env, stairs=None):
    """Stairs plus slope tiles, the same surface as stair_rolling_station."""
    from d2w_rl_lab.utils.terrains import get_terrain_masks

    if stairs is None:
        _, stairs = terrain_masks(env)
    masks = get_terrain_masks(env)
    surface = stairs
    for name in STAIR_SLOPE_TERRAINS:
        surface = surface | masks.get(name, torch.zeros_like(stairs))
    return surface


def straight_translation_gate(command):
    """1 for straight translation, 0 at rest and in turns (command based)."""
    translating = (command[:, :2].norm(dim=-1) / .20).clamp(0., 1.)
    return translating * (1. - turn_activation(command))


def yaw_rate_precision_cost(error, tolerance, scale):
    """Quadratic just above the tolerance, linear for large transients."""
    squared = ((error.abs() - tolerance).clamp_min(0.) / scale).square()
    return 2. * squared / (torch.sqrt(1. + squared) + 1.)


class StairYawPrecision(ManagerTermBase):
    """Measured yaw-rate error during straight stair/slope translation."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self._params = (float(params.get('tolerance', .02)), float(params.get('scale', .08)),
                        int(params.get('ramp_updates', 1500)))
        tolerance, scale, ramp_updates = self._params
        if (not math.isfinite(tolerance) or tolerance < 0. or not math.isfinite(scale)
                or scale <= 0. or ramp_updates < 0):
            raise ValueError('Stair yaw precision needs tolerance >= 0, scale > 0 and ramp >= 0')
        self._dt = float(env.step_dt)
        self._origin_step = 0
        self._ramp_steps = 0
        # Until the runner binds the objective origin, ramp from step zero.
        steps = int(getattr(env.cfg.commands.base_velocity, 'num_steps_per_iter', 24))
        self.bind_schedule(0, steps)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def bind_schedule(self, origin_update, steps_per_update):
        """Start the weight ramp at the first PPO update of this objective."""
        origin_update, steps_per_update = int(origin_update), int(steps_per_update)
        if steps_per_update < 1 or origin_update < 0:
            raise ValueError('Stair yaw schedule needs a nonnegative origin and positive rollout length')
        self._origin_step = origin_update * steps_per_update
        self._ramp_steps = self._params[2] * steps_per_update

    def ramp(self, step):
        if self._ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._ramp_steps, 0.), 1.)

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # CommandTerm.reset publishes the episode mean of each tensor and then
        # zeros it for the reset rows. Exposure is kept separately so the mean
        # absolute yaw-rate error is abs_error / exposure for every surface.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return False
        zeros = self._last_value
        self._metrics = {}
        for surface in ('stair', 'flat'):
            for name in ('exposure_s', 'yaw_abs_error_rad', 'yaw_over_0p10_s'):
                key = f'{surface}_straight_{name}'
                self._metrics[key] = torch.zeros_like(zeros)
                term.metrics[key] = self._metrics[key]
        return True

    @torch.no_grad()
    def __call__(self, env, tolerance=.02, scale=.08, ramp_updates=1500):
        if (float(tolerance), float(scale), int(ramp_updates)) != self._params:
            raise ValueError('Stair yaw precision parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        command = _command(env)
        # World vertical axis, the same yaw rate that track_ang_vel_z scores.
        error = env.scene['robot'].data.root_ang_vel_w.torch[:, 2] - command[:, 2]
        gate = straight_translation_gate(command)
        flat, stairs = terrain_masks(env)
        surface = stair_slope_surface(env, stairs)
        cost = yaw_rate_precision_cost(error, self._params[0], self._params[1])
        # Nonfinite state propagates, as in the tracking terms, so the
        # rollout finite-value checks still see it.
        value = self.ramp(step) * surface * gate * cost

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(error) & torch.isfinite(gate)
            safe_gate = torch.where(finite, gate, 0.)
            abs_error = torch.where(finite, error.abs(), 0.)
            for prefix, mask in (('stair', surface), ('flat', flat)):
                weight = mask * safe_gate * self._dt
                self._metrics[f'{prefix}_straight_exposure_s'].add_(weight)
                self._metrics[f'{prefix}_straight_yaw_abs_error_rad'].add_(weight * abs_error)
                self._metrics[f'{prefix}_straight_yaw_over_0p10_s'].add_(weight * (abs_error > .10))
        self._last_step = step
        self._last_value = value
        return value.clone()


def heading_drift_update(drift, error, gate, dt, tau):
    """Leaky heading-error integral (rad) while the gate is open; reset when shut.

    drift' = drift * exp(-dt/tau) + error * dt. A constant yaw-rate bias b
    settles at b * tau; a zero-mean oscillation of amplitude A at f Hz stays
    near A / (2 pi f). Rows with a nonfinite error or gate restart at zero.
    """
    if dt <= 0. or tau <= 0.:
        raise ValueError('Heading drift needs dt > 0 and tau > 0')
    finite = torch.isfinite(error) & torch.isfinite(gate)
    leaked = drift * math.exp(-dt / tau) + torch.where(finite, error, 0.) * dt
    return torch.where(finite & (gate > 0.), leaked, 0.)


class HeadingDrift(ManagerTermBase):
    """Accumulated heading drift during straight translation (v38).

    stair_yaw_precision prices the instantaneous yaw-rate error with a 0.02
    rad/s tolerance and an 0.08 rad/s scale. A persistent 0.05 rad/s bias
    costs little there, yet turns the robot by 29 degrees in 10 s. This term
    prices the leaky integral of the same error (tau 1.5 s), so a systematic
    bias costs quadratically while zero-mean oscillation from stepping and
    riser impacts stays inside the deadband:

        2x/(sqrt(1+x)+1),  x = ((|drift| - 0.03) / 0.06)^2

    It is gated by straight translation (commands, not motion) and is reset
    whenever that gate closes, so turns and parking are untouched. Stairs and
    slopes have full weight; other surfaces ``flat_weight``. Ramped in over
    ``ramp_updates`` PPO updates from the objective origin. No pose anchor,
    observation or action change.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self._params = (float(params.get('tau_s', 1.5)), float(params.get('deadband', .03)),
                        float(params.get('scale', .06)), float(params.get('flat_weight', .5)),
                        int(params.get('ramp_updates', 1000)))
        tau, deadband, scale, flat_weight, ramp_updates = self._params
        if (not all(math.isfinite(x) for x in (tau, deadband, scale, flat_weight)) or tau <= 0.
                or deadband < 0. or scale <= 0. or not 0. <= flat_weight <= 1. or ramp_updates < 0):
            raise ValueError('Heading drift needs tau > 0, deadband >= 0, scale > 0, flat_weight in [0, 1], ramp >= 0')
        self._dt = float(env.step_dt)
        self._origin_step = 0
        self._ramp_steps = 0
        steps = int(getattr(env.cfg.commands.base_velocity, 'num_steps_per_iter', 24))
        self.bind_schedule(0, steps)
        self.drift = torch.zeros(env.num_envs, device=env.device)
        self._last_step = None
        self._last_value = torch.zeros_like(self.drift)
        self._metrics = None

    def bind_schedule(self, origin_update, steps_per_update):
        """Start the weight ramp at the first PPO update of this objective."""
        origin_update, steps_per_update = int(origin_update), int(steps_per_update)
        if steps_per_update < 1 or origin_update < 0:
            raise ValueError('Heading drift schedule needs a nonnegative origin and positive rollout length')
        self._origin_step = origin_update * steps_per_update
        self._ramp_steps = self._params[4] * steps_per_update

    def ramp(self, step):
        if self._ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._ramp_steps, 0.), 1.)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.drift[ids] = 0.
        self._last_value[ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums. Mean |drift| = drift_abs_rad_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for surface in ('stair', 'flat'):
            for name in ('exposure_s', 'drift_abs_rad_s', 'drift_over_0p10_s'):
                key = f'heading_{surface}_{name}'
                self._metrics[key] = torch.zeros_like(self.drift)
                term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, tau_s=1.5, deadband=.03, scale=.06, flat_weight=.5, ramp_updates=1000):
        if (float(tau_s), float(deadband), float(scale), float(flat_weight), int(ramp_updates)) != self._params:
            raise ValueError('Heading drift parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        command = _command(env)
        error = env.scene['robot'].data.root_ang_vel_w.torch[:, 2] - command[:, 2]
        gate = straight_translation_gate(command)
        self.drift.copy_(heading_drift_update(self.drift, error, gate, self._dt, self._params[0]))
        flat, stairs = terrain_masks(env)
        surface = stair_slope_surface(env, stairs)
        cost = yaw_rate_precision_cost(self.drift, self._params[1], self._params[2])
        value = self.ramp(step) * torch.where(surface, 1., self._params[3]) * gate * cost
        # The stored drift is always finite; a nonfinite step still surfaces.
        value = torch.where(torch.isfinite(error), value, torch.full_like(value, torch.nan))

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            safe_gate = torch.where(torch.isfinite(gate) & torch.isfinite(error), gate, 0.)
            magnitude = self.drift.abs()
            for prefix, mask in (('stair', surface), ('flat', flat)):
                weight = mask * safe_gate * self._dt
                self._metrics[f'heading_{prefix}_exposure_s'].add_(weight)
                self._metrics[f'heading_{prefix}_drift_abs_rad_s'].add_(weight * magnitude)
                self._metrics[f'heading_{prefix}_drift_over_0p10_s'].add_(weight * (magnitude > .10))
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['HeadingDrift', 'StairYawPrecision', 'heading_drift_update', 'stair_slope_surface',
           'straight_translation_gate', 'yaw_rate_precision_cost']
