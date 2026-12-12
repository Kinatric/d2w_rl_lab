"""Four-wheel support while rolling straight, in gentle arcs and at speed (v42).

v40 MuJoCo replays on flat ground (wheel mu 0.8 and 0.4, arcs of radius
0.5-4 m at 0.5-2 m/s) measured how often a wheel dropped below 5 N for two or
more control steps:

* model_36000: 3-6 lifts per second at R = 4 m and 6-14 per second at
  1.5-2 m/s, with yaw tracking 0.5-0.85 of the request at 2 m/s;
* model_41200: no lifts at R = 4 m but almost no turning (0.04-0.14 of the
  requested yaw rate), and 6-14 lifts per second at 1.5-2 m/s.

The turn stepping incentives (turn_relocation, idle, chatter,
turn_participation and the rolling_slip scrub tail) now apply only to tight
turns (rewards.STEP_TURN_RADIUS_M). Nothing priced a lifted wheel while
rolling, so a stepping habit learned in tight turns stayed free in arcs and
at speed. rolling_support prices it:

    d_i = clamp((12 N - F_i) / 12 N, 0, 1),   cost = gate * 0.5 (mean(d) + max(d))

with F_i the upward contact load of wheel i (the parked_support measure) and

    moving  = clamp((|vx| - 0.15) / 0.15, 0, 1)
    lateral = 1 - clamp((|vy| - 0.10) / 0.20, 0, 1)     sideways steps stay free
    fast    = clamp((|vx| - 0.80) / 0.40, 0, 1)
    gate    = level_support * moving * lateral * max(1 - tight_turn_gate, fast)

so a request of |vx| >= 0.3 m/s along a turn radius >= 0.9 m, or any
|vx| >= 1.2 m/s, needs four loaded wheels on level support (flat tiles and
certified stair landings). Pivots, tight slow turns, sideways steps, stairs,
slopes and rough tiles are unchanged. One wheel held up costs 0.625 per
second before the weight. At the v42 lateral-acceleration limit (2.5 m/s^2)
the inner wheels keep about 20 N each from static load transfer, so a correct
high-speed turn costs nothing. Reward-side only; no observation, action or
network change. arc_yaw_precision (rewards.py) shares the gate.

v43: weight -1.0 -> -2.0, and rolling_turn_balance below.

rolling_turn_balance (v43)
--------------------------
The 20 N figure above holds for a rigid body with equal axle loads. The
v42r1 policy (model_50000, MuJoCo, mu 0.8) instead carried 42/39/58/56 N
(FL/FR/RL/RR) rolling straight at 2 m/s and, in left arcs at 2 m/s with
1.0-1.25 rad/s, 14-23 N on the inner front wheel against 60-92 N on the outer
front, rolled 0.06 rad outward and lifted the inner front wheel 5-9 cm for
0.2-0.5 s at 1.5-3 Hz while tracking 0.73 of the yaw rate. A wheel below
12 N for part of a cycle cost little in rolling_support, and nothing priced
the load transfer that leads to it. Lateral transfer is m a h / track
(about 53 N per side at 2.5 m/s^2, h 0.42 m, track 0.39 m), carried mostly by
the light front axle; leaning into the turn, lowering the body or moving the
support under the center of mass reduce it. This term prices the lightest
wheel's share of the mean wheel load:

    s = min_i F_i / mean_i F_i,   cost = gate * clamp((0.5 - s) / 0.5, 0, 1)
    gate = level_support * rolling_gate * turn_activation

so it is zero above half the mean load, 1 for a lifted wheel, and silent when
rolling straight, in pivots, tight slow turns, lateral steps, on stairs and
slopes. Turning less also lowers the transfer; arc_yaw_precision (weight
-1.0 in v43) and track_ang_vel_z price that. Reward-side only.

F_i is the upward load low-passed over tau = 0.1 s (first-order, reset to the
current load at the first step of an episode). v42r1 logged a wheel below 12 N
in 61% of fully gated rolling time and 41% of settled parking on level
support, while MuJoCo replays of the same checkpoint rolled straight and
parked on four loaded wheels. Contact-force chatter of the training contact
sensor cannot be separated from a real diagonal twist in those logs; the
filter keeps one-substep dropouts from saturating the cost while 0.2-0.5 s
lifts still read as lifts. rolling_straight_{exposure,light}_s log the same
filtered share while rolling straight (no cost) to tell the two apart.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, _wheel_contact_tensors, rolling_gate, turn_activation
from .zero_schedule import post_v40_ramp

WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')


def rolling_support_math(load, gate, threshold=12.):
    """Returns (cost [N], deficit [N,4]). load [N,4] newtons, gate [N] in [0,1]."""
    if threshold <= 0.:
        raise ValueError('Rolling support needs threshold > 0')
    deficit = ((threshold - load) / threshold).clamp(0., 1.)
    return gate * .5 * (deficit.mean(-1) + deficit.amax(-1)), deficit


BALANCE_SHARE = .5
BALANCE_TAU_S = .10


def rolling_turn_balance_math(load, gate, share=BALANCE_SHARE):
    """Returns (cost [N], min_share [N]). load [N,4] newtons, gate [N] in [0,1]."""
    if not 0. < share <= 1.:
        raise ValueError('Rolling turn balance needs 0 < share <= 1')
    min_share = load.amin(-1) / load.mean(-1).clamp_min(1.)
    deficit = ((share - min_share) / share).clamp(0., 1.)
    return gate * deficit, min_share


def _canonical_wheels(cfg, env, what):
    asset = cfg.params['asset_cfg']
    robot = env.scene[asset.name]
    ids = (list(range(len(robot.body_names)))[asset.body_ids]
           if isinstance(asset.body_ids, slice) else list(asset.body_ids))
    names = tuple(robot.body_names[i] for i in ids)
    if names != WHEEL_BODIES:
        raise ValueError(f'{what} requires the four canonical wheel bodies in order')
    return asset.name, names


def _upward_load(env, body_names, sensor_names):
    """Upward wheel load [N,4] (newtons) and a finite-data mask [N]."""
    _, forces = _wheel_contact_tensors(env, body_names, sensor_names)
    finite = torch.isfinite(forces).all(dim=(1, 2, 3))
    load = torch.where(torch.isfinite(forces), forces, 0.)[..., 2].clamp_min(0.).sum(-1)
    return load, finite


class RollingSupport(ManagerTermBase):
    """Unloaded-wheel cost while rolling on level support, with exposure metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._name, self._body_names = _canonical_wheels(cfg, env, 'Rolling support')
        self._sensor_names = tuple(cfg.params['sensor_names'])
        self._threshold = float(cfg.params.get('threshold', 12.))
        if not math.isfinite(self._threshold) or self._threshold <= 0.:
            raise ValueError('Rolling support needs a finite threshold > 0')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums, logged by CommandTerm.reset like parked_*:
        # share of fully gated rolling time with any wheel below 12 N =
        # rolling_unloaded_s / rolling_exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'unloaded_s', 'wheels_s'):
            key = f'rolling_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, threshold=12.):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or float(threshold) != self._threshold):
            raise ValueError('Rolling support parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        load, finite = _upward_load(env, self._body_names, self._sensor_names)
        level = env.command_manager.get_term('base_velocity').level_support
        gate = rolling_gate(_command(env)) * level.to(load.dtype)
        cost, _ = rolling_support_math(load, gate, self._threshold)
        # Nonfinite contact data propagates so the rollout finite-value checks see it.
        # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
        value = post_v40_ramp(env) * torch.where(finite, cost, torch.full_like(cost, torch.nan))
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            w = (finite & (gate >= 1.)).to(cost.dtype) * self._dt
            low = (load < self._threshold) & finite[:, None]
            self._metrics['rolling_exposure_s'].add_(w)
            self._metrics['rolling_unloaded_s'].add_(w * low.any(-1).to(cost.dtype))
            self._metrics['rolling_wheels_s'].add_(w * low.sum(-1).to(cost.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


class RollingTurnBalance(ManagerTermBase):
    """v43 lightest-wheel load share in rolling turns on level support, with metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._name, self._body_names = _canonical_wheels(cfg, env, 'Rolling turn balance')
        self._sensor_names = tuple(cfg.params['sensor_names'])
        self._share = float(cfg.params.get('share', BALANCE_SHARE))
        if not math.isfinite(self._share) or not 0. < self._share <= 1.:
            raise ValueError('Rolling turn balance needs 0 < share <= 1')
        self._tau = float(cfg.params.get('tau_s', BALANCE_TAU_S))
        if not math.isfinite(self._tau) or self._tau < 0.:
            raise ValueError('Rolling turn balance needs a finite tau_s >= 0')
        self._dt = float(env.step_dt)
        self._alpha = 1. if self._tau == 0. else min(1., self._dt / self._tau)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._load = torch.zeros(env.num_envs, 4, device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        self._last_value[rows] = 0.
        self._fresh[rows] = True

    def _register_metrics(self, env):
        # Per-episode sums over fully gated rolling-turn time (|wz| >= 0.2
        # rad/s): mean lightest-wheel share = rolling_turn_share_s /
        # rolling_turn_exposure_s; light share = rolling_turn_light_s / exposure.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        names = [f'rolling_turn_{n}' for n in ('exposure_s', 'light_s', 'share_s')]
        names += [f'rolling_straight_{n}' for n in ('exposure_s', 'light_s')]
        for key in names:
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, share=BALANCE_SHARE, tau_s=BALANCE_TAU_S):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or float(share) != self._share or float(tau_s) != self._tau):
            raise ValueError('Rolling turn balance parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        raw, finite = _upward_load(env, self._body_names, self._sensor_names)
        # Low-pass only finite readings; a nonfinite step keeps the filter state.
        update = finite[:, None]
        start = (self._fresh & finite)[:, None]
        filtered = torch.where(start, raw, self._load + self._alpha * (raw - self._load))
        self._load = torch.where(update, filtered, self._load)
        self._fresh = self._fresh & ~finite
        load = self._load
        command = _command(env)
        level = env.command_manager.get_term('base_velocity').level_support.to(load.dtype)
        rolling = rolling_gate(command) * level
        activation = turn_activation(command)
        gate = rolling * activation
        cost, min_share = rolling_turn_balance_math(load, gate, self._share)
        # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
        value = post_v40_ramp(env) * torch.where(finite, cost, torch.full_like(cost, torch.nan))
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            w = (finite & (gate >= 1.)).to(cost.dtype) * self._dt
            safe = torch.where(finite, min_share, 0.)
            light = (safe < self._share).to(cost.dtype)
            self._metrics['rolling_turn_exposure_s'].add_(w)
            self._metrics['rolling_turn_light_s'].add_(w * light)
            self._metrics['rolling_turn_share_s'].add_(w * safe.clamp(0., 2.))
            straight = (finite & (rolling >= 1.) & (activation <= 0.)).to(cost.dtype) * self._dt
            self._metrics['rolling_straight_exposure_s'].add_(straight)
            self._metrics['rolling_straight_light_s'].add_(straight * light)
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['RollingSupport', 'RollingTurnBalance', 'rolling_gate', 'rolling_support_math',
           'rolling_turn_balance_math']
