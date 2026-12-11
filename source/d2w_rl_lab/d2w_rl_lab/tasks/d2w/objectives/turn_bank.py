"""Banked rolling turns: lean into the arc on level support (v45).

The body roll that the policies settle into is the opposite of a good turn.
MuJoCo replays (flat ground, mu 0.8, 0.6-2 m/s at 1-1.6 rad/s) of v40
model_10000/36000 and v44z model_4000-5800 all rolled 1-4 degrees away from the
turn centre, and the inner wheels carried 25-40% of the load at 1-2 m/s. v44z
model_5800 lifted every wheel 2-3 times per second by 1.5-3 cm and turned the
outer rear hip 0.24-0.37 rad toward the turn centre (rear axle 7-16 cm inward,
front axle 5-10 cm outward); rolling straight it lifted none.

In a steady arc the ground force on the wheels tilts by atan(a / g) toward the
centre (a = vx * wz, at most 2.5 m/s^2 = 14 degrees by the command limit).
Legs held vertical must carry that sideways force through the hip motors, and
the lateral load transfer ratio is (2h / w)(a / g cos(phi) - sin(phi)) for a
lean phi into the turn (Eisman et al. 2026: active roll on a wheeled quadruped reduced the
mean ratio by up to 44%; h 0.42 m and w 0.39 m here). Leaning the body with the
legs square to it shifts the centre of mass inward over the wheels and points
the legs along the ground force. Offsetting the calf/thigh targets of v44z
model_5800 (inner legs 0.18 rad shorter in calf, outer longer, no retraining)
to an 8-11 degree lean at 1.5 m/s and 1.6 rad/s raised the inner load share
from 0.27 to 0.41 and the lightest wheel from 24 to 38 N, and the outer rear
hip settled from 0.35 to 0.12 rad. The stepping habit stayed: that part is for
rolling_support and rolling_turn_balance to train.

Target (rewards.turn_bank_target): sin of 0.6 * atan(|vx wz| / g), at most
0.15 rad (8.6 degrees), toward the centre of the requested arc, times
rolling_gate * turn_activation. Cost on level support:

    e = |g_y - ramp * target|,  x = (max(e - 0.025, 0) / 0.08)^2,
    cost = ramp * gate * 2x / (sqrt(1 + x) + 1),
    gate = level_support * rolling_gate * turn_activation

with g_y the projected-gravity y component (sin of the lean, + = body +y side
down) and ramp = zero_schedule.post_v40_ramp. About 0.6/s after the -0.25
weight for a 2.5 degree outward roll at the full 8.2 degree target (1.5 m/s,
1.6 rad/s), 0.4/s for a level body, 0.05/s at 2 degrees past the 1.4 degree
deadband. upright uses the same
reference on flat support, and turn_posture widens its loaded-camber allowance
by |ramp * target|. Pivots, tight slow turns, sideways steps, straight rolling,
stairs, slopes and rough tiles are unchanged. Reward-side only; no
observation, action or network change.

Metrics (per-episode sums over fully gated time with |vx wz| >= 1 m/s^2,
logged as Metrics/base_velocity/bank_*): exposure_s, lean_s (signed lean toward
the turn centre, rad s), target_s (full target before the ramp, rad s), error_s
(|lean - full target|, rad s). Mean lean = bank_lean_s / bank_exposure_s; like
the other term metrics they are computed before the ramp.
"""
import math

import torch
from isaaclab.managers import ManagerTermBase

from .rewards import _command, rolling_gate, turn_activation, turn_bank_target
from .zero_schedule import post_v40_ramp

TURN_BANK_DEADBAND = .025
TURN_BANK_SCALE = .08
TURN_BANK_METRIC_ACCEL = 1.


def turn_bank_math(gravity_y, target, gate, deadband=TURN_BANK_DEADBAND, scale=TURN_BANK_SCALE):
    """Returns cost [N]. gravity_y, target (projected-gravity y units) and gate [N]."""
    if not (math.isfinite(deadband) and math.isfinite(scale)) or deadband < 0. or scale <= 0.:
        raise ValueError('Turn bank needs a finite deadband >= 0 and scale > 0')
    squared = (((gravity_y - target).abs() - deadband).clamp_min(0.) / scale).square()
    return gate * (2. * squared / (torch.sqrt(1. + squared) + 1.))


class TurnBank(ManagerTermBase):
    """v45 lean-into-the-turn cost on level support, with bank metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._deadband = float(cfg.params.get('deadband', TURN_BANK_DEADBAND))
        self._scale = float(cfg.params.get('scale', TURN_BANK_SCALE))
        if (not math.isfinite(self._deadband) or not math.isfinite(self._scale)
                or self._deadband < 0. or self._scale <= 0.):
            raise ValueError('Turn bank needs a finite deadband >= 0 and scale > 0')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'lean_s', 'target_s', 'error_s'):
            key = f'bank_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, deadband=TURN_BANK_DEADBAND, scale=TURN_BANK_SCALE):
        if float(deadband) != self._deadband or float(scale) != self._scale:
            raise ValueError('Turn bank parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        command = _command(env)
        gravity_y = env.scene['robot'].data.projected_gravity_b.torch[:, 1]
        level = env.command_manager.get_term('base_velocity').level_support.to(gravity_y.dtype)
        turning = level * rolling_gate(command) * turn_activation(command)
        ramp = post_v40_ramp(env)
        full = turn_bank_target(command)
        target = ramp * full
        # Nonfinite attitude propagates so the rollout finite-value checks see it.
        value = turn_bank_math(gravity_y, target, ramp * turning, self._deadband, self._scale)
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            accel = command[:, 0] * command[:, 2]
            finite = torch.isfinite(gravity_y)
            w = (finite & (turning >= 1.) & (accel.abs() >= TURN_BANK_METRIC_ACCEL)).to(gravity_y.dtype) * self._dt
            lean = torch.asin(torch.where(finite, gravity_y, 0.).clamp(-1., 1.))
            goal = torch.asin(full.clamp(-1., 1.))
            side = torch.sign(accel)
            self._metrics['bank_exposure_s'].add_(w)
            self._metrics['bank_lean_s'].add_(w * lean * side)
            self._metrics['bank_target_s'].add_(w * goal * side)
            self._metrics['bank_error_s'].add_(w * (lean - goal).abs())
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['TurnBank', 'turn_bank_math', 'TURN_BANK_DEADBAND', 'TURN_BANK_SCALE', 'TURN_BANK_METRIC_ACCEL']
