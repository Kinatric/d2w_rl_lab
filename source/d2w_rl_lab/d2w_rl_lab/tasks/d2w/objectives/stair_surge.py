"""Speed surge and pitch-rate excess on stair and slope tiles (v46).

The first riser of a climb makes the blind policy drive the wheels into the
riser (front wheel speed 3-3.5 times the command in v45 model_18800 MuJoCo
replays at 0.5 m/s) and fold the front legs. When the front wheels clear the
nose the body lurches forward and up: 1.25-1.50 times the commanded speed at
0.5 m/s and 1.1-1.25 times at 1.0 m/s, the same in v40 model_36000. The
pitch excursion on the first step grew from 16-26 deg (v45 model_7400) to
20-34 deg (model_18800), with peak pitch rates of 1.6-3.5 rad/s at
0.5-1.0 m/s and 4-5 rad/s on mu 0.3.

On stairs these motions are close to free: upright keeps only 0.10 g_x^2 of
the pitch cost, vertical_motion 0.12 vz^2, and the tracking kernel loses only
0.18 of its 3.0 weight at 1.5 times a 0.5 m/s command. This term prices the
surge itself, on stair and slope tiles under a translation command:

    along = v . c_hat,   over = (along - (|c| + 0.10))+ / 0.15
    rate  = (|w_y| - 1.5)+ / 1.5,   fade = clamp((1.5 - |c|) / 0.5, 0, 1)
    s = over^2 + 0.5 fade rate^2,   cost = 2 s / (sqrt(1 + s) + 1)

v is the yaw-frame horizontal base velocity (as in track_xy and
stair_progress), w_y the body pitch rate. The command gate is the
stair_progress gate (0 below 0.10 m/s, 1 above 0.30 m/s). The pitch-rate
part fades out between 1.0 and 1.5 m/s: fast climbs need the pitch motion,
and v46 stair_progress removes their stall instead. At weight -1.0 a 0.75 m/s
surge on a 0.5 m/s command costs about 0.83/s (0.64 m/s, the usual per-step
peak, about 0.07/s), a 3 rad/s pitch rate about 0.45/s.
It ramps in with zero_schedule.post_v40_ramp.

Metrics (seconds per episode): exposure, over (speed above the limit) and
rate (pitch rate above the deadband with the fade > 0).
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, horizontal_velocity
from .stair_progress import progress_math
from .stair_yaw import stair_slope_surface
from .zero_schedule import post_v40_ramp


def stair_surge_math(velocity, command, pitch_rate, ratio=1.0, margin=.10, scale=.15,
                     rate_deadband=1.5, rate_scale=1.5, rate_weight=.5, fade=(1.0, 1.5)):
    """Returns (cost [N] before the surface/ramp factor, over [N], rate [N], fade [N]).

    velocity, command: [N,2] planar velocities in the same (yaw) frame; pitch_rate [N].
    """
    _, _, gate = progress_math(velocity, command)
    speed = command.norm(dim=-1)
    direction = command / speed.clamp_min(1.e-6)[:, None]
    along = (velocity * direction).sum(-1)
    over = (along - (ratio * speed + margin)).clamp_min(0.) / scale
    rate = (pitch_rate.abs() - rate_deadband).clamp_min(0.) / rate_scale
    lo, hi = fade
    f = ((hi - speed) / (hi - lo)).clamp(0., 1.)
    s = over.square() + rate_weight * f * rate.square()
    return gate * (2. * s / (torch.sqrt(1. + s) + 1.)), over * gate, rate * gate, f


class StairSurge(ManagerTermBase):
    """Ramped stair/slope surge cost with per-episode metrics."""

    _KEYS = (('ratio', 1.0), ('margin', .10), ('scale', .15), ('rate_deadband', 1.5),
             ('rate_scale', 1.5), ('rate_weight', .5))

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._params = tuple(float(cfg.params.get(k, d)) for k, d in self._KEYS)
        ratio, margin, scale, deadband, rate_scale, rate_weight = self._params
        if (not all(math.isfinite(x) for x in self._params) or ratio < 1. or margin < 0. or scale <= 0.
                or deadband < 0. or rate_scale <= 0. or rate_weight < 0.):
            raise ValueError('Stair surge needs ratio >= 1, margin >= 0, positive scales and rate_weight >= 0')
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
        for name in ('exposure_s', 'over_s', 'rate_s'):
            key = f'surge_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, ratio=1.0, margin=.10, scale=.15, rate_deadband=1.5, rate_scale=1.5, rate_weight=.5):
        if tuple(float(x) for x in (ratio, margin, scale, rate_deadband, rate_scale, rate_weight)) != self._params:
            raise ValueError('Stair surge parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene['robot']
        command = _command(env)[:, :2]
        velocity = horizontal_velocity(robot)
        pitch_rate = robot.data.root_ang_vel_b.torch[:, 1]
        cost, over, rate, fade = stair_surge_math(velocity, command, pitch_rate, *self._params)
        surface = stair_slope_surface(env).to(cost.dtype)
        # Nonfinite state propagates so the rollout finite-value checks see it.
        value = post_v40_ramp(env) * surface * cost
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            _, _, gate = progress_math(velocity, command)
            finite = torch.isfinite(cost)
            w = surface * (gate > 0.).to(cost.dtype) * finite.to(cost.dtype) * self._dt
            self._metrics['surge_exposure_s'].add_(w)
            self._metrics['surge_over_s'].add_(w * (torch.where(finite, over, 0. * over) > 0.).to(cost.dtype))
            self._metrics['surge_rate_s'].add_(
                w * ((torch.where(finite, rate, 0. * rate) > 0.) & (fade > 0.)).to(cost.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['StairSurge', 'stair_surge_math']
