"""Progress along the commanded direction on stairs and slopes (v40).

v39 MuJoCo replay (model_4000 and model_4200, 0.31 m treads, 0.13 and
0.16 m risers, mu 0.8) climbs at 0.5-1.0 m/s. At 1.5 and 2.0 m/s the robot
hits the first riser, the front wheels reach the tread and drop back, the
body settles 0.10 m low and all four wheels drive backwards at about
0.6 m/s while the command is still +1.5 m/s. It ends 2.8-6.3 m behind the
start and never retries.

track_lin_vel_xy is nearly flat at large errors. With
0.75 exp(-x) + 0.25 / (1 + x/4) and x = err^2 / 0.25, a 1.5 m/s command
scores 0.077 stalled at the riser and 0.047 reversing at 0.6 m/s:
3.0 x 0.03 = 0.09 per second apart. Pressing the riser costs more than that
in wheel slip, spin and friction utilization, and backing away removes
those costs. Nothing in the objective made sustained reversing worse than
trying again.

stair_progress is a linear signal along the commanded planar direction:

    p = clamp(v . c / (|c| clamp(|c|, floor, full)), -1, 1)

v is the yaw-frame horizontal base velocity (the same one track_xy uses), c
the commanded planar velocity. A gate ramps it in between `lo` and `hi`
m/s of command speed, and it applies on stair and slope tiles only.
Full credit needs min(|c|, full) along the command, so with full = 1.0 a
1.5 m/s command scores 1 at 1.0 m/s, 0 stalled and -0.6 reversing at
0.6 m/s. The term pays for direction, not for rushing a fast descent; the
tracking kernel still sets the speed target. Backward commands (40-50% of
the straight stair commands) are treated the same way.

Metrics (seconds per episode on stair/slope tiles under a translation
command): exposure, stalled (|p| < 0.1) and reversing (p < -0.1).

v46: concave progress near zero. v45 (model_12000-18800) stalled again on
fast climbs: at 2.0 m/s with a 2 m run-up the robot hit the first riser,
pitched 24-40 deg, put the front wheels on the tread and then held all
wheels near zero speed for the rest of the 13 s replay (full climbs 12-14 of
20 at model_16000-18800, 20 of 20 at v40 model_36000 and v45 model_8000).
In training the stalled share of stair time rose from 2.0% (update 7600) to
3.9% (18700) and the reversing share from 2.8% to 3.5%, after the action
noise fell from 0.80 to 0.40. A linear p pays only 0.3/s for creeping at
0.3 m/s against a 2 m/s command (tracking adds 0.08/s), which a retry from a
pitched, half-climbed pose does not clear. The shaped progress

    f(p) = p (1 + k) / (|p| + k),   k = knee = 0.20

keeps f(0) = 0, f(+-1) = +-1 and odd symmetry (oscillating earns nothing),
but pays 0.40 at p = 0.1 and 0.72 at p = 0.3, so leaving a stall pays at
once and reversing costs as much. The value is gate * (p + ramp (f(p) - p))
with zero_schedule.post_v40_ramp: linear for the first 4000 updates from
zero (the v40 term), fully shaped from update 10000. Metrics stay on p.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, horizontal_velocity
from .stair_yaw import stair_slope_surface
from .zero_schedule import post_v40_ramp

STALL_BAND = .10


def progress_math(velocity, command, lo=.10, hi=.30, floor=.30, full=1.):
    """Returns (value [N], p [N], gate [N]).

    velocity, command: [N,2] planar velocities in the same (yaw) frame.
    value = gate * p, p = clamp(v . c_hat / clamp(|c|, floor, full), -1, 1).
    """
    if not (0. <= lo < hi) or not (0. < floor <= full):
        raise ValueError('Progress needs 0 <= lo < hi and 0 < floor <= full')
    speed = command.norm(dim=-1)
    direction = command / speed.clamp_min(1.e-6)[:, None]
    along = (velocity * direction).sum(-1)
    p = (along / speed.clamp(floor, full)).clamp(-1., 1.)
    gate = ((speed - lo) / (hi - lo)).clamp(0., 1.)
    return gate * p, p, gate


def shaped_progress(p, knee):
    """v46 concave progress f(p) = p (1 + knee) / (|p| + knee); knee <= 0 is linear."""
    if knee <= 0.:
        return p
    return p * (1. + knee) / (p.abs() + knee)


class StairProgress(ManagerTermBase):
    """Linear command-direction progress on stair and slope tiles."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self._params = (float(params.get('lo', .10)), float(params.get('hi', .30)),
                        float(params.get('floor', .30)), float(params.get('full', 1.)))
        self._knee = float(params.get('knee', 0.))
        lo, hi, floor, full = self._params
        if not all(math.isfinite(x) for x in self._params) or not (0. <= lo < hi) or not (0. < floor <= full):
            raise ValueError('Stair progress needs finite 0 <= lo < hi and 0 < floor <= full')
        if not (math.isfinite(self._knee) and 0. <= self._knee <= 1.):
            raise ValueError('Stair progress knee must be in [0, 1]')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'stall_s', 'reverse_s'):
            key = f'progress_stair_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, lo=.10, hi=.30, floor=.30, full=1., knee=0.):
        if (float(lo), float(hi), float(floor), float(full)) != self._params or float(knee) != self._knee:
            raise ValueError('Stair progress parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        command = _command(env)[:, :2]
        velocity = horizontal_velocity(env.scene['robot'])
        value, p, gate = progress_math(velocity, command, *self._params)
        if self._knee > 0.:
            # v46: ramped concave shaping; ramp 0 is the v40 linear value exactly.
            ramp = post_v40_ramp(env)
            if ramp > 0.:
                value = gate * (p + ramp * (shaped_progress(p, self._knee) - p))
        surface = stair_slope_surface(env).to(value.dtype)
        # Nonfinite state propagates so the rollout finite-value checks see it.
        value = surface * value

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(p)
            w = surface * (gate > 0.).to(value.dtype) * finite.to(value.dtype) * self._dt
            p0 = torch.where(finite, p, 0.)
            self._metrics['progress_stair_exposure_s'].add_(w)
            self._metrics['progress_stair_stall_s'].add_(w * (p0.abs() < STALL_BAND).to(value.dtype))
            self._metrics['progress_stair_reverse_s'].add_(w * (p0 < -STALL_BAND).to(value.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()
