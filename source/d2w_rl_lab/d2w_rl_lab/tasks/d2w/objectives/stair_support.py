"""Wheel over-spin and support continuity on stairs and slopes (v37).

v36 from-zero replay in MuJoCo (model_9800, 0.31 m treads, 0.13 m risers,
command 0.5 m/s) showed the same climbing pattern at every friction:

* mu 0.2: the robot stalls at the first riser. Wheels spin at 1.5-2.8 m/s of
  surface speed with wheel actions of 4-8, near the 36 rad/s clip. The robot
  oscillates back and forth and never lifts a leg onto the tread. Median
  over-spin is 1.03 m/s; 81% of samples exceed 0.15 m/s.
* mu 0.3: it climbs by spin-bouncing. All wheel contacts drop out
  intermittently, the wheels turn at 1.2-2.6 m/s against a body speed of
  0.5 m/s, and the catch makes the body lurch to 0.8 m/s on a 0.5 command.
* mu 0.8, flat ground: over-spin is 0.00 at p95 straight, forward or back.

stair_traction (v36) prices only the slip of upward-supporting contacts.
A wheel spinning against a vertical riser, or spinning in the air between
bounces, carries no upward load, so the failure mode above was free.

stair_wheel_spin is kinematic and needs no contact. It compares each wheel's
spin surface speed |w . axle| r with its center speed in the wheel plane. A
wheel rolling without slip on any surface, including around a riser edge,
has the two equal. A wheel spun in the air at the body speed lands matched.
Only spin above the center speed by more than 0.15 m/s costs

    2x/(sqrt(1+x)+1),  x = ((excess - 0.15) / 0.25)^2

averaged over four wheels, on stair and slope tiles, at any command. It is
quadratic near the deadband and linear (about 8 per m/s) at large excess, so
it never saturates.

stair_support prices the loss of support on the same tiles. With n wheels
carrying >= 12 N, the cost is clamp(2 - n, 0, 2) / 2: 0 with two or more,
0.5 with one and 1 in flight. Lifting one or two legs onto a tread keeps two
supports and costs nothing.

Neither term reads friction or adds observations. Wheel friction is read
only to split the diagnostic metrics at mu <= 0.3.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply
from .rewards import _wheel_contact_tensors, terrain_masks
from .stair_yaw import stair_slope_surface
from .wheel_geometry import WHEEL_RADIUS_M

WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')
SUPPORT_LOAD_N = 12.


def wheel_overspin_math(linear, angular, axles, radius, deadband, scale):
    """Spin above the wheel-plane center speed.

    linear/angular: [N,4,3] wheel link velocities (world); axles: [N,4,3]
    unit spin axes. Returns (cost [N], excess [N,4] in m/s, signed).
    """
    if radius <= 0. or deadband < 0. or scale <= 0.:
        raise ValueError('Over-spin needs radius > 0, deadband >= 0 and scale > 0')
    spin = (angular * axles).sum(-1).abs() * radius
    plane = linear - (linear * axles).sum(-1, keepdim=True) * axles
    excess = spin - plane.norm(dim=-1)
    x = ((excess - deadband).clamp_min(0.) / scale).square()
    tail = 2. * x / (torch.sqrt(1. + x) + 1.)
    return tail.mean(-1), excess


def support_deficit_math(load, threshold=SUPPORT_LOAD_N):
    """0 with >= 2 supporting wheels, 0.5 with one and 1 in flight. load [N,4]."""
    supported = (torch.where(torch.isfinite(load), load, 0.) >= threshold).sum(-1)
    return (2. - supported.to(load.dtype)).clamp(0., 2.) / 2.


class StairWheelSpin(ManagerTermBase):
    """Kinematic wheel over-spin on stair and slope tiles."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        self._sensor_names = tuple(cfg.params['sensor_names'])
        robot = env.scene[self._name]
        self._body_ids = (list(range(len(robot.body_names)))[asset.body_ids]
                          if isinstance(asset.body_ids, slice) else list(asset.body_ids))
        if tuple(robot.body_names[i] for i in self._body_ids) != WHEEL_BODIES:
            raise ValueError('Stair wheel spin requires the four canonical wheel bodies in order')
        self._params = (float(cfg.params.get('deadband', .15)), float(cfg.params.get('scale', .25)))
        deadband, scale = self._params
        if not (math.isfinite(deadband) and math.isfinite(scale)) or deadband < 0. or scale <= 0.:
            raise ValueError('Stair wheel spin needs deadband >= 0 and scale > 0')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them. Mean
        # over-spin above the deadband (m/s) = spin_m / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for group in ('stair_lowmu', 'stair_highmu', 'flat'):
            for name in ('exposure_s', 'spin_m', 'flight_s'):
                key = f'overspin_{group}_{name}'
                self._metrics[key] = torch.zeros_like(self._last_value)
                term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, deadband=.15, scale=.25):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or (float(deadband), float(scale)) != self._params):
            raise ValueError('Stair wheel spin parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        ids = self._body_ids
        quats = robot.data.body_quat_w.torch[:, ids]
        local_y = quats.new_tensor((0., 1., 0.)).expand(*quats.shape[:-1], 3)
        axles = quat_apply(quats.reshape(-1, 4), local_y.reshape(-1, 3)).reshape(*quats.shape[:-1], 3)
        cost, excess = wheel_overspin_math(
            robot.data.body_link_lin_vel_w.torch[:, ids], robot.data.body_link_ang_vel_w.torch[:, ids],
            axles, WHEEL_RADIUS_M, *self._params)
        flat, stairs = terrain_masks(env)
        surface = stair_slope_surface(env, stairs)
        # Nonfinite state propagates so the rollout finite-value checks see it.
        value = surface * cost

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(excess).all(-1)
            over = torch.where(finite[:, None], (excess - self._params[0]).clamp_min(0.), 0.).mean(-1)
            mu = getattr(env, 'd2w_wheel_mu', None)
            low = (mu <= .3) if mu is not None else torch.zeros_like(finite)
            _, forces = _wheel_contact_tensors(env, list(WHEEL_BODIES), self._sensor_names)
            load = torch.where(torch.isfinite(forces), forces, 0.)[..., 2].clamp_min(0.).sum(-1)
            flight = support_deficit_math(load)
            w = finite.to(over.dtype) * self._dt
            for group, gate in (('stair_lowmu', surface * low), ('stair_highmu', surface * ~low), ('flat', flat)):
                g = w * gate
                self._metrics[f'overspin_{group}_exposure_s'].add_(g)
                self._metrics[f'overspin_{group}_spin_m'].add_(g * over)
                self._metrics[f'overspin_{group}_flight_s'].add_(g * flight)
        self._last_step = step
        self._last_value = value
        return value.clone()


def stair_support(env, asset_cfg, sensor_names):
    """Support deficit (fewer than two loaded wheels) on stair and slope tiles."""
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    names = robot.body_names[ids] if isinstance(ids, slice) else [robot.body_names[i] for i in ids]
    if tuple(names) != WHEEL_BODIES:
        raise ValueError('Stair support requires the four canonical wheel bodies in order')
    _, forces = _wheel_contact_tensors(env, names, sensor_names)
    finite = torch.isfinite(forces).all(dim=(1, 2, 3))
    load = torch.where(torch.isfinite(forces), forces, 0.)[..., 2].clamp_min(0.).sum(-1)
    _, stairs = terrain_masks(env)
    value = stair_slope_surface(env, stairs) * support_deficit_math(load)
    return torch.where(finite, value, torch.full_like(value, torch.nan))


__all__ = ['StairWheelSpin', 'stair_support', 'wheel_overspin_math', 'support_deficit_math']
