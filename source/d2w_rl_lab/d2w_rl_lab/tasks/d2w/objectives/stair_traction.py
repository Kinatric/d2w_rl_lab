"""Non-saturating support slip on stairs and slopes (v36).

rolling_slip prices support slip with x/(1+x) per wheel at a 0.35 m/s scale
and halves it on every non-flat tile, so a loaded wheel spinning at 1 m/s on a
low-friction tread costs barely more than one sliding at 0.4 m/s. On low
friction the learned stair gait therefore leans on traction it does not have
(driving the tire into the riser edge) until the base contacts the stairs.

This term adds a tail that keeps growing with the material-point slip speed
of upward-supporting contacts on stair and slope tiles:

* contact geometry follows rolling_slip: actual wheel-body velocity at the
  sensed contact point, tangential to the contact normal, weighted by the
  upward support force; vertical riser contacts carry no upward load;
* a lifted wheel has no contact and costs nothing, so stepping a wheel onto
  the next tread is never priced as slip;
* turn requests are excluded (1 - turn_activation), leaving landing pivots
  to the level-turn objectives; zero commands are included, since sliding
  while parked on stairs is also a precursor of a fall;
* per-wheel load ratio is capped at 2 so impact spikes stay bounded.

It uses no friction value and no observation: the policy is asked not to
spin or slide loaded wheels on stairs, which is friction-agnostic. The wheel
friction is read only to split the diagnostic metrics at mu <= 0.3.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, _wheel_contact_tensors, terrain_masks, turn_activation
from .stair_yaw import stair_slope_surface

WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')
LOAD_RATIO_CAP = 2.


def support_slip_tail_math(body_pos, linear, angular, points, forces, up, reference, scale):
    """Load-weighted slip tail of upward-supporting wheel contacts.

    body_pos/linear/angular: [N,4,3] wheel-body frames in world coordinates.
    points/forces: [N,4,F,3] sensed contact points and normal forces.
    up: [3] unit vertical; reference: [N] nominal per-wheel load (m g / 4).
    Returns (cost [N], load-weighted mean slip speed [N], supported [N]).
    """
    if scale <= 0.:
        raise ValueError('Stair traction scale must be positive.')
    valid = torch.isfinite(points).all(-1) & torch.isfinite(forces).all(-1)
    f = torch.where(valid[..., None], forces, 0.)
    magnitude = f.norm(dim=-1)
    active = valid & (magnitude > 1.)
    normal = f / magnitude[..., None].clamp_min(1.e-8)
    vertical = (normal * up).sum(-1)
    upward = torch.where(active & (vertical > 0.), magnitude * vertical.clamp_min(0.), 0.)
    point = torch.where(active[..., None], points, body_pos[..., None, :])
    velocity = linear[..., None, :] + torch.cross(
        angular[..., None, :].expand_as(point), point - body_pos[..., None, :], dim=-1)
    tangent = velocity - (velocity * normal).sum(-1, keepdim=True) * normal
    slip_sq = tangent.square().sum(-1)
    x = slip_sq / (scale * scale)
    # Quadratic for small slip, linear at large slip: never saturates.
    tail = 2. * x / (torch.sqrt(1. + x) + 1.)
    wheel_load = upward.sum(-1)
    per_wheel = (tail * upward).sum(-1) / wheel_load.clamp_min(1.)
    load_ratio = (wheel_load / reference[:, None].clamp_min(1.)).clamp_max(LOAD_RATIO_CAP)
    cost = (load_ratio * per_wheel).mean(-1)
    total = wheel_load.sum(-1)
    slip_speed = (torch.sqrt(slip_sq) * upward).sum(dim=(1, 2)) / total.clamp_min(1.)
    return cost, slip_speed, total > 1.


class StairTraction(ManagerTermBase):
    """Support slip tail on stair/slope tiles outside turn requests."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        self._sensor_names = tuple(cfg.params['sensor_names'])
        robot = env.scene[self._name]
        self._body_ids = (list(range(len(robot.body_names)))[asset.body_ids]
                          if isinstance(asset.body_ids, slice) else list(asset.body_ids))
        self._body_names = [robot.body_names[i] for i in self._body_ids]
        if tuple(self._body_names) != WHEEL_BODIES:
            raise ValueError('Stair traction requires the four canonical wheel bodies in order')
        self._params = (float(cfg.params.get('scale', .15)), int(cfg.params.get('ramp_updates', 1000)))
        scale, ramp_updates = self._params
        if not math.isfinite(scale) or scale <= 0. or ramp_updates < 0:
            raise ValueError('Stair traction needs scale > 0 and ramp >= 0')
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
            raise ValueError('Stair traction schedule needs a nonnegative origin and positive rollout length')
        self._origin_step = origin_update * steps_per_update
        self._ramp_steps = self._params[1] * steps_per_update

    def ramp(self, step):
        if self._ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._ramp_steps, 0.), 1.)

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Published as episode means by CommandTerm.reset, then zeroed. Mean
        # support slip speed = slip_m / exposure_s per group. The flat group
        # is logged only (no reward): nearly no true slip happens there outside
        # turns, so it measures the contact-point noise floor of the estimate.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for group in ('stair_lowmu', 'stair_highmu', 'flat'):
            for name in ('exposure_s', 'slip_m', 'cost'):
                key = f'traction_{group}_{name}'
                self._metrics[key] = torch.zeros_like(self._last_value)
                term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, scale=.15, ramp_updates=1000):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or (float(scale), int(ramp_updates)) != self._params):
            raise ValueError('Stair traction parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        ids = self._body_ids
        points, forces = _wheel_contact_tensors(env, self._body_names, sensor_names)
        command = _command(env)
        gravity = command.new_tensor(env.cfg.sim.gravity)
        up = -gravity / gravity.norm().clamp_min(1.e-8)
        reference = robot.data.body_mass.torch.sum(-1) * gravity.norm() / 4.
        cost, slip_speed, supported = support_slip_tail_math(
            robot.data.body_pos_w.torch[:, ids], robot.data.body_link_lin_vel_w.torch[:, ids],
            robot.data.body_link_ang_vel_w.torch[:, ids], points, forces, up, reference, self._params[0])
        flat, stairs = terrain_masks(env)
        straight = 1. - turn_activation(command)
        gate = stair_slope_surface(env, stairs) * straight
        # Nonfinite state propagates so the rollout finite-value checks see it.
        value = self.ramp(step) * gate * cost

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = (torch.isfinite(cost) & torch.isfinite(slip_speed)
                      & torch.isfinite(straight) & supported)
            mu = getattr(env, 'd2w_wheel_mu', None)
            low = (mu <= .3) if mu is not None else torch.zeros_like(supported)
            safe_speed = torch.where(finite, slip_speed, 0.)
            safe_cost = torch.where(finite, cost, 0.)
            stair_weight = torch.where(finite, gate, 0.) * self._dt
            flat_weight = torch.where(finite, flat * straight, 0.) * self._dt
            for group, w in (('stair_lowmu', stair_weight * low), ('stair_highmu', stair_weight * ~low),
                             ('flat', flat_weight)):
                self._metrics[f'traction_{group}_exposure_s'].add_(w)
                self._metrics[f'traction_{group}_slip_m'].add_(w * safe_speed)
                self._metrics[f'traction_{group}_cost'].add_(w * safe_cost)
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['StairTraction', 'support_slip_tail_math']
