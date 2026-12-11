"""Friction-aware wheel traction margin and motor energy (v38, revised in v39).

wheel_friction_margin
---------------------
A velocity-controlled wheel transmits longitudinal ground force only through
its motor torque (no armature or joint friction in the RS02 model, and the
wheel inertia term is small for a loaded wheel). The traction it asks for is
therefore |tau| / r, and its friction utilization is

    u_i = |tau_i| / (r * mu_b * N_i)

with N_i the sensed normal force magnitude summed over the wheel's ground
contacts (tread and riser alike: pressing a tire into a riser does enlarge the
friction it can use there, and the reaction is paid by the other wheels' u).
This is the friction-cone ratio that model-based wheeled-legged controllers
keep below one with a safety margin, and the "required coefficient of
friction" of gait slip studies, applied per wheel.

The cost per wheel is load-weighted, so a lifted or lightly touching wheel
costs nothing here (its spin is priced by stair_wheel_spin):

    cost = mean_i clamp(N_i / N_ref, 0, 2) * clamp((u_i - eta) / (1 - eta), 0, 2)

eta = 0.7. A wheel that slides steadily has u ~ 1 at any mu (the motor torque
then equals the kinetic friction torque), so the cost is about 1 per sliding
loaded wheel whatever the friction. Slip speed terms scale with how fast the
wheel slides; this one fires as soon as the torque demand reaches the limit.

mu_b is the environment's wheel friction, a privileged simulator value used
only in the reward (no observation is added). v38 capped it at 0.6 on stair
and slope tiles. With that cap a wheel pressed into a riser on high friction
paid for traction it really had, and the v38 student stopped at the first
riser on mu 0.8 instead of rolling or stepping up. v39 uses the true mu
everywhere (``stair_mu_cap=None``), raises eta to 0.8 and ramps the term in.
Stair and slope tiles keep full weight; elsewhere the cost is halved.

motor_energy
------------
Motor power of all sixteen motors as a cost-of-transport-like dimensionless
rate (watts / (m g * 1 m/s)). v39 prices the mechanical power that does not
lift the body:

    P = max(sum_j |tau_j qdot_j| + c * sum_j k_j tau_j^2 - m g max(vz, 0), 0)

sum |tau qdot| is the mechanical power of Fu et al. (CoRL 2021) and of the
RMA work term. k tau^2 is the copper (Joule) loss used by Aractingi et al.
(Sci. Rep. 2023). k for RS06 is 1.5 R_line / Kt^2 from its manual (0.23 ohm,
1.09 Nm/Arms): 0.290 W/Nm^2. The RS02 manual gives no winding resistance, so
0.55 W/Nm^2 is an assumption, not a measurement.

v38 priced both with c = 1 and no lift credit at weight -0.20. Copper loss
was 60-70% of that cost, and it charges a stalled, loaded motor the most: a
wheel pressed into a riser or a calf pushing the body up a step. The v38
policy learned to stop at risers on high friction and its exploration noise
collapsed from 0.80 to 0.26 within 1000 updates. v39 sets c = 0 (copper is
still logged) and credits the useful climbing work m g max(vz, 0), so the
term asks for efficient motion and not for avoiding necessary effort. It is
ramped in over ``ramp_updates`` PPO updates (a cost curriculum as in Hwangbo
et al., Sci. Robotics 2019). joint_power (-2e-5 sum |tau qdot|, about
0.004/s) stays removed.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_CANONICAL_JOINT_ORDER, D2W_WHEEL_JOINT_ORDER
from .rewards import _wheel_contact_tensors, horizontal_velocity, terrain_masks
from .stair_yaw import stair_slope_surface
from .wheel_geometry import WHEEL_RADIUS_M

WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')
LOAD_RATIO_CAP = 2.
OVER_CAP = 2.
LOADED_N = 12.
RS06_COPPER_W_PER_NM2 = 1.5 * .23 / 1.09 ** 2
RS02_COPPER_W_PER_NM2 = .55
POWER_RATIO_CAP = 20.


class _UpdateRamp:
    """Linear 0 -> 1 weight ramp over PPO updates from the objective origin."""

    def _init_ramp(self, env, ramp_updates):
        if ramp_updates < 0:
            raise ValueError('Ramp length must be nonnegative')
        self._ramp_updates = int(ramp_updates)
        self._origin_step = 0
        self._ramp_steps = 0
        self.bind_schedule(0, int(getattr(env.cfg.commands.base_velocity, 'num_steps_per_iter', 24)))

    def bind_schedule(self, origin_update, steps_per_update):
        """Start the weight ramp at the first PPO update of this objective."""
        origin_update, steps_per_update = int(origin_update), int(steps_per_update)
        if steps_per_update < 1 or origin_update < 0:
            raise ValueError('Ramp schedule needs a nonnegative origin and positive rollout length')
        self._origin_step = origin_update * steps_per_update
        self._ramp_steps = self._ramp_updates * steps_per_update

    def ramp(self, step):
        if self._ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._ramp_steps, 0.), 1.)


def friction_utilization_math(torque, forces, mu, mu_cap, reference, radius, eta):
    """Load-weighted friction utilization above eta.

    torque: [N,4] delivered wheel torques; forces: [N,4,F,3] sensed contact
    normal forces; mu, mu_cap, reference: [N] (mu_cap may be inf). Returns
    (cost [N], utilization [N,4], load [N,4]). Nonfinite torque propagates;
    nonfinite force entries count as no contact.
    """
    if radius <= 0. or not 0. <= eta < 1.:
        raise ValueError('Friction margin needs radius > 0 and 0 <= eta < 1')
    valid = torch.isfinite(forces).all(-1)
    load = torch.where(valid, forces.norm(dim=-1), 0.).sum(-1)
    budget = torch.minimum(mu, mu_cap).clamp_min(1.e-3)
    capacity = (budget[:, None] * load * radius).clamp_min(1.e-6)
    utilization = torque.abs() / capacity
    over = ((utilization - eta) / (1. - eta)).clamp(0., OVER_CAP)
    weight = (load / reference[:, None].clamp_min(1.)).clamp(0., LOAD_RATIO_CAP)
    return (weight * over).mean(-1), utilization, load


def motor_power_math(torque, velocity, copper):
    """Mechanical |tau qdot| and copper k tau^2 power in watts, [N] each."""
    return (torque * velocity).abs().sum(-1), (copper * torque.square()).sum(-1)


def excess_power_math(mechanical, copper, lift, copper_weight):
    """Priced power in watts: mechanical + c copper - lift work, floored at 0.

    lift is m g max(vz, 0). Nonfinite inputs propagate.
    """
    return (mechanical + copper_weight * copper - lift).clamp_min(0.)


def _group_metrics(term, prefix, groups, names, like):
    metrics = {}
    for group in groups:
        for name in names:
            key = f'{prefix}_{group}_{name}'
            metrics[key] = torch.zeros_like(like)
            term.metrics[key] = metrics[key]
    return metrics


class WheelFrictionMargin(_UpdateRamp, ManagerTermBase):
    """Friction-cone utilization of loaded wheels from motor torque."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        self._sensor_names = tuple(cfg.params['sensor_names'])
        robot = env.scene[self._name]
        self._body_ids = (list(range(len(robot.body_names)))[asset.body_ids]
                          if isinstance(asset.body_ids, slice) else list(asset.body_ids))
        self._joint_ids = (list(range(len(robot.joint_names)))[asset.joint_ids]
                           if isinstance(asset.joint_ids, slice) else list(asset.joint_ids))
        if tuple(robot.body_names[i] for i in self._body_ids) != WHEEL_BODIES:
            raise ValueError('Friction margin requires the four canonical wheel bodies in order')
        if tuple(robot.joint_names[i] for i in self._joint_ids) != tuple(D2W_WHEEL_JOINT_ORDER):
            raise ValueError('Friction margin requires the four canonical wheel joints in order')
        cap = cfg.params.get('stair_mu_cap', None)
        self._params = (float(cfg.params.get('eta', .8)), None if cap is None else float(cap),
                        float(cfg.params.get('flat_weight', .5)), int(cfg.params.get('ramp_updates', 1000)))
        eta, cap, flat_weight, ramp_updates = self._params
        if not (0. <= eta < 1. and (cap is None or (math.isfinite(cap) and cap > 0.))
                and 0. <= flat_weight <= 1.):
            raise ValueError('Friction margin needs 0 <= eta < 1, stair_mu_cap None or > 0 and 0 <= flat_weight <= 1')
        self._init_ramp(env, ramp_updates)
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums, logged as means over resetting envs. Fraction of
        # loaded-wheel time at the friction limit = limit_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if hasattr(term, 'metrics'):
            self._metrics = _group_metrics(term, 'friction', ('stair_lowmu', 'stair_highmu', 'flat'),
                                           ('exposure_s', 'limit_s', 'cost'), self._last_value)

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, eta=.8, stair_mu_cap=None, flat_weight=.5, ramp_updates=1000):
        cap = None if stair_mu_cap is None else float(stair_mu_cap)
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or (float(eta), cap, float(flat_weight), int(ramp_updates)) != self._params):
            raise ValueError('Friction margin parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        torque = robot.actuators.applied_effort.torch[:, self._joint_ids]
        _, forces = _wheel_contact_tensors(env, list(WHEEL_BODIES), self._sensor_names)
        gravity = torque.new_tensor(env.cfg.sim.gravity)
        reference = robot.data.body_mass.torch.sum(-1) * gravity.norm() / 4.
        flat, stairs = terrain_masks(env)
        surface = stair_slope_surface(env, stairs)
        mu = getattr(env, 'd2w_wheel_mu', None)
        stair_cap = math.inf if self._params[1] is None else self._params[1]
        if mu is None:  # no material event: a conservative 0.6 budget everywhere
            mu = torch.full_like(reference, min(stair_cap, .6))
        cap = torch.where(surface, torch.full_like(mu, stair_cap), torch.full_like(mu, math.inf))
        cost, utilization, load = friction_utilization_math(
            torque, forces, mu, cap, reference, WHEEL_RADIUS_M, self._params[0])
        value = self.ramp(step) * torch.where(surface, 1., self._params[2]) * cost

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(cost)
            loaded = load >= LOADED_N
            limit = ((utilization >= .95) & loaded).sum(-1) / loaded.sum(-1).clamp_min(1)
            limit = torch.where(finite, limit.to(cost.dtype), 0.)
            safe_cost = torch.where(finite, cost, 0.)
            low = mu <= .3
            w = finite.to(cost.dtype) * self._dt
            for group, gate in (('stair_lowmu', surface & low), ('stair_highmu', surface & ~low), ('flat', flat)):
                g = w * gate
                self._metrics[f'friction_{group}_exposure_s'].add_(g)
                self._metrics[f'friction_{group}_limit_s'].add_(g * limit)
                self._metrics[f'friction_{group}_cost'].add_(g * safe_cost)
        self._last_step = step
        self._last_value = value
        return value.clone()


class MotorEnergy(_UpdateRamp, ManagerTermBase):
    """Motor power above the body's lift work, per m g (1 m/s)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        robot = env.scene[self._name]
        self._joint_ids = (list(range(len(robot.joint_names)))[asset.joint_ids]
                           if isinstance(asset.joint_ids, slice) else list(asset.joint_ids))
        names = tuple(robot.joint_names[i] for i in self._joint_ids)
        if names != tuple(D2W_CANONICAL_JOINT_ORDER):
            raise ValueError('Motor energy requires the sixteen canonical joints in order')
        self._copper = torch.tensor([RS02_COPPER_W_PER_NM2 if name in D2W_WHEEL_JOINT_ORDER
                                     else RS06_COPPER_W_PER_NM2 for name in names], device=env.device)
        self._params = (float(cfg.params.get('copper_weight', 0.)), bool(cfg.params.get('lift_credit', True)),
                        int(cfg.params.get('ramp_updates', 2000)))
        if not (math.isfinite(self._params[0]) and 0. <= self._params[0] <= 1.):
            raise ValueError('Motor energy copper_weight must be in [0, 1]')
        self._init_ramp(env, self._params[2])
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums. Energy cost of transport per surface:
        # (mech_j + copper_j) / (m g distance_m); mean power = joules / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if hasattr(term, 'metrics'):
            self._metrics = _group_metrics(term, 'energy', ('stair', 'flat'),
                                           ('exposure_s', 'mech_j', 'copper_j', 'lift_j', 'distance_m'),
                                           self._last_value)

    @torch.no_grad()
    def __call__(self, env, asset_cfg, copper_weight=0., lift_credit=True, ramp_updates=2000):
        if (asset_cfg.name != self._name
                or (float(copper_weight), bool(lift_credit), int(ramp_updates)) != self._params):
            raise ValueError('Motor energy parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        torque = robot.actuators.applied_effort.torch[:, self._joint_ids]
        velocity = robot.data.joint_vel.torch[:, self._joint_ids]
        mechanical, copper = motor_power_math(torque, velocity, self._copper.to(torque.dtype))
        gravity = torque.new_tensor(env.cfg.sim.gravity)
        weight = robot.data.body_mass.torch.sum(-1) * gravity.norm()
        lift = weight * robot.data.root_lin_vel_w.torch[:, 2].clamp_min(0.)
        priced = excess_power_math(mechanical, copper, lift if self._params[1] else torch.zeros_like(lift),
                                   self._params[0])
        # Nonfinite state propagates; the cap bounds simulator spikes.
        value = self.ramp(step) * (priced / weight.clamp_min(1.)).clamp_max(POWER_RATIO_CAP)

        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            flat, stairs = terrain_masks(env)
            surface = stair_slope_surface(env, stairs)
            finite = torch.isfinite(mechanical) & torch.isfinite(copper)
            speed = horizontal_velocity(robot).norm(dim=-1)
            speed = torch.where(torch.isfinite(speed), speed, 0.)
            w = finite.to(value.dtype) * self._dt
            for group, gate in (('stair', surface), ('flat', flat)):
                g = w * gate
                self._metrics[f'energy_{group}_exposure_s'].add_(g)
                self._metrics[f'energy_{group}_mech_j'].add_(g * torch.where(finite, mechanical, 0.))
                self._metrics[f'energy_{group}_copper_j'].add_(g * torch.where(finite, copper, 0.))
                self._metrics[f'energy_{group}_lift_j'].add_(g * torch.where(torch.isfinite(lift), lift, 0.))
                self._metrics[f'energy_{group}_distance_m'].add_(g * speed)
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['MotorEnergy', 'WheelFrictionMargin', 'excess_power_math', 'friction_utilization_math',
           'motor_power_math', 'RS02_COPPER_W_PER_NM2', 'RS06_COPPER_W_PER_NM2']
