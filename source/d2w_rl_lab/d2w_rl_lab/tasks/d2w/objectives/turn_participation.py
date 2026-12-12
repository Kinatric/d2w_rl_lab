"""Reward-side evidence of supported wheel repositioning during level turning."""
import math
import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .wheel_geometry import wheel_centers, WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M
from .rewards import _wheel_contact_tensors, step_turn_strength


def turn_contact_state(env, robot, joint_ids, body_ids, body_names, sensor_names):
    """Wheel support state shared by the level-turn terms.

    Returns load [N,4] (upward contact force), clearance [N,4] (tire extent
    above the load-weighted support plane, 0 where that plane is unknown),
    ground_valid [N], body-frame wheel centers [N,4,3] and finite-state
    validity [N]. Pure function of the current simulation state.
    """
    points, forces = _wheel_contact_tensors(env, body_names, sensor_names)
    finite_force = torch.isfinite(forces).all(dim=(1, 2, 3))
    safe_forces = torch.where(torch.isfinite(forces), forces, 0.)
    upward = safe_forces[..., 2].clamp_min(0.)
    load = upward.sum(-1)
    point_valid = torch.isfinite(points).all(-1)
    # Missing point + zero force is a normal absent contact. A loaded
    # contact without a point is invalid data, never a useful unload.
    loaded_point = upward > 1.
    valid_points = (~loaded_point | point_valid).all(dim=(1, 2))
    supported = load >= 12.
    use = loaded_point & point_valid & supported[..., None]
    weight = torch.where(use, upward, 0.)
    z = torch.where(point_valid, points[..., 2], 0.)
    sum_weight = weight.sum(dim=(1, 2))
    ground_z = (z * weight).sum(dim=(1, 2)) / sum_weight.clamp_min(1.)
    zmin = torch.where(use, z, torch.full_like(z, torch.inf)).amin(dim=(1, 2))
    zmax = torch.where(use, z, torch.full_like(z, -torch.inf)).amax(dim=(1, 2))
    # Require usable points on at least two distinct wheels, not merely
    # two filters belonging to the same support wheel.
    ground_valid = (use.any(-1).sum(-1) >= 2) & (zmax - zmin <= .02)

    legs = robot.data.joint_pos.torch[:, joint_ids].reshape(-1, 4, 3)
    root_q = robot.data.root_quat_w.torch
    root_p = robot.data.root_pos_w.torch
    wheel_q = robot.data.body_quat_w.torch[:, body_ids]
    valid = (finite_force & valid_points & torch.isfinite(legs).all(dim=(1, 2))
             & torch.isfinite(root_q).all(-1) & (root_q.norm(dim=-1) > 1.e-6)
             & torch.isfinite(root_p).all(-1) & torch.isfinite(wheel_q).all(dim=(1, 2))
             & (wheel_q.norm(dim=-1) > 1.e-6).all(-1))
    center_b = wheel_centers(legs)
    center_w = quat_apply(root_q[:, None].expand(-1, 4, -1).reshape(-1, 4),
                          center_b.reshape(-1, 3)).reshape(-1, 4, 3) + root_p[:, None]
    local_y = torch.zeros_like(center_w)
    local_y[..., 1] = 1.
    axle = quat_apply(wheel_q.reshape(-1, 4), local_y.reshape(-1, 3)).reshape(-1, 4, 3)
    axle_z = axle[..., 2].abs().clamp(0., 1.)
    extent = (WHEEL_RADIUS_M * (1. - axle_z.square()).clamp_min(0.).sqrt()
              + WHEEL_HALF_WIDTH_M * axle_z)
    clearance = center_w[..., 2] - extent - ground_z[:, None]
    clearance = torch.where(ground_valid[:, None], clearance, 0.)
    return load, clearance, ground_valid, center_b, valid


class ParticipationTracker:
    """Pure tensor state machine. ``update`` returns a signed density [N].

    load/clearance: [N,4], active/valid/ground_valid: [N]. ``valid`` denotes
    finite physical state, while unavailable ground is an ordinary non-event.
    A reset clears affected histories but never advances the global step cache.
    """
    def __init__(self, num_envs, device, dt, dtype=torch.float32):
        if not math.isfinite(dt) or dt <= 0 or dt > .06:
            raise ValueError('Participation tracker requires 0 < control dt <= 0.06 s')
        self.dt = float(dt)
        # The runner binds this to the actual PPO discount before rollout.
        self.discount = .99
        self.decay = math.exp(-self.dt / 1.5)
        self.trace = torch.zeros((num_envs, 4), device=device, dtype=dtype)
        self.loaded_time = torch.zeros_like(self.trace)
        self.unloaded_time = torch.zeros_like(self.trace)
        self.flight_time = torch.zeros_like(self.trace)
        # The oldest sample may cover only part of the 60 ms scoring window.
        self._quality_window_s = .06
        samples = self._quality_window_s / self.dt
        capacity = math.ceil(samples)
        self._unused_oldest_fraction = capacity - samples
        self._quality_cursor = 0
        self.quality_window = self.trace.new_zeros((num_envs, 4, capacity))
        self.quality_peak = torch.zeros_like(self.trace)
        # 0 unarmed, 1 armed, 2 qualified unload, 3 invalid until stable reload.
        self.phase = torch.zeros((num_envs, 4), device=device, dtype=torch.long)
        self.age = torch.zeros(num_envs, device=device, dtype=dtype)
        self.anchor_y = torch.zeros_like(self.trace)
        self.touchdown_travel = torch.zeros_like(self.trace)
        # Each wheel renews its own recent, confirmed placement quality.
        self.recent_placement = torch.zeros_like(self.trace)
        self.placement_decay = math.exp(-self.dt / 1.0)
        self._share_ref = torch.zeros_like(self.trace)
        self._ref_rate = 1. - math.exp(-self.dt / .75)
        self.last_potential = torch.zeros_like(self.age)
        self.last_event_reward = torch.zeros_like(self.age)
        self.last_replant_reward = torch.zeros_like(self.age)
        self.last_shaping_reward = torch.zeros_like(self.age)
        self.last_placement_quality = torch.zeros_like(self.trace)
        # Per-wheel scoring regime: +/-1 directed repositioning sign, +/-2
        # undirected turn participation, 0 disabled. A change discards that
        # wheel's flight and recent placement only.
        self._mode = torch.zeros((num_envs, 4), device=device, dtype=torch.int8)
        # Nominal hip stations. A planted wheel at body x_i drifts laterally
        # in the body frame at -(vy + wz * x_i); rolling absorbs fore/aft.
        self._hip_x = self.trace.new_tensor([.1934, .1934, -.1934, -.1934])
        self.directed_legs = torch.zeros((num_envs, 4), device=device, dtype=torch.bool)
        self.directed_env = torch.zeros(num_envs, device=device, dtype=torch.bool)
        # Axle balance of the recent-placement score. The runner binds the
        # schedule origin to the first update of this objective; kappa ramps
        # the balance factor in, so an existing rear-only gait is not erased
        # in one step. power < 1 forgives ordinary decay-timing differences.
        self.axle_balance_power = .5
        self.balance_origin_step = 0
        self.balance_ramp_steps = 0
        self.balance_kappa = 1.
        self._last_step = None
        self._last_value = torch.zeros(num_envs, device=device, dtype=dtype)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.trace, self.loaded_time, self.unloaded_time,
                      self.flight_time, self.quality_window, self.quality_peak,
                      self.phase, self.age, self.anchor_y, self.touchdown_travel,
                      self.recent_placement, self.last_placement_quality, self.last_replant_reward,
                      self._share_ref, self.last_potential, self.last_event_reward,
                      self.last_shaping_reward, self._mode, self.directed_legs,
                      self.directed_env, self._last_value):
            value[ids] = 0

    def set_balance_schedule(self, origin_step, ramp_steps):
        """Bind the axle-balance ramp to control steps of this objective."""
        origin_step, ramp_steps = int(origin_step), int(ramp_steps)
        if origin_step < 0 or ramp_steps < 0:
            raise ValueError('Axle-balance schedule needs a nonnegative origin and ramp')
        self.balance_origin_step, self.balance_ramp_steps = origin_step, ramp_steps

    def _balance_kappa(self, step):
        if self.balance_ramp_steps <= 0:
            return 1.
        return min(max((step - self.balance_origin_step) / self.balance_ramp_steps, 0.), 1.)

    def _group_score(self, best, legs=None):
        """Mean plus weakest-two over required wheels, times an axle balance.

        ``legs`` marks wheels that must reposition for the current command;
        a wheel with negligible lateral demand neither adds nor withholds
        credit. Balance compares the front and rear required-wheel means, so
        a rear-only (or front-only) stepping gait no longer earns most of the
        score. Diagonal or alternating four-wheel gaits keep a factor near one.

        v36: the balance never removes the credit of a single full-quality
        wheel (0.5 / required count). From-zero training showed the v34
        product also discounted the first exploratory placement by about 70%,
        so turn stepping was rarely discovered at all. With this floor a first
        step keeps full credit, a second wheel on the same axle adds nothing,
        and only a wheel on the other axle raises the score further.
        """
        if legs is None:
            legs = torch.ones_like(best, dtype=torch.bool)
        count = legs.sum(-1)
        mean = torch.where(legs, best, 0.).sum(-1) / count.clamp_min(1)
        # Sentinel 2 exceeds any quality; with one required wheel use its value.
        lowest = torch.where(legs, best, torch.full_like(best, 2.)).topk(2, dim=-1, largest=False).values
        weakest = torch.where(count >= 2, lowest.mean(-1), mean)
        score = torch.where(count > 0, .5 * mean + .5 * weakest, 0.)
        if self.balance_kappa <= 0.:
            return score
        front_n, rear_n = legs[:, :2].sum(-1), legs[:, 2:].sum(-1)
        front = torch.where(legs[:, :2], best[:, :2], 0.).sum(-1) / front_n.clamp_min(1)
        rear = torch.where(legs[:, 2:], best[:, 2:], 0.).sum(-1) / rear_n.clamp_min(1)
        ratio = (torch.minimum(front, rear) + .05) / (torch.maximum(front, rear) + .05)
        balance = torch.where((front_n > 0) & (rear_n > 0), ratio.pow(self.axle_balance_power), 1.)
        single = .5 / count.clamp_min(1).to(score.dtype)
        balanced = torch.maximum(score * balance, torch.minimum(score, single))
        return torch.lerp(score, balanced, self.balance_kappa)

    @torch.no_grad()
    def update(self, load, clearance, active, valid, step, ground_valid=None,
               *, wheel_y=None, command=None, strength=None, terminated=None):
        step = int(step)
        if self._last_step == step:
            return self._last_value.clone()
        if load.shape != self.trace.shape or clearance.shape != self.trace.shape:
            raise ValueError('Participation needs canonical [N,4] load and clearance')
        if active.shape != self.age.shape or valid.shape != self.age.shape:
            raise ValueError('Participation active/valid masks must be [N]')
        if ground_valid is None:
            ground_valid = torch.ones_like(active, dtype=torch.bool)
        if ground_valid.shape != self.age.shape:
            raise ValueError('Participation ground mask must be [N]')
        if strength is None:
            strength = torch.ones_like(self.age)
        if terminated is None:
            terminated = torch.zeros_like(active, dtype=torch.bool)
        if strength.shape != self.age.shape or terminated.shape != self.age.shape:
            raise ValueError('Participation strength and episode-end flags must be [N]')
        terminated = terminated.bool()
        valid = (valid.bool() & torch.isfinite(load).all(-1) & (load >= 0.).all(-1)
                 & torch.isfinite(clearance).all(-1) & torch.isfinite(strength)
                 & (strength >= 0.) & (strength <= 1.))
        # Surface the invalid sample below, without persisting its NaN into
        # the temporal credit state used on the following valid frame.
        strength = torch.where(valid, strength, 0.)
        if (command is None) != (wheel_y is None):
            raise ValueError('Pass wheel_y and command together for directed repositioning')
        if command is None:
            yaw = torch.zeros_like(self.age)
            leg_directed = torch.zeros_like(load, dtype=torch.bool)
            direction = torch.zeros_like(load)
            mode = torch.full_like(self._mode, 2)
        else:
            if wheel_y.shape != load.shape or command.shape != (load.shape[0], 3):
                raise ValueError('Wheel y must be [N,4] and command [N,3]')
            valid &= torch.isfinite(command).all(-1) & torch.isfinite(wheel_y).all(-1)
            wheel_y = torch.where(valid[:, None], wheel_y, 0.)
            safe_command = torch.where(valid[:, None], command, 0.)
            yaw = safe_command[:, 2]
            # Requested lateral relocation of each wheel. A planted wheel
            # drifts at -(vy + wz * x_i) in the body frame, so its swing must
            # move along +(vy + wz * x_i). Pure yaw keeps the former signs
            # (front +sign(wz), rear -sign(wz)); arcs with sidestep now get
            # a per-wheel direction instead of losing directed credit.
            demand = safe_command[:, 1:2] + yaw[:, None] * self._hip_x
            magnitude = demand.abs()
            # A wheel whose demand is small relative to the others need not
            # step for this command; it is excluded from the group score.
            floor = torch.clamp(.2 * magnitude.amax(-1, keepdim=True), min=.005)
            leg_directed = (yaw != 0.)[:, None] & (magnitude >= floor)
            direction = demand.sign()
            mode = torch.where(leg_directed, direction, 2. * yaw.sign()[:, None]).to(self._mode.dtype)
        active = active.bool()
        enabled = active & valid
        leg_directed &= enabled[:, None]
        directed = leg_directed.any(-1)
        mode = torch.where(enabled[:, None], mode, torch.zeros_like(mode))
        # A flight cannot span separate commands, a sensor gap or a change
        # of that wheel's scoring regime.
        discard = (mode != self._mode) | ~enabled[:, None]
        if self._last_step is not None and step != self._last_step + 1:
            discard = torch.ones_like(discard)
        for value in (self.loaded_time, self.unloaded_time, self.flight_time,
                      self.quality_peak, self.phase,
                      self.anchor_y, self.touchdown_travel, self._share_ref):
            value.masked_fill_(discard, 0)
        self._mode.copy_(mode)
        self.directed_legs.copy_(leg_directed)
        self.directed_env.copy_(directed)
        self.balance_kappa = self._balance_kappa(step)
        self.trace.masked_fill_(~enabled[:, None], 0.)
        self.age.masked_fill_(~enabled, 0.)
        enabled4 = enabled[:, None]
        ground4 = ground_valid.bool()[:, None]
        loaded = (load >= 12.) & enabled4
        other_support = loaded.sum(-1, keepdim=True) - loaded.long() >= 2
        stable_support = ground4 & other_support
        qualifying_load = loaded & (~leg_directed | stable_support)
        interrupted_reload = (leg_directed & (self.flight_time > 0.)
                              & (self.loaded_time > 0.) & ~qualifying_load)
        self.age.add_(enabled.to(self.age.dtype) * self.dt).clamp_max_(.5)
        self.trace.mul_(self.decay)
        self.loaded_time.copy_(torch.where(qualifying_load, self.loaded_time + self.dt, 0.))
        self.loaded_time.clamp_max_(.06)
        stable_loaded = self.loaded_time >= .06 - 1.e-7

        # Count a departure even before a real unload qualifies. A hovering
        # leg cannot indefinitely preserve its arming state across weak taps.
        underway = ((self.phase == 1) | (self.phase == 2)) & (
            ~loaded | (self.flight_time > 0.))
        self.flight_time.copy_(torch.where(underway, self.flight_time + self.dt, 0.))
        invalid_flight = underway & ((self.flight_time > .6 + 1.e-7)
                                     | ~other_support | ~ground4)
        invalid_flight |= interrupted_reload | (leg_directed & ~stable_support)
        self.phase.masked_fill_(invalid_flight, 3)
        self.unloaded_time.masked_fill_(invalid_flight, 0.)

        self.quality_peak.masked_fill_(invalid_flight, 0.)
        # Graded evidence, not a positive reward for remaining in the air.
        # Quality cannot accumulate through repeated tiny lifts or a long hover.
        eligible = (enabled4 & ground4 & ((self.phase == 1) | (self.phase == 2))
                    & (load < 12.) & (clearance > .0005) & other_support)
        quality = ((12. - load) / 8.).clamp(0., 1.) * ((clearance - .0005) / .0075).clamp(0., 1.)
        self.unloaded_time.copy_(torch.where(eligible, self.unloaded_time + self.dt, 0.))
        # Evaluate only uninterrupted windows. Earlier, lower clearance during
        # a smooth lift cannot dilute a later sustained clearance measurement.
        self.quality_window.masked_fill_(~eligible[..., None], 0.)
        self.quality_window[..., self._quality_cursor] = torch.where(eligible, quality, 0.)
        self._quality_cursor = (self._quality_cursor + 1) % self.quality_window.shape[-1]
        window_sum = self.quality_window.sum(dim=-1)
        if self._unused_oldest_fraction > 0.:
            window_sum -= self._unused_oldest_fraction * self.quality_window[..., self._quality_cursor]
        qualified = eligible & (self.unloaded_time >= self._quality_window_s - 1.e-7)
        mean_quality = window_sum * (self.dt / self._quality_window_s)
        self.quality_peak.copy_(torch.where(qualified,
            torch.maximum(self.quality_peak, mean_quality.clamp(0., 1.)), self.quality_peak))
        self.phase.masked_fill_(qualified, 2)

        completed = (enabled4 & ground4 & (self.phase == 2)
                     & stable_loaded & other_support & ~invalid_flight)
        self.last_placement_quality.zero_()
        if wheel_y is not None:
            # Keep the displacement that survived the full reload window.
            # Loaded sliding cannot manufacture additional repositioning.
            first_touch = underway & qualifying_load & (self.loaded_time <= self.dt + 1.e-7)
            travel = (wheel_y - self.anchor_y) * direction
            held = torch.minimum(self.touchdown_travel, travel)
            self.touchdown_travel.copy_(torch.where(first_touch, travel,
                torch.where(underway & qualifying_load, held, self.touchdown_travel)))
            quality = self.quality_peak * (self.touchdown_travel / .005).clamp(0., 1.)
            self.last_placement_quality.copy_(torch.where(
                completed & leg_directed & ~terminated[:, None], quality, 0.))
        self.trace.copy_(torch.where(completed,
            torch.maximum(self.trace, self.quality_peak), self.trace))
        # Stable loading is also required before the first attempt and after
        # a disallowed/overlong flight. Re-arming itself earns no credit.
        rearm = (enabled4 & ground4 & stable_loaded & ((self.phase != 2) | completed)
                 & (~leg_directed | other_support))
        if wheel_y is not None:
            # A planted wheel's own recent load share is the reference. A slow
            # release tracks steady redistribution without erasing a developing
            # unload at every frame. Fully supported but already unloading wheels
            # can therefore receive an early signal before reaching the 12 N gate.
            share = load / load.sum(-1, keepdim=True).clamp_min(1.)
            new_stance = rearm & ((self.phase != 1) | underway)
            reference = torch.maximum(share, torch.lerp(self._share_ref, share, self._ref_rate))
            self._share_ref.copy_(torch.where(rearm, torch.where(new_stance, share, reference), self._share_ref))
            relief = ((1. - share / self._share_ref.clamp_min(1.e-6) - .05) / .80).clamp(0., 1.)
            height = ((clearance - .0005) / .0075).clamp(0., 1.)
            placement = (travel / .005).clamp(0., 1.)
            # Progress can be recovered only while supported, armed, and before
            # touchdown. The full cycle reward below still needs a stable landing.
            preparing = (leg_directed & stable_support & ((self.phase == 1) | (self.phase == 2))
                         & ~(underway & loaded) & ~terminated[:, None])
            # Keep a small advance for shifting load; most of the advance
            # requires real tire clearance, with full value for directed travel.
            progress = torch.where(preparing, relief * (.20 + .80 * height * (.75 + .25 * placement)), 0.)
            self.anchor_y.copy_(torch.where(rearm, wheel_y, self.anchor_y))
        self.phase.masked_fill_(rearm, 1)
        self.flight_time.masked_fill_(rearm, 0.)
        self.unloaded_time.masked_fill_(rearm, 0.)
        self.quality_peak.masked_fill_(rearm, 0.)

        deficit = (1. - self.trace).clamp(0., 1.).square()
        cost = .5 * deficit.mean(-1) + .5 * deficit.topk(2, dim=-1).values.mean(-1)
        cost *= (self.age / .5).clamp(0., 1.)
        cost = torch.where(enabled, strength * cost, 0.)
        if wheel_y is not None:
            supported_turn = directed & ground_valid.bool() & (loaded.sum(-1) >= 2) & ~terminated
            self.recent_placement.masked_fill_(discard | ~supported_turn[:, None], 0.)
            prior = self.recent_placement * self.placement_decay
            achieved = torch.maximum(prior, self.last_placement_quality)
            score = self._group_score(achieved, leg_directed)
            gain = (score - self._group_score(prior, leg_directed)).clamp(0., 1.)
            price = .30 - .20 * ((yaw.abs() - .30) / .70).clamp(0., 1.)
            self.last_event_reward.copy_(strength * price * gain)
            # A supported turn with recent real landings receives up to the
            # yaw-tracking reward rate. Each leg's evidence expires on its own.
            # Load transfer, hovering and dragging cannot renew it.
            self.recent_placement.copy_(achieved)
            self.last_replant_reward.copy_(1.5 * self.dt * strength * score)
            # Settle the previous shaping advance even on a stop or reversal.
            pending = (self._group_score(torch.maximum(achieved, progress), leg_directed) - score).clamp_min(0.)
            potential = strength * price * pending / 3.
            self.last_shaping_reward.copy_(self.discount * potential - self.last_potential)
            self.last_potential.copy_(potential)
            # RewardManager applies -0.05 * dt to this density. All components
            # above already include the command gate and have per-step units.
            cost = torch.where(directed, 0., cost) - (
                self.last_event_reward + self.last_replant_reward + self.last_shaping_reward) / (.05 * self.dt)
        self._last_step = step
        self._last_value = torch.where(valid, cost, torch.full_like(cost, torch.nan))
        return self._last_value.clone()


class TurnParticipation(ManagerTermBase):
    """Observe completed four-leg participation during confirmed level turns."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        self._sensor_names = tuple(cfg.params['sensor_names'])
        robot = env.scene[self._name]
        self._joint_ids = (list(range(len(robot.joint_names)))[asset.joint_ids]
                           if isinstance(asset.joint_ids, slice) else list(asset.joint_ids))
        self._body_ids = (list(range(len(robot.body_names)))[asset.body_ids]
                          if isinstance(asset.body_ids, slice) else list(asset.body_ids))
        if tuple(robot.joint_names[i] for i in self._joint_ids) != tuple(D2W_LEG_JOINT_ORDER):
            raise ValueError('Turn participation requires canonical twelve leg joints')
        self._body_names = [robot.body_names[i] for i in self._body_ids]
        if self._body_names != ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']:
            raise ValueError('Turn participation requires canonical four wheel bodies')
        self.tracker = ParticipationTracker(env.num_envs, env.device, env.step_dt,
                                           robot.data.joint_pos.torch.dtype)
        self._balance = (int(cfg.params.get('axle_balance_ramp_updates', 3000)),
                         float(cfg.params.get('axle_balance_power', .5)))
        ramp_updates, power = self._balance
        if ramp_updates < 0 or not math.isfinite(power) or not 0. < power <= 1.:
            raise ValueError('Axle balance needs a nonnegative ramp and power in (0, 1]')
        self.tracker.axle_balance_power = power
        # Until the runner binds the objective origin, ramp from step zero.
        steps = int(getattr(env.cfg.commands.base_velocity, 'num_steps_per_iter', 24))
        self.bind_balance_schedule(0, steps)
        self._last_step = None
        self._last_value = self.tracker.age.clone()
        self._slow_exposure = None
        self._slow_events = None

    def bind_balance_schedule(self, origin_update, steps_per_update):
        """Start the axle-balance ramp at the first PPO update of this objective."""
        if int(steps_per_update) < 1 or int(origin_update) < 0:
            raise ValueError('Axle-balance schedule needs a nonnegative origin and positive rollout length')
        self.tracker.set_balance_schedule(int(origin_update) * int(steps_per_update),
                                          self._balance[0] * int(steps_per_update))

    def reset(self, env_ids=None):
        self.tracker.reset(env_ids)
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    @torch.no_grad()
    def __call__(self, env, asset_cfg, sensor_names, axle_balance_ramp_updates=3000, axle_balance_power=.5):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or (int(axle_balance_ramp_updates), float(axle_balance_power)) != self._balance):
            raise ValueError('Turn participation parameters cannot change during an episode')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        load, clearance, ground_valid, center_b, valid = turn_contact_state(
            env, robot, self._joint_ids, self._body_ids, self._body_names, sensor_names)
        command = env.command_manager.get_command('base_velocity')
        # v42: stepping incentives only for tight turns (rewards.STEP_TURN_RADIUS_M).
        strength = step_turn_strength(command)
        valid &= torch.isfinite(command).all(-1) & torch.isfinite(clearance).all(-1)
        term = env.command_manager.get_term('base_velocity')
        active = term.level_support & (strength > 0.)
        value = self.tracker.update(load, clearance, active, valid, step, ground_valid,
                                    wheel_y=center_b[..., 1], command=command,
                                    strength=strength, terminated=getattr(env, 'reset_buf', None))
        # CommandTerm.reset publishes and then zeros these counters for its
        # reset rows. Separate counts and seconds retain the exposure of
        # episodes without a slow turn when rates are computed from logs.
        if self._slow_exposure is None and hasattr(term, 'metrics'):
            self._slow_exposure = torch.zeros_like(self.tracker.age)
            self._slow_events = self._slow_exposure.new_zeros((4, env.num_envs))
            term.metrics['slow_turn_exposure_s'] = self._slow_exposure
            for index, leg in enumerate(('FL', 'FR', 'RL', 'RR')):
                term.metrics[f'slow_turn_{leg}_q50_placements'] = self._slow_events[index]
            # Every directed level turn, including arcs with sidestep. Front
            # versus rear counts expose a single-axle stepping gait directly.
            self._turn_exposure = torch.zeros_like(self.tracker.age)
            self._turn_events = self._turn_exposure.new_zeros((4, env.num_envs))
            term.metrics['directed_turn_exposure_s'] = self._turn_exposure
            for index, leg in enumerate(('FL', 'FR', 'RL', 'RR')):
                term.metrics[f'directed_turn_{leg}_q50_placements'] = self._turn_events[index]
        if self._slow_exposure is not None:
            yaw = command[:, 2].abs()
            # Keep the v33 slow-turn definition (pure yaw or near-zero sidestep)
            # so placement counts stay comparable across objectives.
            slow = (self.tracker.directed_env & (command[:, 1].abs() <= .10 * yaw)
                    & (yaw >= .08)
                    & (yaw <= .30) & (command[:, 0].abs() <= .30))
            self._slow_exposure.add_(slow * self.tracker.dt)
            self._slow_events.add_(((self.tracker.last_placement_quality >= .5) & slow[:, None]).T)
            directed = self.tracker.directed_env
            self._turn_exposure.add_(directed * self.tracker.dt)
            self._turn_events.add_(((self.tracker.last_placement_quality >= .5) & directed[:, None]).T)
        self._last_step = step
        self._last_value = value
        return self._last_value.clone()


__all__ = ['ParticipationTracker', 'TurnParticipation', 'turn_contact_state']
