"""Dense credit for lateral wheel relocation during level turns (v37).

v36 from-zero replay in MuJoCo (model_2600 to model_9800, wheel mu 0.8 and
0.3, yaw 0.6-2.0 rad/s) found every checkpoint turning by skid steering.
Three wheels unload by 0.5-2 cm at 2-6 Hz without lateral travel (dy ~ 0),
the front-outer wheel never unloads, and leg joint std stays near 0.03 rad.
turn_participation pays only after a complete qualified cycle: 60 ms unload
at >= 8 mm, two other supports, 60 ms stable reload and >= 5 mm directed
travel. Its credit stayed near zero (0.003 placements per turning second).

A planted wheel at body x_i drifts laterally in the body frame at
-(vy + wz x_i) while the body turns. A stepping turn needs two motions. While
loaded, the hip follows that drift. While lifted, the wheel is carried back
along d_i = sign(vy + wz x_i).

The term pays the signed body-frame lateral wheel velocity v_i. v_i comes
from joint forward kinematics only, so body yaw alone earns nothing:

    u_i = q_i * max(d_i v_i, 0) * [load < 5 N]
          + min(d_i v_i, 0) * [load < 20 N]

q_i is tire clearance quality, rising from 0.5 cm to full at 2 cm. u_i is
normalized by max(|vy + wz x_i|, 0.05 m/s) and clipped to [-4, 4]. Moving a
wheel back is free only while it carries >= 20 N, which is the stance sweep
that follows the ground. A lifted wheel that wiggles, or one lifted low and
dragged back under light load, therefore earns no net credit.

Each wheel's u_i is averaged with a 0.4 s time constant and capped at 1.5.
A wheel that fully replaces scrub averages its stance fraction, about 0.75
for a four-beat gait, with swing peaks below the cap. The payout is

    strength * (0.5 mean + 0.5 mean of the two weakest required wheels)

A passive front wheel (FR in v36 left turns) withholds about 40% of the
credit. Over-stepping beyond the drift needs the loaded wheel to be dragged
back across the ground; that scrub is priced by rolling_slip, and the cap
bounds what the extra swing can earn.

turn_chatter prices touchdowns during a level turn whose unload (load < 5 N
for at least one control step) peaked below 1.5 cm clearance or carried the
wheel less than 1 cm along d_i. These micro-hops only shed scrub cost. Each
one returns 1/dt for one step, so it costs |weight| after the reward
manager's dt scaling. The cost ramps in over ``chatter_ramp_updates`` PPO
updates, giving stepping time to be discovered first.

turn_leg_idle (v38) prices a required wheel that has not completed an
effective step (lift >= 1.5 cm and >= 1 cm travel along d_i, the same test
as turn_chatter) for longer than its grace time

    grace_i = max(1.2 s, 0.04 m / max(|vy + wz x_i|, 1e-6))

i.e. one step per 4 cm of accumulated drift, never more often than every
1.2 s. Overdue time ramps the per-wheel cost from 0 to 1 over 1 s. The cost
is strength * (0.5 mean + 0.5 max) over the required wheels, so one wheel
that is never lifted costs 0.625 and full skid steering costs 1. v37 replays
with the user still showed one front wheel (the front-outer wheel, mirrored
by the symmetry augmentation) staying planted while the other three stepped:
withholding about 40% of the relocation credit was not enough against the
load shift that lifting the most loaded wheel needs. The cost ramps in over
``idle_ramp_updates`` PPO updates so stepping is discovered first.

Reward-side state only; no observation, action or network change.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .rewards import step_turn_strength
from .turn_participation import turn_contact_state

LOAD_AIR_N = 5.
LOAD_STANCE_N = 20.
LOAD_TOUCHDOWN_N = 12.
CLEARANCE_LOW_M = .005
CLEARANCE_FULL_M = .02
DEMAND_FLOOR_M_S = .05
RATE_CLIP = 4.
EMA_TAU_S = .4
CREDIT_CAP = 1.5
HOP_MIN_CLEARANCE_M = .015
HOP_MIN_TRAVEL_M = .01
IDLE_GRACE_S = 1.2
IDLE_TRAVEL_M = .04
IDLE_RAMP_S = 1.
HIP_X_M = (.1934, .1934, -.1934, -.1934)


class RelocationTracker:
    """Pure tensor state for turn relocation. ``update`` caches per step.

    Inputs per call: load/clearance/wheel_y [N,4], command [N,3],
    strength/active/valid/ground_valid [N]. Returns (reward [N], chatter [N]).
    Rows that are not active, or not valid, keep no history.
    """

    def __init__(self, num_envs, device, dt, dtype=torch.float32):
        if not math.isfinite(dt) or dt <= 0. or dt > .06:
            raise ValueError('Relocation tracker requires 0 < control dt <= 0.06 s')
        self.dt = float(dt)
        self.alpha = 1. - math.exp(-self.dt / EMA_TAU_S)
        shape = (num_envs, 4)
        self.ema = torch.zeros(shape, device=device, dtype=dtype)
        self.last_y = torch.zeros_like(self.ema)
        self.has_last = torch.zeros(shape, device=device, dtype=torch.bool)
        self.air = torch.zeros_like(self.has_last)
        self.peak = torch.zeros_like(self.ema)
        self.start_y = torch.zeros_like(self.ema)
        self.swing_dir = torch.zeros_like(self.ema)
        self.hip_x = self.ema.new_tensor(HIP_X_M)
        self.required = torch.zeros_like(self.has_last)
        # Diagnostics of the latest step (meters of credited air travel,
        # effective landings and micro-hops per wheel).
        self.last_travel = torch.zeros_like(self.ema)
        self.last_effective = torch.zeros_like(self.has_last)
        self.last_hop = torch.zeros_like(self.has_last)
        # v38: seconds since each required wheel's last effective step, the
        # overdue fraction of the latest step and the resulting idle cost.
        self.idle = torch.zeros_like(self.ema)
        self.last_overdue = torch.zeros_like(self.ema)
        self.last_idle_cost = torch.zeros(num_envs, device=device, dtype=dtype)
        self._last_step = None
        self._last_reward = torch.zeros(num_envs, device=device, dtype=dtype)
        self._last_chatter = torch.zeros_like(self._last_reward)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.ema, self.last_y, self.has_last, self.air, self.peak, self.start_y,
                      self.swing_dir, self.required, self.last_travel, self.last_effective,
                      self.last_hop, self.idle, self.last_overdue, self.last_idle_cost,
                      self._last_reward, self._last_chatter):
            value[ids] = 0

    @torch.no_grad()
    def update(self, load, clearance, wheel_y, command, strength, active, valid, step,
               ground_valid=None):
        step = int(step)
        if step == self._last_step:
            return self._last_reward.clone(), self._last_chatter.clone()
        if load.shape != self.ema.shape or clearance.shape != self.ema.shape or wheel_y.shape != self.ema.shape:
            raise ValueError('Relocation needs canonical [N,4] load, clearance and wheel y')
        n = load.shape[0]
        if command.shape != (n, 3) or strength.shape != (n,) or active.shape != (n,) or valid.shape != (n,):
            raise ValueError('Relocation command must be [N,3] and strength/active/valid [N]')
        if ground_valid is None:
            ground_valid = torch.ones_like(active, dtype=torch.bool)
        valid = (valid.bool() & torch.isfinite(load).all(-1) & torch.isfinite(clearance).all(-1)
                 & torch.isfinite(wheel_y).all(-1) & torch.isfinite(command).all(-1)
                 & torch.isfinite(strength) & (strength >= 0.) & (strength <= 1.))
        enabled = active.bool() & valid
        enabled4 = enabled[:, None]
        safe_load = torch.where(enabled4, load, 0.)
        safe_clear = torch.where(enabled4 & ground_valid.bool()[:, None], clearance, 0.)
        safe_y = torch.where(enabled4, wheel_y, 0.)
        safe_command = torch.where(enabled4, command, 0.)
        safe_strength = torch.where(enabled, strength, 0.)

        demand = safe_command[:, 1:2] + safe_command[:, 2:3] * self.hip_x
        magnitude = demand.abs()
        direction = demand.sign()
        floor = torch.clamp(.2 * magnitude.amax(-1, keepdim=True), min=.005)
        required = enabled4 & (safe_command[:, 2:3] != 0.) & (magnitude >= floor)

        history = self.has_last & enabled4
        if self._last_step is None or step != self._last_step + 1:
            history = torch.zeros_like(history)
        velocity = torch.where(history, (safe_y - self.last_y) / self.dt, 0.)
        directed_v = direction * velocity
        quality = ((safe_clear - CLEARANCE_LOW_M) / (CLEARANCE_FULL_M - CLEARANCE_LOW_M)).clamp(0., 1.)
        lifted = safe_load < LOAD_AIR_N
        unsupported = safe_load < LOAD_STANCE_N
        rate = (torch.where(lifted, quality * directed_v.clamp_min(0.), 0.)
                + torch.where(unsupported, directed_v.clamp_max(0.), 0.))
        rate = (rate / magnitude.clamp_min(DEMAND_FLOOR_M_S)).clamp(-RATE_CLIP, RATE_CLIP)
        rate = torch.where(required & history, rate, 0.)
        # A change of the required set or of a wheel's direction restarts it.
        restart = ~enabled4 | ~required | ((direction != self.swing_dir) & self.air)
        self.ema.copy_(torch.where(enabled4 & required, self.ema + self.alpha * (rate - self.ema), 0.))
        credit = self.ema.clamp_max(CREDIT_CAP)
        count = required.sum(-1)
        mean = torch.where(required, credit, 0.).sum(-1) / count.clamp_min(1)
        lowest = torch.where(required, credit, torch.full_like(credit, 2. * CREDIT_CAP)).topk(
            2, dim=-1, largest=False).values
        weakest = torch.where(count >= 2, lowest.mean(-1), mean)
        score = torch.where(count > 0, .5 * mean + .5 * weakest, 0.)
        reward = safe_strength * score

        # Touchdown classification for chatter. Hysteresis: a wheel is in the
        # air from load < 5 N until load >= 12 N.
        self.air.masked_fill_(restart, False)
        start = required & lifted & ~self.air
        self.start_y.copy_(torch.where(start, safe_y, self.start_y))
        self.swing_dir.copy_(torch.where(start, direction, self.swing_dir))
        self.peak.copy_(torch.where(start, safe_clear, torch.where(self.air, torch.maximum(self.peak, safe_clear), self.peak)))
        landing = self.air & required & (safe_load >= LOAD_TOUCHDOWN_N)
        travel = self.swing_dir * (safe_y - self.start_y)
        good = (self.peak >= HOP_MIN_CLEARANCE_M) & (travel >= HOP_MIN_TRAVEL_M)
        hop = landing & ~good & ground_valid.bool()[:, None]
        self.last_effective.copy_(landing & good)
        self.last_hop.copy_(hop)
        # Idle timers restart after an effective step or when a wheel stops
        # being required; nothing accrues outside requested level turns.
        idle = torch.where(required, self.idle + self.dt, 0.)
        idle = torch.where(landing & good, 0., idle)
        self.idle.copy_(idle)
        grace = (IDLE_TRAVEL_M / magnitude.clamp_min(1.e-6)).clamp_min(IDLE_GRACE_S)
        overdue = torch.where(required, ((idle - grace) / IDLE_RAMP_S).clamp(0., 1.), 0.)
        self.last_overdue.copy_(overdue)
        idle_score = .5 * overdue.sum(-1) / count.clamp_min(1) + .5 * overdue.amax(-1)
        idle_cost = safe_strength * torch.where(count > 0, idle_score, 0.)
        self.air.copy_(torch.where(start, True, torch.where(landing | ~required, False, self.air)))
        self.peak.masked_fill_(~self.air, 0.)
        chatter = safe_strength * hop.sum(-1).to(reward.dtype) / self.dt

        self.last_travel.copy_(torch.where(required & history & lifted,
                                           quality * directed_v.clamp_min(0.) * self.dt, 0.))
        self.required.copy_(required)
        self.last_y.copy_(safe_y)
        self.has_last.copy_(enabled4.expand_as(self.has_last))
        self._last_step = step
        # Nonfinite input surfaces as NaN for the rollout finite-value checks.
        self._last_reward = torch.where(valid, reward, torch.full_like(reward, torch.nan))
        self._last_chatter = torch.where(valid, chatter, torch.full_like(chatter, torch.nan))
        self.last_idle_cost = torch.where(valid, idle_cost, torch.full_like(idle_cost, torch.nan))
        return self._last_reward.clone(), self._last_chatter.clone()


class TurnRelocation(ManagerTermBase):
    """Signed lateral relocation of lifted wheels during level turns."""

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
            raise ValueError('Turn relocation requires canonical twelve leg joints')
        self._body_names = [robot.body_names[i] for i in self._body_ids]
        if self._body_names != ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']:
            raise ValueError('Turn relocation requires canonical four wheel bodies')
        self._chatter_ramp_updates = int(cfg.params.get('chatter_ramp_updates', 2000))
        self._idle_ramp_updates = int(cfg.params.get('idle_ramp_updates', 3000))
        if self._chatter_ramp_updates < 0 or self._idle_ramp_updates < 0:
            raise ValueError('Chatter and idle ramps must be nonnegative')
        self.tracker = RelocationTracker(env.num_envs, env.device, env.step_dt,
                                         robot.data.joint_pos.torch.dtype)
        self._origin_step = 0
        self._ramp_steps = 0
        self._idle_ramp_steps = 0
        steps = int(getattr(env.cfg.commands.base_velocity, 'num_steps_per_iter', 24))
        self.bind_schedule(0, steps)
        self._step = None
        self._reward = torch.zeros(env.num_envs, device=env.device)
        self._chatter = torch.zeros_like(self._reward)
        self._idle = torch.zeros_like(self._reward)
        self._metrics = None

    def bind_schedule(self, origin_update, steps_per_update):
        """Start the chatter and idle ramps at the first PPO update of this objective."""
        origin_update, steps_per_update = int(origin_update), int(steps_per_update)
        if steps_per_update < 1 or origin_update < 0:
            raise ValueError('Turn relocation schedule needs a nonnegative origin and positive rollout length')
        self._origin_step = origin_update * steps_per_update
        self._ramp_steps = self._chatter_ramp_updates * steps_per_update
        self._idle_ramp_steps = self._idle_ramp_updates * steps_per_update

    def chatter_ramp(self, step):
        if self._ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._ramp_steps, 0.), 1.)

    def idle_ramp(self, step):
        if self._idle_ramp_steps <= 0:
            return 1.
        return min(max((step - self._origin_step) / self._idle_ramp_steps, 0.), 1.)

    def reset(self, env_ids=None):
        self.tracker.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._reward[ids] = 0.
        self._chatter[ids] = 0.
        self._idle[ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them.
        # Rates: turn_reloc_{leg}_m / turn_reloc_exposure_s (m/s of credited
        # air travel), turn_steps_effective / exposure, turn_hops / exposure.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {'turn_reloc_exposure_s': torch.zeros_like(self._reward),
                         'turn_steps_effective': torch.zeros_like(self._reward),
                         'turn_hops': torch.zeros_like(self._reward)}
        for leg in ('FL', 'FR', 'RL', 'RR'):
            self._metrics[f'turn_reloc_{leg}_m'] = torch.zeros_like(self._reward)
            # v38: seconds a required wheel spent overdue for a step; the
            # fraction of turning time = turn_overdue_{leg}_s / exposure.
            self._metrics[f'turn_overdue_{leg}_s'] = torch.zeros_like(self._reward)
        for key, value in self._metrics.items():
            term.metrics[key] = value

    @torch.no_grad()
    def update(self, env):
        step = int(env.common_step_counter)
        if step == self._step:
            return self._reward, self._chatter
        robot = env.scene[self._name]
        load, clearance, ground_valid, center_b, valid = turn_contact_state(
            env, robot, self._joint_ids, self._body_ids, self._body_names, self._sensor_names)
        command = env.command_manager.get_command('base_velocity')
        # v42: stepping incentives only for tight turns (rewards.STEP_TURN_RADIUS_M).
        strength = step_turn_strength(command)
        term = env.command_manager.get_term('base_velocity')
        active = term.level_support & (strength > 0.)
        reward, chatter = self.tracker.update(load, clearance, center_b[..., 1], command, strength,
                                              active, valid, step, ground_valid)
        self._reward = reward
        self._chatter = self.chatter_ramp(step) * chatter
        self._idle = self.idle_ramp(step) * self.tracker.last_idle_cost
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            directed = self.tracker.required.any(-1)
            self._metrics['turn_reloc_exposure_s'].add_(directed.to(self._reward.dtype) * self.tracker.dt)
            self._metrics['turn_steps_effective'].add_(self.tracker.last_effective.sum(-1).to(self._reward.dtype))
            self._metrics['turn_hops'].add_(self.tracker.last_hop.sum(-1).to(self._reward.dtype))
            for index, leg in enumerate(('FL', 'FR', 'RL', 'RR')):
                self._metrics[f'turn_reloc_{leg}_m'].add_(self.tracker.last_travel[:, index])
                self._metrics[f'turn_overdue_{leg}_s'].add_(
                    (self.tracker.last_overdue[:, index] > 0.).to(self._reward.dtype) * self.tracker.dt)
        self._step = step
        return self._reward, self._chatter

    def __call__(self, env, asset_cfg, sensor_names, chatter_ramp_updates=2000, idle_ramp_updates=3000):
        if (asset_cfg.name != self._name or tuple(sensor_names) != self._sensor_names
                or int(chatter_ramp_updates) != self._chatter_ramp_updates
                or int(idle_ramp_updates) != self._idle_ramp_updates):
            raise ValueError('Turn relocation parameters cannot change during training')
        reward, _ = self.update(env)
        return reward.clone()


def turn_chatter(env, source='turn_relocation'):
    """Micro-hop touchdowns of the shared relocation tracker (events / dt)."""
    term = env.reward_manager.get_term_cfg(source).func
    _, chatter = term.update(env)
    return chatter.clone()


def turn_leg_idle(env, source='turn_relocation'):
    """Overdue-step cost of required wheels from the shared relocation tracker."""
    term = env.reward_manager.get_term_cfg(source).func
    term.update(env)
    return term._idle.clone()


__all__ = ['RelocationTracker', 'TurnRelocation', 'turn_chatter', 'turn_leg_idle']
