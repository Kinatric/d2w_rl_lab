"""One D2W command sampler: zero / rolling / lateral / yaw / mixed commands."""
import torch
from d2w_rl_lab.cmd_utils.rl_gym_cmd import RLGymVelCommand
from .objectives.rewards import horizontal_velocity, level_support_mask, terrain_masks


def _signed_command_band(bounds, minimum, maximum):
    """Sample either feasible sign equally, including one-sided curriculum ranges."""
    lo, hi = bounds.unbind(-1)
    pos_lo, pos_hi = lo.clamp_min(minimum), hi.clamp_max(maximum)
    neg_lo, neg_hi = (-hi).clamp_min(minimum), (-lo).clamp_max(maximum)
    pos_ok, neg_ok = pos_lo <= pos_hi, neg_lo <= neg_hi
    choose_pos = pos_ok & (~neg_ok | (torch.rand_like(lo) < .5))
    lower = torch.where(choose_pos, pos_lo, neg_lo)
    upper = torch.where(choose_pos, pos_hi, neg_hi)
    magnitude = lower + torch.rand_like(lo) * (upper - lower)
    return torch.where(choose_pos, magnitude, -magnitude), pos_ok | neg_ok


def _prefer_stop_after_turn(xy_speed, yaw):
    return (yaw.abs() > .18) & (xy_speed < .22)


# v41: a blind policy cannot observe heading, so deployment closes heading
# with an outer loop that adds small yaw-rate requests while translating.
# v40 straight stair samples carried exactly zero yaw; the uniform mixed
# branch put |yaw| <= 0.12 rad/s in about 1.5% of stair motion. Practice the
# correction on part of the straight stair samples. Turn-gated terms stay off
# (turn_strength is zero below 0.12 rad/s) and the stop class is unchanged.
STAIR_HEADING_PROB = .35
STAIR_HEADING_YAW = .12

# v42: lateral (centripetal) acceleration limit of the issued command,
# |v_xy| * |wz| <= 2.5 m/s^2. The v41 flat ranges allowed 2 m/s with 2 rad/s
# (4 m/s^2). Static rollover over the wheel track needs g * 0.195 / 0.42 =
# 4.6 m/s^2 at nominal height, and sliding starts at mu * g (2.9 m/s^2 at
# mu 0.3). v40 replays at 4 m/s^2 rolled 0.08 rad outward with 7-15 wheel
# lifts per second and tracked 0.56-0.79 of the yaw rate. Yaw is reduced,
# speed is kept; the deployment filter applies the same limit.
LATERAL_ACCEL_LIMIT = 2.5


# v43: rolling arcs. In v42r1 (model_46000-50000) fast turns were the least
# practiced command: the mixed branch draws vy uniformly in +-1 m/s, so a
# 1.2-2.6 m/s request with |vy| < 0.1 m/s (rolling_gate on) was about 1% of
# flat motion samples, and most of those sat on the 2.5 m/s^2 clamp. MuJoCo
# replays of model_50000 tracked 0.73 of (2.0 m/s, 1.0-1.25 rad/s), lifted the
# inner front wheel 5-9 cm for 0.2-0.5 s at 1.5-3 Hz and rolled 0.06 rad
# outward; (2.0 m/s, 0.5 rad/s) tracked 0.11. ARC_PROB of the non-stair
# straight samples and of the non-practice mixed samples become arcs with
# vy = 0, the drawn vx, and |wz| = min(a / |vx|, |vx| / ARC_MIN_RADIUS_M) for a
# lateral acceleration a uniform in ARC_ACCEL_RANGE (inside the v42 limit).
# R >= 0.9 m keeps every arc on the rolling side of rewards.STEP_TURN_RADIUS_M.
ARC_PROB = .35
ARC_ACCEL_RANGE = (.20, 2.5)
ARC_MIN_RADIUS_M = .90
ARC_MIN_SPEED_M_S = .30


def rolling_arc_yaw(vx, accel, left, yaw_bounds, min_radius=ARC_MIN_RADIUS_M):
    """Signed arc yaw rate [N]: |wz| = min(a / |vx|, |vx| / R_min), clamped to the yaw range."""
    if min_radius <= 0.:
        raise ValueError('Arc radius must be positive')
    speed = vx.abs().clamp_min(1.e-6)
    magnitude = torch.minimum(accel / speed, speed / min_radius)
    lo, hi = yaw_bounds.unbind(-1)
    signed = torch.where(left, magnitude, -magnitude)
    return torch.minimum(torch.maximum(signed, lo), hi)


def limit_lateral_acceleration(command, limit=LATERAL_ACCEL_LIMIT):
    """Clamp |wz| to limit / |v_xy| in place on a [N,3] command; returns it."""
    speed = command[:, :2].norm(dim=-1)
    bound = limit / speed.clamp_min(1.e-6)
    command[:, 2] = torch.maximum(torch.minimum(command[:, 2], bound), -bound)
    return command


class D2WNativeCommand(RLGymVelCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.quiet_age = torch.zeros(self.num_envs, device=self.device)
        self.parking_age = torch.zeros_like(self.quiet_age)
        self.level_support = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._landing_turn_pending = torch.zeros_like(self.level_support)
        self.parking_on_level = torch.zeros_like(self.level_support)
        self.requested_distance = torch.zeros_like(self.quiet_age)
        self.tracking_progress = torch.zeros_like(self.quiet_age)
        self._step_command = torch.zeros_like(self.command)
        self._step_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._episode_start_xy = self.robot.data.root_pos_w.torch[:, :2].clone()
        self._step_start_xy = self._episode_start_xy.clone()
        self._commanded_displacement_xy = torch.zeros_like(self._episode_start_xy)
        self.max_commanded_distance = torch.zeros_like(self.quiet_age)

    def begin_step(self):
        """Lock the command paired with the action, before physics or resampling."""
        self._step_command.copy_(self.command)
        self._step_start_xy.copy_(self.robot.data.root_pos_w.torch[:, :2])
        self._step_pending.fill_(True)
        quiet = self.command.abs().amax(-1) < 1.e-6
        self.quiet_age = torch.where(quiet, self.quiet_age + self._env.step_dt, 0.)
        # These are reward-side measurements. They never change motor targets.
        flat, stairs = terrain_masks(self._env)
        self.level_support.copy_(level_support_mask(self._env, flat, stairs))
        # Latch only the availability of a level stopping surface. No hidden
        # position/heading reference, no motor targets and no extra actor state.
        self.parking_on_level.copy_((self.level_support | self.parking_on_level) & quiet)
        self.parking_age.copy_(torch.where(self.parking_on_level, self.parking_age + self._env.step_dt, 0.))

    def record_completed_step(self, env_ids=None):
        """Count one physical interval exactly once, including the terminal one.

        D2WEnv calls this for terminating rows before the scene/curriculum reset.
        CommandManager calls it for the surviving rows after the physical step.
        A public reset, a repeated call, and freshly reset rows have no pending
        interval and therefore cannot contribute artificial reset velocities.
        """
        ids = slice(None) if env_ids is None else self._ids(env_ids)
        if isinstance(ids, torch.Tensor) and not len(ids):
            return
        pending = self._step_pending[ids]
        command = self._step_command[ids, :2]
        speed = command.norm(dim=-1)
        velocity = horizontal_velocity(self.robot)[ids]
        # Task-tracking quality integrated in distance units, not physical net
        # displacement. For same-direction underspeed v=alpha*c (0<=alpha<=1),
        # this retains alpha*|c|. Backsliding, sideways error, overspeed and drift
        # during a zero command reduce credit instead of manufacturing progress.
        tracking_progress = speed - (velocity - command).norm(dim=-1)
        self.requested_distance[ids] += torch.where(pending, speed, 0.) * self._env.step_dt
        self.tracking_progress[ids] += torch.where(pending, tracking_progress, 0.) * self._env.step_dt
        # Integrate actual world-XY position increments only while translation
        # was requested. Excluding a parking interval here also prevents its
        # displacement from reappearing as credit when motion commands resume.
        moving = pending & (speed > 0.)
        delta_xy = self.robot.data.root_pos_w.torch[ids, :2] - self._step_start_xy[ids]
        self._commanded_displacement_xy[ids] += torch.where(moving[:, None], delta_xy, 0.)
        commanded_distance = self._commanded_displacement_xy[ids].norm(dim=-1)
        self.max_commanded_distance[ids] = torch.where(
            moving, torch.maximum(self.max_commanded_distance[ids], commanded_distance),
            self.max_commanded_distance[ids],
        )
        distance = (self.robot.data.root_pos_w.torch[ids, :2] - self._episode_start_xy[ids]).norm(dim=-1)
        self.max_move_distance[ids] = torch.where(
            pending, torch.maximum(self.max_move_distance[ids], distance), self.max_move_distance[ids]
        )
        self._step_pending[ids] = False

    def synchronize_curriculum(self):
        """Apply the restored iteration before the first resumed command sample."""
        self._update_command_range_curriculum()
        self._update_limit_vel_curriculum()
        self._update_env_command_ranges()

    def _ids(self, ids):
        if ids is None or isinstance(ids, slice):
            return torch.arange(self.num_envs, device=self.device)[ids or slice(None)]
        return torch.as_tensor(ids, device=self.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        self.quiet_age[ids] = 0.
        self.parking_age[ids] = 0.
        self.parking_on_level[ids] = False
        self.level_support[ids] = False
        self._landing_turn_pending[ids] = False
        self.requested_distance[ids] = 0.
        self.tracking_progress[ids] = 0.
        self._commanded_displacement_xy[ids] = 0.
        self.max_commanded_distance[ids] = 0.
        self._step_pending[ids] = False
        self._step_command[ids] = 0.
        result = super().reset(ids)
        self._episode_start_xy[ids] = self.robot.data.root_pos_w.torch[ids, :2]
        self._step_start_xy[ids] = self._episode_start_xy[ids]
        return result

    def _resample(self, env_ids):
        ids = self._ids(env_ids)
        if not len(ids):
            return
        if self.cfg.limit_vel_hold_prob == 1.0:
            super()._resample(ids)
            return
        self.synchronize_curriculum()
        # Sample unmodified requests first. The shared sampler clips fast vx
        # before this branch choice, which can accidentally turn lateral/yaw
        # branches into extra zero commands. Apply all clipping only at the end.
        ranges = self._env_command_ranges[ids]
        c = ranges[..., 0] + torch.rand(len(ids), 3, device=self.device) * (ranges[..., 1] - ranges[..., 0])
        u = torch.rand(len(ids), device=self.device)
        stairs = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        if self._terrain_lookup is not None:
            for name in ('stairs_up', 'stairs_down'):
                if name in self._terrain_lookup.names:
                    stairs |= self.current_terrain_ids[ids] == self._terrain_lookup.names.index(name)
        # Prefer motion-to-zero transitions over consecutive zero commands.
        # Preserve the relative mix of moving commands on each terrain.
        moving = self.command[ids].abs().amax(-1) >= 1.e-6
        prior_turn = _prefer_stop_after_turn(self.command[ids, :2].norm(dim=-1), self.command[ids, 2])
        stop_probability = torch.where(prior_turn, .44, torch.where(moving, .26, .06))
        zero = (u < stop_probability) | self._landing_turn_pending[ids]
        motion_u = (u - stop_probability) / (1. - stop_probability)
        landing_turn = stairs & self.level_support[ids] & (~zero) & (motion_u >= .78)
        straight = (~zero) & (motion_u < torch.where(stairs, .75, .375))
        lateral = (~zero) & (~stairs) & (motion_u >= .375) & (motion_u < .5625)
        yaw = (~zero) & (~stairs) & (motion_u >= .5625) & (motion_u < .6875)
        c[zero] = 0.
        c[straight, 1:] = 0.
        c[lateral, 0] = 0.; c[lateral, 2] = 0.
        c[yaw | landing_turn, :2] = 0.
        c[landing_turn, 2] = c[landing_turn, 2].clamp(-1.05, 1.05)
        self._landing_turn_pending[ids] = landing_turn
        # Cover the complete speed range without halving the prior high-speed
        # practice: 25% lower-half and 75% upper-half straight samples on non-stairs.
        # Stairs stay uniform, retaining slow placement at every curriculum stage.
        # The branch chooses a command only; it never modifies motor actions.
        bounds = self.env_command_ranges['lin_vel_x'][ids]
        positive = torch.rand(len(ids), device=self.device) < .5
        extreme = torch.where(positive, bounds[:, 1], bounds[:, 0])
        uniform = torch.rand(len(ids), device=self.device)
        fast_half = torch.rand(len(ids), device=self.device) < .75
        fraction = torch.where(stairs, uniform, .5 * uniform + .5 * fast_half)
        c[straight, 0] = (extreme * fraction)[straight]
        # Preserve the established short/long stop distribution and draw order.
        hold_scale = torch.where(torch.rand(len(ids), device=self.device) < .20, 2.6, .6)
        duration = torch.where(zero, self.cfg.resampling_time * hold_scale, self.cfg.resampling_time)

        # Reallocate part of each existing flat turn branch to persistent low-speed
        # commands. Slopes, rough terrain, stairs (including landings), and the
        # dedicated straight/lateral/stop branches keep their original sampling.
        flat, stair_tiles = terrain_masks(self._env)
        level_flat = flat[ids] & ~stair_tiles[ids] & ~stairs
        mixed = (~zero) & (motion_u >= .6875)
        low_yaw, yaw_ok = _signed_command_band(ranges[:, 2], .08, .30)
        low_vx, vx_ok = _signed_command_band(ranges[:, 0], .10, .40)
        turn_vx = torch.where(yaw, 0., low_vx)
        zero_allowed = (ranges[..., 0] <= 0.) & (ranges[..., 1] >= 0.)
        # Requests feed back into the next resample's stop probability. Keep
        # that classification as drawn, even when slow practice changes speed.
        same_stop_class = (_prefer_stop_after_turn(c[:, :2].norm(dim=-1), c[:, 2]) ==
                           _prefer_stop_after_turn(turn_vx.abs(), low_yaw))
        eligible = (level_flat & yaw_ok & zero_allowed[:, 1] &
                    same_stop_class & (c.abs().amax(-1) >= 1.e-6) &
                    ((yaw & zero_allowed[:, 0]) | (mixed & vx_ok)))
        practice_draw = torch.rand_like(low_yaw)
        practice = eligible & (practice_draw < 1. / 3.)
        # Half of the feasible low-yaw arc practice instead requests a pivot.
        # The same draw selects both groups. Their duration, yaw direction
        # and next stop-probability class are identical at |yaw| <= 0.18.
        slow_pivot = mixed & zero_allowed[:, 0] & (low_yaw.abs() <= .18) & (practice_draw < 1. / 6.)
        turn_vx = torch.where(slow_pivot, 0., turn_vx)
        c[practice, 0] = turn_vx[practice]
        c[practice, 1] = 0.
        c[practice, 2] = low_yaw[practice]
        # Within each eligible branch, (1/3)*1.5T + (2/3)*0.75T = T.
        turn_duration = self.cfg.resampling_time * torch.where(practice, 1.5, .75)
        duration = torch.where(eligible, turn_duration, duration)
        # Drawn after every earlier draw, leaving their order unchanged.
        heading_draw = torch.rand(len(ids), device=self.device)
        heading_yaw = (2. * torch.rand(len(ids), device=self.device) - 1.) * STAIR_HEADING_YAW
        heading = straight & stairs & (heading_draw < STAIR_HEADING_PROB)
        c[heading, 2] = heading_yaw[heading]
        # v43 rolling arcs (ARC_* above), drawn after every earlier draw. Stairs,
        # slow low-yaw practice, pivots and lateral steps keep their sampling;
        # |vx| >= 0.3 m/s keeps the stop class of the drawn request.
        # ARC_PROB = 0 restores the v42 sampler exactly (no extra draws).
        if ARC_PROB > 0.:
            arc_draw = torch.rand(len(ids), device=self.device)
            arc_accel = ARC_ACCEL_RANGE[0] + torch.rand(len(ids), device=self.device) * (
                ARC_ACCEL_RANGE[1] - ARC_ACCEL_RANGE[0])
            arc_left = torch.rand(len(ids), device=self.device) < .5
            arc = ((~stairs) & (straight | (mixed & ~practice)) & (c[:, 0].abs() >= ARC_MIN_SPEED_M_S)
                   & (arc_draw < ARC_PROB))
            c[arc, 1] = 0.
            c[arc, 2] = rolling_arc_yaw(c[:, 0], arc_accel, arc_left, ranges[:, 2])[arc]
        self._requested_velocity_command_b[ids] = c
        self._apply_terrain_command_limits(ids)
        self.commands_xy_accumulation[ids] += self.command[ids, :2]
        self.command_counter[ids] += 1
        self.last_is_limit_vel[ids] = False
        self.time_left[ids] = torch.where(landing_turn, 2.5, duration)

    def _apply_terrain_command_limits(self, env_ids=None):
        """Terrain limits and clip rules, then the v42 lateral-acceleration limit.

        Only the issued command is limited; the stored request keeps its yaw,
        so the full request returns when the speed drops.
        """
        super()._apply_terrain_command_limits(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self.velocity_command_b[rows] = limit_lateral_acceleration(self.velocity_command_b[rows].clone())

    def _update_command(self):
        self.record_completed_step()
        self._update_env_command_ranges()
        self._apply_terrain_command_limits()
        # Age only advances in begin_step, after the command is actually used.
        self.quiet_age[self.command.abs().amax(-1) >= 1.e-6] = 0.
