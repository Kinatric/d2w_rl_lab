"""Task-first wheeled quadruped rewards. All terms return [num_envs].
Weights in RewardsCfg are D2W starting hypotheses; no claimed published optimum.
Body velocity tracking uses yaw-aligned horizontal velocity (not pitch-dependent
body x), while the wheel slip is measured at a representative contact point.
"""
from __future__ import annotations
import torch
from .motor_load import effort_cost
from .wheel_geometry import (
    calf_interference_cost, maneuver_clearance_cost, sagittal_station_cost, stance_cost, tire_proximity_cost, wheel_centers,
)
from .zero_schedule import V40_TIRE_PROXIMITY_SHARE, blend, post_v40_ramp


def tracking_score(error_sq, std):
    """Gaussian peak plus a rational tail, strictly decreasing for error > 0."""
    x = error_sq / (std * std)
    return .75 * torch.exp(-x) + .25 / (1. + .25*x)


def horizontal_velocity(robot):
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    return quat_apply_inverse(yaw_quat(robot.data.root_quat_w.torch), robot.data.root_lin_vel_w.torch)[:, :2]


def _command(env):
    return env.command_manager.get_command('base_velocity')


def track_xy(env, std):
    error_sq = (_command(env)[:, :2] - horizontal_velocity(env.scene['robot'])).square().sum(-1)
    return tracking_score(error_sq, std)


def track_yaw(env, std):
    # World vertical axis, matching horizontal yaw rather than pitch-dependent body yaw.
    w = env.scene['robot'].data.root_ang_vel_w.torch[:, 2]
    return tracking_score((_command(env)[:, 2] - w).square(), std)


def terrain_masks(env):
    from d2w_rl_lab.utils.terrains import get_terrain_masks
    m = get_terrain_masks(env)
    zero = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    flat = m.get('flat', zero)
    if not m and env.scene.terrain.cfg.terrain_type == 'plane':
        flat = torch.ones_like(zero)
    return flat, m.get('stairs_up', zero) | m.get('stairs_down', zero)


def level_support_mask(env, flat, stairs):
    """Recognize a landing only when the scan covers the whole wheel footprint.

    Use measured world ray positions: a fixed body crop can miss a trailing
    wheel on the preceding tread. This only gates rewards and command sampling;
    it neither prescribes footholds nor modifies policy actions.
    """
    from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
    from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
    from .wheel_geometry import PAIR_CONTACT_DISTANCE_M

    robot = env.scene['robot']
    if not hasattr(env, '_level_support_leg_ids'):
        names = list(robot.joint_names)
        if any(names.count(name) != 1 for name in D2W_LEG_JOINT_ORDER):
            raise ValueError('Landing support requires all 12 canonical leg joints.')
        env._level_support_leg_ids = [names.index(name) for name in D2W_LEG_JOINT_ORDER]
    legs = robot.data.joint_pos.torch[:, env._level_support_leg_ids].reshape(-1, 4, 3)
    centers = wheel_centers(legs)
    root_q = robot.data.root_quat_w.torch
    centers_w = quat_apply(root_q[:, None, :].expand(-1, 4, -1), centers)
    yaw = yaw_quat(root_q)

    def horizontal_frame(points):
        # Use the backend math convention, including Isaac Lab 3's XYZW.
        return quat_apply_inverse(yaw[:, None, :].expand(-1, points.shape[1], -1), points)[..., :2]

    wheel_xy = horizontal_frame(centers_w)
    sensor = env.scene.sensors['height_scanner']
    hits = sensor.data.ray_hits_w.torch
    valid = torch.isfinite(hits).all(-1)
    safe_hits = torch.where(valid[..., None], hits, 0.)
    ray_xy = horizontal_frame(safe_hits - robot.data.root_pos_w.torch[:, None, :])
    resolution = float(sensor.cfg.pattern_cfg.resolution)
    if resolution <= 0.:
        raise ValueError('Landing support requires a positive scan resolution.')
    # Include the tire radius and retain the old central support region.
    # Snap outward to grid lines so a boundary between rays cannot shrink it.
    radius = PAIR_CONTACT_DISTANCE_M / 2.
    lower = torch.minimum(wheel_xy.amin(1) - radius, wheel_xy.new_tensor((-.30, -.25)))
    upper = torch.maximum(wheel_xy.amax(1) + radius, wheel_xy.new_tensor((.30, .25)))
    scan_lower, scan_upper = ray_xy.amin(1), ray_xy.amax(1)
    tolerance = 1.e-4  # World-position float32 roundoff; meters, not posture slack.
    lower = scan_lower + torch.floor((lower - scan_lower + tolerance) / resolution) * resolution
    upper = scan_lower + torch.ceil((upper - scan_lower - tolerance) / resolution) * resolution
    covered = ((lower >= scan_lower - tolerance) & (upper <= scan_upper + tolerance)).all(-1)
    region = ((ray_xy >= lower[:, None] - tolerance) &
              (ray_xy <= upper[:, None] + tolerance)).all(-1)
    high = torch.where(region & valid, safe_hits[..., 2], -torch.inf).amax(-1)
    low = torch.where(region & valid, safe_hits[..., 2], torch.inf).amin(-1)
    # Unknown/out-of-scan support is not certified as a flat stair landing.
    # Known flat tiles retain their existing classification.
    level = (valid.all(-1) & torch.isfinite(wheel_xy).all(dim=(1, 2)) &
             covered & region.any(-1) & ((high - low) <= .035))
    return flat | (stairs & level)


def turn_strength(command):
    yaw = ((command[:, 2].abs() - .12) / .48).clamp(0., 1.)
    # An ordinary arc is still a turn. Translation must not switch off all
    # posture learning at 0.7 m/s. Lateral steps retain extra freedom.
    mobility = 1. / (1. + (command[:, 0] / 1.).square()
                    + (command[:, 1] / .35).square())
    return yaw * mobility



def turn_activation(command):
    """Recognize requested level turning, including low yaw; not an IMU switch."""
    return ((command[:, 2].abs() - .02) / .18).clamp(0., 1.)


def level_turn_strength(command):
    """Level maneuver activation with the existing translation attenuation."""
    mobility = 1. / (1. + (command[:, 0] / 1.).square()
                    + (command[:, 1] / .35).square())
    return turn_activation(command) * mobility


# v42: stepping permission follows the requested turn radius, not |wz| alone.
# A wheel at the hip corner (x 0.193 m) scrubs sideways at wz*0.19 m/s in any
# arc, so the slip angle of a rolling wheel is about atan(0.19/R). At R = 4 m
# that is 2.7 degrees: skid steering costs a few cm/s of slip and the wheels
# should keep rolling. v40 MuJoCo replays (model_36000) still lifted wheels
# 3-6 times per second at R = 4 m because the turn stepping incentives read
# level_turn_strength, which is already 0.5 at 1 m/s with 0.25 rad/s. The gate
# is 1 at R <= 0.40 m (pivots and tight turns, slip angle >= 25 degrees) and 0
# at R >= 0.90 m (slip angle <= 12 degrees), linear in R between.
STEP_TURN_RADIUS_M = (.40, .90)


def turn_radius(command):
    """Requested turn radius |v_xy| / |wz| in meters (inf without yaw)."""
    speed = command[:, :2].norm(dim=-1)
    yaw = command[:, 2].abs()
    return torch.where(yaw > 1.e-6, speed / yaw.clamp_min(1.e-6), torch.full_like(speed, float('inf')))


def tight_turn_gate(command):
    """1 for pivots and tight turns, 0 for gentle arcs and straight motion."""
    lo, hi = STEP_TURN_RADIUS_M
    radius = turn_radius(command)
    gate = ((hi - radius) / (hi - lo)).clamp(0., 1.)
    # inf radius (no yaw) gives -inf / positive -> 0; keep NaN commands NaN.
    return torch.where(torch.isnan(radius), radius, gate)


def step_turn_strength(command):
    """level_turn_strength restricted to tight turns (v42 stepping gate)."""
    return level_turn_strength(command) * tight_turn_gate(command)


def rolling_gate(command):
    """v42 rolling activation [N] from the command alone (never achieved speed).

    1 for |vx| >= 0.3 m/s on a turn radius >= 0.9 m and for any |vx| >= 1.2 m/s;
    0 for pivots, tight slow turns and sideways steps (|vy| >= 0.3 m/s).
    """
    vx, vy = command[:, 0].abs(), command[:, 1].abs()
    moving = ((vx - .15) / .15).clamp(0., 1.)
    lateral = 1. - ((vy - .10) / .20).clamp(0., 1.)
    fast = ((vx - .80) / .40).clamp(0., 1.)
    return moving * lateral * torch.maximum(1. - tight_turn_gate(command), fast)


# v44: the posture slack of a turn follows the rolling gate, not |wz| alone.
# flat_rolling_stance, hip_alignment and turn_posture read turn_activation or
# |wz| / 0.8, so a 2 m/s arc at 1.25 rad/s had the full stepping-turn slack:
# no wheelbase/station target, a quarter of the hip weight, and turn_posture
# scaled by the speed attenuation (0.2 at 2 m/s). MuJoCo replays (flat, mu 0.8,
# 2 m/s at 0.5-1.25 rad/s, R 1.6-4 m): v42r1 model_50000 turned the FL and RR
# hips 0.16-0.30 rad (front axle 3 cm outward, rear axle 5 cm inward); v43
# model_54000-58000 turned both rear hips 0.20-0.31 rad toward the turn centre
# (rear axle centre 6.5-8 cm inward, the inner rear wheel 5-8 cm outside its
# standing track) and let two to four wheels trail 12-16 cm behind their hip
# stations. The rear wheels then carried 22-29 N against 88-112 N on the outer
# front wheel and lifted 6-7 times per second.
def rolling_turn_freedom(command, ramp=1.):
    """Turn posture slack [N]: turn_activation outside the rolling gate.

    Pivots, tight slow turns and sideways steps keep the full slack (stepping
    is allowed there); arcs inside the rolling gate (R >= 0.9 m at |vx| >= 0.3
    m/s, or |vx| >= 1.2 m/s) get none: the wheels roll and the stance is held.
    v44z: `ramp` (zero_schedule.post_v40_ramp) blends from the v40 slack
    turn_activation (ramp 0) to this (ramp 1).
    """
    return turn_activation(command) * (1. - ramp * rolling_gate(command))


def rolling_turn_strength(command, ramp=1.):
    """Rolling-arc activation [N]: turn_activation inside the rolling gate (no speed attenuation).

    v44z: scaled by `ramp`; 0 restores the v40 turn_posture strength.
    """
    return ramp * turn_activation(command) * rolling_gate(command)


# v45: banked rolling turns. In a rolling arc the ground force on the wheels
# tilts by atan(a / g) toward the turn centre (a = vx * wz, up to the 2.5 m/s^2
# command limit, 14 degrees). With the legs vertical the hips carry that
# sideways force, and the load moves to the outer wheels: the lateral load
# transfer ratio is (2h / w)(a / g cos(phi) - sin(phi)) for a lean phi into the
# turn (Eisman et al. 2026, wheeled-legged racing; h 0.42 m, track w 0.39 m here). All
# MuJoCo replays (flat, mu 0.8; v40 model_10000/36000, v44z model_4000-5800)
# rolled 1-4 degrees outward at 0.6-2 m/s and 1-1.6 rad/s; the inner wheels
# carried 25-40% of the load at 1-2 m/s and the outer rear hip of model_5800
# turned 0.24-0.37 rad toward the turn centre. Offsetting the calf/thigh targets of v44z model_5800
# (inner legs shorter, outer longer, no retraining) to an 8-11 degree lean at
# 1.5 m/s and 1.6 rad/s raised the inner share from 0.27 to 0.41 and the
# lightest wheel from 24 to 38 N, and the outer rear hip settled from 0.35 to
# 0.12 rad. The target leans 0.6 of the way to the force direction, at most
# 0.15 rad (8.6 degrees), inside the rolling gate of a turn only: pivots, tight
# slow turns, sideways steps and straight rolling keep a level target.
TURN_BANK_GAIN = .6
TURN_BANK_MAX_RAD = .15
GRAVITY_M_S2 = 9.81


def turn_bank_angle(command):
    """v45 lean target [N] in rad, signed like projected-gravity y (+: body +y side down).

    0.6 * atan(|vx * wz| / g), at most 0.15 rad, toward the turn centre (the sign
    of vx * wz, so reversing arcs lean the other way), times
    rolling_gate * turn_activation. Command-based, never achieved motion.
    """
    accel = command[:, 0] * command[:, 2]
    angle = (TURN_BANK_GAIN * torch.atan(accel.abs() / GRAVITY_M_S2)).clamp_max(TURN_BANK_MAX_RAD)
    return torch.sign(accel) * angle * rolling_gate(command) * turn_activation(command)


def turn_bank_target(command):
    """v45 projected-gravity y target [N]: sin(turn_bank_angle)."""
    return torch.sin(turn_bank_angle(command))


def arc_yaw_precision(env, std=.15):
    """v42: yaw-rate precision while rolling on level support.

    track_ang_vel_z (std 0.5) barely separates small yaw requests: it keeps
    95% of its reward at 0.125 rad/s of error and 82% at 0.25 rad/s, so
    ignoring a 0.25 rad/s arc costs about 0.27/s after its weight. v40 model_41200 tracked 0.04-0.14 of 0.12-0.5 rad/s arcs (R 4 m)
    in MuJoCo; model_36000 tracked them by stepping. With the stepping
    incentives limited to tight turns, this keeps gentle arcs turning on
    rolling wheels: 1 - exp(-(e / 0.15)^2) on the world yaw-rate error, under
    rolling_gate and level support. It also prices yaw drift while rolling
    straight. Not active on stairs, slopes and rough tiles.
    """
    if std <= 0.:
        raise ValueError('Arc yaw precision needs std > 0')
    command = _command(env)
    level = env.command_manager.get_term('base_velocity').level_support
    w = env.scene['robot'].data.root_ang_vel_w.torch[:, 2]
    error = w - command[:, 2]
    # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
    return post_v40_ramp(env) * level * rolling_gate(command) * (1. - torch.exp(-(error / std).square()))


def pivot_strength(command):
    """Continuous command gate; never use achieved speed to disable accuracy."""
    yaw = turn_activation(command)
    translation = (1. - command[:, :2].norm(dim=-1) / .22).clamp(0., 1.)
    return yaw * translation


def pivot_planar_precision(env):
    """Precise planar velocity tracking on level turns, without a pose anchor.

    Pivots keep the original full planar error. v34 adds a lateral-only
    component on level arcs: if the base center slides sideways the turn is
    rotating about one axle (e.g. front wheels rolling differentially while
    the rear swings out), which removes the need for one axle to reposition.
    Its tolerance widens with requested speed, and the existing translation
    attenuation of level_turn_strength weakens it in fast arcs. The two
    components describe one velocity error, so their maximum is used.
    """
    command = _command(env)
    level = env.command_manager.get_term('base_velocity').level_support
    velocity = horizontal_velocity(env.scene['robot'])
    error = (velocity - command[:, :2]).norm(dim=-1)
    squared = ((error - .005).clamp_min(0.) / .06).square()
    cost = 2. * squared / (torch.sqrt(1. + squared) + 1.)
    pivot = pivot_strength(command) * cost
    lateral_error = (velocity[:, 1] - command[:, 1]).abs()
    tolerance = .02 + .05 * command[:, :2].norm(dim=-1)
    lateral_squared = ((lateral_error - tolerance).clamp_min(0.) / .08).square()
    lateral = 2. * lateral_squared / (torch.sqrt(1. + lateral_squared) + 1.)
    arc = level_turn_strength(command) * lateral
    return level * torch.maximum(pivot, arc)


def posture_surface_mask(env):
    flat, stairs = terrain_masks(env)
    command = env.command_manager.get_term('base_velocity')
    maneuver = (command.parking_age > .30) | (turn_activation(_command(env)) > 0.)
    return flat | (stairs & command.level_support & maneuver)


def vertical_motion(env):
    flat, stairs = terrain_masks(env)
    v = env.scene['robot'].data.root_lin_vel_w.torch[:, 2]
    return torch.where(flat, 1., torch.where(stairs, .12, .30)) * v.square().clamp_max(9.)


def upright(env):
    flat, stairs = terrain_masks(env)
    term = env.command_manager.get_term('base_velocity')
    # A landing uses flat attitude tolerance only during parking and turns.
    level_maneuver = stairs & term.level_support & (
        (term.parking_age > .22) | (turn_activation(_command(env)) > 0.))
    flat = flat | level_maneuver
    g = env.scene['robot'].data.projected_gravity_b.torch
    terrain_cost = g[:, 1].square() + .10 * g[:, 0].square()
    # v37: stairs keep pitch freedom, but roll beyond ~6 deg grows without
    # saturating. v36 replay reached 0.5 rad roll at the first riser on mu 0.2
    # before falling; g_y^2 alone priced that at about 0.12 per second.
    roll = ((g[:, 1].abs() - .10).clamp_min(0.) / .10).square()
    terrain_cost = terrain_cost + stairs * .5 * (2. * roll / (torch.sqrt(1. + roll) + 1.))
    command = _command(env)
    maneuver = (command[:, 1].abs() / .3 + command[:, 2].abs() / .8).clamp(0., 1.)
    # Keep standing and rolling body attitude level. Let steering load the
    # legs asymmetrically and preserve pitch freedom on stairs.
    flat_band = .030 + .027 * maneuver
    # v45: the roll reference of a rolling turn is the bank target (rewards
    # turn_bank_target, ramped in with zero_schedule.post_v40_ramp); level
    # otherwise. Ramp 0 is the v40 form exactly.
    tilt = torch.stack((g[:, 0], g[:, 1] - post_v40_ramp(env) * turn_bank_target(command)), dim=-1)
    error = ((tilt.abs() - flat_band[:, None]).clamp_min(0.) / .10).square().sum(-1)
    # Preserve a small-angle deadband, but do not make sustained large
    # flat-ground tilt nearly free through a saturating attitude penalty.
    flat_cost = tilt.square().sum(-1) + .65 * (2. * error / (torch.sqrt(1. + error) + 1.))
    return torch.where(flat, flat_cost, terrain_cost)


def angular_motion(env):
    w = env.scene['robot'].data.root_ang_vel_b.torch[:, :2]
    return w.square().sum(-1).clamp_max(25.)


def action_rate(env, scale):
    """Smoothly compress action changes without the old hard-cap plateau.

    For s=sum((action-prev_action)**2), cost=2*s/(sqrt(1+s/scale)+1).
    Small changes retain the L2 cost; large changes remain distinguishable.
    This is a D2W engineering regularizer, not a published optimum.
    """
    if scale <= 0.:
        raise ValueError('Action-rate scale must be positive.')
    s = (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)
    finite = torch.isfinite(s)
    safe = torch.where(finite, s, 0.)
    cost = 2. * (safe / (torch.sqrt(1. + safe / scale) + 1.))
    # Preserve invalid inputs for the rollout/optimizer finite-value checks.
    return torch.where(finite, cost, s)


def base_height(env, flat_range, rough_range, sensor_cfg, x_range, y_range, scale=.10, flat_scale=None):
    """Keep base-link clearance in a terrain-specific band, without a fixed pose.

    The local ray crop supplies terrain height on both flat and rough ground.
    The wider rough band leaves room for transient stair pitch and elevation;
    these are soft reward targets, not guaranteed geometric constraints.

    v37: the flat band has its own, tighter scale. v36 replay on flat ground
    held 0.338 m at -1.5 m/s and 0.462 m at +1.5 m/s. That is 4 cm outside the
    0.38-0.42 m band, which at the shared 0.10 m scale cost about 0.1 per
    second, far below the tracking terms.
    """
    from d2w_rl_lab.utils.height_scan import _get_crop_mask
    flat_scale = scale if flat_scale is None else flat_scale
    if scale <= 0. or flat_scale <= 0. or any(
            len(bounds) != 2 or bounds[0] >= bounds[1] for bounds in (flat_range, rough_range)):
        raise ValueError('Height bands must be ordered pairs and the scales positive.')
    flat = posture_surface_mask(env)
    sensor = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch[:, _get_crop_mask(sensor, x_range, y_range), 2]
    valid = torch.isfinite(hits)
    ground = torch.where(valid, hits, 0.).sum(-1) / valid.sum(-1).clamp_min(1)
    h = env.scene['robot'].data.root_pos_w.torch[:, 2] - ground
    lower = torch.where(flat, float(flat_range[0]), float(rough_range[0]))
    upper = torch.where(flat, float(flat_range[1]), float(rough_range[1]))
    excess = (lower - h).clamp_min(0.) + (h - upper).clamp_min(0.)
    squared = (excess / torch.where(flat, float(flat_scale), float(scale))).square()
    # Quadratic near the band and linear at large errors, with no hard plateau.
    cost = 2. * squared / (torch.sqrt(1. + squared) + 1.)
    return torch.where(valid.any(-1), cost, 0.)


HIP_GRIP_MU = (.40, .55)


def hip_friction_gate(mu, like):
    """0 at wheel mu <= 0.40, 1 at mu >= 0.55, linear between (v40).

    Without a per-environment material (no wheel-friction event) the gate is 1.
    """
    if mu is None:
        return torch.ones_like(like)
    lo, hi = HIP_GRIP_MU
    return ((mu.to(like.dtype) - lo) / (hi - lo)).clamp(0., 1.)


def slope_tile_mask(env, stairs):
    """v46: slope tiles (stair_yaw.STAIR_SLOPE_TERRAINS) that are not stair tiles."""
    from .stair_yaw import stair_slope_surface
    return stair_slope_surface(env, stairs) & ~stairs


def hip_alignment(env, asset_cfg, deadband, scale):
    """Discourage excessive wheel camber/track narrowing or widening.

    Zero training hip offsets align the four wheel axles with body +Y. Small
    hip motion remains free for balance; this does not clamp action targets or
    change hardware joint limits. Wheel spin and thigh/calf motion are excluded.
    """
    if deadband < 0. or scale <= 0.:
        raise ValueError('Hip deadband must be nonnegative and scale positive.')
    robot = env.scene[asset_cfg.name]
    delta = (robot.data.joint_pos.torch[:, asset_cfg.joint_ids]
             - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids])
    if delta.shape[1] != 4:
        raise ValueError('Hip posture requires exactly four canonical hip joints.')
    squared = (delta.abs().sub(deadband).clamp_min(0.) / scale).square()
    flat = posture_surface_mask(env)
    command = _command(env)
    # Reduce camber pressure during turns, lateral steps and stair placement.
    maneuver = (command[:, 1].abs() / .32 + command[:, 2].abs() / .8).clamp(0., 1.)
    # v40: straight translation on stair tiles keeps 0.80 of the flat camber
    # weight (v39: 0.20 everywhere off level support). v39 descents held the
    # hips 0.14-0.21 rad inward (front track 36% and rear 18% narrower than on
    # flat ground). Turns, lateral steps and parking on stairs keep 0.20.
    # The raise applies only with enough wheel friction: replaying v39 with
    # hip targets clamped to +-0.06 rad climbed 46-48 of 48 steps at mu >= 0.5
    # and descended normally, but only 24 at mu 0.4 and 1 of 32 at mu 0.2-0.3,
    # where hip motion is part of the climbing technique.
    _, stairs = terrain_masks(env)
    translating = (command[:, :2].norm(dim=-1) / .20).clamp(0., 1.)
    grip = hip_friction_gate(getattr(env, 'd2w_wheel_mu', None), translating)
    # v46: slope tiles get the same straight-translation weight, ramped in with
    # zero_schedule.post_v40_ramp (ramp 0 is the v40-v45 form). v45 slope
    # descents (grade 0.3-0.4, 1-2 m/s) held the front hips 0.13-0.29 rad
    # inward at 0.20 weight until the FL/FR calf hubs touched;
    # lateral_clearance prices the contact itself.
    surface = stairs.to(translating.dtype)
    ramp = post_v40_ramp(env)
    if ramp > 0.:
        surface = surface + ramp * slope_tile_mask(env, stairs).to(translating.dtype)
    stair_weight = .20 + .60 * surface * (1. - maneuver) * translating * grip
    # v44: on level support the yaw share of the slack follows the rolling
    # gate; rolling arcs keep the straight-line hip weight (see
    # rolling_turn_freedom). Lateral steps and stair weights are unchanged.
    flat_maneuver = (command[:, 1].abs() / .32
                     + command[:, 2].abs() / .8 * (1. - post_v40_ramp(env) * rolling_gate(command))).clamp(0., 1.)
    weight = torch.where(flat, 1. - .75 * flat_maneuver, stair_weight)
    return weight * (2. * squared / (torch.sqrt(1. + squared) + 1.)).mean(-1)


def parking_cost(env):
    """Angular and planar stop accuracy with time for deceleration."""
    robot = env.scene['robot']
    command = env.command_manager.get_term('base_velocity')
    quiet = _command(env).abs().amax(-1) < 1.e-6
    # Stopping accuracy applies to every terrain. Only posture/stance targets
    # depend on having level support; residual motion does not.
    age = command.quiet_age
    speed = robot.data.root_lin_vel_w.torch[:, :2].norm(dim=-1)
    spin = robot.data.root_ang_vel_w.torch[:, 2].abs()
    # Centimeter-per-second creep accumulates substantial displacement during
    # a sustained stop. Shape the measured residual velocity near zero; do not
    # introduce an unobserved position anchor or alter actuator commands.
    linear = (speed - .001).clamp_min(0.) / .025
    angular = (spin - .005).clamp_min(0.) / .08
    # Sustained small creep must remain distinguishable near zero. Keep the
    # existing quadratic growth above each scale, with a linear precision
    # region below it. This remains a measured-state reward, never an action.
    translation = torch.maximum(linear.square(), linear)
    rotation = torch.maximum(angular.square(), angular)
    # Normalize independent physical errors separately. With a shared
    # denominator, yaw exploration suppresses the gradient for translational
    # drift, and vice versa. Each single-axis response remains unchanged.
    motion = translation / (1. + translation) + rotation / (1. + rotation)
    motion *= ((age - .12) / .60).clamp(0., 1.)
    # The actor has no absolute parking anchor in its input. Returning to a
    # hidden position/heading competes with stopping now. Penalize residual
    # motion only, independent of where or which way a zero command began.
    return torch.where(quiet, motion, 0.)



def flat_rolling_stance(env, asset_cfg):
    """Learn the wheel stance with slack for braking, turning and steps."""
    flat, _ = terrain_masks(env)
    command = _command(env)
    level = env.command_manager.get_term('base_velocity').level_support
    # v44: rolling arcs keep the nominal stance (rolling_turn_freedom).
    yaw_motion = torch.where(level, rolling_turn_freedom(command, post_v40_ramp(env)),
                            ((command[:, 2].abs() - .06) / .24).clamp(0., 1.))
    cross_motion = torch.maximum(
        ((command[:, 1].abs() - .04) / .12).clamp(0., 1.), yaw_motion)
    quiet = command.abs().amax(-1) < 1.e-6
    age = env.command_manager.get_term('base_velocity').parking_age
    settling = torch.where(quiet, ((age - .30) / .55).clamp(0., 1.), 1.)
    robot = env.scene[asset_cfg.name]
    legs = robot.data.joint_pos.torch[:, asset_cfg.joint_ids].reshape(-1, 4, 3)
    centers = wheel_centers(legs)
    # Blend toward clearance-only shaping as the command calls for turning or
    # lateral placement. The 3-D term leaves room for vertical wheel travel.
    nominal = (1. - cross_motion) * settling * stance_cost(centers)
    maneuver = .55 * cross_motion * maneuver_clearance_cost(centers)
    term = env.command_manager.get_term('base_velocity')
    parked_landing = term.level_support & quiet & ~flat
    # A horizontal landing has the same parked wheel geometry as flat ground.
    # The full target is still disabled while climbing or stepping over a ledge.
    return flat * (nominal + maneuver) + parked_landing * nominal



def stair_rolling_station(env, asset_cfg, deadband=.08, scale=.12,
                          group_deadband=.04, group_scale=.10, group_weight=.5):
    """Soft horizontal wheel reach on stairs/slopes and during settled parking.

    Both stair tile types contain ascending and descending faces. Preserve
    vertical placement and body pitch, and evaluate each leg independently.
    Exact-zero commands retain the same broad target after a braking grace
    period; it must not disappear when a descending robot is asked to stop.
    Pure yaw remains free to choose fore-aft stepping. All gates are based on
    requested commands/time, not achieved speed, so drifting cannot disable it.
    """
    from d2w_rl_lab.utils.terrains import get_terrain_masks

    _, stairs = terrain_masks(env)
    # Extend only the wheel-placement objective. Do not classify slopes as
    # stairs for attitude, height, contact, command or curriculum terms.
    masks = get_terrain_masks(env)
    surface = stairs
    for name in ('slope_up', 'slope_down', 'rough_slope'):
        surface = surface | masks.get(name, torch.zeros_like(stairs))
    command = _command(env)
    translating = (command[:, :2].norm(dim=-1) / .20).clamp(0., 1.)
    quiet = command.abs().amax(-1) < 1.e-6
    age = env.command_manager.get_term('base_velocity').quiet_age
    settled = quiet * ((age - .30) / .70).clamp(0., 1.)
    activity = torch.maximum(translating, settled)
    robot = env.scene[asset_cfg.name]
    legs = robot.data.joint_pos.torch[:, asset_cfg.joint_ids].reshape(-1, 4, 3)
    return surface * activity * sagittal_station_cost(
        wheel_centers(legs), robot.data.projected_gravity_b.torch, deadband, scale,
        group_deadband, group_scale, group_weight)


def turn_posture(env, asset_cfg, sensor_names):
    """Limit sustained outward placement and camber, while allowing leg lift."""
    from isaaclab.utils.math import quat_apply

    command = _command(env)
    level = env.command_manager.get_term('base_velocity').level_support
    robot = env.scene[asset_cfg.name]
    joints = robot.data.joint_pos.torch[:, asset_cfg.joint_ids].reshape(-1, 4, 3)
    centers = wheel_centers(joints)
    left, right = centers[:, ::2], centers[:, 1::2]
    track = left[..., 1] - right[..., 1]
    lateral_bias = (left[..., 1] + right[..., 1]).abs()
    wide = ((track - .425).clamp_min(0.) / .085).square().mean(-1)
    # v37: 6 cm deadband (was 4 cm). A stepping turn moves both wheels of an
    # axle the same way (front toward the turn, rear away). A centered stance
    # sweep plus swing of +/-3 cm per wheel now stays free; sustained one-sided
    # placement is still priced.
    bias = ((lateral_bias - .060).clamp_min(0.) / .080).square().mean(-1)

    quats = robot.data.body_quat_w.torch[:, asset_cfg.body_ids]
    local_y = quats.new_tensor((0., 1., 0.)).expand(*quats.shape[:-1], 3)
    axles = quat_apply(quats.reshape(-1, 4), local_y.reshape(-1, 3)).reshape(*local_y.shape)
    names = [robot.body_names[i] for i in asset_cfg.body_ids]
    _, forces = _wheel_contact_tensors(env, names, sensor_names)
    finite = torch.isfinite(forces).all(-1)
    upward = torch.where(finite, forces[..., 2].clamp_min(0.), 0.).sum(-1)
    # Penalize loaded tire camber. An unloaded swing wheel may tilt without
    # fighting the user's intended stepping option. Fixed denominator prevents
    # diluting one loaded wheel's cost by adding another contact.
    supported = ((upward - 1.) / 11.).clamp(0., 1.)
    # v45: a banked body tilts every axle by the lean (hips at zero), so the
    # camber allowance grows by the |sin| of the ramped bank target.
    allowance = .105 + post_v40_ramp(env) * turn_bank_target(command).abs()
    camber_per_wheel = (((axles[..., 2].abs() - allowance[:, None]).clamp_min(0.) / .18).square()
                        * supported)
    # Loaded camber belongs here. Hip recentering is already handled by the
    # weaker maneuver-aware hip_alignment term. Adding a second hip target
    # during both support and swing restricted natural load transfer.
    # Unloading at fixed pose can only reduce this camber cost; lateral
    # footprint and the independent geometry/load protections remain active.
    orientation = (.5 * camber_per_wheel.mean(-1)
                   + .5 * camber_per_wheel.topk(2, dim=-1).values.mean(-1))
    squared = wide + 2.0 * bias + orientation
    # Smooth growth keeps large loaded camber/bias distinguishable, without
    # fixing joint targets, contact timing or the height of a lifted wheel.
    # v44: rolling arcs are priced at full strength; level_turn_strength fell
    # to 0.2 at 2 m/s, which left a 14 cm sideways rear axle nearly free.
    strength = torch.maximum(level_turn_strength(command), rolling_turn_strength(command, post_v40_ramp(env)))
    return level * strength * (2. * squared / (torch.sqrt(1. + squared) + 1.))


# v44: graded leg-body contact force. undesired_contacts counts thigh/calf
# bodies above 110 N (Newton) as 1 each, so a 1.5 kN nosing strike costs the
# same 0.014 per control step as a 120 N brush. MuJoCo stair replays (2.0 and
# 1.5 m/s, risers 0.13-0.19 m, treads 0.26-0.31 m, mu 0.8 and 0.4) of v43
# model_54000-58000 struck the stair edges with the front thighs at 300-1485 N
# (model_58000, mu 0.4, 0.19 m riser at 2 m/s: FL_thigh 1485 N, FR_thigh 306 N)
# while all climbs finished. Per body i (hip, thigh, calf):
#
#     x_i = min(max(F_i - 110 N, 0) / 250 N, 4),  cost = min(sum_i x_i, 8)
#
# F_i is the peak contact-force norm over the sensor history (same data as
# undesired_contacts). A 360 N hit costs 1 (0.02 per step after the -1.0
# weight), 600 N about 2 and anything above 1.11 kN the per-body cap 4; the
# total cap keeps a pile-up from outweighing a fall.
def body_contact_force(env, sensor_cfg, threshold, scale=250., body_cap=4., total_cap=8.):
    if threshold < 0. or scale <= 0. or body_cap <= 0. or total_cap < body_cap:
        raise ValueError('Body contact force needs threshold >= 0, scale > 0 and 0 < body_cap <= total_cap')
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    peak = forces.norm(dim=-1).amax(1)
    finite = torch.isfinite(peak).all(-1)
    excess = ((torch.where(torch.isfinite(peak), peak, 0.) - threshold).clamp_min(0.) / scale).clamp_max(body_cap)
    cost = excess.sum(-1).clamp_max(total_cap)
    # Nonfinite sensor data propagates so the rollout finite-value checks see it.
    # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
    return post_v40_ramp(env) * torch.where(finite, cost, torch.full_like(cost, torch.nan))


def tire_proximity(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    legs = robot.data.joint_pos.torch[:, asset_cfg.joint_ids].reshape(-1, 4, 3)
    centers = wheel_centers(legs)
    tire_cost = tire_proximity_cost(centers)
    calf_cost = calf_interference_cost(centers, legs)
    from .wheel_impact import impact_cost
    # v44z: from zero the term starts at the v40 share (weight -1.0 of the
    # current -1.5) and reaches the full weight with the ramp.
    share = blend(V40_TIRE_PROXIMITY_SHARE, 1., post_v40_ramp(env))
    return share * (torch.maximum(tire_cost, 2. * calf_cost) + impact_cost(env.d2w_wheel_impact.pair_peak))


TURN_SCRUB_SCALE_M_S = .12


def contact_slip_math(body_pos, linear, angular, points, forces, axles, up, reference, lateral_demand, pivot=None, turn_scrub=None,
                      turn_scrub_scale=TURN_SCRUB_SCALE_M_S):
    """Load-weighted material-point slip on upward supporting contacts only.

    Rolling and axle-wise slip have different meanings for a wheeled leg.
    Lateral/yaw commands relax axle-wise scrubbing only; longitudinal wheel
    spin always keeps its full cost. Contacts on a vertical riser are excluded:
    base horizontal speed cannot distinguish a climbing wheel from blockage.
    A contact sensor supplies a representative point per filter, so this is
    not exact multipoint frictional power. Lifting a wheel earns no reward.
    """
    valid = torch.isfinite(points).all(-1) & torch.isfinite(forces).all(-1)
    f = torch.where(valid[..., None], forces, 0.)
    magnitude = f.norm(dim=-1)
    active = valid & (magnitude > 1.)
    normal = f / magnitude[..., None].clamp_min(1.e-8)
    vertical = (normal * up).sum(-1)
    # A filter can aggregate tread and riser normals. A 60-degree cutoff
    # would erase loaded tread slip as soon as the wall force grows slightly.
    # Keep every upward component and weight it continuously by F_up below;
    # a purely vertical riser still has zero upward load and contributes zero.
    ground = active & (vertical > 0.)
    point = torch.where(active[..., None], points, body_pos[..., None, :])
    velocity = linear[..., None, :] + torch.cross(angular[..., None, :].expand_as(point), point - body_pos[..., None, :], dim=-1)
    tangent = velocity - (velocity * normal).sum(-1, keepdim=True) * normal
    # Project each wheel's actual axle into the contact plane, not a global
    # chassis lateral axis. This remains valid while legs tilt or turn wheels.
    rolling = torch.cross(axles[..., None, :].expand_as(normal), normal, dim=-1)
    rolling_norm = rolling.norm(dim=-1, keepdim=True)
    usable_basis = torch.isfinite(rolling).all(-1) & (rolling_norm[..., 0] > 1.e-6)
    rolling = rolling / rolling_norm.clamp_min(1.e-6)
    sideways = torch.cross(normal, rolling, dim=-1)
    long_sq = (tangent * rolling).sum(-1).square()
    side_sq = (tangent * sideways).sum(-1).square()
    # If the axle is nearly normal to the surface, there is no reliable
    # rolling direction. Keep all tangential slip unrelaxed in that case.
    long_sq = torch.where(usable_basis, long_sq, tangent.square().sum(-1))
    side_sq = torch.where(usable_basis, side_sq, 0.)
    long_x, side_x = long_sq / (.35 ** 2), side_sq / (.35 ** 2)
    longitudinal = long_x / (1. + long_x)
    lateral = side_x / (1. + side_x)
    side_weight = 1. - .65 * lateral_demand.clamp(0., 1.)
    # Bounded to [0,1], monotone in either slip component. Adding side slip
    # cannot dilute longitudinal spin, unlike normalizing by their joint sum.
    # This composition is a D2W engineering regularizer, not a paper optimum.
    bounded = longitudinal + side_weight[:, None, None] * (1. - longitudinal) * lateral
    # Fixed four-wheel denominator: no dilution by adding contacts.
    ground_cost = torch.where(ground, bounded * magnitude * vertical.clamp_min(0.), 0.).sum(-1) / reference[:, None].clamp_min(1.)
    slip = ground_cost.clamp_max(2.).mean(-1)
    if turn_scrub is not None:
        # Extra level-turn lateral scrub tail grows linearly at high speed.
        # Keep the slip-direction decomposition and nonturn costs intact.
        # For active level turns use actual upward load in both components.
        # Per-wheel clipping grants an artificial discount to concentrated
        # support (e.g. [3,1,0,0] versus [2,2,0,0] nominal loads).
        # Applicability follows requested turn strength, never achieved speed.
        slip = torch.where(turn_scrub > 0., ground_cost.mean(-1), slip)
        load_ratio = torch.where(ground, magnitude * vertical.clamp_min(0.), 0.).sum(-1) / reference[:, None].clamp_min(1.)
        # v34: the yaw-induced scrub of a planted wheel is only 0.19*wz m/s
        # (0.39*wz when the turn pivots about one axle). The 0.35 m/s base
        # scale made it nearly free below 1 rad/s, so dragging a tire cost far
        # less than repositioning it. Only this turn tail uses the tighter scale.
        if turn_scrub_scale <= 0.:
            raise ValueError('Turn scrub scale must be positive.')
        side_turn = side_sq / (turn_scrub_scale ** 2)
        tail = 2. * side_turn / (torch.sqrt(1. + side_turn) + 1.)
        # Average contact filters by upward load, not by their count.
        upward = torch.where(ground, magnitude * vertical.clamp_min(0.), 0.)
        per_wheel = (tail * upward).sum(-1) / upward.sum(-1).clamp_min(1.)
        slip = slip + turn_scrub * (load_ratio * per_wheel).mean(-1)
    if pivot is None:
        return slip
    load = torch.where(ground, magnitude * vertical.clamp_min(0.), 0.).sum(-1)
    soft_support = ((load - 4.) / 8.).clamp(0., 1.).sum(-1)
    # Level turns may use a two-wheel support phase to step/unload instead
    # of dragging all four tires. Fewer than two effectively loaded wheels
    # still cost support; load, tracking, tilt and height costs remain active.
    # Double the deficit slope: one support costs as much as before; flight
    # costs more. This is permission, not a lift bonus or prescribed foot order.
    support_deficit = (2. - soft_support).clamp_min(0.)
    return slip + pivot * 1.30 * support_deficit


def _wheel_contact_tensors(env, body_names, sensor_names):
    """Read one Newton group or four PhysX sensors in canonical wheel order.

    Missing filtering is a configuration error, not zero slip. Contact absence
    inside a valid matrix may contain NaN points and is handled by the math.
    """
    body_names, sensor_names = tuple(body_names), tuple(sensor_names)
    if len(body_names) != 4 or len(sensor_names) not in (1, 4):
        raise ValueError('Slip sensing requires four wheel bodies and one grouped or four individual sensors.')
    points_by_wheel, forces_by_wheel = [], []
    for index, name in enumerate(sensor_names):
        if name not in env.scene.sensors:
            raise RuntimeError(f'Missing wheel contact sensor {name!r}; resolve the physics sensor preset before startup.')
        sensor = env.scene.sensors[name]
        selected = body_names if len(sensor_names) == 1 else (body_names[index],)
        cache = getattr(sensor, '_d2w_slip_body_selection', None)
        if cache is None or cache[0] != selected:
            available = tuple(sensor.body_names)
            if any(available.count(body) != 1 for body in selected):
                raise RuntimeError(f'Wheel contact sensor {name!r} has bodies {available!r}; expected {selected!r}.')
            cache = (selected, [available.index(body) for body in selected])
            sensor._d2w_slip_body_selection = cache
        data = sensor.data
        point_proxy = getattr(data, 'contact_pos_w', None)
        force_proxy = getattr(data, 'normal_force_matrix_w', None)
        if point_proxy is None or force_proxy is None:
            raise RuntimeError(f'Wheel contact sensor {name!r} has no filtered points/normal forces; check backend-specific ground filters.')
        points, forces = point_proxy.torch, force_proxy.torch
        if (points.ndim != 4 or points.shape != forces.shape or points.shape[0] != env.num_envs
                or points.shape[-1] != 3 or points.shape[-2] == 0):
            raise RuntimeError(f'Invalid wheel contact matrices for {name!r}: points={tuple(points.shape)}, forces={tuple(forces.shape)}; expected [num_envs, bodies, filters>0, 3].')
        points_by_wheel.append(points[:, cache[1]])
        forces_by_wheel.append(forces[:, cache[1]])
    if len({point.shape[2] for point in points_by_wheel}) != 1:
        raise RuntimeError('Wheel contact sensors must share the same ground filter layout.')
    if len(sensor_names) == 1:
        return points_by_wheel[0], forces_by_wheel[0]
    return torch.cat(points_by_wheel, dim=1), torch.cat(forces_by_wheel, dim=1)


def rolling_slip(env, asset_cfg, sensor_names):
    from isaaclab.utils.math import quat_apply
    r = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    body_names = r.body_names[ids] if isinstance(ids, slice) else [r.body_names[index] for index in ids]
    points, forces = _wheel_contact_tensors(env, body_names, sensor_names)
    c = _command(env)
    gravity = c.new_tensor(env.cfg.sim.gravity)
    up = -gravity / gravity.norm().clamp_min(1.e-8)
    ref = r.data.body_mass.torch.sum(-1) * gravity.norm() / 4.
    flat, _ = terrain_masks(env)
    level = env.command_manager.get_term('base_velocity').level_support
    pivot = level * pivot_strength(c)
    # v42: the extra scrub tail exists to make dragging a planted tire cost
    # more than relocating it. That is right for pivots and tight turns only;
    # in a gentle arc the scrub is the skid-steer slip itself (wz*0.19 m/s).
    turn_scrub = level * step_turn_strength(c)
    support_gate = torch.maximum(pivot, turn_scrub)
    lateral = (c[:, 1].abs() + .25*c[:, 2].abs() * (1. - .45 * pivot)) / .6
    # All four source-URDF foot joints have axis=(0,1,0), origin rpy=(0,0,0).
    # Use the foot link orientation, not its COM orientation or chassis yaw.
    quaternions = r.data.body_quat_w.torch[:, ids]
    local_axles = quaternions.new_tensor((0., 1., 0.)).expand(*quaternions.shape[:-1], 3)
    axles = quat_apply(quaternions.reshape(-1, 4), local_axles.reshape(-1, 3)).reshape(*quaternions.shape[:-1], 3)
    ground = contact_slip_math(r.data.body_pos_w.torch[:, ids], r.data.body_link_lin_vel_w.torch[:, ids],
        r.data.body_link_ang_vel_w.torch[:, ids], points, forces, axles, up, ref, lateral, support_gate, turn_scrub)
    return ground * torch.where(flat, 1., .5)


def joint_power(env, asset_cfg):
    r = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    return (r.data.joint_vel.torch[:, ids] * r.actuators.applied_effort.torch[:, ids]).abs().sum(-1).clamp_max(5000.)


def calf_load(env):
    """Substep RMS + 2 s EMA on delivered calf torques, mean/peak combined."""
    step = int(env.common_step_counter)
    old = getattr(env, '_d2w_calf_reward', None)
    if old is not None and old[0] == step:
        return old[1]
    observer = env.scene['robot'].actuators['RS06'].calf_load
    ratio, duration = observer.consume_interval()
    instant, valid = effort_cost(ratio)
    sustained, ema_valid = effort_cost(observer.values['ratio_sq_ema'])
    valid = valid & ema_valid & (duration >= .99 * env.step_dt).all(-1)
    # Initial incomplete intervals do not count. Nonfinite torque is not a valid sample.
    value = torch.where(valid, .6 * instant + .4 * sustained, 0.)
    env._d2w_calf_reward = (step, value)
    return value



def turn_leg_load(env):
    """Command-gated substep/EMA torque cost on all twelve leg motors.

    Static torque costs effort even at zero joint speed. Mean plus maximum
    prevents gaining a load-balancing credit by increasing another joint's
    torque. The fixed denominator never changes with the contact count.
    """
    step = int(env.common_step_counter)
    old = getattr(env, '_d2w_turn_load_reward', None)
    if old is not None and old[0] == step:
        return old[1]
    observer = env.scene['robot'].actuators['RS06'].leg_load
    # Consume every interval, including straight/zero commands, so a later
    # turn cannot inherit an accumulated multi-step interval.
    ratio, duration = observer.consume_interval()
    instant, valid = effort_cost(ratio, joint_count=12)
    sustained, ema_valid = effort_cost(observer.values['ratio_sq_ema'], joint_count=12)
    valid = valid & ema_valid & (duration >= .99 * env.step_dt).all(-1)
    # Permit brief load transfer while retaining instantaneous pressure.
    # Sustained equal effort has the same cost; the global calf term and
    # physical torque envelope remain unchanged.
    command = _command(env)
    level = env.command_manager.get_term('base_velocity').level_support
    strength = torch.where(level, level_turn_strength(command), turn_strength(command))
    value = strength * torch.where(valid, .25 * instant + .75 * sustained, 0.)
    env._d2w_turn_load_reward = (step, value)
    return value


def failure(env):
    return env.termination_manager.terminated.float()
