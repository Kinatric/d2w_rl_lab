"""The only D2W reward configuration. No staged reward replacement."""
from isaaclab.managers import RewardTermCfg as R, SceneEntityCfg as S
from isaaclab.utils.configclass import configclass
from isaaclab.envs import mdp
from isaaclab_tasks.utils import preset
from d2w_rl_lab.assets.d2w_metadata import (
    D2W_LEG_JOINT_ORDER, D2W_CANONICAL_JOINT_ORDER, D2W_HIP_JOINT_ORDER, D2W_WHEEL_JOINT_ORDER,
    D2W_HIP_POSTURE_DEADBAND_RAD, D2W_FLAT_HEIGHT_RANGE_M, D2W_ROUGH_HEIGHT_RANGE_M,
)
from d2w_rl_lab.tasks.mixed.mdp import rewards as shared
from . import rewards as r
from .gait_symmetry import GaitSymmetry
from .turn_station import TurnStation
from .turn_participation import TurnParticipation
from .stair_yaw import HeadingDrift, StairYawPrecision
from .stair_traction import StairTraction
from .turn_relocation import TurnRelocation, turn_chatter as turn_chatter_cost, turn_leg_idle as turn_leg_idle_cost
from .stair_support import StairWheelSpin, stair_support as stair_support_cost
from .traction_energy import MotorEnergy, WheelFrictionMargin
from .stair_progress import StairProgress
from .leg_clearance import LegClearance
from .parked_support import ParkedSupport, ParkedWheelTarget
from .rolling_support import RollingSupport, RollingTurnBalance
from .height_band import BaseHeightBand
from .turn_bank import TurnBank
from .lateral_clearance import LateralClearance
from .stair_surge import StairSurge

WHEELS = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']

@configclass
class RewardsCfg:
    track_lin_vel_xy = R(func=r.track_xy, weight=3.0, params={'std': .5})
    track_ang_vel_z = R(func=r.track_yaw, weight=1.5, params={'std': .5})
    # v42: yaw-rate precision while rolling on level support (gentle arcs,
    # straight, fast): 1 - exp(-(e/0.15)^2) under rewards.rolling_gate.
    # v43: -0.5 -> -1.0. v42r1 model_50000 tracked 0.11 of (2 m/s, 0.5 rad/s)
    # and 0.73 of (2 m/s, 1-1.25 rad/s) in MuJoCo. Ignoring a 0.25 rad/s arc
    # now costs about 0.94/s; 0.05 rad/s of error about 0.11/s.
    arc_yaw_precision = R(func=r.arc_yaw_precision, weight=-1.0, params={'std': .15})
    vertical_motion = R(func=r.vertical_motion, weight=-.6)
    upright = R(func=r.upright, weight=-.5)
    angular_motion = R(func=r.angular_motion, weight=-.04)
    # v41: rough/stair band (0.38, 0.46) at scale 0.07 (v40: (0.34, 0.46), 0.10);
    # same reward function, plus stair and fast-reverse height metrics.
    base_height = R(func=BaseHeightBand, weight=-.75, params=dict(
        flat_range=D2W_FLAT_HEIGHT_RANGE_M, rough_range=D2W_ROUGH_HEIGHT_RANGE_M,
        sensor_cfg=S('height_scanner'), x_range=(-.2,.2), y_range=(-.15,.15), scale=.07, flat_scale=.04))
    parking_hold = R(func=r.parking_cost, weight=-1.2)
    # v41: unloaded wheels under a settled zero command (grace 0.25 s, full at
    # 0.60 s): 0.5 mean + 0.5 max of clamp((12 N - F)/12 N, 0, 1); one lifted
    # wheel about 0.94/s after the weight. v40 replays held a diagonal pair up
    # for up to 3.6 s after a turn and at a standing start.
    parked_support = R(func=ParkedSupport, weight=-1.5, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        grace=.25, full=.60, threshold=12.))
    # v44: wheel velocity targets (5 * action, rad/s) under a settled zero
    # command on level support: mean of 2x^2/(sqrt(1+x^2)+1) with
    # x = max(|target| - 0.05, 0) / 0.25, ramped in over 0.60-1.20 s. v43
    # model_58000 held -0.14 to -0.26 rad/s and rolled 6-8 cm in 5 s in MuJoCo
    # (cost 0.33, 0.17/s after the weight). Slopes and stairs are free: holding
    # there needs wheel torque, i.e. a nonzero velocity target.
    parked_wheel_target = R(func=ParkedWheelTarget, weight=-.5, params=dict(
        action_term='joint_pos', grace=.60, full=1.20, deadband=.05, scale=.25))
    # v42: unloaded wheels while rolling on level support: |vx| >= 0.3 m/s on a
    # requested turn radius >= 0.9 m, or any |vx| >= 1.2 m/s; sideways steps
    # (|vy| >= 0.3 m/s), pivots and tight slow turns are exempt. Same deficit
    # measure as parked_support; one wheel held up about 0.63/s after the weight.
    # v40 replays lifted wheels 3-6 times per second in 4 m arcs and 6-14 at
    # 1.5-2 m/s. The turn stepping incentives now apply to tight turns only.
    # v43: -1.0 -> -2.0 (one wheel held up about 1.25/s). v42r1 model_50000
    # still lifted the inner front wheel 5-9 cm at 1.5-3 Hz in 2 m/s arcs and
    # 5-7 times per second in R = 2 m arcs at 1-1.5 m/s (MuJoCo, mu 0.8).
    rolling_support = R(func=RollingSupport, weight=-2.0, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        threshold=12.))
    # v43: lightest wheel below half the mean wheel load in a rolling turn on
    # level support (rolling_support.py): 1 for a lifted wheel, about 0.44 for
    # the 14 N inner front wheel of model_50000 at 2 m/s and 1.25 rad/s.
    # Loads low-passed over 0.1 s.
    rolling_turn_balance = R(func=RollingTurnBalance, weight=-1.0, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        share=.5, tau_s=.10))
    # v44: full strength inside the rolling gate (max(level_turn_strength,
    # turn_activation x rolling_gate)); it was 0.2 at 2 m/s.
    turn_posture = R(func=r.turn_posture, weight=-.72, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR')))))
    # v45: lean into rolling arcs on level support (objectives/turn_bank.py).
    # Target sin(min(0.6 atan(|vx wz| / g), 0.15 rad)) toward the turn centre
    # inside rolling_gate * turn_activation; cost 2x / (sqrt(1 + x) + 1) with
    # x = (max(|g_y - target| - 0.025, 0) / 0.08)^2, ramped in with the v41-v44
    # pressure (zero_schedule). upright uses the same roll reference and
    # turn_posture widens its camber allowance by |target|. About 0.6/s for a
    # 2.5 degree outward roll at the 8.2 degree target of 1.5 m/s, 1.6 rad/s.
    turn_bank = R(func=TurnBank, weight=-.25, params=dict(deadband=.025, scale=.08))
    turn_station = R(func=TurnStation, weight=-.35, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True),
        window_s=.5, deadband=.05, scale=.10))
    # Supported load transfer and confirmed wheel repositioning during level turns.
    # v34: per-wheel lateral demand and a front/rear axle balance of the score,
    # ramped in over 3000 PPO updates from the first update of this objective.
    turn_participation = R(func=TurnParticipation, weight=-.05, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        axle_balance_ramp_updates=3000, axle_balance_power=.5))
    # v37: dense signed lateral relocation of lifted wheels in level turns
    # (positive weight; about 1 per second for four-leg stepping that fully
    # replaces scrub). Mean plus weakest-two over the required wheels.
    turn_relocation = R(func=TurnRelocation, weight=1.0, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        chatter_ramp_updates=2000, idle_ramp_updates=3000))
    # v37: each level-turn touchdown after a < 1.5 cm or < 1 cm-travel unload
    # costs 0.02 (value 1/dt per event), ramped in over 2000 PPO updates.
    turn_chatter = R(func=turn_chatter_cost, weight=-.02)
    # v38: a required wheel overdue for an effective step (grace max(1.2 s,
    # 4 cm of drift / demand), 1 s ramp); 0.5 mean + 0.5 max over required
    # wheels, so one never-lifted wheel costs 0.25/s. Ramped over 3000 updates.
    turn_leg_idle = R(func=turn_leg_idle_cost, weight=-.40)
    # v34: also centers the turn on level arcs (lateral body velocity only).
    pivot_planar_precision = R(func=r.pivot_planar_precision, weight=-.35)
    # v35: yaw-rate precision while translating straight on stairs/slopes;
    # off at rest and during turns, ramped in over 1500 PPO updates. The
    # weight keeps a 0.6 rad/s yaw push near the track_ang_vel_z loss.
    stair_yaw_precision = R(func=StairYawPrecision, weight=-.12, params=dict(
        tolerance=.02, scale=.08, ramp_updates=1500))
    # v38: leaky (1.5 s) integral of the same yaw-rate error during straight
    # translation, 0.03 rad deadband; a 0.05 rad/s bias costs 0.12/s on
    # stairs. Other surfaces at half weight; ramped over 1000 updates.
    heading_drift = R(func=HeadingDrift, weight=-.25, params=dict(
        tau_s=1.5, deadband=.03, scale=.06, flat_weight=.5, ramp_updates=1000))
    # v36: non-saturating support slip on stairs/slopes outside turns, so a
    # spinning or sliding loaded wheel is never nearly free on low friction.
    # Lifted wheels cost nothing; ramped in over 1000 PPO updates.
    stair_traction = R(func=StairTraction, weight=-.10, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        scale=.15, ramp_updates=1000))
    # v37: kinematic wheel over-spin (spin surface speed above the wheel-plane
    # center speed, 0.15 m/s deadband) on stairs/slopes, airborne and riser
    # contacts included; no ramp.
    stair_wheel_spin = R(func=StairWheelSpin, weight=-.10, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        deadband=.15, scale=.25))
    # v37: fewer than two wheels carrying >= 12 N on stairs/slopes.
    stair_support = R(func=stair_support_cost, weight=-.50, params=dict(
        asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR')))))
    # v40: linear progress along the commanded planar direction on stair and
    # slope tiles, clamp(v . c_hat / clamp(|c|, 0.3, 1.0), -1, 1), ramped in
    # over 0.10-0.30 m/s of command speed. min(|c|, 1 m/s) along the command
    # scores 1, a stall 0 and reversing below 0; it pays for direction, not
    # for speed (track_lin_vel_xy sets the speed). v39 replays reversed
    # 3-6 m at 1.5-2.0 m/s after a failed riser.
    # v46: concave progress f(p) = p (1 + k) / (|p| + k), k = 0.20, ramped in
    # with the from-zero schedule: a stall costs 0.72/s against creeping
    # at 30% of the command (0.30/s linear). v45 model_16000-18800 stalled on
    # the first tread after 2 m/s riser impacts (12-14 of 20 full climbs).
    stair_progress = R(func=StairProgress, weight=1.0, params=dict(lo=.10, hi=.30, floor=.30, full=1., knee=.20))
    # v46: surge above |c| + 0.10 m/s and pitch rate above 1.5 rad/s
    # (faded out at 1.0-1.5 m/s commands) on stair and slope tiles, ramped.
    # v45 replays lurched to 1.25-1.50 times a 0.5 m/s command over the first
    # riser with 20-34 deg pitch (objectives/stair_surge.py).
    stair_surge = R(func=StairSurge, weight=-1.0, params=dict(
        ratio=1.0, margin=.10, scale=.15, rate_deadband=1.5, rate_scale=1.5, rate_weight=.5))
    # v38: load-weighted wheel friction utilization |tau|/(r mu N) above eta.
    # v39: true mu everywhere (the v38 0.6 stair cap priced riser pushes on
    # high friction), eta 0.8, weight -0.15, ramped in over 1000 updates.
    # Half weight off stairs/slopes. About 0.15/s with four sliding loaded wheels.
    wheel_friction_margin = R(func=WheelFrictionMargin, weight=-.15, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_WHEEL_JOINT_ORDER), body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR'))),
        eta=.8, stair_mu_cap=None, flat_weight=.5, ramp_updates=1000))
    # v44: rolling arcs keep the nominal stance (rewards.rolling_turn_freedom).
    flat_rolling_stance = R(func=r.flat_rolling_stance, weight=-.65, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True)))
    stair_rolling_station = R(func=r.stair_rolling_station, weight=-.65, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True),
        deadband=.08, scale=.12, group_deadband=.04, group_scale=.10, group_weight=.5))
    # v43: -1.0 -> -1.5. v42r1 model_46000-50000 brushed the same-side front
    # and rear wheels (FL_foot-RL_foot, FR_foot-RR_foot, 0.5-7 mm, one control
    # step) in 2 m/s stair climbs in MuJoCo; the cost is zero beyond 21 cm.
    tire_proximity = R(func=r.tire_proximity, weight=-1.5, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True)))
    # v41: signed clearance of each wheel to the thigh/knee/calf collision
    # volumes of the other three legs (URDF dimensions, joint positions only).
    # Zero above 2 cm, about 1.8/s at contact, about 8/s at 1 cm overlap.
    # v40 reverse climbs swung the leading rear wheel into the same-side front
    # knee and calf (up to 300 N in MuJoCo); forward climbs, turns, 2 m/s
    # arcs and lateral steps kept more than 3.5 cm. Leg-to-base and hip-to-hip
    # are not priced (6-14 mm apart in ordinary motion); the MuJoCo gate checks them.
    # v42: also the same-side front/rear leg bodies (sphere chain of the same
    # parts); weight -1.0 -> -2.0 and margin 2 -> 3 cm. v41 model_44000 still
    # touched in 0.14 s of MuJoCo reverse climbs, including FR_calf-RR_calf.
    # Forward climbs, turns, arcs, lateral steps and flat reverse keep > 8 cm.
    leg_clearance = R(func=LegClearance, weight=-2.0, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True),
        margin=.030, scale=.020, near=.005, near_scale=.010))
    # v46: left-right clearance of the front and rear pairs, calf hub to calf
    # hub (margin 5 cm) and hip motor to hip motor (6 mm), ramped. v45 slope
    # descents touched the FL/FR hubs; model_18800 touched the hip motors on
    # flat ground at 2.5 and -1.5 m/s. Ordinary motion keeps >= 75 mm and
    # >= 9.3 mm (objectives/lateral_clearance.py).
    lateral_clearance = R(func=LateralClearance, weight=-2.0, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True),
        hub_margin=.050, hub_scale=.025, hip_margin=.006, hip_scale=.004))
    # v44: on level support the yaw slack is |wz|/0.8 x (1 - rolling_gate).
    # v46: slope tiles share the stair straight-translation weight (ramped).
    hip_alignment = R(func=r.hip_alignment, weight=-.50, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_HIP_JOINT_ORDER), preserve_order=True),
        deadband=D2W_HIP_POSTURE_DEADBAND_RAD, scale=.12))
    gait_symmetry = R(func=GaitSymmetry, weight=-.20, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True),
        window_s=.5, mean_deadband=.12, std_deadband=.05, mean_scale=.35, std_scale=.25))
    rolling_slip = R(func=r.rolling_slip, weight=-.15, params=dict(asset_cfg=S('robot', body_names=WHEELS, preserve_order=True),
        sensor_names=preset(default=('wheel_contacts',),
            isaacsim_physx=tuple(f'wheel_contacts_{leg}' for leg in ('FL', 'FR', 'RL', 'RR')))))
    # v38: replaces joint_power (-2e-5 sum|tau qdot|, about 0.004/s).
    # v39: mechanical power sum|tau qdot| over sixteen motors minus the lift
    # work m g max(vz, 0), per (m g * 1 m/s). Copper loss k tau^2 is logged
    # but not priced (it charged stalled riser pushes most). Weight -0.10,
    # ramped in over 2000 updates: about 0.01/s standing, 0.04/s at 0.6 m/s.
    motor_energy = R(func=MotorEnergy, weight=-.10, params=dict(
        asset_cfg=S('robot', joint_names=list(D2W_CANONICAL_JOINT_ORDER), preserve_order=True),
        copper_weight=0., lift_credit=True, ramp_updates=2000))
    calf_load = R(func=r.calf_load, weight=-.10)
    # Extra turn-specific load pressure; global calf protection still applies.
    turn_leg_load = R(func=r.turn_leg_load, weight=-.20)
    action_rate = R(func=r.action_rate, weight=-.01, params={'scale': 20.})
    joint_acc = R(func=shared.clipped_joint_acc_l2, weight=-1.e-7, params=dict(asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True), max_penalty=1.e7))
    joint_pos_limits = R(func=mdp.joint_pos_limits, weight=-2., params=dict(asset_cfg=S('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True)))
    undesired_contacts = R(func=shared.undesired_contacts, weight=-.7, params=dict(sensor_cfg=S('contact_forces', body_names='.*_thigh|.*_calf'), threshold=preset(default=110., isaacsim_physx=5., newton_mjwarp=110.)))
    # v44: graded force above the same threshold on hips, thighs and calves:
    # min(sum_i min((F_i - 110 N) / 250 N, 4), 8). v43 model_54000-58000 hit
    # stair edges with the front thighs at 306-1485 N in MuJoCo climbs at
    # 1.5-2 m/s, which undesired_contacts prices like a 120 N brush.
    body_contact_force = R(func=r.body_contact_force, weight=-1.0, params=dict(
        sensor_cfg=S('contact_forces', body_names='.*_hip|.*_thigh|.*_calf'),
        threshold=preset(default=110., isaacsim_physx=5., newton_mjwarp=110.),
        scale=250., body_cap=4., total_cap=8.))
    failure = R(func=r.failure, weight=-5.)
