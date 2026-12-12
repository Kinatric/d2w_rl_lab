"""Single D2W native Lab 3.0 environment: mixed terrain and one reward set."""
from copy import deepcopy
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg, CurriculumTermCfg, EventTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
from isaaclab_physx.sensors import ContactSensorCfg as PhysXContactSensorCfg
from isaaclab_tasks.utils import preset
from d2w_rl_lab.assets.d2w import D2W_CFG, D2W_LEG_JOINT_ORDER, D2W_RL_RESET_BASE_HEIGHT_M
from d2w_rl_lab.assets.d2w_metadata import D2W_HIP_POSTURE_DEADBAND_RAD
from d2w_rl_lab.tasks.mixed.env_cfg import RobotEnvCfg, RobotSceneCfg
from .env_cfg import ObservationsCfg, ActionsCfg
from .native_command import D2WNativeCommand
from .objectives.config import RewardsCfg
from .objectives.load_observer import LoadObservedRobStrideActuator
from .curriculum import terrain_levels
from .friction import SharedWheelFriction
from . import mdp as d2w_mdp

def wheel_pair_sensor(source, others):
    return PhysXContactSensorCfg(
        class_type='d2w_rl_lab.tasks.d2w.objectives.wheel_impact_physx:WheelPairContactSensor',
        prim_path='{ENV_REGEX_NS}/Robot/' + source + '_foot',
        filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/' + target + '_foot' for target in others],
        max_contact_data_count_per_prim=64, update_period=.005, debug_vis=False)


@configclass
class D2WNativeSceneCfg(RobotSceneCfg):
    robot = D2W_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
    wheel_pairs_FL = preset(default=None, isaacsim_physx=wheel_pair_sensor('FL', ('FR','RL','RR')))
    wheel_pairs_FR = preset(default=None, isaacsim_physx=wheel_pair_sensor('FR', ('RL','RR')))
    wheel_pairs_RL = preset(default=None, isaacsim_physx=wheel_pair_sensor('RL', ('RR',)))
    # Newton supports many-to-many shape filtering; PhysX supports only one
    # source body per filtered sensor and ignores filter_shape_prim_expr.
    # Presets select sensing adapters only; both backends use one slip reward.
    wheel_contacts = preset(
        default=NewtonContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/.*_foot',
            filter_shape_prim_expr=['/World/ground/.*'], track_contact_points=True,
            history_length=5, update_period=.005, debug_vis=False),
        isaacsim_physx=None,
    )
    wheel_contacts_FL = preset(default=None, isaacsim_physx=PhysXContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/FL_foot', filter_prim_paths_expr=['/World/ground/.*'],
        track_contact_points=True, history_length=5, update_period=.005, debug_vis=False))
    wheel_contacts_FR = preset(default=None, isaacsim_physx=PhysXContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/FR_foot', filter_prim_paths_expr=['/World/ground/.*'],
        track_contact_points=True, history_length=5, update_period=.005, debug_vis=False))
    wheel_contacts_RL = preset(default=None, isaacsim_physx=PhysXContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/RL_foot', filter_prim_paths_expr=['/World/ground/.*'],
        track_contact_points=True, history_length=5, update_period=.005, debug_vis=False))
    wheel_contacts_RR = preset(default=None, isaacsim_physx=PhysXContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/RR_foot', filter_prim_paths_expr=['/World/ground/.*'],
        track_contact_points=True, history_length=5, update_period=.005, debug_vis=False))

@configclass
class D2WCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=terrain_levels)

@configclass
class D2WNativeEnvCfg(RobotEnvCfg):
    d2w_upstream_profile: bool = True
    scene: D2WNativeSceneCfg = D2WNativeSceneCfg(num_envs=8192, env_spacing=.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    curriculum: D2WCurriculumCfg = D2WCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.prim_path = '{ENV_REGEX_NS}/Robot/base_link'
        self.scene.terrain.max_init_terrain_level = 2
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        # Use physical FK of the D2W reset pose with 3 cm clearance, independent
        # of the 0.40 m standing-height reward target. Do not drop from a fixed 0.45 m.
        self.scene.robot.init_state.pos = (0., 0., D2W_RL_RESET_BASE_HEIGHT_M + .03)
        cmd = self.commands.base_velocity
        cmd.class_type = D2WNativeCommand
        cmd.dynamic_resample_commands = False
        cmd.limit_vel_prob = 0.
        cmd.limit_vel_hold_prob = 0.
        cmd.zero_command_curriculum = None
        cmd.limit_ang_vel_at_zero_command_prob = 0.
        cmd.limit_vel_curriculum = cmd.limit_vel_curriculum[:1]
        cmd.ranges.lin_vel_x = (-.6, .6)
        cmd.ranges.lin_vel_y = (-.35, .35)
        cmd.ranges.ang_vel_yaw = (-.8, .8)
        cmd.command_range_curriculum = [
            dict(iter=1000, lin_vel_x=(-1.,1.), lin_vel_y=(-.6,.6), ang_vel_yaw=(-1.2,1.2)),
            dict(iter=3000, lin_vel_x=(-1.5,1.5), lin_vel_y=(-.8,.8), ang_vel_yaw=(-1.6,1.6)),
            dict(iter=6000, lin_vel_x=(-2.,2.), lin_vel_y=(-1.,1.), ang_vel_yaw=(-2.,2.)),
            dict(iter=8000, lin_vel_x=(-2.,2.6), lin_vel_y=(-1.,1.), ang_vel_yaw=(-2.,2.)),
        ]
        for name, limits in cmd.terrain_max_command_ranges.items():
            lo, hi = limits['lin_vel_x']
            limits['lin_vel_x'] = (max(-2.,lo), min(2.,hi))
        cmd.terrain_max_command_ranges['flat'] = dict(lin_vel_x=(-2.,2.6), lin_vel_y=(-1.,1.), ang_vel_yaw=(-2.,2.))
        # v37 capped backward stair commands at -1.0 m/s: the blind student
        # crouched with backward speed everywhere (0.338 m at -1.5 m/s on flat)
        # under -2.0. v41 restores -2.0 (the robot's top speed; hardware reverse
        # climbs above 2 m/s lost posture). The flat band has had its 0.04 m
        # scale since v37, v41 raises the stair band to 0.38 m and logs the
        # fast-reverse flat height; the v40 rear-wheel tuck is priced by
        # leg_clearance.
        for name in ('stairs_up','stairs_down'):
            cmd.terrain_max_command_ranges[name]['lin_vel_x'] = (-2.,2.)
        for rule in cmd.command_clip_rules:
            if rule['command'] == 'lin_vel_x' and rule['limit'] == 2.:
                rule['clip']['lin_vel_y'] = (0.,0.)
                rule['clip']['ang_vel_yaw'] = (0.,0.)
        self.scene.robot.actuators = deepcopy(D2W_CFG.actuators)
        self.scene.robot.actuators['RS06'].class_type = LoadObservedRobStrideActuator
        self.terminations.illegal_contact.params['sensor_cfg'] = SceneEntityCfg('contact_forces', body_names='base_link')
        self.terminations.bad_orientation.params['limit_angle'] = 1.0
        self.configure_motor_protection()
        for name in ('randomize_rigid_body_mass_base','randomize_com_positions'):
            term = getattr(self.events, name, None)
            for variant in [term] + [getattr(term, k, None) for k in ('default','newton_mjwarp','isaacsim_physx')]:
                if variant is not None and 'asset_cfg' in getattr(variant, 'params', {}):
                    variant.params['asset_cfg'] = SceneEntityCfg('robot', body_names='base_link')
        physics = self.sim.physics
        for choice in [physics] + [getattr(physics,k,None) for k in ('newton_mjwarp','isaacsim_physx','default')]:
            shape = getattr(choice, 'default_shape_cfg', None)
            if shape is not None:
                shape.margin = 0.
            solver = getattr(choice, 'solver_cfg', None)
            buckets = getattr(solver, 'body_com_buckets', None)
            if buckets is not None:
                buckets.body_name_pattern = r'(?:^|/)Robot/base_link$'
        # Small additive joint reset rather than 0.5--1.5 times the crouched pose.
        self.events.reset_robot_joints.func = d2w_mdp.reset_joints_by_offset
        self.events.reset_robot_joints.params = dict(position_range=(-.10,.10), velocity_range=(0.,0.),
            hip_position_range=(-D2W_HIP_POSTURE_DEADBAND_RAD, D2W_HIP_POSTURE_DEADBAND_RAD),
            asset_cfg=SceneEntityCfg('robot', joint_names=list(D2W_LEG_JOINT_ORDER), preserve_order=True))
        self.events.reset_base.params['pose_range']['z'] = (0., .04)
        # Exact policy PD parity on every reset, not just the nominal center.
        self.events.randomize_actuator_gains.params['stiffness_distribution_params'] = (1.,1.)
        self.events.randomize_actuator_gains.params['damping_distribution_params'] = (1.,1.)
        # Keep the original material range, but expose complete low-friction
        # episodes: the four wheels share one material draw per environment.
        # Ground never raises the requested wheel mu under max combining.
        self.scene.terrain.physics_material.static_friction = .2
        self.scene.terrain.physics_material.dynamic_friction = .2
        self.scene.terrain.physics_material.friction_combine_mode = 'max'
        self.sim.physics_material = self.scene.terrain.physics_material
        mat = self.events.randomize_rigid_body_material.params
        mat['static_friction_range'] = (.2,1.2)
        mat['dynamic_friction_range'] = (.2,1.2)
        mat['restitution_range'] = (0.,.1)
        # Append after the generic startup event; only the wheel shapes are
        # overwritten. Backend adapters share one sampling distribution.
        self.events.shared_wheel_friction = EventTermCfg(
            func=SharedWheelFriction, mode='startup', params=dict(
                asset_cfg=SceneEntityCfg('robot'),
                backend=preset(default='newton_mjwarp', isaacsim_physx='isaacsim_physx'),
                friction_range=(.2,1.2), restitution_range=(0.,.1), num_buckets=64,
                # v38: same range, stratified palette weighted to low mu
                # (P(mu <= 0.3) about 0.24 instead of 0.10).
                friction_power=1.6,
            ),
        )

    def configure_motor_protection(self):
        from d2w_rl_lab.assets.d2w_robstride_motor import CUMULATIVE_OVERLOAD, load_motor_spec
        spec = load_motor_spec(self.scene.robot.actuators['RS06'].motor_config_path)
        self.terminations.motor_overload = (TerminationTermCfg(func=d2w_mdp.motor_overload, params={'actuator_name':'RS06'})
            if spec.protection_mode == CUMULATIVE_OVERLOAD else None)

@configclass
class D2WNativePlayEnvCfg(D2WNativeEnvCfg):
    """Same reward/robot/IO; fixed terrain levels and deterministic forward command."""
    def __post_init__(self):
        super().__post_init__()
        from d2w_rl_lab.tasks.mixed.env_cfg import RobotPlayEnvCfg
        ref = RobotPlayEnvCfg()
        self.scene.num_envs = ref.scene.num_envs
        self.scene.terrain = deepcopy(ref.scene.terrain)
        self.scene.terrain.physics_material.static_friction = .2
        self.scene.terrain.physics_material.dynamic_friction = .2
        self.scene.terrain.physics_material.friction_combine_mode = 'max'
        self.sim.physics_material = self.scene.terrain.physics_material
        self.curriculum.terrain_levels = None
        self.commands.base_velocity.command_range_curriculum = []
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (2.6,2.6)
        cmd.ranges.lin_vel_y = (0.,0.)
        cmd.ranges.ang_vel_yaw = (0.,0.)
        cmd.limit_vel_curriculum = [dict(iter=0, lin_vel_x=[1], lin_vel_y=[0], ang_vel_yaw=[0])]
        cmd.limit_vel_hold_prob = 1.0
        cmd.limit_vel_hold_combo = (1,0,0)
        cmd.resampling_time = 30.
        cmd.resampling_time_range = (30.,30.)
