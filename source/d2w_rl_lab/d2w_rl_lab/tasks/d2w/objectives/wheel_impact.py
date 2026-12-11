"""Reward-side measurement of simultaneous tire contact, in canonical wheel-pair order."""
import torch

WHEEL_NAMES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')
PAIR_NAMES = ('FL_FR', 'FL_RL', 'FL_RR', 'FR_RL', 'FR_RR', 'RL_RR')


def impact_cost(pair_peak):
    """Bound the extra cost at 4; 100 N (about half nominal body weight) gives 2."""
    force = pair_peak.amax(-1)
    return 4. * (force / (100. + force))


class PhysXWheelImpact:
    def __init__(self, env):
        self.sensors = [env.scene['wheel_pairs_' + wheel[:2]] for wheel in WHEEL_NAMES[:3]]
        self.nenv = env.num_envs
        for i, sensor in enumerate(self.sensors):
            sensor.configure_pairs(WHEEL_NAMES[i], WHEEL_NAMES[i+1:], env.num_envs, env.physics_dt)

    @property
    def pair_peak(self):
        return torch.cat([s.pair_peak for s in self.sensors], dim=1)

    def begin(self):
        for sensor in self.sensors:
            sensor.pair_peak.zero_()

    def reset(self, ids):
        for sensor in self.sensors:
            sensor.pair_peak[ids] = 0.

    def close(self):
        pass


def make_wheel_impact(env):
    backend = env.d2w_wheel_friction.backend
    if backend == 'newton_mjwarp':
        from .wheel_impact_newton import NewtonWheelImpact
        return NewtonWheelImpact(env)
    if backend == 'isaacsim_physx':
        return PhysXWheelImpact(env)
    raise ValueError(f'Unsupported wheel-impact backend: {backend}')
