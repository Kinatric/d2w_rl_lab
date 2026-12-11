"""Passive torque-squared load proxy, not temperature or measured current."""
import math
import torch

class LoadAccumulator:
    """Integrate DELIVERED torque at every physical actuator computation."""
    def __init__(self, shape, device, reference_nm=8., filter_s=2.):
        if reference_nm <= 0 or filter_s <= 0:
            raise ValueError('Positive load reference and filter time required')
        self.reference_nm, self.filter_s = reference_nm, filter_s
        self.values = {name: torch.zeros(shape, device=device) for name in (
            'elapsed_s', 'torque_sq_integral', 'mechanical_energy_abs_j',
            'above_reference_s', 'continuous_above_s', 'ratio_sq_ema', 'filtered_above_s',
            'interval_torque_sq', 'interval_s', 'interval_power_j', 'interval_above_s')}

    def update(self, delivered, velocity, dt):
        if dt <= 0:
            raise ValueError('Positive physical timestep required')
        sq = delivered.square()
        above = delivered.abs() > self.reference_nm
        v = self.values
        v['elapsed_s'].add_(dt)
        v['torque_sq_integral'].add_(sq*dt)
        v['mechanical_energy_abs_j'].add_((delivered*velocity).abs()*dt)
        v['above_reference_s'].add_(above*dt)
        v['continuous_above_s'].copy_(torch.where(above, v['continuous_above_s']+dt, 0.))
        v['ratio_sq_ema'].lerp_(sq/self.reference_nm**2, -math.expm1(-dt/self.filter_s))
        v['filtered_above_s'].copy_(torch.where(v['ratio_sq_ema'] > 1., v['filtered_above_s']+dt, 0.))
        v['interval_torque_sq'].add_(sq*dt)
        v['interval_s'].add_(dt)
        v['interval_power_j'].add_((delivered*velocity).abs()*dt)
        v['interval_above_s'].add_(above*dt)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in self.values.values():
            value[ids] = 0.

    def consume_interval(self):
        v = self.values
        duration = v['interval_s'].clone()
        ratio_sq = v['interval_torque_sq']/duration.clamp_min(1.e-9)/self.reference_nm**2
        self.last_interval_power_j = v['interval_power_j'].clone()
        self.last_interval_above_s = v['interval_above_s'].clone()
        v['interval_torque_sq'].zero_()
        v['interval_s'].zero_()
        v['interval_power_j'].zero_()
        v['interval_above_s'].zero_()
        return ratio_sq, duration



def effort_cost(ratio_sq, *, joint_count=4):
    """Penalize total effort AND the hottest torque proxy, without saturation.

    q is half mean and half maximum of the selected interval mean-square torques.
    2*(sqrt(1+q)-1) is quadratic near zero and linear in large torque: unlike
    x/(1+x), high-load penalties keep growing, without quartic impact costs.
    Reducing any effort cannot increase cost. At equal total squared effort,
    reducing the maximum lowers cost; this does not demand equal contact force.
    """
    if joint_count not in (4, 12) or ratio_sq.ndim != 2 or ratio_sq.shape[1] != joint_count:
        raise ValueError(f'Expected {joint_count} canonical interval squared torque ratios')
    valid = torch.isfinite(ratio_sq).all(-1) & (ratio_sq >= 0).all(-1)
    r = torch.where(valid[:, None], ratio_sq, 0.)
    q = .5*r.mean(-1)+.5*r.amax(-1)
    # Algebraically identical, avoids cancellation for very small effort.
    cost = 2.*q/(torch.sqrt(1.+q)+1.)
    return cost, valid
