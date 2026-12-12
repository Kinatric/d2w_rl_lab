"""Left-right clearance of the front and rear leg pairs (v46).

leg_clearance (v41/v42) prices wheels against the other legs and the
same-side front/rear leg bodies. It does not price the two legs of a pair
across the body: hip motor against hip motor and calf hub (wheel-motor
housing) against calf hub. v45 MuJoCo replays found both in contact:

  - slopes (grade 0.3-0.4, 1.0-2.0 m/s descent): the front hips adduct
    0.21-0.39 rad (v40 model_36000, v45 model_8000/12000/17600) and the FL and
    FR calf hubs touch (-0.2 to -1.2 mm), hip motors 5-9 mm apart;
  - flat ground (v45 model_18800, 2.5 m/s forward and -1.5 m/s reverse): the
    rear (and in reverse the front) hips splay outward about 0.35-0.4 rad and
    the top edges of the two hip-motor cylinders touch (-0.4 to 0 mm).

hip_alignment is a mean over the four hips with a 0.06 rad deadband and only
0.20 of its flat weight on slope tiles, so neither case was priced enough.

The model uses the URDF collision cylinders and joint positions only:
the hub cylinder (r 0.0435 m, half-length 0.027 m) at the calf end, and the
hip-motor cylinder (r 0.0465 m, half-length 0.024 m, 6 mm inboard of the hip
joint). Both cylinder axes are the hip-rolled body y axis. Each gap is the
smaller of the two inner-face rim-to-cylinder distances (24 rim samples,
both directions). Against MuJoCo mj_geomDistance on 300 random leg poses the
hip gap is exact and the hub gap at most 0.95 mm larger (rim sampling).

Ordinary motion keeps the hubs 75 mm or more apart and the hip motors 9.3 mm
or more (v40 model_36000, v45 model_8000/17600/18800: flat arcs to 2 m/s,
pivots, lateral steps, stairs 0.13-0.19 m at 1-2 m/s). The cost is zero
there: hub margin 50 mm (scale 25 mm), hip margin 6 mm (scale 4 mm):

    s = ((0.050 - hub_gap)+ / 0.025)^2 + ((0.006 - hip_gap)+ / 0.004)^2
    cost = sum over the two pairs of 2 s / (sqrt(1 + s) + 1)

At weight -2.0 a hub gap of 21 mm costs about 2.1/s, hub contact 4.9/s,
hip contact 3.2/s. It ramps in with zero_schedule.post_v40_ramp (0 for the
first 4000 updates of a from-zero run).

It is a reward measurement only: no observation, action or controller change.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .leg_clearance import CALF_L_M, HIP_X_M, HIP_Y_M, SIDE, THIGH_L_M, THIGH_Y_M
from .zero_schedule import post_v40_ramp

HUB_RADIUS_M = .0435
HUB_HALF_M = .027
HIP_MOTOR_RADIUS_M = .0465
HIP_MOTOR_HALF_M = .024
HIP_MOTOR_Y_M = -.006          # hip-frame lateral offset, multiplied by the side sign
RIM_SAMPLES = 24
LATERAL_PAIRS = ((0, 1), (2, 3))   # (FL, FR), (RL, RR)
_RIM = tuple((math.cos(2. * math.pi * k / RIM_SAMPLES), math.sin(2. * math.pi * k / RIM_SAMPLES))
             for k in range(RIM_SAMPLES))


def lateral_frames(legs):
    """Body-frame hub centers, hip-motor centers and unit cylinder axes, each [N,4,3]."""
    hip, thigh, calf = legs.unbind(-1)
    side = legs.new_tensor(SIDE)
    hip_x = legs.new_tensor(HIP_X_M)
    hc, hs = hip.cos(), hip.sin()
    x = hip_x - THIGH_L_M * thigh.sin() - CALF_L_M * (thigh + calf).sin()
    down = -THIGH_L_M * thigh.cos() - CALF_L_M * (thigh + calf).cos()
    lateral = side * THIGH_Y_M
    hubs = torch.stack((x, side * HIP_Y_M + lateral * hc - down * hs, lateral * hs + down * hc), dim=-1)
    motor_y = side * HIP_MOTOR_Y_M
    motors = torch.stack((hip_x + 0. * hip, side * HIP_Y_M + motor_y * hc, motor_y * hs), dim=-1)
    axes = torch.stack((torch.zeros_like(hip), hc, hs), dim=-1)
    return hubs, motors, axes


def _inner_rim(center, axis, side, radius, half):
    """[N,K,3] rim samples of the inboard face (the face toward the body midline)."""
    face = center - (side * half) * axis
    u = torch.zeros_like(axis)
    u[..., 0] = 1.
    w = torch.cross(axis, u, dim=-1)
    cs = axis.new_tensor(_RIM)
    return (face[..., None, :] + radius * (cs[:, 0:1] * u[..., None, :] + cs[:, 1:2] * w[..., None, :]))


def _point_cylinder(points, center, axis, radius, half):
    """Signed distance [N,K] of points to a solid cylinder."""
    v = points - center[..., None, :]
    along = (v * axis[..., None, :]).sum(-1)
    perp = v - along[..., None] * axis[..., None, :]
    da = along.abs() - half
    dr = perp.norm(dim=-1) - radius
    outside = torch.sqrt(da.clamp_min(0.).square() + dr.clamp_min(0.).square())
    return torch.where((da > 0.) | (dr > 0.), outside, torch.maximum(da, dr))


def _pair_gap(ca, cb, aa, ab, sa, sb, radius, half):
    ra = _inner_rim(ca, aa, sa, radius, half)
    rb = _inner_rim(cb, ab, sb, radius, half)
    return torch.minimum(_point_cylinder(ra, cb, ab, radius, half).amin(-1),
                         _point_cylinder(rb, ca, aa, radius, half).amin(-1))


def lateral_gaps(legs):
    """Signed gaps [N,2,2]: pair (front, rear) x part (hub, hip motor), meters."""
    hubs, motors, axes = lateral_frames(legs)
    out = []
    for i, j in LATERAL_PAIRS:
        si, sj = float(SIDE[i]), float(SIDE[j])
        hub = _pair_gap(hubs[:, i], hubs[:, j], axes[:, i], axes[:, j], si, sj, HUB_RADIUS_M, HUB_HALF_M)
        motor = _pair_gap(motors[:, i], motors[:, j], axes[:, i], axes[:, j], si, sj,
                          HIP_MOTOR_RADIUS_M, HIP_MOTOR_HALF_M)
        out.append(torch.stack((hub, motor), dim=-1))
    return torch.stack(out, dim=1)


def lateral_clearance_cost(gaps, hub_margin=.050, hub_scale=.025, hip_margin=.006, hip_scale=.004):
    """Pseudo-Huber cost [N] summed over the two pairs (formula above)."""
    hub = ((hub_margin - gaps[..., 0]).clamp_min(0.) / hub_scale).square()
    hip = ((hip_margin - gaps[..., 1]).clamp_min(0.) / hip_scale).square()
    s = hub + hip
    return (2. * s / (torch.sqrt(1. + s) + 1.)).sum(-1)


class LateralClearance(ManagerTermBase):
    """Ramped left-right hub and hip-motor clearance cost with per-episode metrics."""

    _KEYS = (('hub_margin', .050), ('hub_scale', .025), ('hip_margin', .006), ('hip_scale', .004))

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        robot = env.scene[self._name]
        self._joint_ids = (list(range(len(robot.joint_names)))[asset.joint_ids]
                           if isinstance(asset.joint_ids, slice) else list(asset.joint_ids))
        if tuple(robot.joint_names[i] for i in self._joint_ids) != tuple(D2W_LEG_JOINT_ORDER):
            raise ValueError('Lateral clearance requires the twelve canonical leg joints in order')
        self._params = tuple(float(cfg.params.get(k, d)) for k, d in self._KEYS)
        if not all(math.isfinite(x) and x > 0. for x in self._params):
            raise ValueError('Lateral clearance needs finite positive margins and scales')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them. Shares of time inside a
        # margin and in modeled contact = near_s / exposure_s, contact_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'near_s', 'contact_s', 'front_hub_near_s', 'hip_contact_s'):
            key = f'lat_clear_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, hub_margin=.050, hub_scale=.025, hip_margin=.006, hip_scale=.004):
        if (asset_cfg.name != self._name
                or (float(hub_margin), float(hub_scale), float(hip_margin), float(hip_scale)) != self._params):
            raise ValueError('Lateral clearance parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        legs = env.scene[self._name].data.joint_pos.torch[:, self._joint_ids].reshape(-1, 4, 3)
        gaps = lateral_gaps(legs)
        # Nonfinite joint state propagates so the rollout finite-value checks see it.
        value = post_v40_ramp(env) * lateral_clearance_cost(gaps, *self._params)
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(gaps).all(-1).all(-1)
            w = finite.to(value.dtype) * self._dt
            safe = torch.where(finite[:, None, None], gaps, torch.ones_like(gaps))
            near = (safe[..., 0] < self._params[0]) | (safe[..., 1] < self._params[2])
            self._metrics['lat_clear_exposure_s'].add_(w)
            self._metrics['lat_clear_near_s'].add_(w * near.any(-1).to(value.dtype))
            self._metrics['lat_clear_contact_s'].add_(w * (safe < 0.).any(-1).any(-1).to(value.dtype))
            self._metrics['lat_clear_front_hub_near_s'].add_(w * (safe[:, 0, 0] < self._params[0]).to(value.dtype))
            self._metrics['lat_clear_hip_contact_s'].add_(w * (safe[..., 1] < 0.).any(-1).to(value.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['LateralClearance', 'LATERAL_PAIRS', 'lateral_frames', 'lateral_gaps', 'lateral_clearance_cost']
