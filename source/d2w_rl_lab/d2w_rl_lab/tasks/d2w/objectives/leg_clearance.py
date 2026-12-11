"""Wheel-to-leg self-clearance of the canonical D2W collision model (v41).

v40 MuJoCo replays (model_36000, 0.13-0.16 m risers, reverse climbs at
1.0-2.5 m/s) showed the leading rear wheel swung forward under the body
(thigh ~0.03 rad, calf ~-1.45 rad, wheel center x ~ +0.02 m) and striking the
same-side front knee and proximal calf at up to 300 N. The same-side wheel
and leg collision volumes share almost the same lateral band (the wheel's
inner face and the calf surface are flush at zero hip angle), so any
sagittal overlap is a collision. tire_proximity priced wheel-wheel distance
and calf_interference_cost only the distal calf hub, so this contact was free.

This module measures, from joint positions only, the signed clearance of every
wheel cylinder to the collision volumes of the three other legs: the thigh
pitch-motor cylinder, the thigh box, the knee cylinder, both calf cylinders
and the calf hub, with the URDF dimensions. Each part is sampled along its
axis as a lateral disc of in-plane radius rho_r and lateral half-thickness
rho_a. For a wheel with center c, unit axle a, radius R and half-width h,
a part sample p has

    da = |(p - c).a| - h - rho_a,    dr = |(p - c) - ((p - c).a) a| - R - rho_r
    gap = sqrt(max(da, 0)^2 + max(dr, 0)^2)   if da > 0 or dr > 0
        = max(da, dr)                          otherwise (penetration)

Checked against MuJoCo exact geom distances over v40 replays: 0.6-12 mm
conservative within 3 cm, the same contacts found; forward climbs, pivots,
2 m/s arcs and lateral steps keep more than 3.5 cm, so the cost is silent there.

Not priced here, by design: leg-to-base and hip-to-hip. In ordinary v40
motion (turns, arcs, climbs) their exact clearances are only 6-14 mm, below
what a joint-space model separates reliably, so a cost would reshape normal
hip roll. They met only in one -2.0 m/s reverse climb (model_29600, outside
the v40 -1.0 m/s stair range) that crouched to 0.21 m. v41 trains that speed,
and the MuJoCo gate requires zero robot-robot contact time for every pair.

It is a reward measurement only: no observation, action or controller change.
"""
import math
import torch

from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .wheel_geometry import WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M
from .zero_schedule import post_v40_ramp

HIP_X_M = (.1934, .1934, -.1934, -.1934)
SIDE = (1., -1., 1., -1.)
HIP_Y_M = .0465
THIGH_Y_M = .103
THIGH_L_M = .213
CALF_L_M = .2264
WHEEL_Y_M = .0455

# (frame, x, y_inboard, z, rho_r, rho_a). y_inboard is multiplied by -side.
# Thigh: pitch motor, five samples of the box (center -0.015, -0.12, axis
# tilted 0.07 rad, half-length 0.086), knee. Calf: five samples of the
# proximal cylinder (center 0.009, -0.05, axis (0.118, -0.993), half-length
# 0.0765), three of the distal cylinder (center 0.0205, -0.147, axis
# (0.071, -0.997), half-length 0.0351), and the hub.
_BOX_AXIS = (.0699, .9976)
_CALF1_AXIS = (.118, -.993)
_CALF2_AXIS = (.071, -.997)


def _parts():
    parts = [('thigh', 0., .034, 0., .0482, .049)]
    for t in (-1., -.5, 0., .5, 1.):
        parts.append(('thigh', -.015 + t * .086 * _BOX_AXIS[0], 0., -.12 + t * .086 * _BOX_AXIS[1], .0285, .016))
    parts.append(('thigh', 0., 0., -THIGH_L_M, .017, .021))
    for t in (-1., -.5, 0., .5, 1.):
        parts.append(('calf', .009 + t * .0765 * _CALF1_AXIS[0], 0., -.05 + t * .0765 * _CALF1_AXIS[1], .021, .021))
    for t in (-1., 0., 1.):
        parts.append(('calf', .0205 + t * .0351 * _CALF2_AXIS[0], 0., -.147 + t * .0351 * _CALF2_AXIS[1], .0185, .0185))
    parts.append(('calf', 0., 0., -CALF_L_M, .0435, .027))
    return tuple(parts)


LEG_PARTS = _parts()


def _rot_y(x, z, angle):
    c, s = angle.cos(), angle.sin()
    return x * c + z * s, -x * s + z * c


def leg_part_points(legs):
    """Body-frame part samples [N,4,P,3] and (rho_r, rho_a) tensors [P]."""
    hip, thigh, calf = legs[..., 0:1], legs[..., 1:2], legs[..., 2:3]
    side = legs.new_tensor(SIDE)[None, :, None]
    hip_x = legs.new_tensor(HIP_X_M)[None, :, None]
    is_thigh = legs.new_tensor([1. if p[0] == 'thigh' else 0. for p in LEG_PARTS])
    px = legs.new_tensor([p[1] for p in LEG_PARTS])
    py = legs.new_tensor([p[2] for p in LEG_PARTS])
    pz = legs.new_tensor([p[3] for p in LEG_PARTS])
    # Thigh-frame points rotate by the thigh angle; calf-frame points by
    # thigh + calf after the knee offset. Rotations about +y, then hip roll.
    tx, tz = _rot_y(px, pz, thigh)
    kx, kz = -THIGH_L_M * thigh.sin(), -THIGH_L_M * thigh.cos()
    cx, cz = _rot_y(px, pz, thigh + calf)
    x = torch.where(is_thigh > .5, tx, kx + cx)
    z = torch.where(is_thigh > .5, tz, kz + cz)
    y = side * (THIGH_Y_M - py)
    hc, hs = hip.cos(), hip.sin()
    body = torch.stack((hip_x + x, side * HIP_Y_M + y * hc - z * hs, y * hs + z * hc), dim=-1)
    radial = legs.new_tensor([p[4] for p in LEG_PARTS])
    axial = legs.new_tensor([p[5] for p in LEG_PARTS])
    return body, radial, axial


def wheel_frames(legs):
    """Body-frame wheel cylinder centers and unit axles, each [N,4,3]."""
    hip, thigh, calf = legs.unbind(-1)
    side = legs.new_tensor(SIDE)
    hip_x = legs.new_tensor(HIP_X_M)
    x = hip_x - THIGH_L_M * thigh.sin() - CALF_L_M * (thigh + calf).sin()
    down = -THIGH_L_M * thigh.cos() - CALF_L_M * (thigh + calf).cos()
    lateral = side * (THIGH_Y_M + WHEEL_Y_M)
    hc, hs = hip.cos(), hip.sin()
    centers = torch.stack((x, side * HIP_Y_M + lateral * hc - down * hs, lateral * hs + down * hc), dim=-1)
    axles = torch.stack((torch.zeros_like(hip), hc, hs), dim=-1)
    return centers, axles


def _disc_gap(points, rho_r, rho_a, center, axle, radius, half):
    """Signed gap of lateral-disc samples to a solid cylinder (formula above)."""
    v = points - center
    along = (v * axle).sum(-1)
    perp = v - along[..., None] * axle
    da = along.abs() - half - rho_a
    dr = perp.norm(dim=-1) - radius - rho_r
    outside = torch.sqrt(da.clamp_min(0.).square() + dr.clamp_min(0.).square())
    return torch.where((da > 0.) | (dr > 0.), outside, torch.maximum(da, dr))


def leg_wheel_gaps(legs):
    """Signed clearance [N,4,4] of wheel i to the parts of leg j (diag = +inf)."""
    points, radial, axial = leg_part_points(legs)
    centers, axles = wheel_frames(legs)
    gap = _disc_gap(points[:, None], radial, axial, centers[:, :, None, None], axles[:, :, None, None],
                    WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M).amin(-1)   # [N,i,j]
    eye = legs.new_tensor([[1. if i == j else 0. for j in range(4)] for i in range(4)])
    return torch.where(eye[None] > .5, torch.full_like(gap, float('inf')), gap)


def leg_wheel_clearance(legs):
    """Smallest wheel-to-other-leg clearance [N] in meters (negative overlaps)."""
    return leg_wheel_gaps(legs).amin(-1).amin(-1)


# v42: same-side front/rear leg bodies. v41 model_44000 MuJoCo reverse climbs
# still touched FR_calf-RR_calf and FR_thigh-RR_calf (0.02-0.04 s, up to
# 3.4 mm), pairs without a wheel that v41 did not model.
SAME_SIDE_LEGS = ((0, 2), (1, 3))


def leg_leg_gaps(legs):
    """Sphere-chain clearance [N,2] of the same-side front and rear leg bodies.

    Every part sample is a sphere of its in-plane radius rho_r. Both legs of a
    side share one lateral band, so their contacts are sagittal and the
    sphere chain is accurate there; across a hip-roll difference it is
    conservative where rho_r exceeds the part's lateral half-thickness.
    """
    points, radial, _ = leg_part_points(legs)
    reach = radial[:, None] + radial[None, :]
    gaps = []
    for front, rear in SAME_SIDE_LEGS:
        distance = (points[:, front, :, None, :] - points[:, rear, None, :, :]).norm(dim=-1)
        gaps.append((distance - reach).amin(-1).amin(-1))
    return torch.stack(gaps, dim=-1)


def self_clearance(legs):
    """Smallest modeled self clearance [N]: wheel to other legs, and same-side legs."""
    return torch.minimum(leg_wheel_clearance(legs), leg_leg_gaps(legs).amin(-1))


def leg_clearance_cost(clearance, margin=.020, scale=.020, near=.005, near_scale=.010):
    """Broad approach shaping below `margin` plus a steep near-contact term.

    Zero above 2 cm. At contact about 1.8, at 1 cm overlap about 8 (before
    the reward weight), linear rather than saturating at large overlap.
    """
    if margin <= near or scale <= 0. or near_scale <= 0.:
        raise ValueError('Leg clearance needs margin > near and positive scales')
    broad = ((margin - clearance).clamp_min(0.) / scale).square()
    tight = ((near - clearance).clamp_min(0.) / near_scale).square()
    return (2. * broad / (torch.sqrt(1. + broad) + 1.)
            + 4. * (2. * tight / (torch.sqrt(1. + tight) + 1.)))


class LegClearance(ManagerTermBase):
    """Wheel-to-other-leg clearance cost on every terrain and command."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = cfg.params['asset_cfg']
        self._name = asset.name
        robot = env.scene[self._name]
        self._joint_ids = (list(range(len(robot.joint_names)))[asset.joint_ids]
                           if isinstance(asset.joint_ids, slice) else list(asset.joint_ids))
        if tuple(robot.joint_names[i] for i in self._joint_ids) != tuple(D2W_LEG_JOINT_ORDER):
            raise ValueError('Leg clearance requires the twelve canonical leg joints in order')
        params = cfg.params
        self._params = tuple(float(params.get(k, d)) for k, d in
                             (('margin', .020), ('scale', .020), ('near', .005), ('near_scale', .010)))
        margin, scale, near, near_scale = self._params
        if not all(math.isfinite(x) for x in self._params) or margin <= near or scale <= 0. or near_scale <= 0.:
            raise ValueError('Leg clearance needs finite margin > near and positive scales')
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Per-episode sums; CommandTerm.reset logs their mean over the
        # resetting environments, then zeroes them. Shares of time below the
        # 2 cm margin and in modeled contact = near_s / exposure_s, contact_s / exposure_s.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('exposure_s', 'near_s', 'contact_s'):
            key = f'leg_clear_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, asset_cfg, margin=.020, scale=.020, near=.005, near_scale=.010):
        if (asset_cfg.name != self._name
                or (float(margin), float(scale), float(near), float(near_scale)) != self._params):
            raise ValueError('Leg clearance parameters cannot change during training')
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        legs = env.scene[self._name].data.joint_pos.torch[:, self._joint_ids].reshape(-1, 4, 3)
        clearance = self_clearance(legs)
        # Nonfinite joint state propagates so the rollout finite-value checks see it.
        # v44z: from-zero ramp of the v41-v44 pressure (1 for continuations).
        value = post_v40_ramp(env) * leg_clearance_cost(clearance, *self._params)
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            finite = torch.isfinite(clearance)
            w = finite.to(value.dtype) * self._dt
            safe = torch.where(finite, clearance, torch.ones_like(clearance))
            self._metrics['leg_clear_exposure_s'].add_(w)
            self._metrics['leg_clear_near_s'].add_(w * (safe < self._params[0]).to(value.dtype))
            self._metrics['leg_clear_contact_s'].add_(w * (safe < 0.).to(value.dtype))
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['LegClearance', 'LEG_PARTS', 'leg_part_points', 'wheel_frames', 'leg_wheel_gaps', 'leg_wheel_clearance',
           'leg_leg_gaps', 'self_clearance', 'leg_clearance_cost']
