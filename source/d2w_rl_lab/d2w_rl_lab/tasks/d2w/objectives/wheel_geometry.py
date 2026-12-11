"""Geometry used by the rewards for the canonical D2W wheel cylinders."""

import torch

WHEEL_RADIUS_M = .0813
WHEEL_HALF_WIDTH_M = .04935 / 2.
PAIR_CONTACT_DISTANCE_M = 2. * (WHEEL_RADIUS_M**2 + WHEEL_HALF_WIDTH_M**2)**.5


def wheel_centers(leg_positions):
    """Body-frame cylinder centers in FL, FR, RL, RR order, in meters."""
    hip, thigh, calf = leg_positions.unbind(-1)
    side = hip.new_tensor((1., -1., 1., -1.))
    hip_x = hip.new_tensor((.1934, .1934, -.1934, -.1934))
    x = hip_x - .213 * thigh.sin() - .2264 * (thigh + calf).sin()
    down = -.213 * thigh.cos() - .2264 * (thigh + calf).cos()
    lateral = side * (.103 + .0455)
    y = .0465 * side + lateral * hip.cos() - down * hip.sin()
    z = lateral * hip.sin() + down * hip.cos()
    return torch.stack((x, y, z), dim=-1)


def _outside_band(value, lower, upper):
    return (lower - value).clamp_min(0.) + (value - upper).clamp_min(0.)


def stance_cost(centers):
    """Bilateral wheelbase and track tolerance about the nominal rolling stance."""
    hip_station = centers.new_tensor((.1934, .1934, -.1934, -.1934))
    offsets = (centers[..., 0] - hip_station).abs()
    station = (((offsets - .028).clamp_min(0.) / .080).square()).amax(-1)
    wheelbase = centers[:, :2, 0] - centers[:, 2:, 0]
    track = centers[:, ::2, 1] - centers[:, 1::2, 1]
    span = ((_outside_band(wheelbase, .348, .435) / .055).square()).amax(-1)
    width = ((_outside_band(track, .33, .425) / .050).square()).amax(-1)
    # Station offset and wheelbase can be the same physical error.
    squared = torch.maximum(station, span) + width
    return 2. * squared / (torch.sqrt(1. + squared) + 1.)


def maneuver_clearance_cost(centers):
    """Flat turns leave wheel placement free inside a wider 3-D clearance band."""
    span = (centers[:, :2] - centers[:, 2:]).norm(dim=-1)
    narrow = ((.215 - span).clamp_min(0.) / .065).square().amax(-1)
    return narrow / (1. + narrow)


def tire_proximity_cost(centers):
    """Conservative wheel-pair distance proxy. Vertical separation also counts."""
    left = (0, 0, 0, 1, 1, 2)
    right = (1, 2, 3, 2, 3, 3)
    distance = (centers[:, left] - centers[:, right]).norm(dim=-1).amin(-1)
    risk = ((PAIR_CONTACT_DISTANCE_M + .040 - distance) / .025).clamp_min(0.)
    squared = risk.square()
    # Broad approach shaping plus a steeper near-contact cost. Both use
    # 3-D clearance, so a raised wheel remains a valid way to pass another.
    near = ((PAIR_CONTACT_DISTANCE_M + .010 - distance) / .015).clamp_min(0.).square()
    return (2. * squared / (torch.sqrt(1. + squared) + 1.)
            + 4. * (2. * near / (torch.sqrt(1. + near) + 1.)))


def calf_interference_cost(centers, legs):
    """Clearance between other-leg wheel and distal calf collision cylinders."""
    calf_radius = (.0435**2 + (.054 / 2.)**2)**.5
    wheel_radius = PAIR_CONTACT_DISTANCE_M / 2.
    hip = legs[..., 0]
    offset = hip.new_tensor((.0455, -.0455, .0455, -.0455))
    hubs = centers - torch.stack((torch.zeros_like(hip), offset * hip.cos(), offset * hip.sin()), dim=-1)
    a, b = (0, 0, 0, 1, 1, 2), (1, 2, 3, 2, 3, 3)
    hub_gap = (hubs[:, a] - hubs[:, b]).norm(dim=-1) - 2. * calf_radius
    first_gap = (centers[:, a] - hubs[:, b]).norm(dim=-1) - (wheel_radius + calf_radius)
    second_gap = (hubs[:, a] - centers[:, b]).norm(dim=-1) - (wheel_radius + calf_radius)
    clearance = torch.minimum(torch.minimum(hub_gap, first_gap), second_gap).amin(-1)
    squared = ((.020 - clearance) / .025).clamp_min(0.).square()
    return 2. * squared / (torch.sqrt(1. + squared) + 1.)


def sagittal_station_cost(centers, projected_gravity, deadband=.08, scale=.12,
                          group_deadband=.04, group_scale=.10, group_weight=.5):
    """Soft per-wheel horizontal reach about its hip, with vertical freedom.

    Project body +X into the gravity-horizontal plane. Body pitch must not
    redefine 'under the hip'. A per-leg cost prevents front/rear cancellation.
    This is a reward measurement, never an action projection or IK controller.
    """
    if deadband < 0. or scale <= 0.:
        raise ValueError('Station deadband must be nonnegative and scale positive.')
    if group_deadband < 0. or group_scale <= 0. or group_weight < 0.:
        raise ValueError('Directional reach requires nonnegative band/weight and positive scale.')
    gravity = projected_gravity / projected_gravity.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
    forward = torch.zeros_like(gravity)
    forward[:, 0] = 1.
    forward = forward - gravity * gravity[:, :1]
    forward = forward / forward.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
    hips = centers.new_tensor(((.1934, .0465, 0.), (.1934, -.0465, 0.),
                              (-.1934, .0465, 0.), (-.1934, -.0465, 0.)))
    reach = ((centers - hips) * forward[:, None]).sum(-1)
    squared = ((reach.abs() - deadband).clamp_min(0.) / scale).square()
    per_leg = 2. * squared / (torch.sqrt(1. + squared) + 1.)
    # Keep whole-body placement pressure while preventing two trailing legs
    # from being diluted by two well-placed legs. Select by reach cost rather
    # than fixed front/rear labels, preserving reverse travel and LR symmetry.
    # Each component is monotone in every leg error, with the same free band.
    worst_pair = per_leg.topk(2, dim=-1).values.mean(-1)
    per_leg_cost = .5 * per_leg.mean(-1) + .5 * worst_pair
    # The per-leg free band alone allows all four wheels to trail together.
    # Account for forward and backward reach separately, always dividing by
    # four legs. Opposite offsets cannot cancel and lifting/unloading a wheel
    # cannot remove its reach from this measurement. A staggered stair stance
    # retains more slack than moving the entire footprint in one direction.
    directional_mean = torch.stack((reach.clamp_min(0.).mean(-1),
                                    (-reach).clamp_min(0.).mean(-1)), dim=-1)
    group_squared = ((directional_mean - group_deadband).clamp_min(0.) / group_scale).square()
    group_cost = (2. * group_squared / (torch.sqrt(1. + group_squared) + 1.)).sum(-1)
    return per_leg_cost + group_weight * group_cost
