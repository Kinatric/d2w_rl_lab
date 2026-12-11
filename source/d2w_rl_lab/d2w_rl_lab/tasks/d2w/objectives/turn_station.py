"""Reward-only average wheel reach during level turns; no gait/action targets."""
import math
import torch
from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .wheel_geometry import wheel_centers
from .rewards import level_turn_strength


class TurnStation(ManagerTermBase):
    """Discourage sustained fore/aft placement while permitting transient swing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        self._parameters = (float(p.get('window_s', .5)),
                            float(p.get('deadband', .05)), float(p.get('scale', .10)))
        window, band, scale = self._parameters
        if not all(math.isfinite(x) for x in self._parameters) or window <= 0 or band < 0 or scale <= 0:
            raise ValueError('Turn reach requires finite positive window/scale and nonnegative band')
        self._steps = round(window / env.step_dt)
        if self._steps < 2 or not math.isclose(self._steps * env.step_dt, window, abs_tol=1.e-7):
            raise ValueError('Turn reach window must contain integer control steps')
        asset = p['asset_cfg']
        self._name = asset.name
        robot = env.scene[self._name]
        ids = asset.joint_ids
        if isinstance(ids, slice):
            ids = list(range(len(robot.joint_names)))[ids]
        if tuple(robot.joint_names[i] for i in ids) != tuple(D2W_LEG_JOINT_ORDER):
            raise ValueError('Turn reach requires canonical twelve leg joints')
        self._ids = ids
        sample = robot.data.joint_pos.torch
        self._history = sample.new_zeros((env.num_envs, self._steps, 4))
        self._sum = sample.new_zeros((env.num_envs, 4))
        self._count = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._index = 0
        self._last_step = None
        self._last_value = sample.new_zeros(env.num_envs)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._history[ids] = 0.
        self._sum[ids] = 0.
        self._count[ids] = 0
        self._last_value[ids] = 0.

    @torch.no_grad()
    def __call__(self, env, asset_cfg, window_s=.5, deadband=.05, scale=.10):
        if (window_s, deadband, scale) != self._parameters or asset_cfg.name != self._name:
            raise ValueError('Turn reach parameters cannot change during an episode')
        step = int(env.common_step_counter)
        if self._last_step == step:
            return self._last_value.clone()
        robot = env.scene[self._name]
        centers = wheel_centers(robot.data.joint_pos.torch[:, self._ids].reshape(-1, 4, 3))
        gravity = robot.data.projected_gravity_b.torch
        valid = torch.isfinite(centers).all(dim=(1, 2)) & torch.isfinite(gravity).all(-1) & (gravity.norm(dim=-1) > 1.e-6)
        gravity = torch.where(valid[:, None], gravity, gravity.new_tensor((0., 0., -1.)))
        gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
        forward = torch.zeros_like(gravity)
        forward[:, 0] = 1.
        forward -= gravity * gravity[:, :1]
        forward /= forward.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
        hips = centers.new_tensor(((.1934, .0465, 0.), (.1934, -.0465, 0.),
                                   (-.1934, .0465, 0.), (-.1934, -.0465, 0.)))
        reach = ((centers - hips) * forward[:, None]).sum(-1)
        strength = level_turn_strength(env.command_manager.get_command('base_velocity'))
        level = env.command_manager.get_term('base_velocity').level_support
        active = level & (strength > 0.)
        # Never carry straight, parked or rough-surface reach into a new turn.
        self.reset(torch.nonzero(~active | ~valid, as_tuple=False).flatten())
        sample = torch.where((active & valid)[:, None], reach, 0.)
        self._sum.sub_(self._history[:, self._index]).add_(sample)
        self._history[:, self._index] = sample
        self._count.add_((active & valid).long()).clamp_max_(self._steps)
        self._index = (self._index + 1) % self._steps
        mean = self._sum / self._count.clamp_min(1)[:, None]
        squared = ((mean.abs() - deadband).clamp_min(0.) / scale).square()
        per_leg = 2. * squared / (torch.sqrt(1. + squared) + 1.)
        reach_cost = .5 * per_leg.mean(-1) + .5 * per_leg.topk(2, dim=-1).values.mean(-1)
        # Turning needs more fore/aft freedom than straight rolling:
        # forcing a long footprint also increases unavoidable tire scrub.
        # Keep a broad mean-span guard (0.300--0.435 m on a level body).
        # This is not an instantaneous contact or collision bound; existing
        # 3-D tire/calf clearance and per-leg reach still apply independently.
        span_delta = mean[:, :2] - mean[:, 2:]
        span_error = (-.0868 - span_delta).clamp_min(0.) + (span_delta - .0482).clamp_min(0.)
        span_squared = (span_error / .055).square()
        span_cost = (2. * span_squared / (torch.sqrt(1. + span_squared) + 1.)).amax(-1)
        # Both terms may describe the same leg displacement. Do not add them
        # twice, and never allow the new term to reduce the original cost.
        cost = torch.maximum(reach_cost, span_cost)
        value = torch.where(active & (self._count >= self._steps), strength * cost, 0.)
        self._last_step = step
        self._last_value = torch.where(valid, value, torch.full_like(value, torch.nan))
        return self._last_value.clone()
