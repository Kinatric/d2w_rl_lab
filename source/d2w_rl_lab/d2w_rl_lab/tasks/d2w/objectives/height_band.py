"""Base height band with stair and fast-reverse height metrics (v41).

The reward is rewards.base_height unchanged; only its configured band moves.
v40 MuJoCo replays (model_36000, mean ground under x +-0.2 m as in the
height-scanner crop) held 0.355-0.369 m on 0.13-0.16 m stairs at 0.5-1.5 m/s
and 0.336-0.341 m at 2.0 m/s (minimum 0.28 m), inside the v40 rough band
(0.34, 0.46) at scale 0.10, so a crouched climb was nearly free. v41 raises
the rough/stair lower bound to the flat lower bound 0.38 m and the scale to
0.07: 2 cm below costs about 0.06/s and 4 cm about 0.23/s after the -0.75
weight.

v37 found the blind student crouching on flat ground when reversing fast
(0.338 m at -1.5 m/s) while backward stair commands reached -2.0 m/s. v41
restores -2.0 m/s on stairs, so it logs the flat height under fast reverse
commands next to the stair height, for the watchdog.
"""
import torch

from isaaclab.managers import ManagerTermBase
from .rewards import _command, base_height, posture_surface_mask, terrain_masks
from .zero_schedule import V40_ROUGH_HEIGHT_FLOOR_M, V40_ROUGH_HEIGHT_SCALE_M, blend, post_v40_ramp


class BaseHeightBand(ManagerTermBase):
    """rewards.base_height plus per-episode height metrics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._dt = float(env.step_dt)
        self._last_step = None
        self._last_value = torch.zeros(env.num_envs, device=env.device)
        self._metrics = None

    def reset(self, env_ids=None):
        self._last_value[slice(None) if env_ids is None else env_ids] = 0.

    def _register_metrics(self, env):
        # Mean height (m) = height_*_m / height_*_exposure_s; the share of
        # stair time below the band = height_stair_below_s / exposure.
        term = env.command_manager.get_term('base_velocity')
        if not hasattr(term, 'metrics'):
            return
        self._metrics = {}
        for name in ('stair_exposure_s', 'stair_m', 'stair_below_s', 'flatback_exposure_s', 'flatback_m'):
            key = f'height_{name}'
            self._metrics[key] = torch.zeros_like(self._last_value)
            term.metrics[key] = self._metrics[key]

    @torch.no_grad()
    def __call__(self, env, flat_range, rough_range, sensor_cfg, x_range, y_range, scale=.10, flat_scale=None):
        step = int(env.common_step_counter)
        if step == self._last_step:
            return self._last_value.clone()
        # v44z: from zero, the rough/stair band starts at the v40 floor 0.34 m and
        # scale 0.10 m and reaches the configured v41 values with the ramp.
        ramp = post_v40_ramp(env)
        rough = (blend(V40_ROUGH_HEIGHT_FLOOR_M, rough_range[0], ramp), float(rough_range[1]))
        value = base_height(env, flat_range, rough, sensor_cfg, x_range, y_range,
                            blend(V40_ROUGH_HEIGHT_SCALE_M, scale, ramp), flat_scale)
        if self._metrics is None:
            self._register_metrics(env)
        if self._metrics is not None:
            from d2w_rl_lab.utils.height_scan import _get_crop_mask
            sensor = env.scene.sensors[sensor_cfg.name]
            hits = sensor.data.ray_hits_w.torch[:, _get_crop_mask(sensor, x_range, y_range), 2]
            valid = torch.isfinite(hits)
            ground = torch.where(valid, hits, 0.).sum(-1) / valid.sum(-1).clamp_min(1)
            h = env.scene['robot'].data.root_pos_w.torch[:, 2] - ground
            ok = valid.any(-1) & torch.isfinite(h)
            h = torch.where(ok, h, torch.zeros_like(h))
            command = _command(env)
            moving = command[:, :2].norm(dim=-1) >= .20
            _, stairs = terrain_masks(env)
            stair = (ok & stairs & moving).to(h.dtype) * self._dt
            back = (ok & posture_surface_mask(env) & (command[:, 0] <= -1.)).to(h.dtype) * self._dt
            self._metrics['height_stair_exposure_s'].add_(stair)
            self._metrics['height_stair_m'].add_(stair * h)
            self._metrics['height_stair_below_s'].add_(stair * (h < float(rough_range[0])).to(h.dtype))
            self._metrics['height_flatback_exposure_s'].add_(back)
            self._metrics['height_flatback_m'].add_(back * h)
        self._last_step = step
        self._last_value = value
        return value.clone()


__all__ = ['BaseHeightBand']
