"""Soft symmetry of leg statistics over a fixed control-time window.

The 0.5 s window is not a detected gait cycle. A partial true cycle can have
unequal statistics even for phase-shifted symmetric motion. This weak, bounded
regularizer does not prescribe trot, phase, contact timing, or wheel speed.
Its history is reward-side state; no actor observation is added.
"""

from __future__ import annotations

import math
import torch

from isaaclab.managers import ManagerTermBase
from d2w_rl_lab.assets.d2w_metadata import D2W_LEG_JOINT_ORDER
from .rewards import terrain_masks, turn_activation


class GaitSymmetry(ManagerTermBase):
    """Compare canonical FL/FR/RL/RR leg means and motion standard deviations."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self._parameters = (
            float(params.get('window_s', .5)), float(params.get('mean_deadband', .12)),
            float(params.get('std_deadband', .05)), float(params.get('mean_scale', .35)),
            float(params.get('std_scale', .25)),
        )
        window_s, mean_band, std_band, mean_scale, std_scale = self._parameters
        if (not all(math.isfinite(value) for value in self._parameters)
                or window_s <= 0. or mean_band < 0. or std_band < 0.
                or mean_scale <= 0. or std_scale <= 0.):
            raise ValueError('Gait symmetry requires finite positive window/scales and nonnegative deadbands.')
        self.window_steps = round(window_s / env.step_dt)
        if self.window_steps < 2 or not math.isclose(self.window_steps * env.step_dt, window_s, abs_tol=1.e-7):
            raise ValueError('Gait symmetry window must contain an integer number of at least two control steps.')
        asset_cfg = params['asset_cfg']
        self._asset_name = asset_cfg.name
        robot = env.scene[self._asset_name]
        indices = asset_cfg.joint_ids
        if isinstance(indices, slice):
            indices = list(range(len(robot.joint_names)))[indices]
        indices = torch.as_tensor(indices, dtype=torch.long, device=env.device)
        names = tuple(robot.joint_names[index] for index in indices.cpu().tolist())
        if names != tuple(D2W_LEG_JOINT_ORDER):
            raise ValueError('Gait symmetry requires exactly the canonical 12 leg joints; wheels are excluded.')
        self._joint_ids = indices
        sample = robot.data.joint_pos.torch
        self._history = sample.new_zeros((env.num_envs, self.window_steps, 12))
        self._sum = sample.new_zeros((env.num_envs, 12))
        self._sum_sq = sample.new_zeros((env.num_envs, 12))
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._write_index = 0
        self._last_step = None
        self._last_value = sample.new_zeros(env.num_envs)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._history[ids] = 0.
        self._sum[ids] = 0.
        self._sum_sq[ids] = 0.
        self._count[ids] = 0
        self._last_value[ids] = 0.
        # The shared write index and step guard belong to real control steps.
        # Partial/public recovery resets must not advance surviving histories.

    @staticmethod
    def _cost(delta, deadband, scale):
        squared = ((delta.abs() - deadband).clamp_min(0.) / scale).square()
        return squared / (1. + squared)

    @torch.no_grad()
    def __call__(self, env, asset_cfg, window_s=.5, mean_deadband=.12,
                 std_deadband=.05, mean_scale=.35, std_scale=.25):
        if (window_s, mean_deadband, std_deadband, mean_scale, std_scale) != self._parameters:
            raise ValueError('Gait symmetry parameters cannot change after its history is initialized.')
        if asset_cfg.name != self._asset_name:
            raise ValueError('Gait symmetry asset cannot change during an episode.')
        step = int(env.common_step_counter)
        if self._last_step == step:
            return self._last_value.clone()
        robot = env.scene[self._asset_name]
        position = robot.data.joint_pos.torch[:, self._joint_ids]
        default = robot.data.default_joint_pos.torch[:, self._joint_ids]
        sample = position - default
        valid = torch.isfinite(sample).all(-1)
        safe_sample = torch.where(valid[:, None], sample, 0.)
        old = self._history[:, self._write_index]
        self._sum.sub_(old).add_(safe_sample)
        self._sum_sq.sub_(old.square()).add_(safe_sample.square())
        self._history[:, self._write_index] = safe_sample
        self._count.add_(1).clamp_max_(self.window_steps)
        self._write_index = (self._write_index + 1) % self.window_steps
        self._last_step = step

        denominator = self._count.clamp_min(1).to(sample.dtype).unsqueeze(1)
        mean = self._sum / denominator
        variance = (self._sum_sq / denominator - mean.square()).clamp_min(0.)
        mean = mean.reshape(env.num_envs, 4, 3)
        amplitude = variance.sqrt().reshape(env.num_envs, 4, 3)
        mirror_sign = sample.new_tensor((-1., 1., 1.))
        mean_error = mean[:, (0, 2)] - mean[:, (1, 3)] * mirror_sign
        left_right_amplitude = amplitude[:, (0, 2)] - amplitude[:, (1, 3)]
        front_rear_amplitude = amplitude[:, (0, 1)] - amplitude[:, (2, 3)]
        mean_cost = self._cost(mean_error, mean_deadband, mean_scale).mean(dim=(1, 2))
        lr_amplitude_cost = self._cost(left_right_amplitude, std_deadband, std_scale).mean(dim=(1, 2))
        fr_amplitude_cost = self._cost(front_rear_amplitude, std_deadband, std_scale).mean(dim=(1, 2))
        left_right = .5 * (mean_cost + lr_amplitude_cost)
        flat, _ = terrain_masks(env)
        # Front and rear can cross a stair more than one window apart. Only
        # flat terrain compares their amplitudes; their means are never tied.
        cost = torch.where(flat, .75 * left_right + .25 * fr_amplitude_cost, .25 * left_right)
        command = env.command_manager.get_command('base_velocity')
        yaw_activity = command[:, 2].abs() / .6
        level = env.command_manager.get_term('base_velocity').level_support
        # Low-rate turns need phase freedom too; retain high-yaw and rough
        # terrain statistics. This does not relax the separate hip alignment.
        yaw_activity = torch.where(level, torch.maximum(yaw_activity, turn_activation(command)), yaw_activity)
        activity = 1. / (1. + (command[:, 1].abs() / .3).square() + yaw_activity.square())
        cost = torch.where(self._count >= self.window_steps, cost * activity, 0.)
        # Invalid robot state must reach the wrapper's finite-value recovery,
        # including during warmup; it must not look like perfectly symmetric motion.
        self._last_value = torch.where(valid, cost, torch.full_like(cost, torch.nan))
        return self._last_value.clone()


__all__ = ['GaitSymmetry']
