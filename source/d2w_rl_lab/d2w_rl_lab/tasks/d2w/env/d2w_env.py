"""D2W environment reusing the shared action manager."""

from contextlib import nullcontext

import torch

from d2w_rl_lab.assets.d2w_robstride_motor import INSTANTANEOUS_ENVELOPE
from d2w_rl_lab.tasks.d2w import mdp as d2w_mdp
from d2w_rl_lab.tasks.d2w.env.base_env import D2WBaseEnv


class D2WEnv(D2WBaseEnv):
    """D2W quadruped locomotion environment."""

    def __init__(self, cfg, *args, **kwargs):
        # The D2W packed terminal path supplies current student history as well
        # as critic observations. Lab's generic final_obs path reads old history.
        if cfg.compute_final_obs:
            raise ValueError("D2W uses packed terminal observations; leave compute_final_obs=False.")
        if not getattr(cfg, "_d2w_preserve_disabled_terminations", False):
            cfg.configure_motor_protection()
        super().__init__(cfg, *args, **kwargs)
        if getattr(cfg, 'd2w_upstream_profile', False):
            from d2w_rl_lab.tasks.d2w.objectives.wheel_impact import make_wheel_impact
            self.d2w_wheel_impact = make_wheel_impact(self)
        from d2w_rl_lab.assets.d2w_metadata import D2W_TRAINING_JOINT_LIMITS, D2W_SOFT_LIMIT_FACTOR
        robot = self.scene['robot']
        ids, names = robot.find_joints(list(D2W_TRAINING_JOINT_LIMITS), preserve_order=True)
        hard = robot.data.soft_joint_pos_limits.torch.new_tensor([D2W_TRAINING_JOINT_LIMITS[n] for n in names])
        expected = hard.mean(-1, keepdim=True) + (hard-hard.mean(-1, keepdim=True))*D2W_SOFT_LIMIT_FACTOR
        actual = robot.data.soft_joint_pos_limits.torch[:, ids]
        if len(names) != 12 or not torch.allclose(actual, expected.expand_as(actual), rtol=0., atol=2.e-3):
            raise RuntimeError('Physics backend did not apply the D2W training limits; inspect parsed articulation before training.')

    def close(self):
        observer = getattr(self, 'd2w_wheel_impact', None)
        if observer is not None:
            observer.close()
            self.d2w_wheel_impact = None
        super().close()

    def step(self, action):
        # Isaac Lab retains extras across steps without resets. A fresh log
        # dictionary prevents counting the previous completed episodes again.
        self.extras['log'] = {}
        self.extras.pop('terminal_obs', None)
        self.extras.pop('terminal_env_ids', None)
        self._d2w_terminal_capture_pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._d2w_in_step = True
        completed = False
        # Count the command paired with this action, before reset/resampling.
        # Metrics do not change commands, rewards, actions, or RNG draws.
        native = getattr(self.cfg, 'd2w_upstream_profile', False)
        try:
            if native:
                self.d2w_wheel_impact.begin()
                self.command_manager.get_term('base_velocity').begin_step()
                command = self.command_manager.get_command('base_velocity')
                pure_zero = (command == 0).all(dim=1).float().mean()
                fast_straight = ((command[:, 0] >= 1.6) & (command[:, 1:].abs().amax(dim=1) < 1.e-6)).float().mean()
            result = super().step(action)
            if native:
                self._zero_sample_sum = getattr(self, '_zero_sample_sum', 0.0) + pure_zero
                self._zero_sample_steps = getattr(self, '_zero_sample_steps', 0) + 1
                log = self.extras.setdefault('log', {})
                log['Sampling/pure_zero_fraction'] = pure_zero
                log['Sampling/pure_zero_fraction_cumulative'] = self._zero_sample_sum / self._zero_sample_steps
                log['Sampling/fast_straight_fraction'] = fast_straight
            completed = True
            return result
        finally:
            # Public resets, resume resets, and a wrapper's later nonfinite
            # recovery must never capture stale timeout flags as another step.
            self._d2w_in_step = False
            self._d2w_terminal_capture_pending = None
            if not completed:
                self.extras.pop('terminal_obs', None)
                self.extras.pop('terminal_env_ids', None)

    def reset(self, env_ids=slice(None), *, seed=None, options=None):
        # A wrapper recovery happens after the normal step has already
        # committed observations. It replaces only failed rows in the returned
        # batch, so survivors must not receive another internal history frame.
        external_failure = getattr(self, '_rl_external_reset_failure_mask', None)
        scope = (self.observation_manager.external_reset_scope(env_ids)
                 if external_failure is not None else nullcontext())
        with scope:
            return super().reset(env_ids=env_ids, seed=seed, options=options)

    def _capture_terminal_observations(self, env_ids):
        if not getattr(self, '_d2w_in_step', False):
            return
        pending = self._d2w_terminal_capture_pending
        ids = torch.arange(self.num_envs, device=self.device)[env_ids].long()
        pure_timeout = self.termination_manager.time_outs[ids] & ~self.termination_manager.terminated[ids]
        terminal_ids = ids[pending[ids] & pure_timeout]
        pending[ids] = False
        if terminal_ids.numel() == 0:
            return
        terminal_obs = self.observation_manager.peek_terminal(terminal_ids)
        if 'terminal_env_ids' in self.extras:
            self.extras['terminal_env_ids'] = torch.cat((self.extras['terminal_env_ids'], terminal_ids))
            self.extras['terminal_obs'] = {
                key: torch.cat((self.extras['terminal_obs'][key], value), dim=0)
                for key, value in terminal_obs.items()
            }
        else:
            self.extras['terminal_env_ids'] = terminal_ids.clone()
            self.extras['terminal_obs'] = terminal_obs

    def _episode_reward_log_batch(self, env_ids):
        """Snapshot reward means and their exact completed-episode denominator.

        Lab's reward manager averages every reset row and divides integrated
        returns by the configured maximum episode duration. Keep that time
        normalization, but exclude cold and administrative resets from training
        samples. Selecting the accumulated returns directly also handles a
        mixed batch containing both completed and zero-duration rows exactly.
        """
        result = {"Episode_Reward/completed_count": 0}
        if not getattr(self, "_d2w_in_step", False):
            return result
        completed = self.episode_length_buf[env_ids] > 0
        returns = self.reward_manager._episode_sum_buf[env_ids][completed]
        count = returns.shape[0]
        result["Episode_Reward/completed_count"] = count
        if count:
            means = returns.mean(dim=0) / self.max_episode_length_s
            result.update({
                "Episode_Reward/" + name: means[index]
                for index, name in enumerate(self.reward_manager._term_names)
            })
        return result

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        """Log and clear cumulative RS06 clipping metrics per completed episode."""
        if hasattr(self, 'd2w_wheel_impact'):
            self.d2w_wheel_impact.reset(env_ids)
        self._capture_terminal_observations(env_ids)
        reward_log = self._episode_reward_log_batch(env_ids)
        if getattr(self.cfg, 'd2w_upstream_profile', False):
            # Curriculum is computed inside the parent reset. Finish the actual
            # terminal interval before it reads progress or moves the robot.
            self.command_manager.get_term('base_velocity').record_completed_step(env_ids)
        diagnostics = d2w_mdp.rs06_episode_diagnostics(self, env_ids, reset=True)
        wheel_diagnostics = self.scene["robot"].actuators["RS02"].diagnostics(env_ids, reset=True)
        actuator = self.scene["robot"].actuators["RS06"]
        load = actuator.calf_load.values
        duration = load["elapsed_s"][env_ids].clamp_min(1.e-9)
        rms = (load["torque_sq_integral"][env_ids] / duration).sqrt()
        mean_rms, peak_rms = rms.mean(), rms.amax(-1).mean()
        above = (load["above_reference_s"][env_ids] / duration).mean()
        energy = load["mechanical_energy_abs_j"][env_ids].sum(-1).mean()
        leg_load = actuator.leg_load.values
        leg_duration = leg_load["elapsed_s"][env_ids].clamp_min(1.e-9)
        leg_rms = (leg_load["torque_sq_integral"][env_ids] / leg_duration).sqrt().reshape(-1, 4, 3)
        leg_above = (leg_load["above_reference_s"][env_ids] / leg_duration).reshape(-1, 4, 3)
        leg_metrics = {}
        for index, joint in enumerate(("hip", "thigh", "calf")):
            leg_metrics[f"Metrics/{joint}_group_rms_nm"] = leg_rms[..., index].mean()
            leg_metrics[f"Metrics/{joint}_group_max_rms_nm"] = leg_rms[..., index].amax(-1).mean()
            leg_metrics[f"Metrics/{joint}_group_above_reference_fraction"] = leg_above[..., index].mean()
        mode = actuator.motor_spec.protection_mode
        # A captured cold-start timeout entered NVRTC from the shared quaternion
        # reset math. Keep the same scripted formulas and random draws, but avoid
        # optimizing a new reset batch shape in the instantaneous runtime. The
        # context restores the previous executor setting, including on errors.
        reset_execution = torch.jit.optimized_execution(False) if mode == INSTANTANEOUS_ENVELOPE else nullcontext()
        with reset_execution:
            super()._reset_idx(env_ids)
        log = self.extras.setdefault("log", {})
        # The parent has cleared the accumulators and emitted an all-reset-row
        # mean. Replace only reward logs with the snapshot and exact cohort size.
        for name in self.reward_manager._term_names:
            log.pop("Episode_Reward/" + name, None)
        log.update(reward_log)
        log["Metrics/motor_torque_clip_ratio"] = torch.mean(diagnostics.clip_ratio)
        log["Metrics/motor_torque_max_exceed_nm"] = torch.mean(diagnostics.max_exceed_nm)
        log["Metrics/wheel_torque_clip_ratio"] = torch.mean(wheel_diagnostics.clip_ratio)
        log["Metrics/wheel_torque_max_exceed_nm"] = torch.mean(wheel_diagnostics.max_exceed_nm)
        log["Metrics/calf_rms_nm"] = mean_rms
        log["Metrics/calf_max_rms_nm"] = peak_rms
        log["Metrics/calf_above_reference_fraction"] = above
        log["Metrics/calf_abs_mechanical_energy_j"] = energy
        log.update(leg_metrics)
