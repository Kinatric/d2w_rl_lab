"""D2W continuation state on the vendored MoE-CTS rollout loop.

Checkpoints keep terrain progress paired with the assigned wheel materials and
the actual teacher/student environment groups. Other physics state, command
history and the general simulation RNG are reset on continuation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import torch
from rsl_rl.moe_cts.runner import MoeCtsRunner
from rsl_rl.utils import resolve_callable, resolve_obs_groups
from d2w_rl_lab.assets.d2w_metadata import D2W_TRAINING_CONTRACT
from d2w_rl_lab.tasks.d2w.objectives.zero_schedule import bind_zero_schedule, ramp_at


# v46: v45 plus left-right leg clearance (objectives/lateral_clearance.py), the
# stair straight-translation hip weight on slopes, concave stair progress and a
# stair/slope surge cost (objectives/stair_surge.py), all ramped like v41-v45.
# v45: v44z plus banked rolling turns (objectives/turn_bank.py; rewards.upright
# and turn_posture read the same bank target), ramped with the v41-v44 pressure.
# v44z: the v44 rewards with the v41-v44 additions ramped in over updates
# 4000-10000 of a run that starts from zero (objectives/zero_schedule.py).
# Continuations keep their origin, so the v40 -> v44 lineage is unchanged.
D2W_OBJECTIVE = 'learned_turn_window_contact_v46'
# v37: upper bound on the scalar action noise, applied after every PPO update.
# v36 from zero: 0.71 at update 2600 rising to 1.09 at 9800 with each command
# range expansion, together with more slip, failures and calf load.
D2W_MAX_NOISE_STD = .8
# v40: entropy coefficient schedule over absolute PPO update indices. The
# configured 0.01 holds while stairs and the 1.5/2.0 m/s command ranges are
# learned (they open at updates 3000 and 6000), then falls linearly to 0.005
# between updates 8000 and 10000 so late checkpoints refine turning precision.
# v37 saw noise climb to 1.09 at 0.01 without a cap; v38/v39 collapsed to 0.30
# at 0.005 from the start. Stateless in the index, so resumes continue it.
D2W_ENTROPY_DECAY = (8000, 10000, .005)


def d2w_entropy_coef(index, base, decay=D2W_ENTROPY_DECAY):
    """Entropy coefficient for PPO update `index` (0-based, absolute)."""
    start, end, final = decay
    if not (0 <= start < end) or not all(math.isfinite(float(x)) for x in (base, final)):
        raise ValueError('Entropy schedule needs 0 <= start < end and finite coefficients')
    if index <= start:
        return float(base)
    if index >= end:
        return float(final)
    return float(base) + (float(final) - float(base)) * (index - start) / (end - start)


class D2WRunner(MoeCtsRunner):
    def __init__(self, env, train_cfg, log_dir=None, device='cpu', *, inference_only=False):
        self.inference_only = inference_only
        if not inference_only:
            self._synchronize_curriculum_clock(env, train_cfg)
            super().__init__(env, train_cfg, log_dir, device)
            term = env.unwrapped.reward_manager.get_term_cfg('turn_participation').func
            # The reward pays back provisional credit using this PPO run's discount.
            term.tracker.discount = float(self.alg.gamma)
            return
        # Playback uses the exact trained network, including its student encoder,
        # but does not allocate teacher/student rollout storage or optimizers.
        # A single real environment is sufficient for this path.
        self.env, self.device = env, device
        self.cfg = deepcopy(train_cfg)
        obs = env.get_observations()
        self.cfg['obs_groups'] = resolve_obs_groups(obs, self.cfg['obs_groups'], ['critic'])
        policy_cfg = deepcopy(self.cfg['policy'])
        policy_class = resolve_callable(policy_cfg.pop('class_name'))
        policy = policy_class(obs, self.cfg['obs_groups'], env.num_actions, **policy_cfg).to(device)
        self.alg = SimpleNamespace(policy=policy)
        self.current_learning_iteration = 0

    @staticmethod
    def _synchronize_curriculum_clock(env, train_cfg):
        """Use the actual PPO rollout length to interpret completed updates.

        A continuation may change its rollout length. The saved iteration still
        counts completed PPO updates; both the restored step counter and command
        curriculum use the current rollout length, so stages retain that meaning.
        """
        steps = train_cfg['num_steps_per_env']
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError('num_steps_per_env must be a positive integer for the D2W curriculum clock')
        command = env.unwrapped.command_manager.get_term('base_velocity')
        command.cfg.num_steps_per_iter = steps
        # CommandManager owns a deep copy; keep the environment configuration
        # archived in env.yaml consistent with the effective command term.
        env.unwrapped.cfg.commands.base_velocity.num_steps_per_iter = steps
        return steps

    def get_inference_policy(self, device=None):
        if not self.inference_only:
            return super().get_inference_policy(device)
        self.alg.policy.eval()
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    def _get_logger_env_groups(self):
        groups = super()._get_logger_env_groups()
        base = self.env.unwrapped
        # A diagnostic snapshot of actual algorithm indices, never a second
        # implementation of its grouping rule. Do not expose mutable aliases.
        base.d2w_environment_groups = MappingProxyType({
            name: indices.detach().to(base.device).clone() for name, indices in groups.items()
        })
        return groups

    def _load_checkpoint_state(self, loaded_dict, load_optimizer):
        if loaded_dict.get('d2w_training_contract') != D2W_TRAINING_CONTRACT:
            raise ValueError('Checkpoint is not from this D2W training contract. Start a fresh run.')
        if self.inference_only:
            if load_optimizer:
                raise ValueError('Inference-only loading requires load_optimizer=False')
            self.alg.policy.load_state_dict(loaded_dict['model_state_dict'])
            self.current_learning_iteration = int(loaded_dict['iter'])
            return loaded_dict.get('infos')
        if loaded_dict.get('d2w_objective') != D2W_OBJECTIVE:
            raise ValueError('Checkpoint reward objective differs. An explicit reviewed objective migration is required for continuation.')
        origin = loaded_dict.get('d2w_objective_origin')
        if origin is not None and (isinstance(origin, bool) or not isinstance(origin, int)
                                   or not 0 <= origin <= int(loaded_dict['iter']) + 1):
            raise ValueError('Checkpoint objective origin is invalid')
        # A migrated checkpoint has no origin: the axle-balance, stair-yaw,
        # stair-traction, relocation (chatter/idle) and heading-drift ramps
        # start at its first resumed update. A native
        # checkpoint continues the saved ramps.
        self._objective_origin = origin
        if not load_optimizer:
            raise ValueError('D2W training continuation requires both optimizers; use inference_only=True for model-only loading.')
        if getattr(self, 'gpu_world_size', 1) > 1:
            raise ValueError('Full D2W training resume is single-process only: per-rank curriculum/material state was not saved.')
        if 'd2w_training_environment' not in loaded_dict:
            raise ValueError('Checkpoint has no joint terrain/material/role state; it can be played, but cannot resume training.')
        pending = deepcopy(loaded_dict['d2w_training_environment'])
        # Validate the entire joint state before loading or publishing any of
        # it. Recheck against the live environment immediately before restore.
        self._validate_training_environment_state(pending)
        result = super()._load_checkpoint_state(loaded_dict, load_optimizer)
        self._resume_index = int(loaded_dict['iter'])
        rates = [float(g['lr']) for g in self.alg.optimizer.param_groups]
        if not rates or any(v != rates[0] or not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError('D2W resume requires equal finite positive PPO group learning rates')
        self.alg.learning_rate = rates[0]
        if any(not math.isfinite(float(g['lr'])) or g['lr'] <= 0
               for g in self.alg.optimizer_stu_enc.param_groups):
            raise ValueError('Invalid student optimizer learning rate')
        self._pending_training_environment = pending
        return result

    def _wheel_friction(self):
        friction = getattr(self.env.unwrapped, 'd2w_wheel_friction', None)
        if friction is None:
            raise ValueError('D2W training requires initialized shared-wheel material state.')
        return friction

    def _environment_group_state(self):
        return {
            'schema': 1, 'num_envs': self.env.num_envs,
            'teacher': self.alg.teacher_env_idxs.detach().cpu().clone(),
            'student': self.alg.student_env_idxs.detach().cpu().clone(),
        }

    def _validate_environment_group_state(self, state):
        if (not isinstance(state, dict) or state.get('schema') != 1
                or state.get('num_envs') != self.env.num_envs):
            raise ValueError('Checkpoint environment-group contract does not match the current batch.')
        current = self._environment_group_state()
        for name in ('teacher', 'student'):
            indices = state.get(name)
            if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.long
                    or indices.shape != current[name].shape
                    or not torch.equal(indices.detach().cpu(), current[name])):
                raise ValueError(f'Checkpoint {name} environment indices differ from the current algorithm.')
        all_ids = torch.cat((current['teacher'], current['student']))
        if not torch.equal(all_ids.sort().values, torch.arange(self.env.num_envs)):
            raise ValueError('Teacher/student environment indices must partition the complete environment batch.')

    def _training_environment_state(self):
        state = {
            'schema': 1,
            'world_size': getattr(self, 'gpu_world_size', 1),
            'terrain': self._terrain_curriculum_state(),
            'wheel_friction': self._wheel_friction().state_dict(),
            'environment_groups': self._environment_group_state(),
        }
        self._validate_training_environment_state(state)
        return state

    def _validate_training_environment_state(self, state):
        if not isinstance(state, dict) or state.get('schema') != 1:
            raise ValueError('Unsupported D2W joint training-environment checkpoint schema.')
        if state.get('world_size') != getattr(self, 'gpu_world_size', 1):
            raise ValueError('Checkpoint world size differs; per-rank curriculum/material state was not saved for full continuation.')
        self._validate_environment_group_state(state.get('environment_groups'))
        self._validate_terrain_curriculum(state.get('terrain'))
        self._wheel_friction().validate_state_dict(state.get('wheel_friction'))

    def _terrain_curriculum_state(self):
        terrain = self.env.unwrapped.scene.terrain
        generator = terrain.cfg.terrain_generator
        if generator is None:
            return {'schema': 1, 'active': False}
        return {
            'schema': 1, 'active': True,
            'terrain_names': list(generator.sub_terrains),
            'levels': terrain.terrain_levels.detach().cpu().clone(),
            'types': terrain.terrain_types.detach().cpu().clone(),
            'origin_grid': terrain.terrain_origins.detach().cpu().clone(),
        }

    def _validate_terrain_curriculum(self, state):
        terrain = self.env.unwrapped.scene.terrain
        generator = terrain.cfg.terrain_generator
        if (not isinstance(state, dict) or state.get('schema') != 1
                or state.get('active') != (generator is not None)):
            raise ValueError('Checkpoint terrain curriculum does not match the current scene')
        if generator is None:
            return
        if state.get('terrain_names') != list(generator.sub_terrains):
            raise ValueError('Checkpoint terrain categories differ from the current scene')
        grid = state.get('origin_grid')
        actual_grid = terrain.terrain_origins
        if (not isinstance(grid, torch.Tensor) or grid.shape != actual_grid.shape
                or not torch.isfinite(grid).all() or not torch.isfinite(actual_grid).all()
                or not torch.allclose(grid.to(actual_grid), actual_grid, rtol=0., atol=1.e-4)):
            raise ValueError('Checkpoint terrain layout differs from the current scene')
        levels, types = state.get('levels'), state.get('types')
        if (not isinstance(levels, torch.Tensor) or not isinstance(types, torch.Tensor)
                or levels.shape != terrain.terrain_levels.shape or types.shape != terrain.terrain_types.shape):
            raise ValueError('Resume requires the saved number of environments to restore terrain progress')
        if (levels.dtype != torch.long or types.dtype != torch.long or
                not bool(((levels >= 0) & (levels < actual_grid.shape[0])).all()) or
                not bool(((types >= 0) & (types < actual_grid.shape[1])).all())):
            raise ValueError('Checkpoint contains invalid terrain curriculum indices')

    def _restore_terrain_curriculum(self, state):
        self._validate_terrain_curriculum(state)
        self._apply_terrain_curriculum(state)

    def _apply_terrain_curriculum(self, state):
        """Apply a prevalidated terrain state after joint-state validation."""
        if not state['active']:
            return
        terrain = self.env.unwrapped.scene.terrain
        levels, types = state['levels'], state['types']
        terrain.terrain_levels.copy_(levels.to(terrain.terrain_levels))
        terrain.terrain_types.copy_(types.to(terrain.terrain_types))
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        # Assigned-category diagnostics must not retain the cold-start mapping.
        terrain._assigned_terrain_masks = None

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.inference_only:
            raise RuntimeError('This runner was constructed for inference only')
        if num_learning_iterations < 0:
            raise ValueError('Use a positive training budget or zero for open-ended training')
        start = getattr(self, '_resume_index', -1) + 1
        self.current_learning_iteration = start
        limit = num_learning_iterations or None
        self._budget = dict(first_index=start, last_index=None if limit is None else start + limit - 1,
                            additional_updates=limit)
        self._completed_updates = 0
        root = Path(__file__).resolve().parents[5]
        self._source_inventory = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for base in ('source', 'scripts') for p in (root / base).rglob('*.py')
        }
        if self.logger.log_dir and not self.logger.disable_logs:
            directory = Path(self.logger.log_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'budget.json').write_text(json.dumps(self._budget, indent=2))
            (directory / 'source_inventory.json').write_text(json.dumps(self._source_inventory, indent=2))
        try:
            return super().learn(limit, init_at_random_ep_len)
        finally:
            if hasattr(self, '_unchecked_update'):
                self.alg.update = self._unchecked_update
            if self._completed_updates:
                self._resume_index = self._budget['first_index'] + self._completed_updates - 1

    def _before_learn(self):
        super()._before_learn()
        base = self.env.unwrapped
        steps_per_update = self._synchronize_curriculum_clock(self.env, self.cfg)
        pending = getattr(self, '_pending_training_environment', None)
        if pending is not None:
            # No native material or terrain write may precede validation of
            # both states and their shared per-environment role assignment.
            self._validate_training_environment_state(pending)
        base.common_step_counter = self.current_learning_iteration * steps_per_update
        if getattr(self, '_objective_origin', None) is None:
            self._objective_origin = self.current_learning_iteration
        base.reward_manager.get_term_cfg('turn_participation').func.bind_balance_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('stair_yaw_precision').func.bind_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('stair_traction').func.bind_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('turn_relocation').func.bind_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('heading_drift').func.bind_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('wheel_friction_margin').func.bind_schedule(
            self._objective_origin, steps_per_update)
        base.reward_manager.get_term_cfg('motor_energy').func.bind_schedule(
            self._objective_origin, steps_per_update)
        bind_zero_schedule(base, self._objective_origin, steps_per_update)
        command = base.command_manager.get_term('base_velocity')
        command.synchronize_curriculum()
        if pending is not None:
            self._wheel_friction().load_state_dict(pending['wheel_friction'])
            self._apply_terrain_curriculum(pending['terrain'])
            # Restored materials, difficulty and command range must all be in
            # place before the first resumed rollout. This administrative reset
            # must not grade an earlier episode against the restored levels.
            missing = object()
            previous = getattr(base, '_d2w_restoring_curriculum', missing)
            base._d2w_restoring_curriculum = True
            try:
                base.reset()
            finally:
                if previous is missing:
                    del base._d2w_restoring_curriculum
                else:
                    base._d2w_restoring_curriculum = previous
            del self._pending_training_environment
        if self.logger.log_dir and not self.logger.disable_logs:
            directory = Path(self.logger.log_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'wheel_materials.json').write_text(
                json.dumps(self._wheel_friction().summary(), indent=2, allow_nan=False)
            )
        update = self.alg.update
        self._unchecked_update = update
        policy = self.alg.policy
        if not hasattr(self, '_entropy_base'):
            self._entropy_base = float(self.alg.entropy_coef)
        def checked_update():
            index = self._budget['first_index'] + self._completed_updates
            self.alg.entropy_coef = d2w_entropy_coef(index, self._entropy_base)
            losses = update()
            losses['Policy/entropy_coef'] = float(self.alg.entropy_coef)
            losses['Policy/post_v40_ramp'] = ramp_at(index - self._objective_origin)
            with torch.no_grad():
                if isinstance(getattr(policy, 'std', None), torch.nn.Parameter):
                    policy.std.clamp_(max=D2W_MAX_NOISE_STD)
                elif isinstance(getattr(policy, 'log_std', None), torch.nn.Parameter):
                    policy.log_std.clamp_(max=math.log(D2W_MAX_NOISE_STD))
            self._completed_updates += 1
            if not all(math.isfinite(float(value)) for value in losses.values()):
                raise FloatingPointError('Nonfinite D2W training loss')
            limit = self._budget['additional_updates']
            if limit is not None and self._completed_updates > limit:
                raise RuntimeError('Training budget exceeded')
            return losses
        self.alg.update = checked_update

    def _checkpoint_state(self, infos):
        state = super()._checkpoint_state(infos)
        state['d2w_training_contract'] = D2W_TRAINING_CONTRACT
        state['d2w_objective'] = D2W_OBJECTIVE
        state['d2w_objective_origin'] = int(self._objective_origin)
        state['d2w_training_environment'] = self._training_environment_state()
        state['d2w_budget'] = self._budget
        state['d2w_relearn_updates'] = self._completed_updates
        state['d2w_source_inventory'] = self._source_inventory
        return state

    def save(self, path, infos=None, *, iteration=None, final=False):
        if self.inference_only:
            raise RuntimeError('Inference-only runners cannot write training checkpoints')
        if self.logger.disable_logs:
            return
        index = self.current_learning_iteration
        last = self._budget['last_index']
        if index < self._budget['first_index'] or (last is not None and index > last):
            raise RuntimeError('Checkpoint iteration outside training budget')
        for value in self.alg.policy.state_dict().values():
            if not torch.isfinite(value).all():
                raise FloatingPointError('Refusing a nonfinite policy checkpoint')
        for optimizer in (self.alg.optimizer, self.alg.optimizer_stu_enc):
            for values in optimizer.state.values():
                if any(isinstance(value, torch.Tensor) and not torch.isfinite(value).all()
                       for value in values.values()):
                    raise FloatingPointError('Refusing a nonfinite optimizer checkpoint')
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        torch.save(self._checkpoint_state(infos), temporary)
        os.replace(temporary, path)
        receipt = dict(index=index, path=str(path), final=final,
                       updates_this_process=self._completed_updates)
        destination = path.parent / 'latest_checkpoint.json'
        tmp_receipt = destination.with_suffix('.tmp')
        tmp_receipt.write_text(json.dumps(receipt, indent=2))
        os.replace(tmp_receipt, destination)
        self._after_save(index, final)
