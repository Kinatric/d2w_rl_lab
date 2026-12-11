"""One sampled policy frame, shared history, and read-only terminal observations.

This adapter deliberately targets Isaac Lab 3.0's ObservationManager and
CircularBuffer layout. The upstream manager still owns term resolution and
noise/clip/scale processing; this class only assembles the fixed D2W IO contract.
Unsupported stateful observation pipelines fail during initialization.
"""

from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import inspect

import torch

from isaaclab.managers import ObservationManager
from isaaclab.utils import string_to_callable
from isaaclab.utils.noise import UniformNoiseCfg, uniform_noise
from ..observation_noise import joint_velocity_uniform_noise


class D2WObservationManager(ObservationManager):
    TERM_NAMES = (
        "base_ang_vel", "projected_gravity", "velocity_commands",
        "joint_pos", "joint_vel", "actions",
    )
    TERM_WIDTHS = (3, 3, 3, 16, 16, 16)
    HISTORY_LENGTH = 10

    def __init__(self, cfg, env):
        # Copy before the parent resolves terms and converts scale to tensors.
        policy_cfg = deepcopy(cfg["policy"] if isinstance(cfg, dict) else cfg.policy)
        policy_cfg.history_length = 0
        super().__init__(cfg, env)
        self._validate_layout()
        self._frame_manager = ObservationManager({"policy": policy_cfg}, env)
        if self._frame_manager.group_obs_dim != {"policy": (57,)}:
            raise RuntimeError("D2W current-frame manager must produce exactly 57 observations.")
        self._initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._current_frame = None
        self._needs_read_sample = True
        self._reset_commit_ids = None
        self._reset_previous_observations = None

    def _validate_layout(self):
        expected = {"policy": (570,), "single_obs": (57,), "critic": (295,)}
        if self.group_obs_dim != expected:
            raise ValueError(f"D2W requires the 570/57/295 observation contract; got {self.group_obs_dim}.")
        for group in expected:
            if not self._group_obs_concatenate[group] or self._group_obs_time_major[group]:
                raise ValueError("D2W requires concatenated, term-major observations.")
            for term in self._group_obs_term_cfgs[group]:
                # Current terms are plain, stateless functions. Forking Torch
                # RNG cannot undo a class, delay, or custom modifier's state.
                if (not inspect.isfunction(term.func) or term.modifiers
                        or term.delay_min_lag != 0 or term.delay_max_lag != 0):
                    raise ValueError("D2W terminal peek requires stateless terms without modifiers or delays.")
                if term.noise is not None:
                    noise_func = term.noise.func
                    if isinstance(noise_func, str):
                        noise_func = string_to_callable(noise_func)
                    if type(term.noise) is not UniformNoiseCfg or noise_func not in (uniform_noise, joint_velocity_uniform_noise):
                        raise ValueError("D2W supports only the configured stateless uniform observation noise.")
                if group == "critic" and (term.history_length != 0 or term.noise is not None):
                    raise ValueError("The D2W critic must not have observation-manager history or noise.")
        for group, history in (("policy", self.HISTORY_LENGTH), ("single_obs", 1)):
            if tuple(self.active_terms[group]) != self.TERM_NAMES:
                raise ValueError(f"Unexpected D2W {group} term order: {self.active_terms[group]}.")
            dims = [(width * history,) for width in self.TERM_WIDTHS]
            if self.group_obs_term_dim[group] != dims:
                raise ValueError(f"Unexpected D2W {group} term dimensions.")
            for term in self._group_obs_term_cfgs[group]:
                if term.history_length != history or not term.flatten_history_dim:
                    raise ValueError(f"Unexpected D2W {group} history configuration.")
        for policy, single in zip(self._group_obs_term_cfgs["policy"], self._group_obs_term_cfgs["single_obs"]):
            for name in ("func", "params", "noise", "clip", "scale"):
                if not _same_config(getattr(policy, name), getattr(single, name)):
                    raise ValueError(f"policy and single_obs must share the same {name} configuration.")

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        self._frame_manager.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._initialized[ids] = False
        self._needs_read_sample = True
        self._obs_buffer = None
        return result

    @contextmanager
    def external_reset_scope(self, env_ids):
        """Keep surviving histories fixed during a wrapper's recovery reset.

        Lab's public partial reset ends with a full-batch compute(True), whereas
        the wrapper returns only the reset rows from that call. Restrict this
        one commit so surviving internal histories match the returned rollout.
        Ordinary public resets and automatic step resets keep Lab semantics.
        """
        old_ids = self._reset_commit_ids
        old_observations = self._reset_previous_observations
        self._reset_commit_ids = torch.arange(self.num_envs, device=self.device)[
            slice(None) if env_ids is None else env_ids
        ]
        self._reset_previous_observations = self._obs_buffer
        try:
            yield
        finally:
            self._reset_commit_ids = old_ids
            self._reset_previous_observations = old_observations

    def _append_reset_rows(self, frame, ids):
        # This exceptional path uses the official append/backfill operation,
        # then restores survivors. Avoid a second implementation of the ring
        # buffer's layout and first-frame handling. No snapshots are made on
        # the ordinary per-physics-step path.
        if self._initialized[ids].any():
            raise RuntimeError("External observation commit requires rows that were just reset.")
        alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        alive[ids] = False
        for group in ("policy", "single_obs"):
            for name, current in zip(self.TERM_NAMES, frame.split(self.TERM_WIDTHS, dim=-1)):
                buffer = self._group_obs_term_history_buffer[group][name]
                saved = None if buffer._buffer is None else buffer.buffer[alive].clone()
                pushes = buffer._num_pushes[alive].clone()
                try:
                    buffer.append(current)
                finally:
                    if buffer._buffer is not None:
                        buffer.buffer[alive] = 0.0 if saved is None else saved
                    buffer._num_pushes[alive] = pushes
                    buffer._need_reset = bool((buffer._num_pushes == 0).any())
        current = frame.clone() if self._current_frame is None else self._current_frame.clone()
        current[ids] = frame[ids]
        self._current_frame = current
        self._initialized[ids] = True
        self._needs_read_sample = not bool(self._initialized.all())
        return alive

    def _fork_rng(self):
        device = torch.device(self.device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        return torch.random.fork_rng(devices=devices)

    def _sample_frame(self):
        return self._frame_manager.compute_group("policy", update_history=False)

    def _read_frame(self):
        if self._needs_read_sample:
            # A read after a partial reset must not expose the previous episode
            # or consume a future normal observation's noise sample.
            with self._fork_rng():
                sampled = self._sample_frame()
            if self._current_frame is None:
                return sampled
            return torch.where(self._initialized.unsqueeze(1), self._current_frame, sampled)
        return self._current_frame

    def _history_snapshot(self, frame, env_ids, *, advance):
        initialized = self._initialized[env_ids]
        blocks = []
        for name, current in zip(self.TERM_NAMES, frame.split(self.TERM_WIDTHS, dim=-1)):
            buffer = self._group_obs_term_history_buffer["policy"][name]
            repeated = current.unsqueeze(1).expand(-1, self.HISTORY_LENGTH, -1)
            if buffer._buffer is None:
                history = repeated
            else:
                history = buffer.buffer[env_ids]
                if advance:
                    history = torch.cat((history[:, 1:], current.unsqueeze(1)), dim=1)
                history = torch.where(initialized[:, None, None], history, repeated)
            blocks.append(history.flatten(1))
        return torch.cat(blocks, dim=-1)

    def compute(self, update_history=False):
        alive = None
        if update_history:
            frame = self._sample_frame()
            critic = super().compute_group("critic", update_history=False)
            if self._reset_commit_ids is None:
                for name, current in zip(self.TERM_NAMES, frame.split(self.TERM_WIDTHS, dim=-1)):
                    # Preserve both groups' official buffers and public metadata.
                    self._group_obs_term_history_buffer["policy"][name].append(current)
                    self._group_obs_term_history_buffer["single_obs"][name].append(current)
                self._current_frame = frame
                self._initialized.fill_(True)
                self._needs_read_sample = False
            else:
                alive = self._append_reset_rows(frame, self._reset_commit_ids)
                frame = self._current_frame
        else:
            frame = self._read_frame()
            critic = super().compute_group("critic", update_history=False)
        result = {
            "policy": self._history_snapshot(frame, slice(None), advance=False),
            "critic": critic,
            "single_obs": frame.clone(),
        }
        if alive is not None and self._reset_previous_observations is not None:
            # Policy/single_obs already come from unchanged survivor buffers.
            # Keep the published critic cache paired with that same sample.
            result["critic"][alive] = self._reset_previous_observations["critic"][alive]
        self._obs_buffer = result
        return result

    def compute_group(self, group_name, update_history=False):
        if group_name in ("policy", "single_obs"):
            if update_history:
                raise ValueError("Advance D2W shared history with compute(update_history=True), not per group.")
            frame = self._read_frame()
            if group_name == "single_obs":
                return frame.clone()
            return self._history_snapshot(frame, slice(None), advance=False)
        return super().compute_group(group_name, update_history=update_history)

    def peek_terminal(self, env_ids):
        """Return selected post-physics rows including the current history frame.

        No history, current-frame cache, or random-number-generator state is
        advanced. Stateless official term functions still read the live scene.
        """
        with self._fork_rng():
            frame = self._sample_frame()[env_ids]
            critic = super().compute_group("critic", update_history=False)[env_ids]
        return {
            "policy": self._history_snapshot(frame, env_ids, advance=True),
            "critic": critic.clone(),
            "single_obs": frame.clone(),
        }


def _same_config(left, right):
    """Compare resolved stateless term settings, including tensorized scales."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_config(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_config(a, b) for a, b in zip(left, right))
    if hasattr(left, "__dict__") and not callable(left):
        return _same_config(vars(left), vars(right))
    return left == right
