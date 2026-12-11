"""D2W hybrid actions, reset and motor diagnostics."""
from __future__ import annotations
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from d2w_rl_lab.assets.d2w_robstride_actuator import RobStrideDiagnosticSnapshot, load_motor_spec
from d2w_rl_lab.assets.d2w_metadata import D2W_CANONICAL_JOINT_ORDER, D2W_HIP_JOINT_ORDER, D2W_WHEEL_INDICES

def reset_joints_by_offset(
    env,
    env_ids: torch.Tensor | slice,
    position_range: tuple[float, float],
    velocity_range: tuple[float, float],
    hip_position_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset selected joints with a small additive perturbation.

    A multiplicative 0.5--1.5 reset is inappropriate for D2W because it
    magnifies the non-zero crouched pose.  Additive noise has a direct angular
    interpretation and is clamped to the articulation's soft limits. The four
    named hip joints use a narrower band around their zero-hip default pose.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    joint_pos = asset.data.default_joint_pos.torch[env_ids][:, joint_ids].clone()
    joint_vel = asset.data.default_joint_vel.torch[env_ids][:, joint_ids].clone()
    names = asset.joint_names[joint_ids] if isinstance(joint_ids, slice) else [asset.joint_names[int(index)] for index in joint_ids]
    hip_columns = [index for index, name in enumerate(names) if name in D2W_HIP_JOINT_ORDER]
    position_noise = torch.empty_like(joint_pos).uniform_(*position_range)
    position_noise[:, hip_columns] = torch.empty_like(position_noise[:, hip_columns]).uniform_(*hip_position_range)
    joint_pos += position_noise
    joint_vel += torch.empty_like(joint_vel).uniform_(*velocity_range)
    limits = asset.data.soft_joint_pos_limits.torch[env_ids][:, joint_ids]
    joint_pos.clamp_(limits[..., 0], limits[..., 1])
    asset.write_joint_position_to_sim_index(position=joint_pos, joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, joint_ids=joint_ids, env_ids=env_ids)
    wheel_ids, _ = asset.find_joints(".*_foot_joint")
    wheel_zero = joint_pos.new_zeros((joint_pos.shape[0], len(wheel_ids)))
    asset.write_joint_position_to_sim_index(position=wheel_zero, joint_ids=wheel_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=wheel_zero, joint_ids=wheel_ids, env_ids=env_ids)


def motor_torque_feasibility_values(
    requested: torch.Tensor,
    applied: torch.Tensor,
    peak_torque_nm: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized excess, clipped-joint ratio, and max excess in N.m."""
    excess_nm = torch.relu(torch.abs(requested) - torch.abs(applied))
    normalized_excess = excess_nm / float(peak_torque_nm)
    clip_ratio = torch.mean((excess_nm > 0.0).to(requested.dtype), dim=-1)
    max_exceed_nm = torch.amax(excess_nm, dim=-1)
    return normalized_excess, clip_ratio, max_exceed_nm


def motor_torque_feasibility(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize RS06 envelope exceedance normalized by its output peak torque."""
    asset = env.scene[asset_cfg.name]
    requested = asset.actuators.computed_effort.torch[:, asset_cfg.joint_ids]
    applied = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    normalized_excess, _, _ = motor_torque_feasibility_values(
        requested,
        applied,
        load_motor_spec().peak_torque_nm,
    )
    return torch.sum(normalized_excess, dim=1)


def motor_torque_clip_ratio(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return the instantaneous fraction of joints clipped by the motor envelope."""
    asset = env.scene[asset_cfg.name]
    requested = asset.actuators.computed_effort.torch[:, asset_cfg.joint_ids]
    applied = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    _, clip_ratio, _ = motor_torque_feasibility_values(requested, applied, load_motor_spec().peak_torque_nm)
    return clip_ratio


def motor_torque_max_exceed_nm(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return instantaneous maximum requested torque above the envelope in N.m."""
    asset = env.scene[asset_cfg.name]
    requested = asset.actuators.computed_effort.torch[:, asset_cfg.joint_ids]
    applied = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    _, _, maximum = motor_torque_feasibility_values(requested, applied, load_motor_spec().peak_torque_nm)
    return maximum


def rs06_episode_diagnostics(
    env,
    env_ids: torch.Tensor | slice | None = None,
    *,
    reset: bool = False,
    actuator_name: str = "RS06",
) -> RobStrideDiagnosticSnapshot:
    """Read cumulative RS06 diagnostics for episode logging/reset hooks."""
    actuator = env.scene["robot"].actuators[actuator_name]
    return actuator.diagnostics(env_ids, reset=reset)


def motor_overload(env, actuator_name: str = "RS06") -> torch.Tensor:
    """Terminate environments latched by the RS06 hard-safety monitor."""

    actuator = env.scene["robot"].actuators[actuator_name]
    overload_tripped = getattr(actuator, "overload_tripped", None)
    if overload_tripped is None:
        raise RuntimeError(
            f"D2W actuator {actuator_name!r} does not expose overload_tripped; "
            "the RS06 hard-safety contract is incomplete."
        )
    if not isinstance(overload_tripped, torch.Tensor):
        raise RuntimeError("RS06 overload_tripped must be a torch.Tensor.")
    if overload_tripped.ndim == 2:
        overload_tripped = torch.any(overload_tripped, dim=-1)
    if overload_tripped.ndim != 1 or overload_tripped.shape[0] != env.num_envs:
        raise RuntimeError(
            "RS06 overload_tripped must provide one value per environment; "
            f"got shape={tuple(overload_tripped.shape)}, num_envs={env.num_envs}."
        )
    return overload_tripped.to(dtype=torch.bool)


# D2 action/observation interface adapted only for the four continuous joints.
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from d2w_rl_lab.assets.d2w_wheel_motor import load_wheel_motor_spec

class D2WHybridAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self._joint_names) != D2W_CANONICAL_JOINT_ORDER:
            raise ValueError("D2W hybrid action joint order differs from the asset contract")
        self._wheel_columns = list(D2W_WHEEL_INDICES)
        self._wheel_speed_limit = load_wheel_motor_spec().target_speed_rad_s

    def process_actions(self, actions):
        super().process_actions(actions)
        self._processed_actions[:, self._wheel_columns] = (self._raw_actions[:, self._wheel_columns] * self._scale[:, self._wheel_columns]).clamp(-self._wheel_speed_limit, self._wheel_speed_limit)

    def apply_actions(self):
        positions = self._processed_actions.clone()
        velocities = torch.zeros_like(positions)
        velocities[:, self._wheel_columns] = positions[:, self._wheel_columns]
        positions[:, self._wheel_columns] = 0.
        self._asset.actuators.target_command.set_position_index(value=positions, joint_ids=self._joint_ids)
        self._asset.actuators.target_command.set_velocity_index(value=velocities, joint_ids=self._joint_ids)

@configclass
class D2WHybridActionCfg(JointPositionActionCfg):
    class_type: type = D2WHybridAction

def joint_pos_rel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    values = (asset.data.joint_pos.torch - asset.data.default_joint_pos.torch).clone()
    ids, _ = asset.find_joints(".*_foot_joint")
    values[:, ids] = 0.
    return values[:, asset_cfg.joint_ids]
