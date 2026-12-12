"""Stateless per-joint velocity noise; canonical observation values stay unchanged."""
import torch


def joint_velocity_uniform_noise(data, cfg):
    """Uniform encoder noise with serializable bounds in canonical joint order."""
    if cfg.operation != "add":
        raise ValueError("D2W joint velocity noise must be additive.")
    lower = torch.as_tensor(cfg.n_min, device=data.device, dtype=data.dtype)
    upper = torch.as_tensor(cfg.n_max, device=data.device, dtype=data.dtype)
    if data.shape[-1] != 16 or lower.shape != (16,) or upper.shape != (16,):
        raise ValueError("D2W velocity noise requires 16 canonical joint bounds.")
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all() or (lower > upper).any():
        raise ValueError("Invalid D2W joint velocity noise bounds.")
    return data + (torch.rand_like(data) * (upper - lower) + lower)
