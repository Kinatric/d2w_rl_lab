"""One material draw per environment, shared by the four D2W wheels.

Keep the existing friction/restitution ranges and a 64-bucket wheel palette. Sharing
the draw fixes the accidental scarcity of episodes where all four wheels have
low friction. This is a sampling correction, not an identified tire model.

Uses the public Lab 3.0 native-access APIs used by its material events:
Newton root_view bindings + SHAPE_PROPERTIES notification, and PhysX tensor
get/set_material_properties. Backend shape order is resolved from body names.
Only material-buffer readback is checked; solved contact friction is not measured.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase


WHEEL_BODIES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')


def sample_wheel_material_buckets(friction_range, restitution_range, num_buckets, *, generator=None,
                                  friction_power=None):
    """Sample a small CPU palette with one shared static/dynamic coefficient.

    friction_power=None keeps the original uniform random palette. A power
    p >= 1 (v38) draws mu by jittered stratified quantiles u in [0, 1),
    mu = lo + (hi - lo) * u**p, which keeps the same range but oversamples
    low friction: with (0.2, 1.2) and p = 1.6, P(mu <= 0.3) is about 0.24
    instead of 0.10. Stratification removes the palette-draw luck of a
    64-bucket random sample. Restitution keeps its uniform random draw.
    """
    if isinstance(num_buckets, bool) or int(num_buckets) != num_buckets or num_buckets < 1:
        raise ValueError('Wheel material bucket count must be a positive integer.')
    for name, bounds in (('friction', friction_range), ('restitution', restitution_range)):
        if len(bounds) != 2 or not all(math.isfinite(float(x)) for x in bounds) or not 0. <= bounds[0] <= bounds[1]:
            raise ValueError(f'Invalid wheel {name} range: {bounds!r}')
    if restitution_range[1] > 1.:
        raise ValueError('Wheel restitution must lie in [0, 1].')
    if friction_power is not None and (isinstance(friction_power, bool) or not math.isfinite(float(friction_power))
                                       or float(friction_power) < 1.):
        raise ValueError('Wheel friction power must be None or a finite value >= 1.')
    unit = torch.rand((int(num_buckets), 2), generator=generator, device='cpu', dtype=torch.float32)
    if friction_power is None:
        quantile = unit[:, 0]
    else:
        order = torch.randperm(int(num_buckets), generator=generator, device='cpu').to(torch.float32)
        quantile = ((order + unit[:, 0]) / float(num_buckets)).clamp(0., 1.) ** float(friction_power)
    mu = float(friction_range[0]) + quantile * float(friction_range[1] - friction_range[0])
    restitution = float(restitution_range[0]) + unit[:, 1] * float(restitution_range[1] - restitution_range[0])
    return torch.stack((mu, mu, restitution), dim=-1)


def sample_shared_wheel_materials(buckets, count, *, generator=None):
    """Select one whole material bucket for each environment, not each wheel."""
    if buckets.ndim != 2 or buckets.shape[1] != 3 or buckets.shape[0] < 1:
        raise ValueError('Wheel material palette must have shape [bucket_count, 3].')
    if count < 0:
        raise ValueError('Environment sample count cannot be negative.')
    bucket_ids = torch.randint(buckets.shape[0], (count,), device='cpu', generator=generator)
    return bucket_ids, buckets[bucket_ids]


class SharedWheelFriction(ManagerTermBase):
    """Apply the single shared-wheel material sampler at startup.

    Run after the generic robot-material event so non-wheel material settings
    remain unchanged. Each wheel's sliding coefficient is set to the same mu;
    restitution also shares the selected bucket, preserving the existing range
    without multiplying the number of PhysX material combinations.

    Ground friction must not exceed the requested wheel range's lower bound.
    PhysX must request max combining. Newton MJWarp uses max for equal-priority
    geoms; the validated runtime's priority/solver contact output still requires
    real-backend inspection. Neither this event nor its readback measures it.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._material_env = env
        params = cfg.params
        self.backend = params['backend']
        if self.backend not in ('newton_mjwarp', 'isaacsim_physx'):
            raise ValueError(f'Unsupported D2W wheel-friction backend: {self.backend!r}')
        self.friction_range = tuple(params['friction_range'])
        self.restitution_range = tuple(params['restitution_range'])
        self.num_buckets = int(params['num_buckets'])
        power = params.get('friction_power')
        self.friction_power = None if power is None else float(power)
        self.material_buckets = sample_wheel_material_buckets(
            self.friction_range, self.restitution_range, params['num_buckets'],
            friction_power=self.friction_power,
        )
        self.asset = env.scene[params['asset_cfg'].name]
        self.manager = env.sim.physics_manager
        self.view = self.asset.root_view
        public_ids, names = self.asset.find_bodies(list(WHEEL_BODIES), preserve_order=True)
        if tuple(names) != WHEEL_BODIES:
            raise RuntimeError(f'Wheel friction requires the four canonical wheel bodies, got {names!r}')
        self.public_body_ids = tuple(int(x) for x in public_ids)
        self.backend_body_ids = tuple(int(x) for x in self.asset.map_body_ids_to_backend(public_ids))
        self._validate_ground_request(env)

        if self.backend == 'newton_mjwarp':
            self.model = self.manager.get_model()
            self._mu_binding = self.view.get_attribute('shape_material_mu', self.model)[:, 0]
            self._restitution_binding = self.view.get_attribute('shape_material_restitution', self.model)[:, 0]
            self.wheel_shape_ids = tuple(tuple(int(i) for i in self.view.body_shapes[b]) for b in self.backend_body_ids)
            self.total_shapes = wp.to_torch(self._mu_binding).shape[1]
        else:
            sim_view = self.manager.get_physics_sim_view()
            if sim_view is None:
                raise RuntimeError('PhysX simulation view is not ready for wheel material startup.')
            paths = self.view.link_paths[0]
            counts = [int(sim_view.create_rigid_body_view(path).max_shapes) for path in paths]
            self.total_shapes = int(self.view.max_shapes)
            if sum(counts) != self.total_shapes:
                raise RuntimeError('PhysX per-body shape counts do not match the articulation material layout.')
            starts, total = [], 0
            for count in counts:
                starts.append(total)
                total += count
            self.wheel_shape_ids = tuple(tuple(range(starts[b], starts[b] + counts[b])) for b in self.backend_body_ids)

        flattened = [i for shapes in self.wheel_shape_ids for i in shapes]
        if any(not shapes for shapes in self.wheel_shape_ids) or len(set(flattened)) != len(flattened):
            raise RuntimeError('Each D2W wheel must own a nonempty, disjoint shape selection.')
        if any(i < 0 or i >= self.total_shapes for i in flattened):
            raise RuntimeError('Wheel shape selection exceeds the native material array.')
        self.shape_ids = torch.tensor(flattened, dtype=torch.long, device='cpu')
        self.bucket_ids = torch.full((self.num_envs,), -1, dtype=torch.long, device='cpu')
        self.requested_material = torch.full((self.num_envs, 3), torch.nan, device='cpu')
        self.material_readback = torch.full((self.num_envs, len(flattened), 3), torch.nan, device='cpu')
        # Named diagnostic handle; readers need not access EventManager internals.
        env.d2w_wheel_friction = self

    def _validate_ground_request(self, env):
        material = env.cfg.scene.terrain.physics_material
        self.ground_material_request = self._material_request(material)
        self.simulation_material_request = self._material_request(env.cfg.sim.physics_material)
        for key in ('static_friction', 'dynamic_friction'):
            value = self.ground_material_request[key]
            if not math.isfinite(value) or not 0. <= value <= self.friction_range[0]:
                raise ValueError('Ground friction must not exceed the shared wheel-friction lower bound.')
        if not math.isfinite(self.ground_material_request['restitution']) or not 0. <= self.ground_material_request['restitution'] <= 1.:
            raise ValueError('Ground restitution must be finite and within [0, 1].')
        if self.backend == 'isaacsim_physx' and material.friction_combine_mode != 'max':
            raise ValueError('Shared wheel friction requires PhysX ground friction_combine_mode="max".')
        if self.simulation_material_request != self.ground_material_request:
            raise ValueError('Simulation-default and terrain material requests must match for D2W training.')

    @staticmethod
    def _material_request(material):
        return {
            'static_friction': float(material.static_friction),
            'dynamic_friction': float(material.dynamic_friction),
            'friction_combine_mode': material.friction_combine_mode,
            'restitution': float(material.restitution),
            'restitution_combine_mode': material.restitution_combine_mode,
        }

    def __call__(self, env, env_ids, asset_cfg, backend, friction_range, restitution_range, num_buckets,
                 friction_power=None):
        if (backend != self.backend or tuple(friction_range) != self.friction_range
                or tuple(restitution_range) != self.restitution_range or num_buckets != self.num_buckets
                or (None if friction_power is None else float(friction_power)) != self.friction_power):
            raise ValueError('Wheel friction configuration changed after event construction.')
        if env_ids is None:
            ids = torch.arange(self.num_envs, device='cpu', dtype=torch.long)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device='cpu', dtype=torch.long)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, device='cpu', dtype=torch.long).flatten()
        if ids.numel() == 0:
            return
        if ids.min() < 0 or ids.max() >= self.num_envs or ids.unique().numel() != ids.numel():
            raise ValueError('Wheel friction environment IDs must be unique and within the environment batch.')
        selected_ids, material = sample_shared_wheel_materials(self.material_buckets, ids.numel())
        self._apply_materials(env, ids, selected_ids, material)

    def _apply_materials(self, env, ids, selected_ids, material, *, palette=None):
        """Publish diagnostics only after the native assignment passes readback."""
        if self.backend == 'newton_mjwarp':
            actual = self._write_newton(ids, material)
        else:
            actual = self._write_physx(ids, material)
        expected = material[:, None, :].expand(-1, len(self.shape_ids), -1)
        if not torch.allclose(actual, expected, rtol=0., atol=2.e-6):
            raise RuntimeError('Native wheel-material readback differs from the requested shared material.')
        if palette is not None:
            self.material_buckets = palette
        self.bucket_ids[ids] = selected_ids
        self.requested_material[ids] = material
        self.material_readback[ids] = actual
        if torch.all(self.bucket_ids >= 0):
            # Curriculum diagnostics can group environments without adding actor
            # observations or consulting CPU material buffers on each step.
            env.d2w_wheel_mu = self.requested_material[:, 0].to(env.device)

    def _checkpoint_contract(self):
        contract = {
            'schema': 1,
            'backend': self.backend,
            'num_envs': self.num_envs,
            'num_buckets': self.num_buckets,
            'friction_range': list(self.friction_range),
            'restitution_range': list(self.restitution_range),
            'ground_material_request': dict(self.ground_material_request),
            'simulation_material_request': dict(self.simulation_material_request),
            'wheel_bodies': list(WHEEL_BODIES),
            'public_body_ids': list(self.public_body_ids),
            'backend_body_ids': list(self.backend_body_ids),
            'wheel_shape_ids': [list(ids) for ids in self.wheel_shape_ids],
            'total_shapes': self.total_shapes,
        }
        # v38: present only for the low-friction-weighted palette, so legacy
        # uniform-palette checkpoints keep their exact contract.
        if self.friction_power is not None:
            contract['friction_power'] = self.friction_power
        return contract

    def state_dict(self):
        """Save the fixed wheel assignments, not a seed assumed to replay them."""
        state = self._checkpoint_contract()
        state['material_buckets'] = self.material_buckets.detach().cpu().clone()
        state['bucket_ids'] = self.bucket_ids.detach().cpu().clone()
        # A checkpoint cannot silently turn unassigned environments into a new
        # random draw during continuation.
        self.validate_state_dict(state)
        return state

    def validate_state_dict(self, state):
        """Check the entire restore request without changing native material data."""
        if not isinstance(state, dict):
            raise ValueError('Checkpoint wheel-friction state must be a dictionary.')
        for key, expected in self._checkpoint_contract().items():
            actual = state.get(key)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f'Checkpoint wheel-friction contract differs at {key}.')
        current_ground = self._material_request(self._material_env.cfg.scene.terrain.physics_material)
        current_simulation = self._material_request(self._material_env.cfg.sim.physics_material)
        if current_ground != self.ground_material_request or current_simulation != self.simulation_material_request:
            raise ValueError('Current terrain/simulation material request changed after wheel-friction initialization.')
        palette, bucket_ids = state.get('material_buckets'), state.get('bucket_ids')
        if (not isinstance(palette, torch.Tensor) or palette.dtype != torch.float32
                or palette.shape != (self.num_buckets, 3) or not torch.isfinite(palette).all()):
            raise ValueError('Checkpoint wheel material palette must be finite float32 [num_buckets, 3].')
        if (not torch.equal(palette[:, 0], palette[:, 1])
                or not ((palette[:, :2] >= self.friction_range[0]) &
                        (palette[:, :2] <= self.friction_range[1])).all()
                or not ((palette[:, 2] >= self.restitution_range[0]) &
                        (palette[:, 2] <= self.restitution_range[1])).all()):
            raise ValueError('Checkpoint wheel material values violate the shared friction/restitution contract.')
        if (not isinstance(bucket_ids, torch.Tensor) or bucket_ids.dtype != torch.long
                or bucket_ids.shape != (self.num_envs,)
                or not ((bucket_ids >= 0) & (bucket_ids < self.num_buckets)).all()):
            raise ValueError('Checkpoint wheel bucket IDs must assign every current environment to a valid bucket.')

    def load_state_dict(self, state):
        """Restore exactly the saved palette/assignments and verify native readback.

        Validation errors occur before writes. A native setter/readback failure
        stops continuation; it is not evidence of contact-friction equivalence.
        """
        self.validate_state_dict(state)
        palette = state['material_buckets'].detach().cpu().clone()
        bucket_ids = state['bucket_ids'].detach().cpu().clone()
        ids = torch.arange(self.num_envs, dtype=torch.long, device='cpu')
        self._apply_materials(self._material_env, ids, bucket_ids, palette[bucket_ids], palette=palette)

    def summary(self):
        """Return compact JSON data for requested materials and assignment readback.

        The readback was captured after this event's last successful write for
        each environment. It is not a live probe of subsequent changes, solved
        contact friction, normal loads, or a measurement of tire behavior.
        """
        assigned = self.bucket_ids >= 0
        assigned_count = int(assigned.sum())
        counts = torch.bincount(self.bucket_ids[assigned], minlength=self.num_buckets)
        low_count = int((self.requested_material[assigned, 0] <= .3).sum())
        if assigned_count:
            expected = self.requested_material[assigned, None, :]
            readback_error = float((self.material_readback[assigned] - expected).abs().max())
            assigned_mu_range = [float(self.requested_material[assigned, 0].min()),
                                 float(self.requested_material[assigned, 0].max())]
        else:
            readback_error = None
            assigned_mu_range = None
        return {
            'schema': 'd2w_shared_wheel_materials_v1',
            'measurement': 'requested_materials_and_cached_post_assignment_shape_readback',
            'contact_friction_measured': False,
            'backend': self.backend,
            'friction_range': list(self.friction_range),
            'restitution_range': list(self.restitution_range),
            'ground_material_request': dict(self.ground_material_request),
            'simulation_material_request': dict(self.simulation_material_request),
            'num_buckets': self.num_buckets,
            'friction_power': self.friction_power,
            'material_columns': ['static_friction', 'dynamic_friction', 'restitution'],
            'material_buckets': self.material_buckets.tolist(),
            'environment_bucket_counts': counts.tolist(),
            'num_environments': self.num_envs,
            'assigned_environments': assigned_count,
            'unassigned_environments': self.num_envs - assigned_count,
            'assigned_mu_range': assigned_mu_range,
            'low_mu_threshold': .3,
            'low_mu_environments': low_count,
            'low_mu_fraction_of_assigned': low_count / assigned_count if assigned_count else None,
            'assignment_readback_max_abs_error': readback_error,
            'wheel_mapping': [
                {'body_name': name, 'public_body_id': public_id,
                 'backend_body_id': backend_id, 'shape_ids': list(shape_ids)}
                for name, public_id, backend_id, shape_ids in zip(
                    WHEEL_BODIES, self.public_body_ids, self.backend_body_ids, self.wheel_shape_ids)
            ],
        }

    def _write_newton(self, ids, material):
        from newton import ModelFlags
        mu = wp.to_torch(self._mu_binding)
        restitution = wp.to_torch(self._restitution_binding)
        expected_shape = (self.num_envs, self.total_shapes)
        if mu.shape != expected_shape or restitution.shape != expected_shape:
            raise RuntimeError('Unexpected Newton wheel-material buffer shape.')
        rows, shapes = ids.to(mu.device)[:, None], self.shape_ids.to(mu.device)[None, :]
        values = material.to(mu.device)
        mu[rows, shapes] = values[:, 0, None]
        restitution[rows, shapes] = values[:, 2, None]
        self.manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        # This is a material-buffer readback, not solver contact friction.
        actual_mu = mu[rows, shapes].detach().cpu()
        actual_restitution = restitution[rows, shapes].detach().cpu()
        return torch.stack((actual_mu, actual_mu, actual_restitution), dim=-1)

    def _write_physx(self, ids, material):
        native = wp.to_torch(self.view.get_material_properties()).clone()
        if native.shape != (self.num_envs, self.total_shapes, 3):
            raise RuntimeError(f'Unexpected PhysX material shape: {tuple(native.shape)}')
        rows, shapes = ids.to(native.device)[:, None], self.shape_ids.to(native.device)[None, :]
        if torch.any(native[rows, shapes, 2] < 0.):
            raise RuntimeError('Compliant wheel materials require a separate calibrated contract; refusing to overwrite stiffness.')
        native[rows, shapes] = material.to(native.device)[:, None, :]
        self.view.set_material_properties(
            wp.from_torch(native.contiguous(), dtype=wp.float32),
            wp.from_torch(ids.to(dtype=torch.int32).contiguous(), dtype=wp.int32),
        )
        readback = wp.to_torch(self.view.get_material_properties())
        return readback[rows, shapes].detach().cpu().clone()


__all__ = ['SharedWheelFriction', 'sample_wheel_material_buckets', 'sample_shared_wheel_materials']
