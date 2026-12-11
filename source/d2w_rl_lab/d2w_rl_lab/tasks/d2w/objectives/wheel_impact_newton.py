"""Normal-contact force per wheel pair, sampled from the solved mjWarp constraints."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import ContactType, vec5

from .wheel_impact import WHEEL_NAMES


@wp.kernel
def _collect(count: wp.array[int], geom: wp.array[wp.vec2i], world: wp.array[int],
             kind: wp.array[int], distance: wp.array[float], margin: wp.array[float],
             frame: wp.array[wp.mat33], friction: wp.array[vec5], dim: wp.array[int],
             address: wp.array2d[int], efc: wp.array2d[float], njmax: int, cone: int,
             wheel: wp.array2d[int], phase: wp.array[int], previous: int, pair_sum: wp.array2d[float]):
    i = wp.tid()
    if i >= count[0] or (previous != 0 and phase[0] == 0):
        return
    if not (kind[i] & int(ContactType.CONSTRAINT)) or distance[i] >= margin[i]:
        return
    w = world[i]
    g = geom[i]
    if w < 0 or w >= wheel.shape[0] or g[0] < 0 or g[1] < 0 or g[0] >= wheel.shape[1] or g[1] >= wheel.shape[1]:
        return
    a = wheel[w, g[0]]
    b = wheel[w, g[1]]
    if a < 0 or b < 0 or a == b or address[i, 0] < 0 or address[i, 0] >= njmax:
        return
    # Newton's native MuJoCo solver uses this same constraint solution. In contact
    # coordinates element zero is the compressive normal force in N for either cone.
    f = contact_force_fn(cone, frame, friction, dim, address, efc, njmax, count, w, i, False)
    lo = wp.min(a, b)
    hi = wp.max(a, b)
    pair = lo * (7 - lo) // 2 + hi - lo - 1
    wp.atomic_add(pair_sum, w, pair, wp.abs(f[0]))


@wp.kernel
def _peak(sample: wp.array2d[float], peak: wp.array2d[float]):
    i, j = wp.tid()
    f = sample[i, j]
    if not wp.isfinite(f):
        peak[i, j] = f
    elif wp.isfinite(peak[i, j]):
        peak[i, j] = wp.max(peak[i, j], f)
    sample[i, j] = 0.0


@wp.kernel
def _advance(phase: wp.array[int]):
    phase[0] += 1


class NewtonWheelImpact:
    def __init__(self, env):
        self.manager = env.sim.physics_manager
        # NewtonManager has no public solver accessor. Validate the concrete solver's
        # native per-world mapping instead of guessing the wheel rows in the contact array.
        solver = self.manager._solver
        model = self.manager.get_model()
        data = solver.mjw_data
        self.device = model.device
        self.nenv = env.num_envs
        self.decimation = env.cfg.decimation
        if self.manager.get_solver_dt() != env.physics_dt:
            raise ValueError("Wheel impact requires one Newton solver step per configured physics tick")
        shape_ids = solver.mjc_geom_to_newton_shape.numpy()
        if shape_ids.shape[0] != env.num_envs:
            raise ValueError("Wheel impact needs one native MuJoCo world per environment")
        body_legs = np.full(len(model.body_label), -1, dtype=np.int32)
        for i, label in enumerate(model.body_label):
            for j, name in enumerate(WHEEL_NAMES):
                if label.endswith('/Robot/' + name):
                    body_legs[i] = j
        shape_body = model.shape_body.numpy()
        shape_world = model.shape_world.numpy()
        body = shape_body[shape_ids.clip(min=0)]
        mapped = (shape_ids >= 0) & (body >= 0)
        legs = np.where(mapped, body_legs[body.clip(min=0)], -1)
        if not all((legs == leg).any(1).all() for leg in range(4)):
            raise ValueError("A MuJoCo world lacks a mapped collision geometry for a D2W wheel")
        if np.any((legs >= 0) & (shape_world[shape_ids.clip(min=0)] != np.arange(env.num_envs)[:,None])):
            raise ValueError("Wheel geometry and solver world disagree")
        wheel = wp.array(legs.astype(np.int32), dtype=wp.int32, device=self.device)
        self._phase = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._sample = wp.zeros((env.num_envs, 6), dtype=wp.float32, device=self.device)
        self._peak = wp.zeros_like(self._sample)
        self.pair_peak = wp.to_torch(self._peak)
        c = data.contact
        self._args = [data.nacon, c.geom, c.worldid, c.type, c.dist, c.includemargin, c.frame, c.friction, c.dim,
                      c.efc_address, data.efc.force, data.njmax, solver.mjw_model.opt.cone, wheel, self._phase]
        self._capacity = data.naconmax
        self.fused = env._physics_handles_decimation and self.decimation > 1
        self._closed = False
        if self.fused:
            self.manager.register_post_actuator_callback(self._prior_substep)
        self.manager.register_post_step_callback(self._completed_step)
        # Warmup may have captured old callbacks before the environment built its managers.
        self.manager._invalidate_graph()

    def _sample_step(self, previous):
        wp.launch(_collect, dim=self._capacity, inputs=[*self._args, previous, self._sample], device=self.device)
        wp.launch(_peak, dim=(self.nenv, 6), inputs=[self._sample, self._peak], device=self.device)

    def _prior_substep(self):
        # Only used within a fused Newton decimation loop: reject stale input before its
        # first solver tick; subsequent visits read the preceding tick's solved contacts.
        self._sample_step(1)
        wp.launch(_advance, dim=1, inputs=[self._phase], device=self.device)

    def _completed_step(self):
        self._sample_step(0)

    def begin(self):
        self.pair_peak.zero_()
        wp.to_torch(self._phase).zero_()

    def reset(self, ids):
        self.pair_peak[ids] = 0.

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.manager.unregister_post_step_callback(self._completed_step)
        if self.fused:
            # This Newton version only supplies an unregister method for the post-step hook.
            self.manager._post_actuator_callbacks.remove(self._prior_substep)
        self.manager._invalidate_graph()
