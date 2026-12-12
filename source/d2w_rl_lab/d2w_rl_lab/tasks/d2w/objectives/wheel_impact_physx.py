"""Detailed point forces from one wheel body against its ordered PhysX counterpart filters."""
from typing import Any

import warp as wp
from isaaclab_physx.sensors.contact_sensor.contact_sensor import ContactSensor


@wp.kernel
def _record(forces: wp.array[float], starts: wp.array2d[Any], counts: wp.array2d[Any],
            capacity: int, peak: wp.array2d[float]):
    row, col = wp.tid()
    # Some tensor backends expose uint32. Widen before checking a nonempty
    # block so a malformed address cannot wrap into a valid force index.
    first = wp.int64(starts[row, col])
    count = wp.int64(counts[row, col])
    if count < wp.int64(0) or (count > wp.int64(0) and (first < wp.int64(0) or first + count > wp.int64(capacity))):
        peak[row,col] = wp.nan
        return
    total = float(0.)
    for k in range(int(count)):
        total += wp.abs(forces[int(first)+k])
    if not wp.isfinite(total):
        peak[row,col] = total
    elif wp.isfinite(peak[row,col]):
        peak[row,col] = wp.max(peak[row,col], total)


class WheelPairContactSensor(ContactSensor):
    def configure_pairs(self, source, counterparts, nenv, dt):
        if self.body_names != [source] or self.num_sensors != 1:
            raise ValueError(f"Expected one PhysX contact source per world: {source}")
        filters=self.cfg.filter_prim_paths_expr
        if [x.rsplit('/',1)[-1] for x in filters] != list(counterparts):
            raise ValueError("Unexpected PhysX wheel pair filters or ordering")
        if self.contact_view.filter_count != len(counterparts) or self.body_physx_view.count != nenv:
            raise ValueError("PhysX wheel-pair view has unexpected layout")
        self._pair_dt = dt
        self._pair_max = wp.zeros((nenv,len(counterparts)),dtype=wp.float32,device=self.device)
        self.pair_peak = wp.to_torch(self._pair_max)

    def update(self, dt, force_recompute=False):
        super().update(dt,force_recompute=force_recompute)
        if not hasattr(self,'_pair_max'):
            return
        if abs(dt-self._pair_dt)>1.e-9:
            raise ValueError("PhysX wheel impact must sample each physics tick")
        view=self.contact_view
        read=getattr(view,'get_normal_contact_data',None) or view.get_contact_data
        forces,_,_,_,counts,starts=read(dt=self._pair_dt)
        # PhysX table values are individual normal forces (N with dt supplied);
        # separate scalar magnitudes cannot cancel across opposing contact points.
        values=forces.flatten()
        if counts.shape != self._pair_max.shape or starts.shape != self._pair_max.shape:
            raise ValueError("PhysX detailed-contact table no longer matches the wheel pairs")
        if starts.dtype not in (wp.int32, wp.uint32) or counts.dtype not in (wp.int32, wp.uint32):
            raise ValueError(f"Unsupported PhysX contact index types: {starts.dtype}, {counts.dtype}")
        wp.launch(_record,dim=self._pair_max.shape,
                  inputs=[values,starts,counts,values.size,self._pair_max],device=self.device)
