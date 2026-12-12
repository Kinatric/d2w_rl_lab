"""From-zero schedule for the reward pressure added after the v40 from-zero run (v44z).

v40 is the last objective trained from random initialization: 36060 updates,
10240 envs, seed 42. Its log shows the basics in place early: terrain level 5.2
at update 2000 and 5.9 at 4000 (6.0 plateau), stairs-up 6.4 and low-friction
stairs-up 5.0 at 4000, while the command range opened to 1.5 m/s at 4000 and
2.6 m/s at 10000 and the entropy coefficient fell from 0.01 to 0.005 between
updates 8000 and 10000.

v41-v44 then added reward pressure that was tuned and checked only as
fine-tuning of that run (v40 model_36000 -> v43 model_54000):

  v41  parked_support (new), leg_clearance (new), stair/rough height band
       lower bound 0.34 -> 0.38 m and scale 0.10 -> 0.07 m
  v42  rolling_support (new), arc_yaw_precision (new)
  v43  rolling_turn_balance (new), tire_proximity weight -1.0 -> -1.5
  v44  parked_wheel_target (new), body_contact_force (new), and no posture
       slack for rolling arcs (flat_rolling_stance, hip_alignment, turn_posture)
  v45  turn_bank (new) and the bank roll reference of upright and the camber
       allowance of turn_posture (lean into rolling arcs)
  v46  lateral_clearance (new), stair_surge (new), the concave shaping of
       stair_progress and the slope share of the hip_alignment stair weight

On a run that starts from zero these ramp linearly from their v40 value at
RAMP_START_UPDATES to their full value at RAMP_FULL_UPDATES, counted from the
objective origin, so the first 4000 updates train the v40 reward pressure on
the current command and terrain distribution. Gates that only limit an
incentive (the v42 stepping gate), the command changes (reverse stairs to
-2 m/s, small stair yaw, the 2.5 m/s^2 lateral limit, v43 arcs) and the v42
tread variation are not ramped.

A continuation keeps its saved origin. The v40 -> v44 lineage has origin 0 and
is past update 54000, so every ramp is 1 and its objective is unchanged. The
runner binds the schedule before the first rollout; an environment that was
never bound (tests, play) uses the full objective.
"""
import math

RAMP_START_UPDATES = 4000
RAMP_FULL_UPDATES = 10000

# v40 values of the settings v41-v44 changed: the from-zero starting point.
V40_TIRE_PROXIMITY_SHARE = 1. / 1.5      # weight -1.0 at v40, -1.5 since v43
V40_ROUGH_HEIGHT_FLOOR_M = .34           # rough band (0.34, 0.46) at v40, (0.38, 0.46) since v41
V40_ROUGH_HEIGHT_SCALE_M = .10           # 0.10 m at v40, 0.07 m since v41


def ramp_at(updates_since_origin, start=RAMP_START_UPDATES, full=RAMP_FULL_UPDATES):
    """Ramp in [0, 1] after `updates_since_origin` PPO updates of this objective."""
    if not (0 <= start < full):
        raise ValueError('From-zero ramp needs 0 <= start < full')
    x = float(updates_since_origin)
    if not math.isfinite(x):
        raise ValueError('From-zero ramp needs a finite update count')
    return min(max((x - start) / (full - start), 0.), 1.)


def blend(v40_value, full_value, ramp):
    """Linear blend from the v40 value (ramp 0) to the full value (ramp 1)."""
    return float(v40_value) + (float(full_value) - float(v40_value)) * float(ramp)


class ZeroSchedule:
    """Origin-relative ramp evaluated on env.common_step_counter."""

    def __init__(self, origin_update, steps_per_update, start=RAMP_START_UPDATES, full=RAMP_FULL_UPDATES):
        origin_update, steps_per_update = int(origin_update), int(steps_per_update)
        if origin_update < 0 or steps_per_update < 1 or not (0 <= start < full):
            raise ValueError('From-zero schedule needs origin >= 0, a positive rollout length and 0 <= start < full')
        self.origin_update = origin_update
        self.steps_per_update = steps_per_update
        self.start = int(start)
        self.full = int(full)

    def updates(self, step):
        return int(step) / self.steps_per_update - self.origin_update

    def ramp(self, step):
        return ramp_at(self.updates(step), self.start, self.full)


def bind_zero_schedule(env, origin_update, steps_per_update):
    """Called by the runner before the first rollout of every training process."""
    env.d2w_zero_schedule = ZeroSchedule(origin_update, steps_per_update)
    return env.d2w_zero_schedule


def post_v40_ramp(env):
    """Ramp for the v41-v46 reward pressure at this env step (1 when never bound)."""
    schedule = getattr(env, 'd2w_zero_schedule', None)
    if schedule is None:
        return 1.
    return schedule.ramp(int(env.common_step_counter))


__all__ = ['RAMP_START_UPDATES', 'RAMP_FULL_UPDATES', 'V40_TIRE_PROXIMITY_SHARE', 'V40_ROUGH_HEIGHT_FLOOR_M',
           'V40_ROUGH_HEIGHT_SCALE_M', 'ZeroSchedule', 'bind_zero_schedule', 'blend', 'post_v40_ramp', 'ramp_at']
