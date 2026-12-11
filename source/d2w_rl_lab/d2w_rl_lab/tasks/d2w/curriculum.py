"""Coverage + horizontal tracking curriculum, active from iteration zero."""
import torch
from d2w_rl_lab.utils.terrains import get_assigned_terrain_masks


def _group_metrics(result, prefix, population, env_ids, levels, completed, active,
                   ratio, valid_tracking, failed, up, down, num_levels):
    """Emit scalar means + explicit counts; an empty group is not a zero rate."""
    result[f'{prefix}/population_size'] = population.sum()
    if population.any():
        population_levels = levels[population]
        result[f'{prefix}/mean_level'] = population_levels.mean()
        for level in range(num_levels):
            result[f'{prefix}/level_fraction/{level}'] = (population_levels == level).float().mean()
    sample = population[env_ids] & completed
    qualified = sample & active
    tracking_sample = qualified & valid_tracking
    result[f'{prefix}/completed_count'] = sample.sum()
    result[f'{prefix}/completed_active_count'] = qualified.sum()
    result[f'{prefix}/tracking_valid_count'] = tracking_sample.sum()
    result[f'{prefix}/tracking_nonfinite_count'] = (qualified & (~valid_tracking)).sum()
    result[f'{prefix}/early_failure_count'] = (sample & failed & (~active)).sum()
    result[f'{prefix}/failure_count'] = (sample & failed).sum()
    result[f'{prefix}/promotion_count'] = (sample & up).sum()
    result[f'{prefix}/demotion_count'] = (sample & down).sum()
    if tracking_sample.any():
        result[f'{prefix}/tracking_ratio'] = ratio[tracking_sample].mean()
    if sample.any():
        for metric, values in (('failure_fraction', failed), ('promotion_fraction', up),
                               ('demotion_fraction', down)):
            result[f'{prefix}/{metric}'] = values[sample].float().mean()


def terrain_levels(env, env_ids):
    terrain = env.scene.terrain
    # A checkpoint restoration reset discards the previous rollout. It must
    # not consume its stale episode statistics against newly restored levels.
    if getattr(env, '_d2w_restoring_curriculum', False):
        return {'mean_level': terrain.terrain_levels.float().mean()}
    command = env.command_manager.get_term('base_velocity')
    gen = terrain.cfg.terrain_generator
    if gen is None:
        return {'mean_level': torch.zeros((), device=env.device)}
    wanted = command.requested_distance[env_ids]
    # Integral of speed - full XY velocity error. Unlike a positive projection,
    # this does not give free credit for reverse slip, side slip or parking drift.
    # It is a tracking score in distance units, not a physical net displacement.
    ratio = command.tracking_progress[env_ids] / wanted.clamp_min(.1)
    valid_tracking = (torch.isfinite(ratio) & torch.isfinite(wanted)
                      & torch.isfinite(command.tracking_progress[env_ids]))
    moved = command.max_move_distance[env_ids]
    commanded_coverage = command.max_commanded_distance[env_ids]
    failed = env.termination_manager.terminated[env_ids]
    external_failure = getattr(env, '_rl_external_reset_failure_mask', None)
    if external_failure is not None:
        failed = failed | external_failure[env_ids]
    active = wanted >= 1.
    length = max(0., gen.size[0] - 2. * (getattr(gen, 'sub_terrain_border_width', 0.) or 0.))
    # Require physical coverage and coverage accrued during nonzero XY commands.
    # Either alone can be inflated by parking drift or repeated drift recovery.
    up = (active & (~failed) & valid_tracking
          & torch.isfinite(moved) & torch.isfinite(commanded_coverage) & (ratio >= .65)
          & (moved > .5 * length) & (commanded_coverage > .5 * length))
    down = (~up) & ((active & (ratio < .45)) | (failed & (wanted >= .1)))
    terrain.update_env_origins(env_ids, up, down)
    levels = terrain.terrain_levels.float()
    completed = env.episode_length_buf[env_ids] > 0
    tracking_sample = completed & active & valid_tracking
    result = {'mean_level': levels.mean(), 'completed_active_count': (completed & active).sum(),
              'tracking_valid_count': tracking_sample.sum(),
              'tracking_nonfinite_count': (completed & active & (~valid_tracking)).sum()}
    if tracking_sample.any():
        result['tracking_ratio'] = ratio[tracking_sample].mean()
    masks = get_assigned_terrain_masks(env)
    for name, mask in masks.items():
        if mask.any():
            result[f'{name}/mean_level'] = levels[mask].mean()
    # Read-only diagnostics: material-buffer assignments are not a measured
    # contact coefficient, and promotion is not a stair-completion certificate.
    mu = getattr(env, 'd2w_wheel_mu', None)
    if mu is not None:
        low_mu = mu <= .3
        roles = {}
        for role, indices in getattr(env, 'd2w_environment_groups', {}).items():
            role_mask = torch.zeros_like(low_mu)
            role_mask[indices] = True
            roles[role] = role_mask
        for name in ('stairs_up', 'stairs_down'):
            mask = masks.get(name)
            if mask is None:
                continue
            population = mask & low_mu
            prefix = f'{name}/assigned_mu_le_0_3'
            for suffix, group in [('', population), *[(f'/{role}', population & role_mask)
                                                       for role, role_mask in roles.items()]]:
                _group_metrics(result, prefix + suffix, group, env_ids, levels, completed, active,
                               ratio, valid_tracking, failed, up, down, int(gen.num_rows))
    return result
