"""Local reset adapter for pinned LIBERO f78abd6; external checkout stays intact."""
import random

import numpy as np


def reset_environment(env, seed):
    from robosuite.utils.errors import RandomizationError

    if not env.env.hard_reset or env.env.deterministic_reset:
        raise ValueError('the frozen protocol requires a native hard reset')
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    for _ in range(100):
        # BDDLBaseDomain._load_model appends new property samplers on every
        # hard reset without clearing the old ones. Rebuild just this list,
        # as LIBERO already does for its other placement samplers. Otherwise
        # RNG consumption and model-level fixture positions depend on history.
        env.env.object_property_initializers = []
        try:
            return env.env.reset()
        except RandomizationError:
            continue
    raise RuntimeError('native scene placement failed after 100 reset attempts')


def model_geometry(env):
    return {name: np.array(getattr(env.sim.model, name), copy=True) for name in
            ('body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_size',
             'cam_pos', 'cam_quat', 'cam_fovy', 'geom_rgba', 'geom_matid',
             'site_pos', 'site_rgba', 'mat_rgba', 'light_pos', 'light_dir',
             'light_diffuse', 'light_specular')}
