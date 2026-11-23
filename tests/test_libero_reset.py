"""Native EGL regression for the cabinet task that previously broke pairing."""
from pathlib import Path
import sys

import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_libero import observation_input, prepare_paths
from freespeed.libero_reset import model_geometry, reset_environment


@pytest.mark.parametrize('suite,task_id,seed', [('libero_10', 3, 303007), ('libero_goal', 3, 203007)])
def test_cabinet_hard_reset_preserves_images_and_fixture_positions_after_actions(suite, task_id, seed):
    prepare_paths()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    state = torch.load(Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file,
                       weights_only=False)[0]
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    sampler_count = len(env.env.object_property_initializers)
    expected = None
    try:
        for repeat in range(3):
            reset_environment(env, seed)
            obs = env.set_init_state(state)
            for _ in range(10):
                obs, *_ = env.step([0.] * 6 + [-1.])
            inputs = observation_input(obs, task.language)
            actual = {**model_geometry(env), 'sim': env.get_sim_state().copy(),
                      **{k: v for k, v in inputs.items() if k != 'prompt'}}
            assert len(env.env.object_property_initializers) == sampler_count
            if expected is not None:
                for key in actual:
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
            expected = actual
            for _ in range(20 + repeat * 10):
                env.step([0.2, 0.1, 0.1, 0., 0., 0., 1.])
    finally:
        env.close()
