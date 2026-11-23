import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from freespeed.libero_speed_limits import configure_controller, pts_constraints, speed_conditions, speed_pts_engine
from freespeed.libero_main import pts_path


def test_widening_preserves_small_actions_and_restores_cached_mapping():
    from robosuite.controllers.base_controller import Controller
    c = SimpleNamespace(input_min=-np.ones(6), input_max=np.ones(6),
                        output_min=-np.array([.05]*3+[.5]*3), output_max=np.array([.05]*3+[.5]*3),
                        kp=np.ones(6)*150, kd=np.ones(6)*24, actuator_min=-np.ones(7)*87,
                        actuator_max=np.ones(7)*87, action_scale=None)
    c.scale_action = lambda action: Controller.scale_action(c, action)
    expected = c.scale_action(np.linspace(-1, 1, 6)).copy()
    original_large = c.scale_action(np.ones(6)*2).copy()
    configure_controller(c, 4.)
    np.testing.assert_array_equal(c.scale_action(np.linspace(-1, 1, 6)), expected)
    np.testing.assert_array_equal(c.scale_action(np.ones(6)*2), original_large*2)
    configure_controller(c, 1.)
    np.testing.assert_array_equal(c.scale_action(np.ones(6)*2), original_large)


def test_pts_bound_changes_feasible_progress_without_discarding_displacement():
    raw = np.zeros((10, 7)); raw[:, 0] = .8; raw[:, 3] = .8; raw[:, 6] = -1
    for bound, rate in [(1., 1.25), (4., 3.)]:
        engine = speed_pts_engine(3., bound)
        engine.accept(engine.begin_request(), pts_path(raw))
        c = engine.step(gripper_speed=0)
        assert c.rate == rate
        np.testing.assert_allclose(c.arm[[0, 3]], .8*rate)
        assert pts_constraints(engine, c)['actuator'] == (bound == 1)


def test_scan_covers_two_complete_grids_and_matches_decoder_references():
    rows = speed_conditions()
    names = {c['name'] for c in rows}
    assert len(rows) == len(names) == 28
    assert sum(c['controller_group'] == 'wide' for c in rows) == 14
    for c in rows:
        ref = next(r for r in rows if r['name'] == c['matched_reference'])
        assert c['decoder'] == ref['decoder']
        assert c['input_limit'] == ref['input_limit']


def test_selection_excludes_fast_failures_and_prefers_lower_near_tied_rate():
    script = Path(__file__).parents[1] / 'scripts/analyze_libero_speed_limits.py'
    spec = importlib.util.spec_from_file_location('speed_analysis', script)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    rows = speed_conditions(); scores = []
    for c in rows:
        if c['method'] == 'reference': continue
        scores.append(dict(condition=c['name'], suite='pooled', matched_decoder=True,
                           success_difference=-.1 if c['rate']>=3 else -.01,
                           throughput_ratio=1.1, paired_speedup=1.3 if c['rate'] == 1.5 else 1.31))
    chosen = module.select_candidates(scores, rows)
    assert len(chosen) == 6
    assert all(c['condition']['rate'] == 1.5 for c in chosen)
