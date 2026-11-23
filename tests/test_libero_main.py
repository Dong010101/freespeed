import numpy as np
import pytest

from freespeed.libero_main import (NativeControllerBox, SUITES, conditions, ordered_conditions,
                                  initial_signature, json_hash, paired_groups, paired_statistics,
                                  pts_engine, pts_path, transform_chunk, trial_seed, validate_pair)
from pts.paths import IncrementPath


def test_matrix_and_seed_pairing_are_unique_and_reproducible():
    matrix = conditions()
    assert len(matrix) == len({c['name'] for c in matrix}) == 18
    seeds = {trial_seed(s, t, e) for s in SUITES for t in range(10) for e in range(50)}
    assert len(seeds) == 2000
    assert ordered_conditions(matrix, SUITES[0], 0, 0) == ordered_conditions(matrix, SUITES[0], 0, 0)
    assert set(c['name'] for c in ordered_conditions(matrix, SUITES[0], 0, 0)) == set(c['name'] for c in matrix)


@pytest.mark.parametrize('rate', [1, 1.5, 2, 3, 4])
def test_uniform_sum_conserves_full_prefix_even_at_fractional_tail(rate):
    raw = np.random.default_rng(1).normal(size=(10, 7))
    chunk = transform_chunk(raw, 'sum', rate)
    np.testing.assert_allclose(chunk.actions[:, :6].sum(axis=0), raw[:8, :6].sum(axis=0), atol=1e-12)
    assert chunk.actions[-1, 6] == raw[7, 6]


def test_native_pts_guards_rotation_and_not_just_translation():
    raw = np.zeros((10, 7))
    raw[:, 3] = 0.8
    raw[:, 6] = -0.99
    engine = pts_engine(2)
    engine.accept(engine.begin_request(), pts_path(raw))
    command = engine.step(gripper_speed=0)
    assert command.rate == 1.25
    np.testing.assert_allclose(command.arm[3], 1)
    assert command.gripper == -1


def test_native_pts_checks_rotation_excursions_between_grid_endpoints():
    raw = np.zeros((10, 7))
    raw[:, 3] = [0, 1, -1, 0, 0, 0, 0, 0, 0, 0]
    box = NativeControllerBox((1.,) * 3, (1.,) * 3)
    path = IncrementPath(raw)
    assert box.connected_feasible(path, 0.9, 1.25)
    raw[1, 3] = 1.06
    path = IncrementPath(raw)
    assert abs(path.delta(0.9, 2.15)[3]) < 1
    assert not box.connected_feasible(path, 0.9, 1.25)


def test_pts_d0_ten_step_chunk_replans_without_fabricating_a_fifty_step_horizon():
    engine = pts_engine(1.5)
    raw = np.full((10, 7), 0.01)
    raw[:, 6] = -1
    engine.accept(engine.begin_request(), pts_path(raw))
    rates = []
    while not engine.request_due:
        rates.append(engine.step(gripper_speed=0).rate)
    assert sum(rates) == 9 and len(rates) == 6
    token = engine.begin_request()
    assert engine.accept(token, pts_path(raw)) == 0
    assert engine.path.horizon == 10


def trial(episode, success, steps):
    return {'suite': 'libero_spatial', 'task_id': 0, 'episode': episode, 'success': success, 'steps': steps}


def test_analysis_pairs_success_speed_but_counts_failed_time_in_throughput():
    base = [trial(0, True, 100), trial(1, True, 100)]
    method = [trial(0, True, 50), trial(1, False, 220)]
    stats = paired_statistics(base, method, bootstrap=1000)
    assert stats['paired_speedup'] == 2 and stats['joint_successes'] == 1
    assert stats['successes_per_1000_control_steps'] == pytest.approx(1000 / 270)
    assert stats['success_difference'] == -0.5
    assert not stats['success_not_lower_ci95']
    with pytest.raises(ValueError, match='pairs'):
        paired_statistics(base, method[::-1])


def test_identical_success_labels_use_paired_not_independent_bootstrap():
    base = [trial(i, i % 2 == 0, 100) for i in range(50)]
    stats = paired_statistics(base, base, bootstrap=1000)
    assert stats['success_difference_ci95'] == [0, 0]
    assert stats['paired_speedup_ci95'] == [1, 1]


def test_development_has_both_decoders_and_two_rates_for_both_methods():
    matrix = conditions('development')
    assert len(matrix) == 8
    assert {c['name'] for c in matrix} == {
        'reference_1x', 'one_step_1x', 'freespeed_1.5x', 'freespeed_2x',
        'pts_k_native_d0_1.5x', 'pts_k_native_d0_2x', 'pts_native_d0_1.5x', 'pts_native_d0_2x'}
    assert 40 * 5 * len(matrix) == 1600


def test_incomplete_and_mismatched_starts_do_not_enter_comparisons():
    protocol = {'conditions': conditions('development'), 'tasks': [{'suite': SUITES[0], 'task_id': 0}],
                'initial_states': [0]}
    records = [{**trial(0, True, 100), 'condition': c['name'], 'protocol_sha256': json_hash(protocol),
                'initial_hash': 'a', 'initial_image_hash': 'b', 'initial_model_hash': 'c'}
               for c in protocol['conditions']]
    assert len(paired_groups(records, protocol)[0]) == 8
    assert paired_groups(records[:-1], protocol)[1][0]['reason'] == 'incomplete'
    expected = initial_signature(records[0])
    records[-1]['initial_model_hash'] = 'fixture moved'
    assert paired_groups(records, protocol)[1][0]['reason'] == 'mismatched_start'
    with pytest.raises(RuntimeError, match='unmatched initial'):
        validate_pair(records[-1], expected)
