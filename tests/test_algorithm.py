import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from freespeed import FreeSpeed, FreeSpeedConfig
from freespeed.core import cosine_inconsistency
from freespeed.pose import absolute_to_increments, increments_to_absolute, process_absolute
from freespeed.policy import FreeSpeedPolicy


def straight(n=50):
    actions = np.zeros((n, 7))
    actions[:, 0] = 0.001
    actions[:, 5] = 0.01
    actions[:, 6] = np.arange(n) % 2
    return actions


@pytest.mark.parametrize("rate,count,scale", [
    (0.2, 40, 0.2), (0.3, 27, 0.3), (0.5, 16, 0.5), (1, 8, 1),
    (1.5, 5, 1.35), (2, 4, 1.8), (3, 3, 2.7), (4, 2, 3.6),
])
def test_straight_chunk_matches_paper_endpoints(rate, count, scale):
    actions = straight()
    original = actions.copy()
    result = FreeSpeed().process(actions, rate)
    assert result.actions.shape == (count, 7)
    assert result.scale == pytest.approx(scale)
    assert result.inconsistency == 0
    np.testing.assert_allclose(result.actions[:, 0], 0.001 * scale)
    np.testing.assert_allclose(result.actions[:, 5], 0.01 * scale)
    assert set(result.actions[:, 6]) <= {0, 1}
    np.testing.assert_array_equal(actions, original)


def test_ci_sees_skipped_turn_but_ignores_unused_prediction_tail():
    actions = straight()
    actions[1, :3] = [0, 0.001, 0]  # skipped at 2x, must still affect CI
    result = FreeSpeed().process(actions, 2)
    assert result.inconsistency == 1
    assert result.scale == pytest.approx(1)
    actions[1, :3] = [0.001, 0, 0]
    actions[8:, :3] = [-0.001, 0, 0]
    result = FreeSpeed().process(actions, 2)
    assert result.inconsistency == 0
    assert result.scale == pytest.approx(1.8)


@pytest.mark.parametrize("values,ci", [
    ([[1, 0, 0], [1, 0, 0]], 0),
    ([[1, 0, 0], [0, 1, 0]], 1),
    ([[1, 0, 0], [-1, 0, 0]], 2),
    ([[0, 0, 0], [1, 0, 0]], 1),
    ([[0, 0, 0], [0, 0, 0]], 1),
    ([[1, 0, 0]], 1),
])
def test_inconsistency_boundaries(values, ci):
    assert cosine_inconsistency(values) == ci


def test_noninteger_stride_and_gripper_are_left_hold():
    actions = straight()
    actions[:, 6] = np.arange(len(actions))
    result = FreeSpeed().process(actions, 1.5)
    np.testing.assert_array_equal(result.source_indices, [0, 1, 3, 4, 6])
    np.testing.assert_array_equal(result.actions[:, 6], [0, 1, 3, 4, 6])
    slow = FreeSpeed().process(actions, 0.5)
    np.testing.assert_array_equal(slow.actions[:, 6], np.repeat(np.arange(8), 2))


def test_round_half_up_and_ablation():
    processor = FreeSpeed(FreeSpeedConfig(execution_horizon=5))
    assert len(processor.process(straight(), 2).actions) == 3
    actions = straight()
    actions[1, :3] *= -1
    assert processor.process(actions, 2).scale == pytest.approx(1)
    assert processor.process(actions, 2, method="wo_cr").scale == 2


@pytest.mark.parametrize("rate", [0, -1, 0.7, float("inf"), float("nan")])
def test_unsupported_rates_rejected(rate):
    with pytest.raises(ValueError):
        FreeSpeed().process(straight(), rate)


def test_malformed_actions_and_invalid_reference_rejected():
    for actions in (np.zeros((7, 7)), np.zeros((8, 6)), np.full((8, 7), np.nan)):
        with pytest.raises(ValueError):
            FreeSpeed().process(actions)
    with pytest.raises(ValueError):
        FreeSpeed().process(straight(), 2, method="reference")


def test_so3_roundtrip_noncommuting_rotations_and_pi_branch():
    state = np.array([0.4, -0.2, 0.1, 0, 0, np.pi - 0.01, 0.04])
    delta = straight(8)
    delta[:, 3:6] = [[0, 0, 0.03], [0.04, 0, 0], [0, 0.05, 0],
                    [0.03, -0.02, 0], [0, 0, -0.04], [0.01, 0.03, 0.02],
                    [0, -0.02, 0], [-0.03, 0, 0]]
    absolute = increments_to_absolute(delta, state)
    expected = Rotation.from_rotvec(delta[0, 3:6]) * Rotation.from_rotvec(state[3:6])
    np.testing.assert_allclose(Rotation.from_rotvec(absolute[0, 3:6]).as_matrix(),
                               expected.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(absolute_to_increments(absolute, state), delta, atol=1e-12)


def test_rate_one_keeps_absolute_representation_and_inputs():
    state = np.array([0.4, -0.2, 0.1, 0, 0, np.pi - 0.01, 0.04])
    absolute = increments_to_absolute(straight(), state)
    absolute[:, 3:6] = [0, 0, 2 * np.pi + 0.01]  # noncanonical representation
    original = absolute.copy()
    output, _ = process_absolute(FreeSpeed(), absolute, state, 1)
    np.testing.assert_array_equal(output, absolute[:8])
    output[0, 0] = 99
    np.testing.assert_array_equal(absolute, original)


def test_absolute_speed_change_is_relative_to_observed_pose():
    state = np.array([0.4, -0.2, 0.1, 0, 0, 0, 0.04])
    actions = increments_to_absolute(straight(), state)
    result, _ = process_absolute(FreeSpeed(), actions, state, 2)
    np.testing.assert_allclose(result[:, 0], state[0] + 0.0018 * np.arange(1, 5))
    np.testing.assert_allclose(result[:, 5], 0.018 * np.arange(1, 5))


def test_policy_wrapper_returns_variable_chunks_and_preserves_metadata():
    state = np.zeros(7)
    actions = increments_to_absolute(straight(), state)
    class Policy:
        def infer(self, obs):
            obs["observation/state"][:] = 100  # wrapper must snapshot before inference
            return {"actions": actions, "timing": {"model": 0.1}}

    rates = iter([2, 0.5])
    policy = FreeSpeedPolicy(Policy(), rate=lambda: next(rates))
    for size in (4, 16):
        output = policy.infer({"observation/state": state.copy()})
        assert output["actions"].shape == (size, 7)
        assert output["timing"] == {"model": 0.1}
        assert output["actions"][0, 0] < 1
