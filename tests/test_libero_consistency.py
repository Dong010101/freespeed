import pytest

from freespeed.libero_consistency import capture_paired_start
from freespeed.libero_inference import configure_backend


def snapshot(state='physics', image='pixels', model='geometry'):
    return {'initial_hash': state, 'initial_image_hash': image, 'initial_model_hash': model}


def test_render_retry_accepts_only_exact_match_and_preserves_bad_capture():
    captures = iter([snapshot(image='one channel different'), snapshot()])
    failures = []
    result, attempts = capture_paired_start(lambda: next(captures), ('physics', 'pixels', 'geometry'),
                                            lambda value, attempt: failures.append((value, attempt)))
    assert result == snapshot() and attempts == 2
    assert failures == [(snapshot(image='one channel different'), 1)]


@pytest.mark.parametrize('bad', [snapshot(state='different'), snapshot(model='shifted fixture')])
def test_render_retry_does_not_hide_physical_or_model_changes(bad):
    calls = []
    with pytest.raises(RuntimeError, match='physical state or model'):
        capture_paired_start(lambda: bad, ('physics', 'pixels', 'geometry'),
                             lambda value, attempt: calls.append(attempt))
    assert calls == [1]


def test_persistent_render_difference_is_fatal_without_relaxing_hash_equality():
    calls = []
    with pytest.raises(RuntimeError, match='after 3 exact-match'):
        capture_paired_start(lambda: snapshot(image='almost equal'), ('physics', 'pixels', 'geometry'),
                             lambda value, attempt: calls.append(attempt))
    assert calls == [1, 2, 3]


def test_backend_is_fixed_idempotent_and_rejects_conflicting_tuning(monkeypatch):
    monkeypatch.delenv('XLA_FLAGS', raising=False)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    first = configure_backend()
    assert first == configure_backend()
    assert '--xla_gpu_autotune_level=0' in first['XLA_FLAGS']
    monkeypatch.setenv('XLA_FLAGS', '--xla_gpu_autotune_level=4')
    with pytest.raises(ValueError, match='incompatible'):
        configure_backend()
