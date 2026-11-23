"""Exact pairing helpers; infrastructure retries never inspect policy outcomes."""
from freespeed.libero_main import initial_signature


def capture_paired_start(capture, expected, record_mismatch, max_attempts=3):
    """Recreate the same seeded start if rendering differs, before inference.

    Physics/model changes are fatal immediately. Image differences trigger at
    most two fresh captures; only an exact image hash match is accepted.
    """
    for attempt in range(1, max_attempts + 1):
        snapshot = capture()
        signature = initial_signature(snapshot)
        if expected is None or signature == expected:
            return snapshot, attempt
        record_mismatch(snapshot, attempt)
        if (signature[0], signature[2]) != (expected[0], expected[2]):
            raise RuntimeError('unmatched initial physical state or model geometry')
    raise RuntimeError(f'initial images still differ after {max_attempts} exact-match attempts')
