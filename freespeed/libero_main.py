"""Frozen native-LIBERO comparison conditions (no injected inference delay)."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from freespeed.core import FreeSpeed, FreeSpeedConfig, ProcessedChunk
from pts.core import ActuatorBox, PTSConfig, PTSEngine
from pts.paths import IncrementPath

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
MAX_STEPS = dict(zip(SUITES, (220, 280, 300, 520)))


@dataclass(frozen=True)
class Condition:
    name: str
    method: str
    rate: float
    decoder: str = 'stochastic_10_step'


def conditions(profile='full'):
    result = [Condition('reference_1x', 'reference', 1)]
    for method in ('freespeed', 'wo_cr', 'sum'):
        for rate in (1.5, 2., 3., 4.):
            result.append(Condition(f'{method}_{rate:g}x', method, rate))
    result.append(Condition('one_step_1x', 'reference', 1, 'zero_noise_one_step'))
    for decoder, label in [('stochastic_10_step', 'pts_k'), ('zero_noise_one_step', 'pts')]:
        for rate in (1.5, 2.):
            result.append(Condition(f'{label}_native_d0_{rate:g}x', 'pts', rate, decoder))
    if profile == 'development':
        result = [c for c in result if c.method in ('reference', 'pts') or
                  (c.method == 'freespeed' and c.rate in (1.5, 2.))]
    elif profile != 'full':
        raise ValueError(f'unknown profile: {profile}')
    return [asdict(c) for c in result]


def initial_signature(record):
    return tuple(record.get(k) for k in ('initial_hash', 'initial_image_hash', 'initial_model_hash'))


def validate_pair(record, expected):
    if expected is not None and initial_signature(record) != expected:
        raise RuntimeError('unmatched initial observation or model geometry')


def paired_groups(records, protocol):
    """Only complete, identical-start groups enter the development comparison."""
    expected = {c['name'] for c in protocol['conditions']}
    allowed = {(t['suite'], t['task_id'], e) for t in protocol['tasks'] for e in protocol['initial_states']}
    trials = {}
    for record in records:
        key = (record['suite'], record['task_id'], record['episode'])
        if key not in allowed or record['condition'] not in expected:
            raise ValueError(f'unexpected trial: {key}/{record["condition"]}')
        if record['protocol_sha256'] != json_hash(protocol):
            raise ValueError('record belongs to another protocol')
        group = trials.setdefault(key, {})
        if record['condition'] in group:
            raise ValueError(f'duplicate trial: {key}')
        group[record['condition']] = record
    valid, excluded = [], []
    for key, group in sorted(trials.items()):
        signatures = {initial_signature(r) for r in group.values()}
        if set(group) != expected or len(signatures) != 1:
            excluded.append({'trial': key, 'records': len(group),
                             'reason': 'mismatched_start' if len(signatures) != 1 else 'incomplete'})
        else:
            valid.extend(group.values())
    return valid, excluded


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def trial_seed(suite, task, episode):
    return 7 + SUITES.index(suite) * 100000 + task * 1000 + episode


def ordered_conditions(matrix, suite, task, episode):
    # Ordering is fixed independently of outcomes, and is stable across resume.
    order = np.random.default_rng(trial_seed(suite, task, episode) + 917003).permutation(len(matrix))
    return [matrix[int(i)] for i in order]


def transform_chunk(raw, method, rate, horizon=8):
    processor = FreeSpeed(FreeSpeedConfig(execution_horizon=horizon))
    if method != 'sum':
        return processor.process(raw, rate, method=method)
    # Uniform cumulative-path resampling. The last command consumes the exact
    # remaining prefix; no displacement is discarded at noninteger rates.
    prefix = np.asarray(raw, dtype=np.float64)[:horizon]
    path = IncrementPath(prefix)
    edges = np.r_[np.arange(0, horizon, rate), float(horizon)]
    actions = np.array([np.r_[path.delta(a, b), path.gripper(b)] for a, b in zip(edges[:-1], edges[1:])])
    return ProcessedChunk(actions, edges[:-1], rate, 0., 1., horizon, method)


class NativeControllerBox(ActuatorBox):
    """R4 specialized to native +/-1 input bounds, including rotation.

    This is an input-limit guard, not the calibrated actuator box in PTS.
    Testing every knot prevents hidden excursions between rate grid points.
    """
    def connected_feasible(self, path, p, rate):
        if not super().connected_feasible(path, p, rate):
            return False
        return all(np.max(np.abs(path.delta(p, end)[3:])) <= 1 + 1e-10
                   for end in path.breakpoints(p + min(1., rate), p + rate))


def pts_engine(rate):
    return PTSEngine(PTSConfig(replan_steps=8, rate_cap=rate, latency_steps=0,
                               gripper_min_steps=2, gripper_max_steps=12,
                               gripper_speed_threshold=0.02),
                     NativeControllerBox((1.,) * 3, (1.,) * 3), initial_gripper=-1.)


def pts_path(raw):
    actions = np.clip(np.asarray(raw, dtype=np.float64), -1, 1)
    # PandaGripper.format_action uses sign(action). Match that actual command
    # when detecting flips rather than treating tiny decoder variations as flips.
    actions[:, 6] = np.sign(actions[:, 6])
    return IncrementPath(actions)


def paired_statistics(reference, candidate, bootstrap=20000, seed=20261118):
    """Fixed-task, paired episode bootstrap. Failures remain in throughput."""
    if not reference or len(reference) != len(candidate):
        raise ValueError('matching nonempty trial pairs required')
    keys = lambda r: (r['suite'], r['task_id'], r['episode'])
    if [keys(r) for r in reference] != [keys(r) for r in candidate]:
        raise ValueError('trial pairs do not match')
    a = np.array([[r['success'], r['steps']] for r in reference], dtype=float)
    b = np.array([[r['success'], r['steps']] for r in candidate], dtype=float)
    both = (a[:, 0] == 1) & (b[:, 0] == 1)
    ratio = float(a[both, 1].sum() / b[both, 1].sum()) if both.any() else None
    result = {'n': len(a), 'success_rate': float(b[:, 0].mean()),
              'reference_success_rate': float(a[:, 0].mean()),
              'success_difference': float((b[:, 0] - a[:, 0]).mean()),
              'joint_successes': int(both.sum()), 'paired_speedup': ratio,
              'mean_attempt_s': float(b[:, 1].mean() / 20),
              'successes_per_1000_control_steps': float(1000 * b[:, 0].sum() / b[:, 1].sum()),
              'reference_successes_per_1000_control_steps': float(1000 * a[:, 0].sum() / a[:, 1].sum())}
    if not bootstrap:
        return result
    groups = {}
    for index, r in enumerate(reference):
        groups.setdefault((r['suite'], r['task_id']), []).append(index)
    rng = np.random.default_rng(seed)
    differences, speedups = [], []
    # Batch to bound memory for 2000 paired episodes.
    for start in range(0, bootstrap, 200):
        size = min(200, bootstrap - start)
        selection = np.concatenate([rng.choice(g, (size, len(g)), replace=True) for g in groups.values()], axis=1)
        aa, bb = a[selection], b[selection]
        differences.extend((bb[:, :, 0] - aa[:, :, 0]).mean(axis=1).tolist())
        joint = (aa[:, :, 0] == 1) & (bb[:, :, 0] == 1)
        den = (bb[:, :, 1] * joint).sum(axis=1)
        num = (aa[:, :, 1] * joint).sum(axis=1)
        speedups.extend((num[den > 0] / den[den > 0]).tolist())
    result['success_difference_ci95'] = np.quantile(differences, [.025, .975]).tolist()
    result['paired_speedup_ci95'] = np.quantile(speedups, [.025, .975]).tolist() if speedups else None
    result['success_not_lower_ci95'] = result['success_difference_ci95'][0] >= 0
    return result
