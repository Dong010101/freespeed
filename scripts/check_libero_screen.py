"""Screening gates: RNG isolation, parallel equivalence and timing integrity."""
import argparse
import json
from pathlib import Path
import numpy as np
from freespeed.libero_main import atomic_json, digest, initial_signature
from libero_next_worker import Client, verify_protocol


def check_sessions(output, port):
    from pts.lerobot_libero import synthetic_observation
    p = verify_protocol(output)
    clients = [Client('127.0.0.1', port) for _ in range(3)]
    decoders = ['stochastic_10_step', 'stochastic_2_step']
    for i, client in enumerate(clients):
        client.session_id = f'isolation:{i}'
    obs = {**synthetic_observation(), '_run_id': p['run_id']}
    def reset(c, d, seed):
        c.infer(dict(_run_id=p['run_id'], _libero_reset_seed=seed, _decoder=d))
    hashes = {}
    try:
        for d in decoders:
            reset(clients[0], d, 103)
            expected = [clients[0].infer(obs) for _ in range(3)]
            hashes[d] = [r['noise_sha256'] for r in expected]
            reset(clients[0], d, 103)
            reset(clients[1], decoders[1-decoders.index(d)], 301)
            reset(clients[2], d, 203)
            for i in range(3):
                clients[1].infer(obs); clients[2].infer(obs)
                actual = clients[0].infer(obs)
                assert actual['request_index'] == i
                np.testing.assert_array_equal(expected[i]['actions'], actual['actions'])
                assert expected[i]['noise_sha256'] == actual['noise_sha256']
        assert hashes[decoders[0]] == hashes[decoders[1]]
        atomic_json(output/'session_isolation.json', dict(status='passed', decoders=decoders,
                    checks='interleaved predictions exact; N2 and N10 use same seeded noise sequence'))
    finally:
        for c in clients:
            c._ws.close()


def records(folder):
    return sorted(p for p in folder.glob('*/*/*/*/result.json') if '.interrupted_' not in str(p))


def check_trajectories(output):
    p = verify_protocol(output)
    paths = records(output/'parallel_1')
    expected = sum(len(j['episodes'])*len(j['condition_names']) for j in p['parallel_check_jobs'])
    assert len(paths) == expected
    for path in paths:
        other = output/'parallel_2'/path.relative_to(output/'parallel_1')
        a, b = [json.loads(x.read_text()) for x in (path, other)]
        assert initial_signature(a) == initial_signature(b)
        assert (a['success'], a['steps']) == (b['success'], b['steps'])
        for name in ('trace.npz', 'diagnostics.npz', 'tracking.npz'):
            with np.load(path.parent/name) as x, np.load(other.parent/name) as y:
                for key in x.files:
                    if key != 'inference_s':
                        np.testing.assert_array_equal(x[key], y[key], err_msg=f'{other}:{name}:{key}')
        for name in ('timing.json', 'constraints.json'):
            assert json.loads((path.parent/name).read_text()) == json.loads((other.parent/name).read_text())
    atomic_json(output/'parallel_equivalence.json', dict(status='passed', paired_checks=len(paths), workers=[1,2]))


def check_preflight(output):
    p = verify_protocol(output)
    paths = records(output/'pilot')
    assert len(paths) == sum(len(j['episodes']) for j in p['preflight_jobs'])*len(p['conditions'])
    for path in paths:
        row = json.loads(path.read_text())
        for name, sha in row['artifact_sha256'].items():
            assert digest(path.parent/name) == sha
        timing = json.loads((path.parent/'timing.json').read_text())
        assert sum(timing['steps_by_phase'].values()) == row['steps']
        assert row['controller']['input_limit'] == 1 and row['clipped_steps'] == 0
        for e in timing['acceptances']:
            assert e['arrival_step']-e['observation_step'] == timing['latency_steps']
            assert e['entry_progress'] == e['consumed_at_arrival']-e['consumed_at_observation']
        with np.load(path.parent/'diagnostics.npz') as data:
            assert len(data['goal_truth']) == row['steps']+1
            assert bool(np.all(data['goal_truth'][-1])) == row['success']
    atomic_json(output/'timing_acceptance.json', dict(status='passed', episodes=len(paths),
                checks='native bounds, exact delays, goal truth matches terminal success, artifact hashes'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8045)
    parser.add_argument('--trajectories', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args=parser.parse_args()
    if args.trajectories: check_trajectories(args.output)
    elif args.preflight: check_preflight(args.output)
    else: check_sessions(args.output, args.port)
