"""Check that concurrent scheduling changes neither RNG streams nor trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np

from freespeed.libero_main import atomic_json, initial_signature
from libero_main_worker import Client, verify_protocol


def check_sessions(output, port):
    protocol = verify_protocol(output)
    clients = [Client('127.0.0.1', port) for _ in range(3)]
    for index, client in enumerate(clients):
        client.session_id = f'isolation:{index}'
    obs = {'observation/image': np.zeros((224, 224, 3), np.uint8),
           'observation/wrist_image': np.zeros((224, 224, 3), np.uint8),
           'observation/state': np.zeros(8), 'prompt': 'pick up the black bowl',
           '_run_id': protocol['run_id']}
    decoders = ('stochastic_10_step', 'zero_noise_one_step')

    def reset(client, decoder, seed):
        client.infer({'_run_id': protocol['run_id'], '_libero_reset_seed': seed, '_decoder': decoder})

    try:
        for decoder in decoders:
            reset(clients[0], decoder, 103)
            expected = [clients[0].infer(obs)['actions'] for _ in range(3)]
            reset(clients[0], decoder, 103)
            reset(clients[1], decoders[1 - decoders.index(decoder)], 301)
            reset(clients[2], decoder, 203)
            for index in range(3):
                clients[1].infer(obs)
                clients[2].infer(obs)
                actual = clients[0].infer(obs)
                assert actual['request_index'] == index
                np.testing.assert_array_equal(expected[index], actual['actions'])
        atomic_json(output / 'session_isolation.json', {'status': 'passed', 'decoders': list(decoders),
                    'checks': 'three interleaved sessions; same-seed predictions bitwise equal to isolated sequence'})
    finally:
        for client in clients:
            client._ws.close()


def check_trajectories(output):
    protocol = verify_protocol(output)
    source = output / 'parallel_1'
    records = sorted(source.glob('*/*/*/*/result.json'))
    fallback = protocol.get('probe_conditions', [c for c in protocol['conditions'] if c['method'] == 'reference'])
    count = sum(len(j['episodes']) * len(j.get('condition_names', fallback)) for j in protocol['parallel_check_jobs'])
    if len(records) != count:
        raise ValueError(f'expected {count} serial control episodes, found {len(records)}')
    checks = 0
    for path in records:
        base = json.loads(path.read_text())
        with np.load(path.parent / 'trace.npz') as expected:
            for count in (2, 4):
                other = output / f'parallel_{count}' / path.relative_to(source)
                candidate = json.loads(other.read_text())
                assert initial_signature(base) == initial_signature(candidate)
                assert (base['success'], base['steps']) == (candidate['success'], candidate['steps'])
                with np.load(other.parent / 'trace.npz') as actual:
                    for name in ('actions', 'states', 'rates', 'predictions', 'chunk_control_steps'):
                        np.testing.assert_array_equal(expected[name], actual[name], err_msg=f'{other}: {name}')
                checks += 1
    atomic_json(output / 'parallel_equivalence.json', {'status': 'passed', 'paired_checks': checks,
                'episodes_per_setting': len(records), 'workers': [1, 2, 4],
                'checks': 'bitwise identical starts, states, predictions, actions, rates, replans and outcomes'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8042)
    parser.add_argument('--trajectories', action='store_true')
    args = parser.parse_args()
    if args.trajectories:
        check_trajectories(args.output.resolve())
    else:
        check_sessions(args.output.resolve(), args.port)
    print('parallel check passed', flush=True)
