"""Experiment-owned, dual-decoder server; one frozen pi05_libero parameter tree."""
import argparse
import json
import logging
import os
from pathlib import Path
import time

from freespeed.libero_inference import configure_backend, inference_canary

BACKEND = configure_backend()

import jax
import numpy as np
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config

from freespeed.libero_main import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    jax.config.update('jax_compilation_cache_dir', str(args.output.resolve() / 'jax_cache'))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update('jax_raise_persistent_cache_errors', True)
    cfg = config.get_config('pi05_libero')
    policy = policy_config.create_trained_policy(cfg, args.checkpoint.resolve(), sample_kwargs={'num_steps': 10})
    zero = np.zeros((cfg.model.action_horizon, cfg.model.action_dim), np.float32)

    def predict(observation, decoder):
        one = decoder == 'zero_noise_one_step'
        policy._sample_kwargs = {'num_steps': 1 if one else 10}
        return policy.infer(observation, noise=zero if one else None)

    obs = {'observation/image': np.zeros((224, 224, 3), np.uint8),
           'observation/wrist_image': np.zeros((224, 224, 3), np.uint8),
           'observation/state': np.zeros(8), 'prompt': 'pick up the black bowl'}
    timings = {}
    for decoder in ('stochastic_10_step', 'zero_noise_one_step'):
        start = time.monotonic()
        a = np.asarray(predict(obs, decoder)['actions'])
        assert a.shape == (10, 7) and np.isfinite(a).all()
        if decoder == 'zero_noise_one_step':
            assert np.array_equal(a, predict(obs, decoder)['actions'])
        timings[decoder] = time.monotonic() - start
    canary = inference_canary(policy, predict, args.output)
    metadata = {'run_id': args.run_id, 'config': 'pi05_libero', 'action_shape': [10, 7],
                'checkpoint': str(args.checkpoint.resolve()), 'action_representation': 'libero_osc_delta',
                'decoders': list(timings), 'warmup_s': timings, 'episode_rng_reset': True,
                'session_isolation': True, 'inference_scheduling': 'serialized; independent simulation processes',
                'backend': BACKEND, 'jax_version': jax.__version__, 'device': str(jax.devices()[0]),
                'inference_canary': canary, 'inference_canary_sha256': canary['sha256'],
                'zero_noise_shape': list(zero.shape), 'server_sha256': digest(__file__),
                'norm_stats_sha256': digest(args.checkpoint / 'assets/physical-intelligence/libero/norm_stats.json')}

    class Service:
        def __init__(self):
            self.sessions = {}

        def infer(self, observation):
            if observation.pop('_run_id', None) != args.run_id:
                raise ValueError('wrong experiment identity')
            session_id = observation.pop('_session_id')
            if '_libero_reset_seed' in observation:
                decoder = observation['_decoder']
                if decoder not in timings:
                    raise ValueError('unknown decoder')
                self.sessions[session_id] = {'rng': jax.random.key(int(observation['_libero_reset_seed'])),
                                             'index': 0, 'decoder': decoder}
                return {'reset': True, 'decoder': decoder}
            session = self.sessions[session_id]
            # The websocket server calls infer synchronously on one event loop.
            # Save/restore only the RNG; model parameters remain shared and frozen.
            policy._rng = session['rng']
            started = time.monotonic()
            result = predict(observation, session['decoder'])
            session['rng'] = policy._rng
            result['decode_wall_s'] = time.monotonic() - started
            result['request_index'] = session['index']
            session['index'] += 1
            return result

    atomic_json(args.output / 'server_metadata.json', metadata)
    history = args.output / 'server_launches'
    history.mkdir(exist_ok=True)
    atomic_json(history / f'{time.time_ns()}_{os.getpid()}.json', metadata)
    print('LIBERO_MAIN_READY ' + json.dumps(metadata), flush=True)
    WebsocketPolicyServer(Service(), host='127.0.0.1', port=args.port, metadata=metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    main()
