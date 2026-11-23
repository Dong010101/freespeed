"""Frozen public pi05_libero server, with a reproducible RNG reset per episode."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

import jax
import numpy as np
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8041)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    cfg = config.get_config('pi05_libero')
    policy = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={'num_steps': 10})
    # Warm up compilation outside episode timing, then reset RNG on every episode.
    warmup = {'observation/image': np.zeros((224, 224, 3), np.uint8),
              'observation/wrist_image': np.zeros((224, 224, 3), np.uint8),
              'observation/state': np.zeros(8), 'prompt': 'pick up the black bowl'}
    start = time.monotonic()
    prediction = np.asarray(policy.infer(warmup)['actions'])
    assert prediction.shape == (cfg.model.action_horizon, 7)
    assert np.isfinite(prediction).all()
    metadata = {'config': 'pi05_libero', 'checkpoint': str(checkpoint),
                'action_representation': 'libero_osc_delta', 'state_dimension': 8,
                'action_shape': list(prediction.shape), 'num_steps': 10,
                'episode_rng_reset': True, 'jax_devices': [str(d) for d in jax.devices()],
                'warmup_s': time.monotonic() - start,
                'norm_stats_sha256': hashlib.sha256((checkpoint / 'assets/physical-intelligence/libero/norm_stats.json').read_bytes()).hexdigest()}

    class Service:
        def __init__(self):
            self.index = 0

        def infer(self, observation):
            if '_libero_reset_seed' in observation:
                seed = int(observation['_libero_reset_seed'])
                policy._rng = jax.random.key(seed)
                self.index = 0
                return {'seed': seed, 'reset': True}
            result = policy.infer(observation)
            result['request_index'] = self.index
            self.index += 1
            return result

    print('LIBERO_POLICY_READY ' + json.dumps(metadata), flush=True)
    WebsocketPolicyServer(Service(), host='127.0.0.1', port=args.port, metadata=metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
