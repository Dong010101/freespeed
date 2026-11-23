"""Fixed inference backend and exact restart checks for the local pi05 evaluator."""
import os
from pathlib import Path
import shlex
import time

import numpy as np

from freespeed.libero_main import atomic_json, digest


REQUIRED_XLA_FLAGS = ('--xla_gpu_autotune_level=0', '--xla_gpu_exclude_nondeterministic_ops=true')


def configure_backend():
    # Must run before importing JAX / initializing a GPU backend. Fixed kernels
    # prevent fresh processes from choosing different bf16 accumulation orders.
    flags = shlex.split(os.environ.get('XLA_FLAGS', ''))
    for required in REQUIRED_XLA_FLAGS:
        key = required.split('=')[0]
        conflicts = [f for f in flags if f.split('=')[0] == key and f != required]
        if conflicts:
            raise ValueError(f'incompatible inference backend flags: {conflicts}')
        if required not in flags:
            flags.append(required)
    os.environ['XLA_FLAGS'] = ' '.join(flags)
    existing = os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if existing != ':4096:8':
        raise ValueError('this protocol requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return {key: os.environ[key] for key in ('XLA_FLAGS', 'CUBLAS_WORKSPACE_CONFIG')}


def inference_canary(policy, predict, output):
    """Require exact outputs across server restarts before accepting any clients."""
    import jax

    output = Path(output)
    arrays = {}
    pixels = np.arange(224 * 224 * 3, dtype=np.uint32).reshape(224, 224, 3)
    prompts = ('pick up the black bowl', 'open the top drawer and put the bowl inside',
               'put the red plate on the table')
    for case, prompt in enumerate(prompts):
        observation = {'observation/image': ((pixels * (case + 1) + 31) % 256).astype(np.uint8),
                       'observation/wrist_image': ((pixels[::-1] + case * 73) % 256).astype(np.uint8),
                       'observation/state': np.array([0.1, -0.2, 0.9, 0.03, 0.1, -0.1, 0.02, 0.02]) * (case + 1),
                       'prompt': prompt}
        for decoder in ('stochastic_10_step', 'zero_noise_one_step'):
            policy._rng = jax.random.key(9007 + case)
            for index in range(2):
                actions = np.asarray(predict(observation, decoder)['actions'])
                if actions.shape != (10, 7) or not np.isfinite(actions).all():
                    raise RuntimeError('invalid inference canary prediction')
                arrays[f'{case}_{decoder}_{index}'] = actions
    reference = output / 'inference_canary.npz'
    checksum = output / 'inference_canary.sha256'
    status = 'created'
    if reference.exists():
        if not checksum.exists() or digest(reference) != checksum.read_text().strip():
            raise RuntimeError('inference canary file checksum changed')
        with np.load(reference) as expected:
            failures = {key: ('missing' if key not in expected else float(np.max(np.abs(value - expected[key])))) for key, value in arrays.items()
                        if key not in expected or not np.array_equal(value, expected[key])}
        if failures:
            name = f'inference_canary_mismatch_{time.time_ns()}'
            np.savez_compressed(output / f'{name}.npz', **arrays)
            atomic_json(output / f'{name}.json', failures)
            raise RuntimeError(f'inference changed across restart: {failures}')
        status = 'matched'
    else:
        temporary = output / 'inference_canary.tmp.npz'
        np.savez_compressed(temporary, **arrays)
        temporary.replace(reference)
        checksum.write_text(digest(reference) + '\n')
    return {'status': status, 'predictions': len(arrays), 'sha256': digest(reference),
            'criterion': 'bitwise equality; three synthetic observations, two decoders, two consecutive requests'}
