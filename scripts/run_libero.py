"""Native LIBERO baseline; preserve the checkpoint's OSC delta action contract."""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import imageio.v2 as imageio
import numpy as np
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy
import torch
import yaml

from freespeed.core import FreeSpeed, FreeSpeedConfig

ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300,
             'libero_10': 520, 'libero_90': 400}
DUMMY = [0.] * 6 + [-1.]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation_input(obs, prompt):
    images = [np.ascontiguousarray(obs[k][::-1, ::-1])
              for k in ('agentview_image', 'robot0_eye_in_hand_image')]
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224)) for im in images]
    # Match OpenPI examples/libero/main.py (quaternion uses x,y,z,w).
    quat = np.array(obs['robot0_eef_quat'], dtype=np.float64, copy=True)
    quat[3] = np.clip(quat[3], -1., 1.)
    denominator = np.sqrt(1. - quat[3] ** 2)
    rotvec = np.zeros(3) if denominator < 1e-8 else quat[:3] * (2 * np.arccos(quat[3]) / denominator)
    state = np.concatenate((obs['robot0_eef_pos'], rotvec, obs['robot0_gripper_qpos']))
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError(f'Invalid LIBERO state: {state}')
    return {'observation/image': images[0], 'observation/wrist_image': images[1],
            'observation/state': state, 'prompt': prompt}


def prepare_paths():
    source = Path(os.environ.get('LIBERO_ROOT', ROOT / 'third_party/LIBERO')).resolve()
    benchmark_root = source / 'libero/libero'
    if not (benchmark_root / 'bddl_files').is_dir():
        raise FileNotFoundError(f'Missing LIBERO checkout: {source}')
    config_dir = Path(os.environ.get('LIBERO_CONFIG_PATH', ROOT / 'artifacts/libero_config')).resolve()
    os.environ['LIBERO_CONFIG_PATH'] = str(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / 'datasets').mkdir(exist_ok=True)
    data = {'benchmark_root': str(benchmark_root), 'datasets': str(config_dir / 'datasets')}
    data.update({key: str(benchmark_root / folder) for key, folder in
                 [('bddl_files', 'bddl_files'), ('init_states', 'init_files'), ('assets', 'assets')]})
    destination = config_dir / 'config.yaml'
    serialized = yaml.safe_dump(data)
    if not destination.exists() or destination.read_text() != serialized:
        temporary = config_dir / f'config.{os.getpid()}.tmp'
        temporary.write_text(serialized)
        temporary.replace(destination)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['env-smoke', 'evaluate'], default='evaluate')
    parser.add_argument('--suite', choices=MAX_STEPS, default='libero_spatial')
    parser.add_argument('--task-ids', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--episodes-per-task', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--port', type=int, default=8041)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.episodes_per_task < 1 or args.horizon < 1:
        parser.error('episodes and horizon must be positive')
    np.random.seed(args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = prepare_paths()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    processor = FreeSpeed(FreeSpeedConfig(execution_horizon=args.horizon))
    versions = {}
    for name in ['numpy', 'scipy', 'torch', 'mujoco', 'robosuite', 'bddl', 'gym', 'openpi', 'openpi-client']:
        versions[name] = importlib.metadata.version(name)
    manifest = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'python': sys.executable, 'versions': versions, 'mode': args.mode,
                'libero_commit': subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
                'openpi_commit': subprocess.check_output(['git', '-C', str(ROOT.parent / 'openpi'), 'rev-parse', 'HEAD'], text=True).strip(),
                'runner_sha256': sha256(Path(__file__)), 'core_sha256': sha256(ROOT / 'freespeed/core.py'),
                'control_hz': 20, 'rate': 1, 'method': 'reference', 'settle_steps': 10,
                'action_contract': 'native normalized OSC deltas; default controller clipping [-1,1]',
                'input_contract': 'two RGB images rotated 180 degrees and resized to 224; 8D eef/gripper state',
                'simulation_time_advances_during_inference': False}
    client = None
    if args.mode == 'evaluate':
        client = WebsocketClientPolicy('127.0.0.1', args.port)
        manifest['server'] = client.get_server_metadata()
        if manifest['server'].get('config') != 'pi05_libero' or not manifest['server'].get('episode_rng_reset'):
            raise ValueError('Wrong model endpoint or missing episode RNG reset')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    outcomes = []
    try:
        for task_id in args.task_ids:
            task = suite.get_task(task_id)
            bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
            initial_file = Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file
            # PyTorch >=2.6 changed the default. Only load the pinned benchmark's known initial-state file.
            initial_states = torch.load(initial_file, map_location='cpu', weights_only=False)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            env.seed(args.seed)
            try:
                for episode in range(args.episodes_per_task):
                    episode_dir = output / f'task_{task_id:02d}_episode_{episode:03d}'
                    episode_dir.mkdir()
                    env.reset()
                    obs = env.set_init_state(initial_states[episode])
                    np.save(episode_dir / 'initial_state.npy', initial_states[episode])
                    for _ in range(10):
                        obs, _, _, _ = env.step(DUMMY)
                    inputs = observation_input(obs, task.language)
                    imageio.imwrite(episode_dir / 'initial_agentview.png', inputs['observation/image'])
                    imageio.imwrite(episode_dir / 'initial_wrist.png', inputs['observation/wrist_image'])
                    controller = env.robots[0].controller
                    controller_record = {k: np.asarray(getattr(controller, k)).tolist() for k in
                                         ['input_min', 'input_max', 'output_min', 'output_max']}
                    assert np.all(np.asarray(controller.input_max) == 1)
                    assert np.all(np.asarray(controller.input_min) == -1)
                    seed = args.seed + task_id * 1000 + episode
                    if client:
                        assert client.infer({'_libero_reset_seed': seed})['reset']
                    result = {'task_id': task_id, 'task': task.name, 'prompt': task.language,
                              'initial_state_index': episode, 'seed': seed, 'env_seed': args.seed,
                              'bddl_sha256': sha256(bddl), 'init_file_sha256': sha256(initial_file),
                              'controller': controller_record, 'mode': args.mode, 'success': None,
                              'steps': 0, 'chunks': 0, 'identity_checks': 0, 'above_clip_bound_steps': 0}
                    actions, states, infer_times = [], [], []
                    queue = collections.deque()
                    started = time.monotonic()
                    writer = imageio.get_writer(episode_dir / 'rollout.mp4', fps=20)
                    try:
                        with (episode_dir / 'chunks.jsonl').open('w') as chunk_log:
                            max_steps = 5 if args.mode == 'env-smoke' else MAX_STEPS[args.suite]
                            for step in range(max_steps):
                                inputs = observation_input(obs, task.language)
                                writer.append_data(inputs['observation/image'])
                                if not queue:
                                    if client:
                                        t0 = time.monotonic()
                                        response = client.infer(inputs)
                                        elapsed = time.monotonic() - t0
                                        raw = np.asarray(response['actions'])
                                        expected_index = result['chunks']
                                        assert response['request_index'] == expected_index
                                        processed = processor.process(raw, 1, method='reference')
                                        freespeed_one = processor.process(raw, 1, method='freespeed')
                                        assert np.array_equal(processed.actions, raw[:args.horizon])
                                        assert np.array_equal(freespeed_one.actions, raw[:args.horizon])
                                        result['identity_checks'] += 1
                                        infer_times.append(elapsed)
                                        np.savez_compressed(episode_dir / f'chunk_{expected_index:04d}.npz',
                                                            predicted_actions=raw, executed_prefix=processed.actions,
                                                            image=inputs['observation/image'], wrist_image=inputs['observation/wrist_image'],
                                                            state=inputs['observation/state'])
                                        record = {'index': expected_index, 'control_step': step, 'request_s': elapsed,
                                                  'server_timing': response.get('server_timing'), **processed.metadata(),
                                                  'reference_identity': True, 'freespeed_1x_identity': True}
                                        chunk_log.write(json.dumps(record) + '\n')
                                        chunk_log.flush()
                                        queue.extend(processed.actions)
                                        result['chunks'] += 1
                                    else:
                                        queue.append(np.array(DUMMY))
                                action = queue.popleft()
                                actions.append(action)
                                states.append(inputs['observation/state'])
                                result['above_clip_bound_steps'] += int(np.any(np.abs(action[:6]) > 1))
                                obs, _, done, _ = env.step(action.tolist())
                                result['steps'] = step + 1
                                if args.mode == 'evaluate' and done:
                                    result['success'] = bool(env.check_success())
                                    break
                            if args.mode == 'evaluate' and result['success'] is None:
                                result['success'] = bool(env.check_success())
                    finally:
                        writer.close()
                        result['wall_s'] = time.monotonic() - started
                        result['simulation_s'] = result['steps'] / 20
                        result['inference_total_s'] = sum(infer_times)
                        result['inference_median_s'] = float(np.median(infer_times)) if infer_times else None
                        np.savez_compressed(episode_dir / 'trajectory.npz', actions=actions, states=states, inference_s=infer_times)
                        (episode_dir / 'result.json').write_text(json.dumps(result, indent=2))
                    outcomes.append(result)
                    (output / 'summary.json').write_text(json.dumps({'status': 'running', 'episodes': outcomes}, indent=2))
                    print(json.dumps(result), flush=True)
            finally:
                env.close()
    except BaseException:
        (output / 'error.txt').write_text(traceback.format_exc())
        (output / 'summary.json').write_text(json.dumps({'status': 'failed', 'episodes': outcomes}, indent=2))
        raise
    finally:
        if client is not None:
            client._ws.close()
    summary = {'status': 'completed', 'mode': args.mode, 'episodes': outcomes,
               'successes': sum(e['success'] is True for e in outcomes) if client else None,
               'num_episodes': len(outcomes), 'identity_checks': sum(e['identity_checks'] for e in outcomes)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('LIBERO_RUN_COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()
