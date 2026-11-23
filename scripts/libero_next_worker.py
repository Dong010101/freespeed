"""Prepare a frozen matrix or execute one resumable task batch."""
import argparse
from collections import deque
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time
import traceback

import imageio.v2 as imageio
import numpy as np
import torch
from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy

from freespeed.libero_main import (MAX_STEPS, SUITES, atomic_json, conditions, digest,
                                  initial_signature, json_hash, ordered_conditions, pts_engine, pts_path,
                                  transform_chunk, trial_seed, validate_pair)
from freespeed.libero_reset import model_geometry, reset_environment
from freespeed.libero_consistency import capture_paired_start
from freespeed.libero_render import configure_rendering
from freespeed.libero_speed_limits import (configure_controller, pts_constraints, speed_conditions,
                                          speed_pts_engine, tracking_snapshot)
from run_libero import observation_input, prepare_paths

ROOT = Path(__file__).resolve().parents[1]


def source_paths():
    return [ROOT / p for p in ('freespeed/core.py', 'freespeed/libero_main.py', 'freespeed/libero_reset.py',
            'freespeed/libero_consistency.py', 'freespeed/libero_inference.py',
            'scripts/run_libero.py', 'scripts/libero_python.sh', 'scripts/libero_main_worker.py',
            'scripts/run_libero_main.py', 'scripts/serve_libero_main.py', 'scripts/analyze_libero_main.py',
            'scripts/check_libero_parallel.py',
            'freespeed/libero_speed_limits.py', 'scripts/analyze_libero_speed_limits.py',
            'freespeed/libero_render.py',
            '../pts/src/pts/core.py', '../pts/src/pts/paths.py',
            '../openpi/src/openpi/policies/policy.py', '../openpi/src/openpi/policies/policy_config.py',
            '../openpi/src/openpi/models/pi0.py', '../openpi/src/openpi/models/pi0_config.py',
            '../openpi/src/openpi/training/config.py', '../openpi/src/openpi/policies/libero_policy.py',
            '../openpi/src/openpi/transforms.py',
            'third_party/LIBERO/libero/libero/envs/env_wrapper.py',
            'third_party/LIBERO/libero/libero/envs/bddl_base_domain.py')]


def prepare(output, profile='development'):
    output.mkdir(parents=True, exist_ok=False)
    os.environ['LIBERO_CONFIG_PATH'] = str(output / 'libero_config')
    source = prepare_paths()
    from libero.libero import benchmark, get_libero_path
    tasks = []
    for suite in SUITES:
        instance = benchmark.get_benchmark_dict()[suite]()
        assert instance.n_tasks == 10
        for index in range(10):
            task = instance.get_task(index)
            initial = Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file
            bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
            states = torch.load(initial, map_location='cpu', weights_only=False)
            if len(states) < 50:
                raise ValueError(f'{suite}/{index} has only {len(states)} initial states')
            tasks.append({'suite': suite, 'task_id': index, 'task': task.name, 'prompt': task.language,
                          'bddl': str(bddl), 'bddl_sha256': digest(bddl), 'initial_file': str(initial),
                          'initial_sha256': digest(initial), 'available_states': len(states),
                          'max_steps': MAX_STEPS[suite]})
    sources = {str(p.resolve()): digest(p) for p in source_paths()}
    snapshot = output / 'source_snapshot'
    for p in source_paths():
        relative = p.resolve().relative_to(ROOT.parent)
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    checkpoint_manifest = ROOT / 'artifacts/libero_setup_20261118_220313/checkpoint_verified.json'
    checkpoint = json.loads(checkpoint_manifest.read_text())
    for f in checkpoint['files']:
        assert (Path(checkpoint['path']) / f['path']).stat().st_size == f['bytes']
    shutil.copy2(checkpoint_manifest, output / 'checkpoint_verified.json')
    speed_scan = profile == 'speed_limits'
    count = 5 if profile in ('development', 'speed_limits') else 50
    matrix = speed_conditions() if speed_scan else conditions(profile)
    all_tasks = tasks
    selected_ids = (0, 4, 8) if speed_scan else range(10)
    tasks = [t for t in tasks if t['task_id'] in selected_ids]
    jobs = [{'suite': s, 'task_id': t, 'episodes': list(range(start, start + 5))}
            for start in range(0, count, 5) for t in selected_ids for s in SUITES]
    # Balanced across suites early, then visit every task before the next five states.
    protocol = {'version': 3, 'profile': profile, 'run_id': output.name, 'controller': 'native OSC_POSE +/-1',
                'control_hz': 20, 'prediction_horizon': 10, 'execution_horizon': 8,
                'settle_steps': 10, 'injected_latency_steps': 0, 'initial_states': list(range(count)),
                'conditions': matrix, 'tasks': tasks, 'jobs': jobs,
                'preflight_jobs': [{'suite': s, 'task_id': 0, 'episodes': [49]} for s in SUITES] +
                                  [{'suite': 'libero_10', 'task_id': 3, 'episodes': [0]},
                                   {'suite': 'libero_goal', 'task_id': 3, 'episodes': [0]},
                                   {'suite': 'libero_10', 'task_id': 2, 'episodes': [2]},
                                   {'suite': 'libero_object', 'task_id': 3, 'episodes': [3]}],
                'parallel_check_jobs': [{'suite': s, 'task_id': 0, 'episodes': [49]} for s in SUITES],
                'planned_episodes': len(tasks) * count * len(matrix),
                'scene_reset': 'rebuild property samplers before each hard reset; strict state/model/two-camera pairing before inference',
                'initial_image_attempts': 3,
                'initial_image_recovery': 'same-seed hard reset before any inference; accept exact hash only; state/model mismatch stops immediately',
                'inference_backend': 'XLA autotune level 0; exclude nondeterministic ops; cuBLAS workspace :4096:8; persistent compilation cache; exact startup canary',
                'development_note': 'states 0-4 are development data; state 49 used in preflight; reserve 5-48 for later independent evaluation',
                'parallelism': 'independent environments; one shared serialized inference service with isolated per-worker RNG and decoder',
                'seed_formula': '7 + suite_index*100000 + task_id*1000 + initial_state_index',
                'pts_variant': 'native-bound d=0 adaptation; 10-step predictions, s=8; not PTS paper H=50/d>0',
                'pts_gripper': 'effective Panda sign commands; 2-12 ticks, max absolute two-finger qvel > 0.02',
                'sum_variant': 'fractional cumulative integration of 8-step prefix; keep exact final tail',
                'raw_policy_clipping': 'only PTS preclips native increments before integration; all methods use native final clipping',
                'video_policy': 'initial state 0 for every task/condition, plus every failed episode',
                'statistics': {'bootstrap_resamples': 20000, 'seed': 20261118,
                               'success_claim': 'paired difference CI lower bound >=0; no noninferiority margin',
                               'pairing': 'same suite, task, initial state and model seed',
                               'speedup': 'ratio of summed control steps on jointly successful pairs',
                               'throughput': 'all attempts including failures/timeouts; successes per 1000 steps',
                               'selection': 'report whole fixed grid; choosing best test rate is exploratory'},
                'checkpoint': checkpoint['path'], 'checkpoint_manifest_sha256': digest(checkpoint_manifest),
                'sources': sources,
                'commits': {n: subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip()
                            for n, p in [('freespeed', ROOT), ('pts', ROOT.parent / 'pts'),
                                         ('openpi', ROOT.parent / 'openpi'), ('libero', source)]},
                'versions': {name: importlib.metadata.version(name) for name in
                             ['numpy', 'scipy', 'torch', 'jax', 'jaxlib', 'mujoco', 'robosuite', 'bddl', 'gym']}}
    if speed_scan:
        protocol.update(version=5, controller='condition-specific +/-1 or +/-4; proportional output range',
                        auxiliary_tasks=all_tasks, analyzer='analyze_libero_speed_limits.py',
                        pts_variant='H=10 d=0 input-bound adaptation; NOT PTS paper H=50',
                        analysis_kind='development_scan', confirmation_states=list(range(20, 30)),
                        rendering='GL_DITHER disabled in each new native EGL context; no image edits',
                        selection_margin=0.02,
                        probe_conditions=[f'{g}__{name}' for g in ('native', 'wide') for name in
                                          ('reference_1x', 'freespeed_4x', 'pts_k_3x', 'pts_3x')])
        protocol['statistics']['selection'] = 'matched decoder; delta success >= -0.02, throughput >= reference; maximize actual speed; within 2% prefer lower cap'
        protocol['statistics']['success_claim'] = 'development only; noninferiority requires independent confirmation'
        protocol['parallel_check_jobs'] = [
            {'suite': suite, 'task_id': 0, 'episodes': [49],
             'condition_names': [f'{group}__{name}' for group in ('native', 'wide')]}
            for suite, name in zip(SUITES, ('reference_1x', 'pts_k_3x', 'freespeed_4x', 'pts_3x'))]
    atomic_json(output / 'protocol.json', protocol)
    (output / 'protocol.sha256').write_text(json_hash(protocol) + '\n')
    for name in ('freespeed', 'pts', 'openpi'):
        diff = subprocess.check_output(['git', '-C', str(ROOT.parent / name), 'diff'], text=True)
        (output / f'{name}_existing.diff').write_text(diff)
    print(json.dumps({'prepared': str(output), 'tasks': len(tasks), 'conditions': len(matrix),
                      'episodes': protocol['planned_episodes'], 'protocol_sha256': json_hash(protocol)}), flush=True)


def verify_protocol(output):
    protocol = json.loads((output / 'protocol.json').read_text())
    if json_hash(protocol) != (output / 'protocol.sha256').read_text().strip():
        raise ValueError('protocol changed')
    for name, expected in protocol['sources'].items():
        if digest(name) != expected:
            raise ValueError(f'source changed since freeze: {name}')
    return protocol


class Client(WebsocketClientPolicy):
    def infer(self, observation):
        self._ws.send(self._packer.pack({**observation, '_session_id': self.session_id}))
        response = self._ws.recv(timeout=60)
        if isinstance(response, str):
            raise RuntimeError(response)
        return msgpack_numpy.unpackb(response)


def run_episode(env, state, task, episode, condition, client, protocol, directory, paired=None, first_predictions=None):
    if protocol.get('backend') == 'lerobot_pi05':
        from freespeed.libero_paper_episode import run_paper_episode
        return run_paper_episode(env, state, task, episode, condition, client, protocol, directory, paired, first_predictions)
    directory.mkdir(parents=True, exist_ok=False)
    seed = trial_seed(task['suite'], task['task_id'], episode)
    import hashlib

    def capture():
        reset_environment(env, seed)
        if protocol['profile'] == 'speed_limits':
            configure_rendering(env)
        obs = env.set_init_state(state)
        for _ in range(protocol['settle_steps']):
            obs, _, _, _ = env.step([0.] * 6 + [-1.])
        initial = observation_input(obs, task['prompt'])
        geometry = model_geometry(env)
        sim_state = env.get_sim_state().copy()
        return {'obs': obs, 'initial': initial, 'geometry': geometry, 'sim_state': sim_state,
                'initial_hash': json_hash({'state': initial['observation/state'].tolist(), 'sim': sim_state.tolist()}),
                'initial_image_hash': hashlib.sha256(initial['observation/image'].tobytes() + initial['observation/wrist_image'].tobytes()).hexdigest(),
                'initial_model_hash': hashlib.sha256(b''.join(v.tobytes() for v in geometry.values())).hexdigest()}

    def save_initial(snapshot, path):
        initial = snapshot['initial']
        np.savez_compressed(path, benchmark_state=state, sim_state=snapshot['sim_state'],
                            state=initial['observation/state'], image=initial['observation/image'],
                            wrist_image=initial['observation/wrist_image'], **snapshot['geometry'])

    retries = []
    def record_mismatch(snapshot, attempt):
        save_initial(snapshot, directory / f'initial_mismatch_{attempt:02d}.npz')
        retries.append({'attempt': attempt, 'expected': paired, 'actual': initial_signature(snapshot)})
        atomic_json(directory / 'initial_retries.json', retries)

    snapshot, initial_attempts = capture_paired_start(capture, paired, record_mismatch,
                                                     protocol['initial_image_attempts'])
    obs, initial = snapshot['obs'], snapshot['initial']
    controller = env.robots[0].controller
    limit = condition.get('input_limit', 1.)
    controller_record = configure_controller(controller, limit)
    rendering_record = configure_rendering(env) if protocol['profile'] == 'speed_limits' else None
    initial_hash, image_hash, model_hash = initial_signature(snapshot)
    save_initial(snapshot, directory / 'initial.npz')
    reply = client.infer({'_run_id': protocol['run_id'], '_libero_reset_seed': seed, '_decoder': condition['decoder']})
    assert reply['reset'] and reply['decoder'] == condition['decoder']
    engine = speed_pts_engine(condition['rate'], limit) if condition['method'] == 'pts' else None
    queue = deque()
    actions, states, rates, raw_chunks, chunk_steps, requests, frames = [], [], [], [], [], [], []
    tracking, constraints = [], []
    chunks, clipped, identity = 0, 0, 0
    success = False
    started = time.monotonic()
    with (directory / 'chunks.jsonl').open('w') as events:
        for step in range(task['max_steps']):
            inputs = observation_input(obs, task['prompt'])
            frames.append(inputs['observation/image'])
            due = engine.request_due if engine else not queue
            if due:
                token = engine.begin_request() if engine else None
                t0 = time.monotonic()
                response = client.infer({**inputs, '_run_id': protocol['run_id']})
                requests.append(time.monotonic() - t0)
                assert response['request_index'] == chunks
                raw = np.asarray(response['actions'])
                assert raw.shape == (10, 7) and np.isfinite(raw).all()
                if chunks == 0:
                    first_prediction_hash = hashlib.sha256(raw.tobytes()).hexdigest()
                    np.savez_compressed(directory / 'first_prediction.npz', actions=raw)
                    if first_predictions is not None:
                        expected = first_predictions.setdefault(condition['decoder'], raw.copy())
                        if not np.array_equal(expected, raw):
                            np.savez_compressed(directory / 'prediction_mismatch.npz', expected=expected, actual=raw)
                            raise RuntimeError(f'same-decoder initial predictions differ: max_abs={np.max(np.abs(expected-raw))}')
                raw_chunks.append(raw)
                chunk_steps.append(step)
                if protocol['profile'] == 'speed_limits' and any(p.startswith('parallel_') for p in directory.parts):
                    np.savez_compressed(directory / f'input_{chunks:04d}.npz',
                                        image=inputs['observation/image'], wrist=inputs['observation/wrist_image'],
                                        state=inputs['observation/state'])
                for method in ('reference', 'freespeed'):
                    assert np.array_equal(transform_chunk(raw, method, 1).actions, raw[:8])
                identity += 1
                record = {'index': chunks, 'control_step': step, 'request_s': requests[-1],
                          'decode_wall_s': response['decode_wall_s'], 'identity_checks_passed': True}
                record['input_sha256'] = {k: hashlib.sha256(np.asarray(inputs[k]).tobytes()).hexdigest()
                                           for k in ('observation/image', 'observation/wrist_image', 'observation/state')}
                if engine:
                    consumed = engine.accept(token, pts_path(raw))
                    assert consumed == 0  # d=0; inference does not advance simulation.
                    record.update({'entry_progress': consumed, 'native_clipped_components': int(np.sum(np.abs(raw[:, :6]) > 1))})
                else:
                    processed = transform_chunk(raw, condition['method'], condition['rate'])
                    queue.extend(processed.actions)
                    record.update(processed.metadata())
                events.write(json.dumps(record) + '\n')
                chunks += 1
            if engine:
                speeds = env.sim.data.qvel[env.robots[0]._ref_gripper_joint_vel_indexes]
                cmd = engine.step(gripper_speed=float(np.max(np.abs(speeds))))
                action = np.r_[cmd.arm, cmd.gripper]
                assert np.max(np.abs(action[:6])) <= limit + 1e-9
                rates.append([cmd.rate, cmd.start, cmd.end, float(cmd.gripper_window)])
                if protocol['profile'] == 'speed_limits':
                    constraints.append(pts_constraints(engine, cmd))
            else:
                action = queue.popleft()
                rates.append([condition['rate'], 0., 0., 0.])
            assert action.shape == (7,) and np.isfinite(action).all()
            actions.append(action)
            states.append(inputs['observation/state'])
            clipped += int(np.any(np.abs(action[:6]) > limit))
            obs, _, done, _ = env.step(action.tolist())
            if protocol['profile'] == 'speed_limits':
                tracking.append(tracking_snapshot(env))
            if done:
                success = bool(env.check_success())
                if not success:
                    raise RuntimeError('environment ended without success before protocol timeout')
                break
    success = bool(env.check_success())
    frames.append(observation_input(obs, task['prompt'])['observation/image'])
    wall = time.monotonic() - started
    np.savez_compressed(directory / 'trace.npz', actions=np.asarray(actions),
                        effective_arm_actions=np.clip(np.asarray(actions)[:, :6], -limit, limit),
                        states=np.asarray(states), rates=np.asarray(rates),
                        predictions=np.asarray(raw_chunks), chunk_control_steps=np.asarray(chunk_steps),
                        inference_s=np.asarray(requests))
    if tracking:
        np.savez_compressed(directory / 'tracking.npz', **{k: np.asarray([r[k] for r in tracking]) for k in tracking[0]})
        atomic_json(directory / 'constraints.json', constraints)
    from freespeed.libero_paper_episode import needs_video
    video = needs_video(directory, condition, success)
    if video:
        imageio.mimwrite(directory / 'rollout.mp4', frames, fps=20)
    else:
        imageio.imwrite(directory / 'final.png', frames[-1])
    record = {'status': 'completed', 'suite': task['suite'], 'task_id': task['task_id'],
              'task': task['task'], 'episode': episode, 'seed': seed, 'condition': condition['name'],
              'method': condition['method'], 'decoder': condition['decoder'], 'rate': condition['rate'],
              'success': success, 'termination': 'success' if success else 'timeout',
              'steps': len(actions), 'simulation_s': len(actions) / 20, 'wall_s': wall,
              'inference_s': float(sum(requests)), 'chunks': chunks, 'identity_checks': identity,
              'clipped_steps': clipped, 'above_native_steps': int(np.sum(np.any(np.abs(np.asarray(actions)[:, :6]) > 1, axis=1))),
              'controller_group': condition.get('controller_group', 'native'),
              'controller': controller_record, 'video': video, 'initial_hash': initial_hash,
              'rendering': rendering_record,
              'initial_image_hash': image_hash, 'initial_model_hash': model_hash,
              'initial_capture_attempts': initial_attempts,
              'inference_canary_sha256': client.get_server_metadata()['inference_canary_sha256'],
              'first_prediction_sha256': first_prediction_hash,
              'protocol_sha256': json_hash(protocol),
              'trace_sha256': digest(directory / 'trace.npz'),
              'initial_file_sha256': task['initial_sha256']}
    record['artifact_sha256']={p.name:digest(p) for p in directory.iterdir() if p.is_file()}
    atomic_json(directory / 'result.json', record)  # Written last: commit marker for resume.
    return record


def run_job(output, job_index, port, pilot, probe_tag=None):
    protocol = verify_protocol(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(output / 'libero_config')
    prepare_paths()
    from libero.libero.envs import OffScreenRenderEnv
    job = protocol['parallel_check_jobs' if probe_tag else 'preflight_jobs' if pilot else 'jobs'][job_index]
    kind = f'parallel_{probe_tag}' if probe_tag else 'pilot' if pilot else 'main'
    matrix = [c for c in protocol['conditions'] if not probe_tag or
              (c['name'] in job.get('condition_names', protocol['probe_conditions']) if 'probe_conditions' in protocol else c['method'] == 'reference')]
    task = next(t for t in protocol.get('auxiliary_tasks', protocol['tasks']) if (t['suite'], t['task_id']) == (job['suite'], job['task_id']))
    assert digest(task['bddl']) == task['bddl_sha256'] and digest(task['initial_file']) == task['initial_sha256']
    states = torch.load(task['initial_file'], map_location='cpu', weights_only=False)
    client = Client('127.0.0.1', port)
    client.session_id = f'{kind}:{job_index}'
    assert client.get_server_metadata()['run_id'] == protocol['run_id']
    env = OffScreenRenderEnv(bddl_file_name=task['bddl'], camera_heights=256, camera_widths=256)
    location = output / ('episodes' if kind == 'main' else kind) / task['suite'] / f"task_{task['task_id']:02d}"
    try:
        completed_in_job = 0
        for episode in job['episodes']:
            paired = None
            first_predictions = {}
            for condition in ordered_conditions(matrix, task['suite'], task['task_id'], episode):
                directory = location / f'episode_{episode:03d}' / condition['name']
                result_file = directory / 'result.json'
                if result_file.exists():
                    result = json.loads(result_file.read_text())
                    assert result['protocol_sha256'] == json_hash(protocol)
                    assert result['trace_sha256'] == digest(directory / 'trace.npz')
                    with np.load(directory / 'trace.npz') as trace:
                        first = trace['predictions'][0]
                    expected = first_predictions.setdefault(condition['decoder'], first)
                    assert np.array_equal(expected, first)
                    assert result['inference_canary_sha256'] == client.get_server_metadata()['inference_canary_sha256']
                else:
                    if shutil.disk_usage(output).free < 8 * 1024 ** 3:
                        raise RuntimeError('less than 8 GiB free; checkpoint retained')
                    if directory.exists():
                        archived = directory.with_name(directory.name + f'.interrupted_{time.time_ns()}')
                        directory.rename(archived)
                    try:
                        result = run_episode(env, states[episode], task, episode, condition, client, protocol, directory,
                                             paired, first_predictions)
                    except BaseException:
                        if directory.exists():
                            (directory / 'error.txt').write_text(traceback.format_exc())
                        raise
                validate_pair(result, paired)
                paired = initial_signature(result)
                completed_in_job += 1
                progress_dir = output / f'{kind}_progress'
                progress_dir.mkdir(exist_ok=True)
                atomic_json(progress_dir / f'{job_index:04d}.json', {'pilot': pilot, 'job_index': job_index,
                            'completed_in_job': completed_in_job, 'suite': task['suite'],
                            'task_id': task['task_id'], 'episode': episode, 'condition': condition['name']})
                print(json.dumps({k: result[k] for k in ['suite', 'task_id', 'episode', 'condition', 'success', 'steps']}), flush=True)
        marker = output / ('jobs' if kind == 'main' else f'{kind}_jobs') / f'{job_index:04d}.json'
        marker.parent.mkdir(exist_ok=True)
        atomic_json(marker, {'status': 'completed', 'job': job, 'conditions': len(matrix)})
    finally:
        env.close()
        client._ws.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--profile', choices=('development', 'full', 'speed_limits'), default='development')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--probe-tag', choices=('1', '2', '4'))
    parser.add_argument('--job-index', type=int, default=0)
    parser.add_argument('--port', type=int, default=8042)
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    if args.prepare:
        raise ValueError('Use prepare_libero_stage.py; inherited A preparer is disabled for followup stages')
    else:
        run_job(args.output.resolve(), args.job_index, args.port, args.pilot, args.probe_tag)


if __name__ == '__main__':
    main()
