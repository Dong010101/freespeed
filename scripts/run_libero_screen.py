"""Resumable native-LIBERO supervisor with measured, isolated environment concurrency."""
import argparse
from collections import deque
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

from freespeed.libero_main import atomic_json, digest, json_hash

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8042)
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--stop-after-episodes', type=int, default=0,
                        help='Controlled resume acceptance stop; committed episodes are retained.')
    args = parser.parse_args()
    output = args.output.resolve()
    protocol = json.loads((output / 'protocol.json').read_text())
    assert json_hash(protocol) == (output / 'protocol.sha256').read_text().strip()
    for path, expected in protocol['sources'].items():
        if digest(path) != expected:
            raise ValueError(f'source changed since freeze: {path}')
    lock = (output / 'supervisor.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)
    children, handles = [], []
    launch = ['bash', str(ROOT / 'scripts/libero_python.sh')]
    started = time.monotonic()
    server = None

    def main_progress():
        total = 0
        for index, job in enumerate(protocol['jobs']):
            if (output / 'jobs' / f'{index:04d}.json').exists():
                total += len(job['episodes']) * len(protocol['conditions'])
            else:
                path = output / 'main_progress' / f'{index:04d}.json'
                if path.exists():
                    total += json.loads(path.read_text())['completed_in_job']
        return total

    def status(state, **extra):
        record = {'status': state, 'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  'pid': os.getpid(), 'run_id': protocol['run_id'], 'planned_episodes': protocol['planned_episodes'],
                  'completed_episodes': main_progress(), 'elapsed_s': time.monotonic() - started, **extra}
        atomic_json(output / 'status.json', record)
        print(json.dumps(record), flush=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    def spawn(command, log):
        handle = log.open('a')
        handles.append(handle)
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, 'LIBERO_PYTHON': protocol['python']})
        children.append(process)
        return process

    def auxiliary(script, suffix='', extra=(), timeout=3600):
        process = spawn(launch + [str(ROOT / 'scripts' / script), '--output', str(output), *extra],
                        logs / f'{Path(script).stem}{suffix}_{stamp}.log')
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f'{script} exceeded {timeout} seconds')
            if server is not None and server.poll() is not None:
                raise RuntimeError('experiment server exited')
            time.sleep(0.5)
        if process.returncode:
            raise RuntimeError(f'{script} failed; see {logs}')

    def execute_jobs(indices, workers, kind='main'):
        marker_dir = output / ('jobs' if kind == 'main' else f'{kind}_jobs')
        pending = deque(i for i in indices if not (marker_dir / f'{i:04d}.json').exists())
        active = {}
        last_status = 0
        finished = 0
        retries = {}
        batch_started = time.monotonic()
        fresh = len(pending) == len(indices)
        while pending or active:
            if server.poll() is not None:
                raise RuntimeError('experiment server exited')
            while pending and len(active) < workers:
                index = pending.popleft()
                extra = ['--pilot'] if kind == 'pilot' else ['--probe-tag', kind.split('_')[1]] if kind.startswith('parallel_') else []
                command = launch + [str(ROOT / 'scripts/libero_screen_worker.py'), '--output', str(output),
                                    '--port', str(args.port), '--job-index', str(index), *extra]
                process = spawn(command, logs / f'{kind}_{index:04d}_{stamp}.log')
                active[index] = (process, time.monotonic())
            for index, (process, begin) in list(active.items()):
                if time.monotonic() - begin > 3600:
                    raise TimeoutError(f'{kind} job {index} exceeded one hour')
                if process.poll() is not None:
                    if process.returncode != 0 or not (marker_dir / f'{index:04d}.json').exists():
                        retries[index] = retries.get(index, 0) + 1
                        if retries[index] > 2:
                            raise RuntimeError(f'{kind} job {index} failed after bounded retries; see worker log')
                        atomic_json(output / f'{kind}_retry_{index:04d}_{stamp}.json', dict(attempts=retries[index], returncode=process.returncode, policy='retain completed episodes and archive interrupted attempts'))
                        del active[index]
                        pending.appendleft(index)
                        continue
                    del active[index]
                    finished += 1
                    if kind == 'main' and finished % 4 == 0:
                        auxiliary(protocol.get('analyzer', 'analyze_libero_main.py'), suffix=f'_{finished}', timeout=300)
            if kind == 'main' and args.stop_after_episodes and main_progress() >= args.stop_after_episodes:
                raise KeyboardInterrupt('controlled resume acceptance stop')
            if time.monotonic() - last_status >= 10:
                status('running' if kind == 'main' else 'preflight' if kind == 'pilot' else 'benchmarking_parallel',
                       server_pid=server.pid, workers=workers, phase=kind,
                       active_jobs=[{'job_index': i, 'pid': p.pid} for i, (p, _) in active.items()])
                last_status = time.monotonic()
            if pending or active:
                time.sleep(1)
        n_conditions = len(protocol.get('probe_conditions', [c for c in protocol['conditions'] if c['method'] == 'reference']))
        n_episodes = sum(len(protocol['parallel_check_jobs'][i]['episodes']) *
                         len(protocol['parallel_check_jobs'][i].get('condition_names', [None]*n_conditions)) for i in indices) if kind.startswith('parallel_') else 0
        return {'workers': workers, 'wall_s': time.monotonic() - batch_started,
                'fresh_measurement': fresh, 'episodes': n_episodes}

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    atomic_json(output / 'launch.json', {'pid': os.getpid(), 'cwd': str(ROOT), 'argv': sys.argv,
                'port': args.port, 'stop_command': f'kill -TERM {os.getpid()}',
                'resume_command': f'python scripts/run_libero_screen.py --output {output} --port {args.port}',
                'ownership': 'only server and workers launched by this supervisor; other services are untouched'})
    try:
        idle = 0
        while idle < 3:
            values = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            free, utilization = map(int, values.strip().split(','))
            idle = idle + 1 if free >= 14000 and utilization <= 20 else 0
            status('waiting_gpu', free_mib=free, utilization=utilization, consecutive_checks=idle)
            if idle < 3:
                time.sleep(10)
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', args.port))
        def start_server(label):
            server_log = logs / f'server_{label}_{stamp}.log'
            process = spawn(launch + [str(ROOT / 'scripts' / protocol['server_script']), '--checkpoint', protocol['checkpoint'],
                                     '--output', str(output), '--port', str(args.port), '--run-id', protocol['run_id']], server_log)
            status('loading_model', server_pid=process.pid, phase=label)
            deadline = time.monotonic() + 900
            last_status = time.monotonic()
            while 'LIBERO_MAIN_READY ' not in server_log.read_text(errors='replace'):
                if process.poll() is not None:
                    raise RuntimeError(f'server exited {process.returncode}: {server_log}')
                if time.monotonic() > deadline:
                    raise TimeoutError('model startup exceeded 900 seconds')
                if time.monotonic() - last_status > 20:
                    status('loading_model', server_pid=process.pid, phase=label)
                    last_status = time.monotonic()
                time.sleep(3)
            return process

        server = start_server('initial')
        if not (output / 'restart_validation.json').exists():
            first = json.loads((output / 'server_metadata.json').read_text())
            first_pid = server.pid
            status('checking_server_restart', server_pid=server.pid)
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=30)
            server = start_server('restart')
            second = json.loads((output / 'server_metadata.json').read_text())
            assert second['inference_canary']['status'] == 'matched'
            assert first['inference_canary_sha256'] == second['inference_canary_sha256']
            atomic_json(output / 'restart_validation.json', {'status': 'passed',
                        'server_pids': [first_pid, server.pid], 'backend': second['backend'],
                        'canary_sha256': second['inference_canary_sha256'],
                        'criterion': 'separate server processes; full decoder canary predictions bitwise identical'})

        status('checking_session_isolation', server_pid=server.pid)
        auxiliary('check_libero_screen.py', extra=['--port', str(args.port)])
        timing_path = output / 'parallel_performance.json'
        measurements = json.loads(timing_path.read_text())['measurements'] if timing_path.exists() else {}
        for workers in (1, 2):
            measurement = execute_jobs(list(range(len(protocol['parallel_check_jobs']))), workers, kind=f'parallel_{workers}')
            if str(workers) not in measurements:
                measurements[str(workers)] = measurement
                atomic_json(timing_path, {'measurements': measurements})
        auxiliary('check_libero_screen.py', suffix='_trajectories', extra=['--trajectories'])
        # Prefer fewer environments if wall times differ by less than 5%.
        valid = [v for v in measurements.values() if v['fresh_measurement']]
        best = min((v['wall_s'] for v in valid), default=None)
        workers = min((v['workers'] for v in valid if v['wall_s'] <= best * 1.05), default=2)
        atomic_json(timing_path, {'measurements': measurements, 'selected_workers': workers,
                    'selection': 'fastest measured end-to-end throughput; prefer fewer workers within 5%',
                    'note': 'fixed control episodes per setting, includes worker startup; inference remains serialized'})
        execute_jobs(list(range(len(protocol['preflight_jobs']))), workers, kind='pilot')
        auxiliary('check_libero_screen.py',suffix='_preflight',extra=['--preflight'])
        atomic_json(output / 'preflight.json', {'status': 'passed',
                    'episodes': sum(len(j['episodes']) for j in protocol['preflight_jobs']) * len(protocol['conditions']),
                    'workers': workers, 'checks': ['all four suites', 'all conditions', 'previous cabinet reset failure',
                    'finite commands', 'paired state/model/images before inference', 'per-chunk 1x identity',
                    'registered controller bounds and unit mapping', 'session isolation', '1/2 worker trajectory equivalence'],
                    'note': 'successes and failures are valid outcomes; preflight and timing probes excluded from main statistics'})
        if args.pilot_only:
            status('pilot_completed', workers=workers)
            return 0
        execute_jobs(list(range(len(protocol['jobs']))), workers)
        status('analyzing', workers=workers)
        auxiliary(protocol.get('analyzer', 'analyze_libero_main.py'), suffix='_final', extra=['--final'], timeout=600)
        status('completed', workers=workers)
    except KeyboardInterrupt:
        status('stopped', note='committed episodes retained; resume with the same output directory')
        return 130
    except Exception:
        (output / f'error_{stamp}.txt').write_text(traceback.format_exc())
        status('failed', error=traceback.format_exc().splitlines()[-1])
        return 1
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for handle in handles:
            handle.close()
        atomic_json(output / f'cleanup_{stamp}.json', {'children': [{'pid': p.pid, 'returncode': p.poll()} for p in children]})
    return 0


if __name__ == '__main__':
    sys.exit(main())
