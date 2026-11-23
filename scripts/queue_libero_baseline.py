"""Wait for the shared GPU to become idle, then run and clean up this baseline only."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def gpu_state():
    query = ['nvidia-smi', '-i', '0', '--format=csv,noheader,nounits']
    pids = subprocess.check_output(query + ['--query-compute-apps=pid'], text=True).strip().splitlines()
    free, utilization = map(int, subprocess.check_output(
        query + ['--query-gpu=memory.free,utilization.gpu'], text=True).strip().split(','))
    return {'compute_pids': pids, 'free_mib': free, 'utilization_percent': utilization}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-manifest', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8041)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    children = []
    log_handles = []

    def status(state, **extra):
        record = {'status': state, 'pid': os.getpid(), 'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  'output': str(output), **extra}
        temporary = output / 'status.json.tmp'
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(output / 'status.json')
        print(json.dumps(record), flush=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    def launch(command, log_name):
        handle = (output / log_name).open('w')
        log_handles.append(handle)
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        children.append(process)
        return process

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    (output / 'launch.json').write_text(json.dumps({'argv': sys.argv, 'cwd': str(ROOT), 'pid': os.getpid(),
        'gpu_start_condition': 'no compute processes on GPU 0, >=18000 MiB free, utilization <=20% for 3 checks',
        'stop_command': f'kill -TERM {os.getpid()}', 'port': args.port}, indent=2))
    try:
        while not args.checkpoint_manifest.exists():
            status('waiting_checkpoint', manifest=str(args.checkpoint_manifest))
            time.sleep(30)
        checkpoint = json.loads(args.checkpoint_manifest.read_text())
        checkpoint_path = Path(checkpoint['path'])
        for item in checkpoint['files']:
            assert (checkpoint_path / item['path']).stat().st_size == item['bytes'], item['path']
        (output / 'checkpoint_verified.json').write_text(json.dumps(checkpoint, indent=2))
        idle = 0
        while idle < 3:
            gpu = gpu_state()
            idle = idle + 1 if not gpu['compute_pids'] and gpu['free_mib'] >= 18000 and gpu['utilization_percent'] <= 20 else 0
            status('waiting_gpu', gpu=gpu, consecutive_idle_checks=idle)
            if idle < 3:
                time.sleep(30)
        with socket.socket() as check:
            check.bind(('127.0.0.1', args.port))
        launcher = ['bash', str(ROOT / 'scripts/libero_python.sh')]
        server = launch(launcher + [str(ROOT / 'scripts/serve_libero.py'), '--checkpoint', str(checkpoint_path),
                                    '--port', str(args.port)], 'server.log')
        status('loading_model', server_pid=server.pid)
        deadline = time.monotonic() + 900
        while 'LIBERO_POLICY_READY ' not in (output / 'server.log').read_text(errors='replace'):
            if server.poll() is not None:
                raise RuntimeError(f'Policy server exited {server.returncode}; inspect server.log')
            if time.monotonic() > deadline:
                raise TimeoutError('Model did not become ready within 900 seconds')
            time.sleep(5)
        client = launch(launcher + [str(ROOT / 'scripts/run_libero.py'), '--suite', 'libero_spatial',
                                    '--task-ids', '0', '1', '2', '--episodes-per-task', '2', '--horizon', '8',
                                    '--seed', '7', '--port', str(args.port), '--output', str(output / 'rollouts')],
                        'evaluation.log')
        status('evaluating', server_pid=server.pid, evaluation_pid=client.pid)
        if client.wait() != 0:
            raise RuntimeError('Baseline evaluation failed; inspect evaluation.log')
        summary = json.loads((output / 'rollouts/summary.json').read_text())
        assert summary['status'] == 'completed' and summary['num_episodes'] == 6
        lines = ['# LIBERO / pi05 1x baseline', '',
                 f"Completed: {summary['successes']}/{summary['num_episodes']} successful episodes.",
                 f"Identity checks: {summary['identity_checks']} model chunks; reference and FreeSpeed 1x both preserve the original prefix.", '',
                 '| Task | Initial state | Success | Steps | Simulation seconds | Wall seconds |',
                 '| --- | --- | --- | --- | --- | --- |']
        for episode in summary['episodes']:
            lines.append(f"| {episode['task_id']} | {episode['initial_state_index']} | {episode['success']} | {episode['steps']} | {episode['simulation_s']:.2f} | {episode['wall_s']:.2f} |")
        lines += ['', 'This is a six-episode integration check, not a benchmark-wide success-rate estimate.',
                  'Native 20 Hz OSC, default action clipping, H=8, 10-step frozen pi05_libero sampler.',
                  'Simulation pauses during synchronous inference. No hardware or speedup claim is made.',
                  'See rollouts/manifest.json, per-episode result.json, videos, and chunk NPZ files.']
        (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
        status('completed', successes=summary['successes'], episodes=6, identity_checks=summary['identity_checks'])
    except KeyboardInterrupt:
        status('cancelled')
        return 130
    except Exception:
        (output / 'error.txt').write_text(traceback.format_exc())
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
        for handle in log_handles:
            handle.close()
        (output / 'cleanup.json').write_text(json.dumps({'children': [{'pid': p.pid, 'returncode': p.poll()} for p in children]}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
