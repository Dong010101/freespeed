"""Start stage A, exercise a real resume, then finish its frozen grid."""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2)); temp.replace(path)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_for_port_release(port, timeout_s=180, poll_s=1, report=None):
    """Wait for the frozen supervisor's non-reusing bind probe to succeed.

    A closed server can leave TCP TIME_WAIT entries after all its processes exit.
    Use the same bind semantics as the supervisor, and never evict a listener.
    """
    started = time.monotonic()
    while True:
        try:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', port))
            return {'port': port, 'waited_s': time.monotonic() - started}
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            elapsed = time.monotonic() - started
            if elapsed >= timeout_s:
                raise TimeoutError(f'port {port} remains unavailable after {timeout_s}s; no process was interrupted') from error
            if report is not None:
                report(elapsed)
            time.sleep(min(poll_s, timeout_s - elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8042)
    a = parser.parse_args(); out = a.output.resolve()
    lock = (out/'coordinator.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    child = None
    command = ['bash', str(ROOT/'scripts/libero_python.sh'), str(ROOT/'scripts/run_libero_stage.py'),
               '--output', str(out), '--port', str(a.port)]
    def stop(signum, frame): raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    history = out/'coordinator_history'/str(time.time_ns())
    history.mkdir(parents=True)
    for name in ('coordinator_launch.json', 'coordinator_status.json'):
        if (out/name).exists():
            (history/name).write_bytes((out/name).read_bytes())
    save(out/'coordinator_launch.json', dict(pid=os.getpid(), cwd=str(ROOT), argv=sys.argv,
         port=a.port, stop_command=f'kill -TERM {os.getpid()}', source_sha256=checksum(Path(__file__))))
    def launch_supervisor(log, extra=()):
        readiness = wait_for_port_release(a.port, report=lambda elapsed: save(
            out/'coordinator_status.json', dict(status='waiting_port', stage=json.loads((out/'protocol.json').read_text()).get('stage', 'followup'),
                port=a.port, waited_s=elapsed, pid=os.getpid(), time=time.time())))
        save(history/f'port_ready_{time.time_ns()}.json', readiness)
        save(out/'coordinator_status.json', dict(status='running', stage=json.loads((out/'protocol.json').read_text()).get('stage', 'followup'),
             pid=os.getpid(), time=time.time()))
        return subprocess.Popen(command+list(extra), cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    manifest = out/'resume_before.json'
    try:
        if not manifest.exists():
            with (out/'supervisor.log').open('a') as log:
                child = launch_supervisor(log, ['--stop-after-episodes','12'])
                result = child.wait()
            if result != 130:
                raise RuntimeError(f'controlled-stop supervisor exited {result}')
            paths = sorted((out/'episodes').glob('*/*/*/*/result.json'))
            if len(paths) < 12: raise RuntimeError('controlled stop before required committed records')
            records = {str(p.relative_to(out)): checksum(p) for p in paths if '.interrupted_' not in str(p)}
            save(manifest, dict(records=records, supervisor_pid=child.pid, time=time.time()))
        before = json.loads(manifest.read_text())
        with (out/'supervisor.log').open('a') as log:
            child = launch_supervisor(log)
            while child.poll() is None:
                if not (out/'resume_acceptance.json').exists():
                    for path, expected in before['records'].items():
                        if checksum(out/path) != expected: raise RuntimeError(f'committed result changed: {path}')
                    protocol = json.loads((out/'protocol.json').read_text())
                    groups = {}
                    for p in (out/'episodes').glob('*/*/*/*/result.json'):
                        if '.interrupted_' in str(p): continue
                        r=json.loads(p.read_text())
                        groups.setdefault((r['suite'],r['task_id'],r['episode']),[]).append(r)
                    full = [g for g in groups.values() if len(g)==len(protocol['conditions'])]
                    if full and sum(map(len,groups.values())) > len(before['records']):
                        for group in full:
                            assert len({tuple(r[k] for k in ('initial_hash','initial_image_hash','initial_model_hash')) for r in group}) == 1
                            for decoder in {r['decoder'] for r in group}:
                                assert len({r['first_prediction_sha256'] for r in group if r['decoder']==decoder}) == 1
                        save(out/'resume_acceptance.json', dict(status='passed', preserved_records=len(before['records']),
                             completed_groups=len(full), supervisor_pids=[before['supervisor_pid'],child.pid],
                             criterion='committed hashes unchanged; complete cross-restart groups match initial state/images and first prediction by decoder',time=time.time()))
                time.sleep(5)
            if child.returncode: raise RuntimeError(f'resumed supervisor exited {child.returncode}')
        save(out/'coordinator_status.json',dict(status='completed',stage=json.loads((out/'protocol.json').read_text()).get('stage', 'followup'),time=time.time()))
    except KeyboardInterrupt:
        save(out/'coordinator_status.json',dict(status='stopped',stage=json.loads((out/'protocol.json').read_text()).get('stage', 'followup'),time=time.time()))
        return 130
    except Exception as e:
        save(out/'coordinator_status.json',dict(status='failed',stage=json.loads((out/'protocol.json').read_text()).get('stage', 'followup'),error=repr(e),time=time.time()))
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=90)
    return 0


if __name__ == '__main__': sys.exit(main())
