"""Supervise the frozen stage A run without changing its evaluation protocol."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result_files(output):
    return sorted(p for p in (output/'episodes').glob('*/*/*/*/result.json')
                  if '.interrupted_' not in str(p))


def progress_count(output, formal_count):
    """Preflight/probe commits count as activity, never as formal results."""
    return formal_count + sum(
        1 for phase in ('pilot', 'parallel_1', 'parallel_2', 'parallel_4')
        for path in (output/phase).glob('*/*/*/*/result.json')
        if '.interrupted_' not in str(path))


def audit(output, final=False):
    protocol = read(output/'protocol.json')
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if fingerprint != (output/'protocol.sha256').read_text().strip():
        raise ValueError('protocol hash mismatch')
    for name, expected in protocol['sources'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'frozen source changed: {name}')
    expected = {(j['suite'], j['task_id'], e, c['name']) for j in protocol['jobs']
                for e in j['episodes'] for c in protocol['conditions']}
    if len(expected) != protocol['planned_episodes']:
        raise ValueError('protocol grid size mismatch')
    records, groups, manifest, canaries = {}, {}, {}, set()
    for path in result_files(output):
        row = read(path)
        key = tuple(row[k] for k in ('suite', 'task_id', 'episode', 'condition'))
        if key not in expected or key in records or row['status'] != 'completed':
            raise ValueError(f'unexpected or duplicate committed result: {path}')
        if row['protocol_sha256'] != fingerprint or digest(path.parent/'trace.npz') != row['trace_sha256']:
            raise ValueError(f'committed result integrity failure: {path}')
        for name,expected_hash in row.get('artifact_sha256',{}).items():
            if digest(path.parent/name)!=expected_hash:
                raise ValueError(f'committed artifact integrity failure: {path.parent/name}')
        records[key] = row
        groups.setdefault(key[:3], []).append(row)
        canaries.add(row['inference_canary_sha256'])
        manifest[str(path.relative_to(output))] = digest(path)
    if len(canaries) > 1:
        raise ValueError('inference canary mismatch')
    for group in groups.values():
        if len({tuple(r[k] for k in ('initial_hash', 'initial_image_hash', 'initial_model_hash')) for r in group}) != 1:
            raise ValueError('paired initial inputs mismatch')
        for decoder in {r['decoder'] for r in group}:
            if len({r['first_prediction_sha256'] for r in group if r['decoder'] == decoder}) != 1:
                raise ValueError('paired first predictions mismatch')
    original = read(output/'resume_before.json', {'records': {}})
    for path, expected_hash in original['records'].items():
        if manifest.get(path) != expected_hash:
            raise ValueError(f'pre-restart committed result changed: {path}')
    for saved in (output/'watchdog').glob('audit_*.json'):
        for path, expected_hash in read(saved)['records'].items():
            if manifest.get(path) != expected_hash:
                raise ValueError(f'previously audited committed result changed: {path}')
    if final:
        if records.keys() != expected:
            raise ValueError(f'incomplete grid: {len(records)}/{len(expected)}')
        if read(output/'resume_acceptance.json', {}).get('status') != 'passed':
            raise ValueError('cross-restart acceptance is incomplete')
        analysis = read(output/'analysis.json', {})
        if (analysis.get('status') != 'completed' or not analysis.get('confidence_intervals_computed')
                or analysis.get('completed_episodes') != len(expected) or analysis.get('excluded_groups')):
            raise ValueError('final statistical analysis is incomplete')
        if protocol.get('analysis_kind')=='confirmation':
            if len(analysis.get('primary',[]))!=len(protocol['primary_comparisons']):
                raise ValueError('confirmation comparisons incomplete')
            if read(output/'selection.json',{}).get('status')!='frozen_before_confirmation':
                raise ValueError('confirmation candidates were not frozen')
        elif read(output/'candidates.json', {}).get('status') != 'frozen_from_development':
            raise ValueError('development candidates are not frozen')
        for name in ('preflight.json','parallel_equivalence.json','restart_validation.json','session_isolation.json'):
            if read(output/name,{}).get('status')!='passed':raise ValueError(f'missing acceptance: {name}')
        if protocol.get('backend')=='lerobot_pi05' and read(output/'timing_acceptance.json',{}).get('status')!='passed':
            raise ValueError('paper timing acceptance missing')
        for name in ('REPORT.md', 'scores.csv'):
            if not (output/name).is_file() or (output/name).stat().st_size == 0:
                raise ValueError(f'missing final artifact: {name}')
    return {'status': 'passed', 'time': time.time(), 'episodes': len(records),
            'planned_episodes': len(expected), 'final': final, 'records': manifest}


def owned_process(pid, script, output):
    if not isinstance(pid, int):
        return False
    try:
        proc = Path('/proc')/str(pid)
        if (proc/'stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            return False
        args = (proc/'cmdline').read_bytes().decode().split('\0')
        return str(ROOT/'scripts'/script) in args and str(output) in args
    except (FileNotFoundError, ProcessLookupError):
        return False


def runtime_processes(output):
    coordinator = read(output/'coordinator_launch.json', {})
    state = read(output/'status.json', {})
    candidates = [(coordinator.get('pid'), 'start_libero_stage.py'),
                  (state.get('pid'), 'run_libero_stage.py'),
                  (state.get('server_pid'), read(output/'protocol.json').get('server_script', 'serve_libero_main.py'))]
    candidates.extend((j['pid'], 'libero_next_worker.py') for j in state.get('active_jobs', []))
    return [(pid, script) for pid, script in candidates if owned_process(pid, script, output)]


def stop_runtime(output):
    targets = runtime_processes(output)
    for pid, script in targets:
        if owned_process(pid, script, output):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 60
    while any(owned_process(pid, script, output) for pid, script in targets) and time.monotonic() < deadline:
        time.sleep(.5)
    for pid, script in targets:
        if owned_process(pid, script, output):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def classify_failure(details, process_lost=False):
    """Only infrastructure failures may be retried; unknown errors stay visible."""
    hard = ('assertionerror', 'valueerror', 'mismatch', 'source changed', 'integrity',
            'unmatched initial', 'same-decoder', 'canary', 'less than 8 gib',
            'no space left', 'no such file', 'not finite', 'nan')
    lower = details.lower()
    if any(token in lower for token in hard):
        return 'requires_attention'
    transient = ('address already in use', 'connectionreseterror', 'brokenpipeerror',
                 'websockets.exceptions.connectionclosed', 'cuda out of memory',
                 'resource_exhausted', 'experiment server exited', 'model startup exceeded')
    if any(token in lower for token in transient) or (process_lost and not details):
        return 'retryable_infrastructure_failure'
    if 'job ' in lower and 'exceeded one hour' in lower:
        return 'retryable_infrastructure_failure'
    return 'requires_attention'


def failure_details(output, state, coordinator):
    parts = [state.get('error', ''), coordinator.get('error', '')]
    launch_time = (output/'launch.json').stat().st_mtime if (output/'launch.json').exists() else 0
    for path in list(output.glob('error_*.txt')) + list((output/'logs').glob('*.log')):
        if path.stat().st_mtime >= launch_time and path.is_file():
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 16000))
                tail = stream.read().decode(errors='replace')
            if 'Traceback' in tail or 'ERROR' in tail or 'Error:' in tail:
                parts.append(path.name + '\n' + tail)
    return '\n'.join(p for p in parts if p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8042)
    parser.add_argument('--max-retries', type=int, default=3)
    parser.add_argument('--stall-seconds', type=int, default=900)
    parser.add_argument('--interval', type=float, default=10)
    parser.add_argument('--retry-delay', type=float, default=30)
    args = parser.parse_args()
    output = args.output.resolve()
    folder = output/'watchdog'; folder.mkdir(exist_ok=True)
    lock = (folder/'lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ledger = read(folder/'retry_ledger.json', {'attempts': []})
    latest_progress = time.monotonic()
    previous_count = -1
    child = None

    def status(value, **extra):
        row = dict(status=value, time=datetime.now().astimezone().isoformat(), pid=os.getpid(),
                   retries_used=len(ledger['attempts']), max_retries=args.max_retries, **extra)
        save(folder/'status.json', row)
        return row

    def event(value):
        with (folder/'events.jsonl').open('a') as log:
            log.write(json.dumps(value) + '\n')
        print(json.dumps(value), flush=True)

    def attention(reason):
        event(status('requires_attention', reason=reason))
        (folder/'ATTENTION.md').write_text(f'实验需要检查，自动恢复已停止。\n\n{reason}\n')

    def signal_stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    save(folder/'launch.json', dict(pid=os.getpid(), argv=sys.argv, cwd=str(ROOT), source_sha256=digest(Path(__file__))))
    try:
        save(folder/f'audit_attach_{time.time_ns()}.json', audit(output))
        event(status('attached'))
        while True:
            if child is not None and child.poll() is not None:
                child.wait(); child = None
            state = read(output/'status.json', {})
            coordinator = read(output/'coordinator_status.json', {})
            processes = runtime_processes(output)
            files = result_files(output)
            activity = progress_count(output, len(files))
            if activity != previous_count:
                latest_progress = time.monotonic(); previous_count = activity
            running = state.get('status') in ('running', 'preflight', 'benchmarking_parallel')
            stalled = bool(processes) and running and time.monotonic() - latest_progress > args.stall_seconds
            if processes and not stalled:
                status('monitoring', runtime_status=state.get('status'), completed_episodes=len(files),
                       planned_episodes=read(output/'protocol.json')['planned_episodes'],
                       seconds_without_commits=round(time.monotonic()-latest_progress, 1),
                       processes=[pid for pid, _ in processes])
                time.sleep(args.interval)
                continue
            if not stalled and (state.get('status') == 'completed' or coordinator.get('status') == 'completed'):
                acceptance = audit(output, final=True)
                save(folder/'final_acceptance.json', acceptance)
                event(status('completed', completed_episodes=acceptance['episodes']))
                return 0
            if not stalled and coordinator.get('status') == 'stopped':
                event(status('stopped', reason='explicit coordinator stop; automatic restart suppressed'))
                return 0
            details = failure_details(output, state, coordinator)
            category = classify_failure(details, process_lost=state.get('status') in ('running', 'loading_model', 'checking_session_isolation'))
            if stalled:
                category = 'retryable_infrastructure_failure'
                details = f'No committed episode for {args.stall_seconds} seconds during {state.get("status")}'
                stop_runtime(output)
            if category != 'retryable_infrastructure_failure' or len(ledger['attempts']) >= args.max_retries:
                attention(f'{category}; retries={len(ledger["attempts"])}\n{details}')
                return 0
            stamp = str(time.time_ns())
            saved_audit = audit(output)
            save(folder/f'audit_before_retry_{stamp}.json', saved_audit)
            for name in ('status.json', 'coordinator_status.json', 'coordinator_launch.json'):
                if (output/name).exists():
                    (folder/f'{stamp}_{name}').write_bytes((output/name).read_bytes())
            attempt = dict(time=time.time(), reason=details, preserved_episodes=len(files))
            ledger['attempts'].append(attempt); save(folder/'retry_ledger.json', ledger)
            event(status('retrying', reason=details, completed_episodes=len(files)))
            time.sleep(min(args.retry_delay * len(ledger['attempts']), 60))
            with (output/'coordinator.log').open('a') as log:
                child = subprocess.Popen([sys.executable, str(ROOT/'scripts/start_libero_stage.py'),
                    '--output', str(output), '--port', str(args.port)], cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            latest_progress = time.monotonic()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        stop_runtime(output)
        event(status('stopped', reason='explicit watchdog stop; owned runtime stopped'))
        return 0
    except (ValueError, FileNotFoundError, KeyError) as error:
        stop_runtime(output)
        attention(str(error))
        return 0


if __name__ == '__main__':
    sys.exit(main())
