"""Recovery must preserve completed trials, including policy failures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    'watchdog', Path(__file__).parents[1]/'scripts/watch_libero_speed_limits.py')
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


@pytest.mark.parametrize('error', [
    'OSError: [Errno 98] Address already in use',
    'websockets.exceptions.ConnectionClosedError: no close frame received',
    'RuntimeError: experiment server exited',
    'TimeoutError: main job 3 exceeded one hour',
])
def test_infrastructure_failure_can_retry(error):
    assert watch.classify_failure(error) == 'retryable_infrastructure_failure'


@pytest.mark.parametrize('error', [
    'same-decoder initial predictions differ; ConnectionResetError',
    'AssertionError: paired images mismatch',
    'ValueError: source changed since freeze',
    'RuntimeError: less than 8 GiB free; checkpoint retained',
    'RuntimeError: unexplained failure',
])
def test_quality_resource_and_unknown_errors_stop(error):
    assert watch.classify_failure(error) == 'requires_attention'


def create_run(output):
    p = dict(sources={}, jobs=[dict(suite='suite', task_id=0, episodes=[0, 1])],
             conditions=[dict(name='baseline')], planned_episodes=2)
    fingerprint = hashlib.sha256(json.dumps(p, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    watch.save(output/'protocol.json', p)
    (output/'protocol.sha256').write_text(fingerprint)
    (output/'watchdog').mkdir()
    for episode in (0, 1):
        folder = output/f'episodes/suite/task_00/episode_{episode:03d}/baseline'
        folder.mkdir(parents=True)
        trace = folder/'trace.npz'; trace.write_bytes(b'unchanged trajectory')
        row = dict(suite='suite', task_id=0, episode=episode, condition='baseline', status='completed',
                   success=episode == 0, termination='success' if episode == 0 else 'timeout',
                   protocol_sha256=fingerprint, trace_sha256=watch.digest(trace),
                   inference_canary_sha256='constant', initial_hash='state', initial_image_hash='image',
                   initial_model_hash='model', decoder='decoder', first_prediction_sha256='prediction')
        watch.save(folder/'result.json', row)
    return watch.result_files(output)


def test_final_audit_counts_failures_and_requires_complete_grid_and_analysis(tmp_path):
    files = create_run(tmp_path)
    assert watch.audit(tmp_path)['episodes'] == 2
    watch.save(tmp_path/'resume_acceptance.json', {'status': 'passed'})
    with pytest.raises(ValueError, match='statistical analysis'):
        watch.audit(tmp_path, final=True)
    watch.save(tmp_path/'analysis.json', dict(status='completed', confidence_intervals_computed=True,
               completed_episodes=2, excluded_groups=[]))
    watch.save(tmp_path/'candidates.json', dict(status='frozen_from_development'))
    for name in ['REPORT.md', 'scores.csv']:
        (tmp_path/name).write_text('complete')
    assert watch.audit(tmp_path, final=True)['episodes'] == 2
    files[1].unlink()
    with pytest.raises(ValueError, match='incomplete grid'):
        watch.audit(tmp_path, final=True)


def test_retry_rejects_changed_outcome_even_when_trace_unchanged(tmp_path):
    files = create_run(tmp_path)
    watch.save(tmp_path/'watchdog/audit_before_retry_1.json', watch.audit(tmp_path))
    failed = watch.read(files[1]); failed['success'] = True
    watch.save(files[1], failed)
    with pytest.raises(ValueError, match='previously audited committed result changed'):
        watch.audit(tmp_path)


def test_retry_rejects_damaged_trace(tmp_path):
    files = create_run(tmp_path)
    (files[0].parent/'trace.npz').write_bytes(b'damaged')
    with pytest.raises(ValueError, match='integrity failure'):
        watch.audit(tmp_path)


def test_preflight_progress_prevents_false_stall_without_inflating_formal_count(tmp_path):
    create_run(tmp_path)
    formal = len(watch.result_files(tmp_path))
    assert watch.progress_count(tmp_path, formal) == formal
    path = tmp_path/'pilot/suite/task_00/episode_049/baseline/result.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    assert watch.progress_count(tmp_path, formal) == formal + 1
    assert len(watch.result_files(tmp_path)) == formal


@pytest.mark.parametrize('recover', [True, False])
def test_full_watchdog_recovery_and_retry_budget(tmp_path, recover):
    output = tmp_path/'run'; output.mkdir()
    files = create_run(output)
    before = {str(p): watch.digest(p) for p in files}
    scripts = tmp_path/'scripts'; scripts.mkdir()
    fake = scripts/'start_libero_speed_limits.py'
    fake.write_text('''import json, os, sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--output')+1])
def save(name, data):
    path=out/name; temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data)); temp.replace(path)
save('coordinator_launch.json', {'pid':os.getpid()})
''' + ('''
save('resume_acceptance.json', {'status':'passed'})
save('analysis.json', {'status':'completed','confidence_intervals_computed':True,'completed_episodes':2,'excluded_groups':[]})
save('candidates.json', {'status':'frozen_from_development'})
(out/'REPORT.md').write_text('complete'); (out/'scores.csv').write_text('complete')
save('status.json', {'status':'completed'})
save('coordinator_status.json', {'status':'completed'})
''' if recover else '''
save('status.json', {'status':'failed', 'error':'OSError: [Errno 98] Address already in use'})
save('coordinator_status.json', {'status':'failed'})
sys.exit(1)
'''))
    watch.save(output/'status.json', dict(status='failed', error='OSError: [Errno 98] Address already in use'))
    watch.save(output/'coordinator_status.json', dict(status='failed'))
    loader = '''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('watch',sys.argv.pop(1))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.ROOT=Path(sys.argv.pop(1));sys.exit(module.main())
'''
    proc = subprocess.run([sys.executable, '-c', loader, str(Path(watch.__file__)), str(tmp_path),
                           '--output', str(output), '--interval', '.03', '--retry-delay', '.01',
                           '--max-retries', '2'], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    status = watch.read(output/'watchdog/status.json')
    assert status['status'] == ('completed' if recover else 'requires_attention')
    assert status['retries_used'] == (1 if recover else 2)
    assert {str(p): watch.digest(p) for p in files} == before
    assert (output/'watchdog/final_acceptance.json').exists() == recover
