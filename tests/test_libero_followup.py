"""Scientific acceptance and provenance gates for the remaining stages."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from freespeed.libero_confirmation import success_bounds, paired_inference, select_paper_candidates, extension_triggers
from freespeed.libero_main import atomic_json, digest, json_hash
from pts.libero_timing import paper_conditions

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from watch_libero_stage import audit


def test_zero_discordances_do_not_prove_equality():
    bounds=success_bounds([True]*400,[True]*400,.05/8)
    assert -.02<bounds['lower']<-.01
    assert bounds['upper']>0
    assert success_bounds([True]*40,[True]*40,.05/8)['lower']<-.02


def test_success_bounds_capture_large_paired_loss():
    bounds=success_bounds([True]*400,[True]*280+[False]*120,.05/8)
    assert bounds['upper']<-.02
    assert bounds['losses']==120 and bounds['gains']==0


def test_confirmation_can_pass_and_failures_remain_in_throughput():
    base=[dict(suite='s',task_id=t,episode=e,success=True,steps=100) for t in range(40) for e in range(10)]
    fast=[{**r,'steps':50} for r in base]
    stats=paired_inference(base,fast,final=True)
    assert stats['adjusted']['decision']=='passed'
    assert stats['paired_speedup']==stats['throughput_ratio']==2
    for r in fast[::2]:r.update(success=False,steps=500)
    stats=paired_inference(base,fast,final=True)
    assert stats['paired_speedup']==2 and stats['throughput_ratio']<1
    assert stats['adjusted']['decision']=='not_met'


def test_paper_selection_uses_decoder_matched_baseline_and_lower_tied_cap():
    matrix=paper_conditions();rows=[]
    for c in matrix:
        rows.append(dict(condition=c['name'],suite='pooled',matched_decoder=True,success_difference=0.,
                         throughput_ratio=1.2,paired_speedup=1.5 if c['rate']>=2.5 else 1.1))
    result=select_paper_candidates(rows,matrix)
    assert all(r['condition']['rate']==2.5 for r in result)
    assert all('one_step' in r['condition']['matched_reference'] for r in result if r['family']=='pts')
    assert not any(r['triggered'] for r in extension_triggers(rows,('zero_delay','paper_delay')))
    for row in rows:
        if row['condition']=='paper_delay__pts_k_3x':row['paired_speedup']=1.6
    assert extension_triggers(rows,('zero_delay','paper_delay'))[1]['triggered']
    for row in rows:row['success_difference']=-.2
    assert all(not r['accelerated_candidate_found'] for r in select_paper_candidates(rows,matrix))


def test_confirmation_audit_requires_frozen_selection_and_timing_artifacts(tmp_path):
    p=dict(analysis_kind='confirmation',backend='lerobot_pi05',sources={},jobs=[dict(suite='s',task_id=0,episodes=[20])],
           conditions=[dict(name='candidate')],planned_episodes=1,primary_comparisons=[dict(family='pts')])
    atomic_json(tmp_path/'protocol.json',p);(tmp_path/'protocol.sha256').write_text(json_hash(p))
    folder=tmp_path/'episodes/s/task_00/episode_020/candidate';folder.mkdir(parents=True)
    (folder/'trace.npz').write_bytes(b'trace');(folder/'timing.json').write_text('{}')
    row=dict(suite='s',task_id=0,episode=20,condition='candidate',status='completed',success=False,
             protocol_sha256=json_hash(p),trace_sha256=digest(folder/'trace.npz'),inference_canary_sha256='canary',
             initial_hash='s',initial_image_hash='i',initial_model_hash='m',decoder='d',first_prediction_sha256='p',
             artifact_sha256={'timing.json':digest(folder/'timing.json')})
    atomic_json(folder/'result.json',row);(tmp_path/'watchdog').mkdir()
    for name in ('resume_acceptance','preflight','parallel_equivalence','restart_validation','session_isolation','timing_acceptance'):
        atomic_json(tmp_path/f'{name}.json',dict(status='passed'))
    atomic_json(tmp_path/'analysis.json',dict(status='completed',confidence_intervals_computed=True,
                completed_episodes=1,excluded_groups=[],primary=[dict(family='pts')]))
    for name in ('REPORT.md','scores.csv'):(tmp_path/name).write_text('complete')
    with pytest.raises(ValueError,match='candidates were not frozen'):audit(tmp_path,final=True)
    atomic_json(tmp_path/'selection.json',dict(status='frozen_before_confirmation'))
    assert audit(tmp_path,final=True)['episodes']==1
    (folder/'timing.json').write_text('{"modified":true}')
    with pytest.raises(ValueError,match='artifact integrity'):audit(tmp_path,final=True)


def test_all_confirmation_protocols_freeze_before_any_test_execution(tmp_path,monkeypatch):
    import prepare_libero_stage as prepare
    from freespeed.libero_speed_limits import speed_conditions
    from freespeed.libero_confirmation import STATISTICS
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    def selection(conditions,groups,families):
        rows=[]
        for group in groups:
            for family in families:
                name=f'{group}__'+('reference_1x' if family=='freespeed' else 'one_step_1x' if family=='pts' else 'reference_1x')
                if group=='paper_delay':name=f'{group}__'+('async_one_step_1x' if family=='pts' else 'async_1x')
                rows.append(dict(group=group,family=family,condition=next(c for c in conditions if c['name']==name),
                                 accelerated_candidate_found=False))
        return dict(status='frozen_from_development',candidates=rows)
    native=speed_conditions();paper=paper_conditions()
    atomic_json(a/'candidates.json',selection(native,('native','wide'),('freespeed','pts_k','pts')))
    atomic_json(b/'candidates.json',selection(paper,('paper_delay',),('pts_k','pts')))
    tasks=[dict(suite=s,task_id=t,max_steps=280) for s in prepare.SUITES for t in range(10)]
    template=dict(auxiliary_tasks=tasks,sources={},parallel_check_jobs=[dict(suite=s,task_id=0,episodes=[49]) for s in prepare.SUITES])
    ap={**template,'conditions':native}
    bp={**template,'conditions':paper}
    for key in ('backend','python','server_script','prediction_horizon','injected_latency_steps','inference_backend',
                'controller','checkpoint','tokenizer','checkpoint_revision','tokenizer_files','pts_variant',
                'raw_policy_clipping','timing','local_calibration','versions','controller_calibration_sha256'):bp[key]='fixture'
    monkeypatch.setattr(prepare,'CAMPAIGN',tmp_path)
    monkeypatch.setattr(prepare,'accepted',lambda path:ap if path==a else bp)
    monkeypatch.setattr(prepare,'sources',lambda p:{})
    monkeypatch.setattr(prepare,'history_audit',lambda:dict(status='passed'))
    frozen=[]
    def capture(p,output,manifest,chosen):
        output.mkdir();atomic_json(output/'protocol.json',p);frozen.append((p,chosen))
        assert p['initial_states']==list(range(20,30)) and len(p['tasks'])==40
        assert len(p['conditions'])==len({c['name'] for c in p['conditions']})==5
        assert sum(len(j['episodes']) for j in p['jobs'])*5==2000
        assert chosen['status']=='frozen_before_confirmation' and chosen['statistics']==STATISTICS
    monkeypatch.setattr(prepare,'freeze',capture)
    result=prepare.prepare_confirmations(a,b)
    assert len(result)==len(frozen)==3
    assert sum(len(p['primary_comparisons']) for p,_ in frozen)==8
    assert (tmp_path/'confirmation_freeze.json').exists()


@pytest.mark.parametrize('confirm',[True,False])
def test_final_analyzer_writes_intervals_plots_and_machine_acceptance(tmp_path,confirm):
    import numpy as np
    from analyze_libero_stage import analyze
    conditions=[dict(name=name,method=method,rate=rate,decoder='stochastic_10_step',controller_group='native',
                     reference='base',matched_reference='base') for name,method,rate in [('base','reference',1),('fast','pts',2)]]
    if not confirm:conditions=paper_conditions()
    tasks=[dict(suite='libero_spatial',task_id=t) for t in range(40 if confirm else 4)]
    p=dict(stage='C_test',analysis_kind='confirmation',conditions=conditions,tasks=tasks,initial_states=list(range(20,30)),
           planned_episodes=800,primary_comparisons=[dict(family='pts_k',condition='fast',reference='base',accelerated_candidate_found=True)])
    if not confirm:p.update(stage='B_test',analysis_kind='development_scan',initial_states=list(range(5)),planned_episodes=440)
    atomic_json(tmp_path/'protocol.json',p);(tmp_path/'protocol.sha256').write_text(json_hash(p))
    for task in tasks:
        for episode in p['initial_states']:
            for c in conditions:
                folder=tmp_path/f'episodes/libero_spatial/task_{task["task_id"]:02d}/episode_{episode:03d}/{c["name"]}'
                folder.mkdir(parents=True);np.savez(folder/'trace.npz',rates=np.array([[c['rate'],0,1,0]]))
                atomic_json(folder/'constraints.json',[dict(actuator=False,gripper=False)])
                row=dict(**task,episode=episode,condition=c['name'],success=True,steps=100//c['rate'],
                         protocol_sha256=json_hash(p),inference_canary_sha256='same',initial_hash='s',initial_model_hash='m',
                         initial_image_hash='i',decoder=c['decoder'],first_prediction_sha256='p',clipped_steps=0,above_native_steps=0,
                         trace_sha256=digest(folder/'trace.npz'))
                atomic_json(folder/'result.json',row)
    result=analyze(tmp_path,final=True)
    assert result['completed_episodes']==p['planned_episodes']
    assert len(result['per_task'])==len(conditions)*len(tasks)
    if confirm:
        assert result['primary'][0]['adjusted']['decision']=='passed'
        extra=['figures/confirmation_intervals.png','figures/native_frontiers.pdf']
    else:
        assert len(json.loads((tmp_path/'candidates.json').read_text())['candidates'])==4
        assert all(r['triggered'] for r in json.loads((tmp_path/'extension_decision.json').read_text())['triggers'])
        extra=['figures/zero_delay_frontiers.png','figures/paper_delay_frontiers.pdf']
    for name in ['REPORT.md','scores.csv','analysis.json',*extra]:
        assert (tmp_path/name).stat().st_size>0
