"""Frozen cap 4/5/6 campaign, resumable execution and conditional fresh-state confirmation."""
import argparse
import copy
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from freespeed.libero_main import SUITES, atomic_json, digest, json_hash
from prepare_libero_stage import ROOT, OPENPI, PTS, accepted
from watch_libero_stage import audit, runtime_processes, stop_runtime, owned_process, read

OLD = Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_speed_limits_20261120')
CAMPAIGN = OLD.with_name('libero_speed_stress_20261121')
A = (ROOT/'artifacts/libero_speed_limits_A_v2_20261119').resolve()
SERVICE = 'libero-speed-stress.service'
RULE = dict(margins=[0., .02, .05], minimum_gain=.03, throughput_floor=1.,
    selection='Per family/group: new speed or throughput frontier improves old best >=3% within same success budget; prioritize smallest budget then largest gain then lower cap.',
    confirmation='At most one new candidate per family/group, versus matched 1x and its frozen old incumbent; 40 tasks x 10 fresh states; <=8 primary comparisons.',
    interpretation='0/2pp main; 5pp supplementary only. All scan caps run regardless of success or throughput.')


def reviewed_sources(p):
    """Accept only the inspected unrelated Flip alias; verify predictions again live."""
    changes=[]
    for name,expected in list(p['sources'].items()):
        current=digest(name)
        if current==expected:
            continue
        if (name==str(ROOT.parent/'openpi/src/openpi/training/config.py') and
            expected=='00e837c9dd01b970b9bfb2442bbdb7f14c5c690b0ba27bd672b7a7c2aa9ade36' and
            current=='7f51237c617943ee96dd521f3c378ed0da1f1091802cbc919d68da1e60f9453a'):
            changes.append(dict(path=name,old_sha256=expected,new_sha256=current,
                review='Only pi05_lora_flip_sim_lhs50_v1_15hz_50k alias appended; existing LIBERO config unchanged. Cross-run canary and initial predictions must still match.'))
            p['sources'][name]=current
        else:
            raise ValueError(f'unreviewed source changed: {name}')
    p['source_delta_review']=changes


def history_audit(states):
    seen, inventory, used = set(), [], []
    locations = list((ROOT/'artifacts').iterdir()) + list(OLD.iterdir())
    if CAMPAIGN.exists():
        locations += list(CAMPAIGN.iterdir())
    for location in locations:
        if not (location/'protocol.json').is_file():
            continue
        location = location.resolve()
        if location in seen:
            continue
        seen.add(location)
        observed = set()
        for phase in ('episodes','pilot','parallel_1','parallel_2','parallel_4'):
            for path in (location/phase).glob('*/*/episode_*/*/result.json'):
                if '.interrupted_' in str(path):
                    continue
                state = int(path.parents[1].name.split('_')[1]); observed.add(state)
                if state in states:
                    used.append(str(path))
        inventory.append(dict(output=str(location), protocol_sha256=digest(location/'protocol.json'), states=sorted(observed)))
    if used:
        raise ValueError(f'reserved confirmation states previously used: {used[:3]}')
    return dict(status='passed', states=states, runs=inventory,
        scope='Committed formal/preflight/parallel records in known LIBERO outputs; previous confirmation states 20-29 excluded.')


def freeze(p, output, manifest, selection=None):
    output.mkdir(parents=True, exist_ok=False)
    p.update(run_id=output.name, campaign=str(CAMPAIGN), analyzer='analyze_libero_stress.py')
    p['planned_episodes'] = sum(len(j['episodes']) for j in p['jobs'])*len(p['conditions'])
    p['checkpoint_manifest_sha256'] = digest(manifest)
    for name in ('scripts/libero_stress_campaign.py','scripts/analyze_libero_stress.py'):
        path = ROOT/name; p['sources'][str(path)] = digest(path)
    for name, expected in p['sources'].items():
        source = Path(name)
        if digest(source) != expected:
            raise ValueError(f'frozen source changed: {name}')
        try:
            relative = source.relative_to(ROOT.parent)
        except ValueError:
            relative = Path('environment')/source.relative_to('/')
        dest = output/'source_snapshot'/relative
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source,dest)
    shutil.copy2(manifest,output/'checkpoint_verified.json')
    if selection:
        atomic_json(output/'selection.json',selection);p['selection_sha256']=json_hash(selection)
    atomic_json(output/'protocol.json',p)
    (output/'protocol.sha256').write_text(json_hash(p)+'\n')
    alias=ROOT/'artifacts'/f'libero_stress_{output.name}_20261121'
    if not alias.exists():
        alias.symlink_to(output)
    return p


def prepare():
    if (CAMPAIGN/'freeze.json').exists():
        frozen=read(CAMPAIGN/'freeze.json')
        for path,expected in frozen['protocols'].items():
            if digest(path)!=expected:
                raise ValueError('stress protocol changed')
        return frozen
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    states=list(range(30,40)); history=history_audit(states)
    atomic_json(CAMPAIGN/'confirmation_history_audit.json',history)
    outputs=[]
    for group,base,template in [('wide',A,OLD/'C_wide'),('paper_delay',OLD/'B',OLD/'C_paper_delay')]:
        old=accepted(base);p=copy.deepcopy(accepted(template));reviewed_sources(p)
        for key in ('primary_comparisons','selection_sha256','candidate_source','candidate_source_sha256','base_run','base_protocol_sha256'):
            p.pop(key,None)
        matrix=[]
        for family in ('pts_k','pts'):
            origin=next(c for c in old['conditions'] if c['name']==f'{group}__{family}_3x')
            for cap in (4.,5.,6.):
                c=copy.deepcopy(origin);c.update(name=f'{group}__{family}_{cap:g}x',rate=cap);matrix.append(c)
        p.update(stage=f'D_{group}',analysis_kind='unconditional_high_cap_scan',conditions=matrix,
            initial_states=list(range(5)),confirmation_states=states,tasks=copy.deepcopy(old['tasks']),jobs=copy.deepcopy(old['jobs']),
            base_run=str(base),base_protocol_sha256=json_hash(old),stress_group=group,followup_rule=RULE,
            history_audit_sha256=json_hash(history),development_note='Fixed cap=4,5,6 scan; states0-4 development,30-39 reserved confirmation; all failures retained.')
        p['probe_conditions']=[c['name'] for c in matrix]
        # All six new caps are checked; cover both decoders in each suite.
        pairs=[(0,3),(1,4),(2,5),(0,5)]
        p['parallel_check_jobs']=[dict(suite=s,task_id=0,episodes=[49],condition_names=[matrix[a]['name'],matrix[b]['name']])
                                  for s,(a,b) in zip(SUITES,pairs)]
        output=CAMPAIGN/f'D_{group}'
        freeze(p,output,base/'checkpoint_verified.json');outputs.append(str(output))
    frozen=dict(status='frozen_before_new_formal_results',outputs=outputs,formal_episodes=720,
        protocols={str(Path(o)/'protocol.json'):digest(Path(o)/'protocol.json') for o in outputs},
        confirmation_states=states,followup_rule=RULE,time=datetime.now().astimezone().isoformat())
    atomic_json(CAMPAIGN/'freeze.json',frozen)
    return frozen


def prepare_confirmations():
    target=CAMPAIGN/'confirmation_freeze.json'
    if target.exists():
        return read(target)
    history=history_audit(list(range(30,40)))
    atomic_json(CAMPAIGN/'confirmation_history_audit_after_scan.json',history)
    outputs,decisions=[],[]
    # Freeze every selected condition before executing any fresh confirmation state.
    for group in ('wide','paper_delay'):
        source=CAMPAIGN/f'D_{group}';p=copy.deepcopy(accepted(source))
        selection=read(source/'candidates.json'); decisions+=selection['candidates']
        chosen=[d for d in selection['candidates'] if d['triggered']]
        if not chosen:
            continue
        base=read(Path(p['base_run'])/'protocol.json'); matrix={};specs=[]
        for d in chosen:
            x=d['selected'];new=x['condition'];inc=x['incumbent']
            ref=next(c for c in base['conditions'] if c['name']==new['matched_reference'])
            for c in (ref,inc,new):matrix[c['name']]=copy.deepcopy(c)
            for reference,role in [(ref['name'],'matched_1x'),(inc['name'],'old_frontier')]:
                specs.append(dict(family=d['family'],condition=new['name'],reference=reference,role=role,
                    development_margin=x['margin'],selection_metric=x['metric'],accelerated_candidate_found=True))
        for key in ('base_run','base_protocol_sha256'):
            p.pop(key,None)
        p.update(stage=f'E_{group}',analysis_kind='confirmation',conditions=list(matrix.values()),primary_comparisons=specs,
            tasks=copy.deepcopy(p['auxiliary_tasks']),initial_states=list(range(30,40)),
            jobs=[dict(suite=s,task_id=t,episodes=list(range(start,start+5))) for start in (30,35) for t in range(10) for s in SUITES],
            history_audit_sha256=json_hash(history),candidate_source=str(source),candidate_source_sha256=digest(source/'candidates.json'))
        names=list(matrix);p['probe_conditions']=names
        for i,job in enumerate(p['parallel_check_jobs']):job['condition_names']=[names[i%len(names)],names[(i+1)%len(names)]]
        output=CAMPAIGN/f'E_{group}'
        freeze(p,output,source/'checkpoint_verified.json',dict(status='frozen_before_confirmation',candidates=chosen,
            source=str(source),source_sha256=digest(source/'candidates.json'),states=list(range(30,40))))
        outputs.append(str(output))
    result=dict(status='frozen_before_any_confirmation_episode',outputs=outputs,decisions=decisions,
        protocols={str(Path(o)/'protocol.json'):digest(Path(o)/'protocol.json') for o in outputs},
        reason='New settings meeting the frozen frontier rule are confirmed; no eligible new setting means confirmation is skipped.')
    atomic_json(target,result)
    return result


def write_summary():
    reports=[read(CAMPAIGN/f'D_{g}'/'analysis.json') for g in ('wide','paper_delay')]
    confirmation=read(CAMPAIGN/'confirmation_freeze.json')
    lines=['# PTS高倍率扫描及失效诊断','', '固定720个新增正式回合已完成；高倍率失败没有提前终止或剔除。', '',
           '| 设置 | 条件 | 成功率 | 实际加速 | 吞吐比 | 共同成功数 |','|---|---|---:|---:|---:|---:|']
    for report in reports:
        for r in report['comparisons']:
            if r['suite']=='pooled' and r['matched_decoder']:
                speed=f'{r["paired_speedup"]:.3f}' if r['paired_speedup'] is not None else '不可估计'
                lines.append(f'| {report["stage"]} | {r["condition"]} | {r["success_rate"]:.1%} | {speed} | {r["throughput_ratio"]:.3f} | {r["joint_successes"]} |')
    lines+=['','独立确认：'+(', '.join(confirmation['outputs']) if confirmation['outputs'] else '未触发；新档位未达到固定的速度/吞吐前沿改善门槛。'),
            '', '已有轨迹诊断见 diagnostics_existing/REPORT.md；合并新档位诊断见 diagnostics_all/REPORT.md。',
            '速度仅对共同成功样本有定义；样本数少时不得宣称速度上限。跨checkpoint不合并排名。']
    (CAMPAIGN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    atomic_json(CAMPAIGN/'final_summary.json',dict(status='completed',formal_scan_episodes=720,confirmation=confirmation,
        outputs=[str(CAMPAIGN/f'D_{g}') for g in ('wide','paper_delay')]+confirmation['outputs']))


def run(port,resume):
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    lock=(CAMPAIGN/'campaign.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active=None;child=None;diagnostic=None
    def status(state,**extra):
        value=dict(status=state,time=datetime.now().astimezone().isoformat(),pid=os.getpid(),service=SERVICE,
            stage=active.name if active else None,stop_command=f'systemctl --user stop {SERVICE}',**extra)
        atomic_json(CAMPAIGN/'campaign_status.json',value);print(json.dumps(value),flush=True)
    def stop(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def execute(output):
        nonlocal child,active
        active=output
        if (output/'watchdog/final_acceptance.json').exists():audit(output,final=True);return
        if (output/'watchdog/ATTENTION.md').exists():raise RuntimeError(f'inspect {output}/watchdog/ATTENTION.md')
        old=read(output/'coordinator_status.json',{})
        if old.get('status')=='stopped' and not resume:raise RuntimeError('explicit stop requires --resume')
        if not runtime_processes(output) and (not (output/'status.json').exists() or old.get('status')=='stopped' and resume):
            with (output/'coordinator.log').open('a') as log:
                child=subprocess.Popen([OPENPI,str(ROOT/'scripts/start_libero_stage.py'),'--output',str(output),'--port',str(port)],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+30
            while not runtime_processes(output):
                if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('coordinator did not attach')
                time.sleep(.2)
        atomic_json(ROOT/'artifacts/LIBERO_CURRENT.json',dict(output=str(output),stage=output.name,port=port,
            watchdog_service=SERVICE,stop_command=f'systemctl --user stop {SERVICE}'))
        status('running',output=str(output))
        watchdog_pid=read(output/'watchdog/launch.json',{}).get('pid')
        if owned_process(watchdog_pid,'watch_libero_stage.py',output):
            while owned_process(watchdog_pid,'watch_libero_stage.py',output):time.sleep(10)
        else:
            with (output/'watchdog.log').open('a') as log:
                child=subprocess.Popen([OPENPI,str(ROOT/'scripts/watch_libero_stage.py'),'--output',str(output),'--port',str(port)],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:time.sleep(10)
                if child.returncode:raise RuntimeError(f'watchdog exited {child.returncode}')
        if not (output/'watchdog/final_acceptance.json').exists():raise RuntimeError(f'stage incomplete: {output}')
        audit(output,final=True)
    def diagnose_command(outputs,dest):
        return ['bash',str(ROOT/'scripts/libero_python.sh'),str(ROOT/'scripts/analyze_libero_stress.py'),
                '--output',str(dest),'--diagnose',*[str(p) for p in outputs]]
    try:
        frozen=prepare();status('prepared',formal_scan_episodes=720)
        if not (CAMPAIGN/'diagnostics_existing/diagnostics.json').exists():
            with (CAMPAIGN/'diagnostics_existing.log').open('a') as log:
                diagnostic=subprocess.Popen(diagnose_command([A,OLD/'B'],CAMPAIGN/'diagnostics_existing'),
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for output in frozen['outputs']:execute(Path(output))
        if diagnostic is not None and diagnostic.wait()!=0:raise RuntimeError('existing trajectory diagnosis failed')
        confirmation=prepare_confirmations()
        for protocol,expected in confirmation['protocols'].items():
            if digest(protocol)!=expected:raise ValueError('confirmation protocol changed')
        for output in confirmation['outputs']:execute(Path(output))
        status('analyzing_trajectories')
        with (CAMPAIGN/'diagnostics_all.log').open('a') as log:
            child=subprocess.Popen(diagnose_command([A,OLD/'B',*[Path(x) for x in frozen['outputs']]],CAMPAIGN/'diagnostics_all'),
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if child.wait()!=0:raise RuntimeError('final trajectory diagnosis failed')
        write_summary();status('completed',summary=str(CAMPAIGN/'REPORT.md'))
    except KeyboardInterrupt:
        status('stopped',note='committed results retained')
    except Exception:
        import traceback
        error=traceback.format_exc();(CAMPAIGN/'ATTENTION.md').write_text(error);status('requires_attention',error=error)
    finally:
        for process in (child,diagnostic):
            if process is not None and process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=90)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        if active:stop_runtime(active)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--port',type=int,default=8044)
    args=parser.parse_args()
    if args.prepare:print(json.dumps(prepare()))
    else:run(args.port,args.resume)
