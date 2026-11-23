"""Freeze remaining development/confirmation protocols before touching test states."""
import argparse
import copy
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil

from freespeed.libero_main import SUITES, atomic_json, digest, json_hash
from freespeed.libero_confirmation import STATISTICS
from pts.libero_timing import paper_conditions

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN=Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_speed_limits_20261120')
A=ROOT/'artifacts/libero_speed_limits_A_v2_20261119'
OPENPI='/home/noe_tmp123/miniconda3/envs/openpi/bin/python'
PTS='/home/noe_tmp123/miniconda3/envs/pts_libero/bin/python'
CHECKPOINT=Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/weights/lerobot/pi05_libero_finetuned_v044')
TOKENIZER=CHECKPOINT.parent/'paligemma_public_tokenizer'
NEW_SOURCES=['freespeed/libero_paper_episode.py','freespeed/libero_confirmation.py',
             '../pts/src/pts/lerobot_libero.py','../pts/src/pts/libero_timing.py',
             'scripts/libero_next_worker.py','scripts/serve_libero_paper.py','scripts/check_libero_stage.py',
             'scripts/run_libero_stage.py','scripts/start_libero_stage.py','scripts/watch_libero_stage.py',
             'scripts/analyze_libero_stage.py','scripts/prepare_libero_stage.py','scripts/continue_libero_campaign.py',
             'scripts/calibrate_libero_paper.py']


def read(path):return json.loads(path.read_text())


def accepted(output):
    receipt=read(output/'watchdog/final_acceptance.json')
    if receipt['status']!='passed':raise ValueError(f'run not accepted: {output}')
    for name,expected in receipt['records'].items():
        if digest(output/name)!=expected:raise ValueError(f'accepted result changed: {name}')
    return read(output/'protocol.json')


def sources(base):
    result=dict(base['sources'])
    for name in NEW_SOURCES:
        path=(ROOT/name).resolve();result[str(path)]=digest(path)
    # Freeze relevant installed model/processor code in addition to package versions.
    for package,relative in {
        'lerobot':['policies/pi05','processor','policies/factory.py','policies/pretrained.py','configs/policies.py'],
        'transformers':['models/gemma','models/gemma2','models/paligemma','models/siglip','modeling_utils.py','masking_utils.py'],
    }.items():
        spec=importlib.util.find_spec(package)
        if spec is None:continue
        root=Path(spec.origin).parent
        for name in relative:
            target=root/name
            paths=target.rglob('*.py') if target.is_dir() else [target] if target.is_file() else []
            for path in paths:result[str(path)]=digest(path)
    return result


def freeze(p,output,manifest,selection=None):
    output.mkdir(parents=True,exist_ok=False)
    p['run_id']=output.name;p['campaign']=str(CAMPAIGN)
    p['planned_episodes']=sum(len(j['episodes']) for j in p['jobs'])*len(p['conditions'])
    p['checkpoint_manifest_sha256']=digest(manifest)
    for name,expected in p['sources'].items():
        source=Path(name)
        if digest(source)!=expected:raise ValueError(f'source changed: {name}')
        try:relative=source.relative_to(ROOT.parent)
        except ValueError:relative=Path('environment')/source.relative_to('/')
        dest=output/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    for t in p['auxiliary_tasks']:
        for path,hashkey in [('bddl','bddl_sha256'),('initial_file','initial_sha256')]:
            if digest(t[path])!=t[hashkey]:raise ValueError(f'asset changed: {t[path]}')
    shutil.copy2(manifest,output/'checkpoint_verified.json')
    if selection:
        p['selection_sha256']=json_hash(selection);atomic_json(output/'selection.json',selection)
    atomic_json(output/'protocol.json',p);(output/'protocol.sha256').write_text(json_hash(p)+'\n')
    alias=ROOT/'artifacts'/f'libero_speed_limits_{output.name}_20261120'
    if not alias.exists():alias.symlink_to(output)
    return p


def common(base,stage):
    p=copy.deepcopy(base)
    p.update(version=6,stage=stage,profile='speed_limits',python=OPENPI,backend='openpi',
             server_script='serve_libero_main.py',analyzer='analyze_libero_stage.py',
             sources=sources(base),statistics=STATISTICS,video_policy='all failures; first success per task/condition',
             initial_states=list(range(5)),confirmation_states=list(range(20,30)),
             development_note='states 0-4 development; 49 interface checks; 20-29 independent confirmation',
             controller_calibration=str(CAMPAIGN/'controller_pulses/analysis.json'))
    for name in ('base_run','base_protocol_sha256','extension_triggers'):p.pop(name,None)
    return p


def prepare_b(output):
    base=accepted(A);p=common(base,'B')
    p.update(backend='lerobot_pi05',python=PTS,server_script='serve_libero_paper.py',
             prediction_horizon=50,injected_latency_steps='condition-specific 0/2/3',
             inference_backend='Torch deterministic algorithms; no TF32/autotune; per-session generators; exact cold-start canary',
             conditions=paper_conditions(),analysis_kind='development_scan',
             controller='input/output x4; native kp/kd and torque limits; paper R4 translation box',
             checkpoint=str(CHECKPOINT),tokenizer=str(TOKENIZER),
             checkpoint_revision=read(CHECKPOINT.with_name(CHECKPOINT.name+'.download.json'))['revision'],
             tokenizer_files={f.name:digest(f) for f in TOKENIZER.iterdir() if f.is_file()},
             pts_variant='H=50 s=8; R1-R4; deterministic control-step delay; translation +[2,3,3] -[2,3,2]',
             raw_policy_clipping='all paper conditions preclip decoded increments +/-1; final OSC +/-4',
             timing='observation at request; arrival t+d; async enters at consumed plan progress; sync holds counted',
             local_calibration='paper pulse duration unspecified; preserve paper box even if local diagnostics differ')
    for collection in ('tasks','auxiliary_tasks'):
        for task in p[collection]:
            if task['suite']=='libero_spatial':task['max_steps']=280
    p['probe_conditions']=[c['name'] for c in p['conditions']]
    choices=[['zero_delay__sync_1x','zero_delay__async_1x'],['paper_delay__sync_1x','paper_delay__async_1x'],
             ['paper_delay__pts_k_3x','zero_delay__pts_k_3x'],['paper_delay__pts_3x','zero_delay__pts_3x']]
    p['parallel_check_jobs']=[dict(suite=s,task_id=0,episodes=[49],condition_names=c) for s,c in zip(SUITES,choices)]
    p['versions']={name:importlib.metadata.version(name) for name in
                   ('numpy','scipy','torch','mujoco','robosuite','bddl','gym','lerobot','transformers','tokenizers')}
    calibration=CAMPAIGN/'controller_pulses/analysis.json'
    if not calibration.exists() or read(calibration)['status']!='completed':raise ValueError('controller diagnostics not complete')
    p['controller_calibration_sha256']=digest(calibration)
    return freeze(p,output,CHECKPOINT.with_name(CHECKPOINT.name+'.download.json'))


def prepare_b_extension(base,output):
    old=accepted(base);decision=read(base/'extension_decision.json');p=copy.deepcopy(old)
    matrix=[]
    for group in decision['triggers']:
        if group['triggered']:
            for family in ('pts_k','pts'):
                c=copy.deepcopy(next(c for c in old['conditions'] if c['name']==f'{group["group"]}__{family}_3x'))
                c.update(name=f'{group["group"]}__{family}_4x',rate=4.);matrix.append(c)
    if not matrix:return None
    p.update(stage='B_extension',conditions=matrix,base_run=str(base),base_protocol_sha256=json_hash(old),
             extension_triggers=decision,analysis_kind='preregistered_development_extension')
    p['probe_conditions']=[c['name'] for c in matrix]
    for job in p['parallel_check_jobs']:job['condition_names']=p['probe_conditions']
    return freeze(p,output,base/'checkpoint_verified.json')


def history_audit():
    inventory=[];seen=set();used=[]
    for folder in list((ROOT/'artifacts').iterdir())+list(CAMPAIGN.iterdir()):
        if not folder.is_dir() or not (folder/'protocol.json').is_file():continue
        folder=folder.resolve()
        if folder in seen:continue
        seen.add(folder);p=read(folder/'protocol.json');states=set()
        for phase in ('episodes','pilot','parallel_1','parallel_2','parallel_4'):
            for path in (folder/phase).glob('*/*/episode_*/*/result.json'):
                state=int(path.parents[1].name.split('_')[1]);states.add(state)
                if state in range(20,30):used.append(str(path))
        inventory.append(dict(output=str(folder),protocol_sha256=json_hash(p),observed_states=sorted(states)))
    if used:raise ValueError(f'confirmation states already used before freeze: {used[:3]}')
    report=dict(status='passed',reserved_states=list(range(20,30)),runs=inventory,
                criterion='No committed main/preflight/probe result in known LIBERO runs used states 20-29; labels not inspected.')
    atomic_json(CAMPAIGN/'confirmation_history_audit.json',report)
    return report


def prepare_confirmations(a_final,b_final):
    ap=accepted(a_final);bp=accepted(b_final)
    selection_a=read(a_final/'candidates.json');selection_b=read(b_final/'candidates.json')
    history=history_audit()
    prepared=[]
    for group,base,selected,source in [('native',ap,selection_a,a_final),('wide',ap,selection_a,a_final),
                                        ('paper_delay',bp,selection_b,b_final)]:
        # Use full original baseline grid if the candidate source is an extension.
        full=read(Path(base['base_run'])/'protocol.json') if base.get('base_run') else base
        p=common(full,f'C_{group}')
        # B execution identities and frozen source fingerprints must survive intact.
        if group=='paper_delay':
            for key in ('backend','python','server_script','prediction_horizon','injected_latency_steps','inference_backend',
                        'controller','checkpoint','tokenizer','checkpoint_revision','tokenizer_files','pts_variant',
                        'raw_policy_clipping','timing','local_calibration','versions','controller_calibration_sha256'):
                p[key]=full[key]
        p['sources']=dict(bp['sources'])  # same frozen followup implementation for all C stages
        candidates=[c for c in selected['candidates'] if c['group']==group]
        matrix=[copy.deepcopy(c) for c in full['conditions'] if c['controller_group']==group and c['method']=='reference']
        comparisons=[]
        for candidate in candidates:
            condition=copy.deepcopy(candidate['condition']);reference=condition['matched_reference']
            if not candidate['accelerated_candidate_found']:condition['name']=f'{group}__{candidate["family"]}_fallback_1x'
            matrix.append(condition)
            comparisons.append(dict(family=candidate['family'],condition=condition['name'],reference=reference,
                                    accelerated_candidate_found=candidate['accelerated_candidate_found']))
        assert len(matrix)==5 and len({c['name'] for c in matrix})==5
        p.update(analysis_kind='confirmation',conditions=matrix,tasks=copy.deepcopy(full['auxiliary_tasks']),
                 initial_states=list(range(20,30)),primary_comparisons=comparisons,
                 jobs=[dict(suite=s,task_id=t,episodes=list(range(start,start+5)))
                       for start in (20,25) for t in range(10) for s in SUITES],
                 candidate_source=str(source),candidate_source_sha256=digest(source/'candidates.json'),
                 history_audit_sha256=json_hash(history))
        p['probe_conditions']=[c['name'] for c in matrix]
        for index,job in enumerate(p['parallel_check_jobs']):
            job['condition_names']=[matrix[index%5]['name'],matrix[(index+1)%5]['name']]
        output=CAMPAIGN/f'C_{group}'
        chosen=dict(status='frozen_before_confirmation',source=str(source),source_sha256=digest(source/'candidates.json'),
                    candidates=candidates,statistics=STATISTICS,states=list(range(20,30)),history_audit_sha256=json_hash(history))
        freeze(p,output,source/'checkpoint_verified.json',chosen);prepared.append(str(output))
    atomic_json(CAMPAIGN/'confirmation_freeze.json',dict(status='frozen_before_any_confirmation_episode',outputs=prepared,
                protocols={name:digest(Path(name)/'protocol.json') for name in prepared}))
    return prepared


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['B','B_extension','C'],required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--base',type=Path);parser.add_argument('--a-final',type=Path)
    a=parser.parse_args()
    if a.stage=='B':result=prepare_b(a.output.resolve())
    elif a.stage=='B_extension':result=prepare_b_extension(a.base.resolve(),a.output.resolve())
    else:result=prepare_confirmations(a.a_final.resolve(),a.base.resolve())
    print(json.dumps(result if isinstance(result,list) or result is None else {'stage':result['stage'],'episodes':result['planned_episodes']}))
