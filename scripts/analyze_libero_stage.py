"""Analyze the registered H=50 scan or independent frozen-candidate confirmation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from freespeed.libero_main import SUITES, atomic_json, digest, json_hash, paired_groups, initial_signature
from freespeed.libero_confirmation import paired_inference, select_paper_candidates, extension_triggers, STATISTICS


def load_committed(output, final=False):
    protocol=json.loads((output/'protocol.json').read_text())
    assert json_hash(protocol)==(output/'protocol.sha256').read_text().strip()
    rows=[]
    for path in sorted((output/'episodes').glob('*/*/*/*/result.json')):
        if '.interrupted_' in str(path):continue
        row=json.loads(path.read_text());row['_directory']=str(path.parent)
        if final:
            assert digest(path.parent/'trace.npz')==row['trace_sha256']
            for name,expected in row.get('artifact_sha256',{}).items():assert digest(path.parent/name)==expected
        rows.append(row)
    valid,excluded=paired_groups(rows,protocol)
    for key in {(r['suite'],r['task_id'],r['episode']) for r in rows}:
        group=[r for r in rows if (r['suite'],r['task_id'],r['episode'])==key]
        if len({initial_signature(r) for r in group})!=1:raise ValueError('paired start mismatch')
        for decoder in {r['decoder'] for r in group}:
            if len({r['first_prediction_sha256'] for r in group if r['decoder']==decoder})!=1:raise ValueError('first prediction mismatch')
    if len({r['inference_canary_sha256'] for r in rows})>1:raise ValueError('canary mismatch')
    if final and (excluded or len(valid)!=protocol['planned_episodes']):raise ValueError('incomplete final matrix')
    return protocol,valid,excluded,len(rows)


def plots(output,report,conditions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=output/'figures';folder.mkdir(exist_ok=True)
    groups=sorted({c['controller_group'] for c in conditions})
    mapping={c['name']:c for c in conditions}
    for group in groups:
        rows=[r for r in report['comparisons'] if r['suite']=='pooled' and r['matched_decoder'] and r['controller_group']==group]
        fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
        for family in ('freespeed','pts_k','pts'):
            selected=[r for r in rows if mapping[r['condition']]['method']!='reference' and
                      (family=='freespeed' and mapping[r['condition']]['method']=='freespeed' or
                       family=='pts_k' and mapping[r['condition']]['method']=='pts' and mapping[r['condition']]['decoder']=='stochastic_10_step' or
                       family=='pts' and mapping[r['condition']]['method']=='pts' and mapping[r['condition']]['decoder']=='zero_noise_one_step')]
            selected.sort(key=lambda r:mapping[r['condition']]['rate'])
            if not selected:continue
            cap=[mapping[r['condition']]['rate'] for r in selected]
            speed=[r['paired_speedup'] if r['paired_speedup'] is not None else np.nan for r in selected]
            axes[0,0].plot(cap,speed,'o-',label=family)
            axes[0,1].plot(speed,[r['success_rate']*100 for r in selected],'o-',label=family)
            axes[1,0].plot(cap,[r['throughput_ratio'] for r in selected],'o-',label=family)
            axes[1,1].plot(cap,[r['clipped_step_fraction']*100 for r in selected],'o-',label=family)
        labels=[('Command rate / cap','Actual speed ratio'),('Actual speed ratio','Success (%)'),
                ('Command rate / cap','Throughput ratio'),('Command rate / cap','Controller-clipped steps (%)')]
        for ax,(x,y) in zip(axes.flat,labels):ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.2)
        axes[0,0].legend();fig.suptitle(f'{report["stage"]}: {group} — matched decoder references')
        fig.savefig(folder/f'{group}_frontiers.png',dpi=160);fig.savefig(folder/f'{group}_frontiers.pdf');plt.close(fig)
    if report.get('primary'):
        primary=report['primary'];fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
        for i,r in enumerate(primary):
            for ax,name,point,threshold in zip(axes,('success','speed','throughput'),
                    (r['success_difference'],r['paired_speedup'],r['throughput_ratio']),(-.02,1,1)):
                interval=r['adjusted'][name]
                if point is not None:
                    ax.plot([interval['lower'],interval['upper']],[i,i],'-',color='C0');ax.plot(point,i,'o',color='C0')
                ax.axvline(threshold,color='gray',linestyle='--');ax.set_yticks(range(len(primary)),[x['family'] for x in primary])
        for ax,name in zip(axes,('Paired success difference','Paired speed ratio','Throughput ratio')):ax.set_xlabel(name)
        fig.suptitle('Confirmation: Bonferroni alpha=0.05/8, one-sided bounds')
        fig.savefig(folder/'confirmation_intervals.png',dpi=170);fig.savefig(folder/'confirmation_intervals.pdf');plt.close(fig)


def analyze(output,final=False):
    p,rows,excluded,saved=load_committed(output,final);own_count=len(rows);conditions=list(p['conditions'])
    if p.get('base_run'):
        base=Path(p['base_run']);bp,prior,_,_=load_committed(base,True)
        acceptance=json.loads((base/'watchdog/final_acceptance.json').read_text())
        assert acceptance['status']=='passed' and json_hash(bp)==p['base_protocol_sha256']
        for name,expected in acceptance['records'].items():assert digest(base/name)==expected
        rows=prior+rows;conditions=bp['conditions']+conditions
        groups={}
        for row in rows:groups.setdefault((row['suite'],row['task_id'],row['episode']),[]).append(row)
        for group in groups.values():
            if len({initial_signature(r) for r in group})!=1:raise ValueError('cross-run initial mismatch')
            for decoder in {r['decoder'] for r in group}:
                if len({r['first_prediction_sha256'] for r in group if r['decoder']==decoder})!=1:raise ValueError('cross-run prediction mismatch')
        if len({r['inference_canary_sha256'] for r in rows})>1:raise ValueError('cross-run canary mismatch')
    grouped={}
    for row in rows:grouped.setdefault(row['condition'],{})[(row['suite'],row['task_id'],row['episode'])]=row
    comparisons=[];per_task=[];primary=[]
    is_confirmation=p['analysis_kind']=='confirmation'
    for c in conditions:
        refs=list(dict.fromkeys([c['matched_reference'],c['reference']]))
        if c.get('execution_mode') and c['decoder']=='zero_noise_one_step':
            refs.append(f'{c["controller_group"]}__async_1x')
        for base in dict.fromkeys(refs):
            a,b=grouped.get(base,{}),grouped.get(c['name'],{})
            for suite in ('pooled',*SUITES):
                keys=sorted(k for k in a.keys()&b.keys() if suite=='pooled' or k[0]==suite)
                if not keys:continue
                aa,bb=[a[k] for k in keys],[b[k] for k in keys]
                # Inference for pooled comparisons; suite/task rows are descriptive.
                stats=paired_inference(aa,bb,final=final and suite=='pooled')
                steps=sum(r['steps'] for r in bb)
                stats['clipped_step_fraction']=sum(r['clipped_steps'] for r in bb)/steps
                stats['above_native_step_fraction']=sum(r['above_native_steps'] for r in bb)/steps
                comparisons.append(dict(condition=c['name'],reference=base,controller_group=c['controller_group'],
                                        suite=suite,matched_decoder=base==c['matched_reference'],**stats))
        a,b=grouped.get(c['matched_reference'],{}),grouped.get(c['name'],{})
        for task in p['tasks']:
            keys=sorted(k for k in a.keys()&b.keys() if k[:2]==(task['suite'],task['task_id']))
            if keys:per_task.append(dict(condition=c['name'],reference=c['matched_reference'],suite=task['suite'],task_id=task['task_id'],
                                        **paired_inference([a[k] for k in keys],[b[k] for k in keys])))
    if final and is_confirmation:
        for spec in p['primary_comparisons']:
            row=next(r for r in comparisons if r['suite']=='pooled' and r['condition']==spec['condition'] and r['reference']==spec['reference'])
            primary.append({**row,**spec})
            if not spec['accelerated_candidate_found']:
                primary[-1]['adjusted']['decision']='no_accelerated_development_candidate'
    complete=own_count==p['planned_episodes']
    report=dict(status='completed' if complete else 'partial',stage=p['stage'],completed_episodes=own_count,saved_episodes=saved,
                combined_episodes=len(rows),planned_episodes=p['planned_episodes'],excluded_groups=excluded,
                confidence_intervals_computed=final,comparisons=comparisons,per_task=per_task,primary=primary,
                statistics=STATISTICS,controller_calibration=p.get('controller_calibration'),
                note='Confirmation conditions frozen before states 20–29; task-level results descriptive.' if is_confirmation else
                     'Development only. H=50 LeRobot checkpoint and paper timing; never pooled with OpenPI checkpoint.')
    if final and not is_confirmation:
        atomic_json(output/'candidates.json',dict(status='frozen_from_development',confirmation_states=list(range(20,30)),
                    candidates=select_paper_candidates(comparisons,conditions),margin=.02))
        if not p.get('base_run'):
            atomic_json(output/'extension_decision.json',dict(triggers=extension_triggers(comparisons,('zero_delay','paper_delay'))))
    if final:
        diagnostics=[]
        for c in conditions:
            values=list(grouped.get(c['name'],{}).values());totals={};rates=[]
            for row in values:
                directory=Path(row['_directory'])
                for item in json.loads((directory/'constraints.json').read_text()):
                    for name in ('actuator','gripper','latency','tail','at_cap'):totals[name]=totals.get(name,0)+int(bool(item.get(name)))
                    if item.get('ledger'):totals[item['ledger']]=totals.get(item['ledger'],0)+1
                with np.load(directory/'trace.npz') as trace:
                    if trace['rates'].size:rates.extend(trace['rates'][:,0].tolist())
            diagnostics.append(dict(condition=c['name'],counts=totals,control_steps=sum(r['steps'] for r in values),
                                    mean_commanded_rate=float(np.mean(rates)) if rates else None))
        report['bottlenecks']=diagnostics
        plots(output,report,conditions)
    atomic_json(output/'analysis.json',report)
    with (output/'scores.csv.tmp').open('w') as stream:
        fields=['suite','task_id','episode','condition','success','steps','simulation_s','wall_s','inference_s','clipped_steps','protocol_sha256']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (output/'scores.csv.tmp').replace(output/'scores.csv')
    lines=[f'# {p["stage"]} LIBERO 评测','',f'完成 {own_count}/{p["planned_episodes"]} 回合。',report['note'],'',
           '| 条件 | N | 成功率 | 基线成功率 | 配对实际加速 | 吞吐比 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in comparisons:
        if r['suite']=='pooled' and r['matched_decoder']:
            speed=f'{r["paired_speedup"]:.3f}×' if r['paired_speedup'] is not None else '—'
            tp=f'{r["throughput_ratio"]:.3f}×' if r['throughput_ratio'] is not None else '—'
            lines.append(f'| {r["condition"]} | {r["n"]} | {r["success_rate"]:.1%} | {r["reference_success_rate"]:.1%} | {speed} | {tp} |')
    if primary:
        lines+=['','正式判定：8 个主比较 Bonferroni 校正；成功率差下界 ≥−2pp、速度和吞吐下界均 >1。',
                '成功率采用配对不一致事件的保守 KL-Chernoff 界；速度/吞吐采用 20,000 次按任务分层配对 bootstrap。',
                '每任务仅 10 个状态，不能据此宣称每个任务均非劣。','',
                '| 方法 | 成功率差下界 | 实际加速下界 | 吞吐比下界 | 判定 |','| --- | ---: | ---: | ---: | --- |']
        for r in primary:
            ci=r['adjusted'];lines.append(f'| {r["family"]} | {ci["success"]["lower"]:.2%} | {ci["speed"]["lower"]:.3f} | {ci["throughput"]["lower"]:.3f} | {ci["decision"]} |')
    (output/'REPORT.md.tmp').write_text('\n'.join(lines)+'\n');(output/'REPORT.md.tmp').replace(output/'REPORT.md')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--final',action='store_true')
    a=parser.parse_args();r=analyze(a.output.resolve(),a.final)
    print(json.dumps({k:r[k] for k in ('status','completed_episodes','planned_episodes')}))
