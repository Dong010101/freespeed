"""Matched screening analysis; never discard failed policy episodes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from freespeed.libero_main import atomic_json, digest, initial_signature, json_hash


def pair_stats(base, candidate):
    assert len(base)==len(candidate)
    n=len(base)
    joint=[(a,b) for a,b in zip(base,candidate) if a['success'] and b['success']]
    sa=sum(r['success'] for r in base);sb=sum(r['success'] for r in candidate)
    ta=sum(r['steps'] for r in base);tb=sum(r['steps'] for r in candidate)
    return dict(pairs=n,base_success=sa,candidate_success=sb,
                gains=sum(not a['success'] and b['success'] for a,b in zip(base,candidate)),
                losses=sum(a['success'] and not b['success'] for a,b in zip(base,candidate)),
                joint_successes=len(joint),
                speedup=sum(a['steps'] for a,b in joint)/sum(b['steps'] for a,b in joint) if joint else None,
                throughput_ratio=(sb/tb)/(sa/ta) if sa and ta and tb else None,
                base_steps=ta,candidate_steps=tb)


def complete_blocks(rows, names):
    groups=defaultdict(dict)
    for r in rows:
        key=(r['suite'],r['task_id'],r['episode'])
        assert r['condition'] not in groups[key]
        groups[key][r['condition']]=r
    complete=[];excluded=[]
    for key,g in sorted(groups.items()):
        if set(g)==set(names):complete.append(g)
        else:excluded.append(dict(key=list(key),missing=sorted(set(names)-set(g))))
    return complete,excluded


def diagnostics(directory):
    constraints=json.loads((directory/'constraints.json').read_text())
    chunks=[json.loads(x) for x in (directory/'chunks.jsonl').read_text().splitlines()]
    schema=json.loads((directory/'diagnostics_schema.json').read_text())
    with np.load(directory/'tracking.npz') as t,np.load(directory/'diagnostics.npz') as d,np.load(directory/'trace.npz') as trace:
        goal=d['goal_truth']
        with np.load(directory/'initial.npz') as initial:
            positions=np.vstack([initial['robot0_eef_pos'],t['eef_pos']])
        travel=np.linalg.norm(np.diff(positions,axis=0),axis=1);path=float(travel.sum())
        robot_names=set(schema['robot_contact_geoms']+schema['gripper_contact_geoms'])
        robot_ids={i for i,n in enumerate(schema['geom_names']) if n in robot_names}
        regimes=defaultdict(list)
        for i,c in enumerate(constraints):
            pairs=d['contact_pairs'][d['contact_offsets'][i]:d['contact_offsets'][i+1]]
            contact=any((int(a) in robot_ids)!=(int(b) in robot_ids) for a,b in pairs)
            label=f"goals={int(goal[i].sum())};gripper_window={int(c['gripper'])};sampled_robot_environment_contact={int(contact)}"
            regimes[label].append(i)
        phase_summary=[]
        for label,indices in sorted(regimes.items()):
            phase_summary.append(dict(regime=label,steps=len(indices),simulation_s=len(indices)/20,
                                      path_m=float(travel[indices].sum()),
                                      mean_speed_m_per_sim_s=float(travel[indices].mean()*20),
                                      tracking_error_p95_m=float(np.percentile(t['position_error'][indices],95)),
                                      mean_commanded_rate=float(np.mean(trace['rates'][indices,0]))))
        ages=[x['observation_age_steps'] for x in constraints if x['observation_age_steps'] is not None]
        return dict(path_m=path,position_error_p95_m=float(np.percentile(t['position_error'],95)),
                    rotation_error_p95_rad=float(np.percentile(t['rotation_error'],95)),
                    mean_commanded_rate=float(np.mean(trace['rates'][:,0])),
                    observation_age_mean_ms=float(np.mean(ages)*50) if ages else None,
                    fractions={key:float(np.mean([bool(r[key]) for r in constraints])) for key in
                               ('actuator','gripper','latency','tail','at_cap')},
                    goal_regressions=int(np.sum(goal[:-1]&~goal[1:])),
                    goal_first_steps=[int(np.flatnonzero(goal[:,i])[0]) if np.any(goal[:,i]) else None for i in range(goal.shape[1])],
                    goals_at_terminal=int(np.sum(goal[-1])),total_goals=goal.shape[1],
                    regimes=phase_summary,inference_s=[r['decode_wall_s'] for r in chunks])


def analyze(output, final=False):
    p=json.loads((output/'protocol.json').read_text());sha=json_hash(p)
    assert sha==(output/'protocol.sha256').read_text().strip()
    rows=[];details=[]
    expected={(j['suite'],j['task_id'],e,c['name']) for j in p['jobs'] for e in j['episodes'] for c in p['conditions']}
    for path in sorted((output/'episodes').glob('*/*/episode_*/*/result.json')):
        if '.interrupted_' in str(path):continue
        row=json.loads(path.read_text())
        assert row['protocol_sha256']==sha
        assert (row['suite'],row['task_id'],row['episode'],row['condition']) in expected
        for name,value in row['artifact_sha256'].items():
            assert digest(path.parent/name)==value, f'artifact changed: {path.parent/name}'
        rows.append(row)
        details.append(dict(suite=row['suite'],task_id=row['task_id'],episode=row['episode'],condition=row['condition'],
                            success=row['success'],**diagnostics(path.parent)))
    names=[c['name'] for c in p['conditions']]
    groups,excluded=complete_blocks(rows,names)
    for g in groups:
        assert len({initial_signature(r) for r in g.values()})==1
        for decoder in {r['decoder'] for r in g.values()}:
            assert len({r['first_prediction_sha256'] for r in g.values() if r['decoder']==decoder})==1
    if final:
        assert len(rows)==p['planned_episodes'] and not excluded
        for name in ('preflight','parallel_equivalence','restart_validation','session_isolation','timing_acceptance'):
            assert json.loads((output/f'{name}.json').read_text())['status']=='passed'
    comparisons=[]
    for comp in p['primary_comparisons']:
        by_task=[]
        for task in p['tasks']:
            subset=[g for g in groups if (g[names[0]]['suite'],g[names[0]]['task_id'])==(task['suite'],task['task_id'])]
            by_task.append(dict(suite=task['suite'],task_id=task['task_id'],**pair_stats(
                [g[comp['reference']] for g in subset],[g[comp['candidate']] for g in subset])))
        pooled=pair_stats([g[comp['reference']] for g in groups],[g[comp['candidate']] for g in groups])
        consistent=sum((s['throughput_ratio'] or 0)>=1.1 and s['candidate_success']>=s['base_success'] for s in by_task)
        gate=bool(final and (pooled['throughput_ratio'] or 0)>=1.1 and pooled['candidate_success']>=pooled['base_success'] and consistent>=2)
        comparisons.append({**comp,**pooled,'by_task':by_task,'tasks_with_gain':consistent,'exploratory_gate':gate})
    summaries=[]
    for c in p['conditions']:
        subset=[g[c['name']] for g in groups];ds=[d for d in details if d['condition']==c['name']]
        times=[v for d in ds for v in d['inference_s']]
        summaries.append(dict(condition=c['name'],n=len(subset),successes=sum(r['success'] for r in subset),
                              simulation_s=sum(r['simulation_s'] for r in subset),
                              inference_p50_ms=float(np.median(times)*1000) if times else None,
                              inference_p95_ms=float(np.percentile(times,95)*1000) if times else None,
                              mean_commanded_rate=float(np.mean([d['mean_commanded_rate'] for d in ds])) if ds else None,
                              goal_regressions=sum(d['goal_regressions'] for d in ds)))
    result=dict(status='completed' if final else 'partial',protocol_sha256=sha,completed_episodes=len(rows),
                planned_episodes=p['planned_episodes'],complete_blocks=len(groups),excluded_groups=excluded,
                comparisons=comparisons,summaries=summaries,
                note='development screening; no noninferiority proof or causal attribution from correlation; constant delay scenario')
    atomic_json(output/'analysis.json',result);atomic_json(output/'episode_diagnostics.json',details)
    lines=['# LIBERO 小规模选题筛选',f"\n状态：{result['status']}；正式回合 {len(rows)}/180；完整配对块 {len(groups)}/30。",
           '\n这是固定模型的受控筛选，尚未评价动态调度算法；开发初态不能作为独立确认。',
           '\n| 对照 | 配对数 | 成功数 原→新 | 挽回/损失 | 双成功速度比 | 含失败吞吐比 | 探索门槛 |',
           '|---|---:|---:|---:|---:|---:|---|']
    fmt=lambda x:'未定义' if x is None else f'{x:.3f}'
    for s in comparisons:
        lines.append(f"| {s['label']} | {s['pairs']} | {s['base_success']}→{s['candidate_success']} | {s['gains']}/{s['losses']} | {fmt(s['speedup'])} | {fmt(s['throughput_ratio'])} | {'值得续测' if s['exploratory_gate'] else '未达/未完成'} |")
    lines += ['\n同延迟 N10→N2 检查计算步数影响；同 N2 的150→50ms检查信息延迟影响；同 N/d 的1→2.5检查运动提速。',
              '\n速度比仅针对双方成功初态；吞吐计入全部失败/超时。模拟延迟独立于主机等待，不能将模拟任务倍率称作真机或主机墙钟加速。',
              '\n详细逐任务比较见 analysis.json；限幅、夹爪、跟踪、子目标首次达成和丢失见 episode_diagnostics.json。接触为20Hz末状态采样，可能漏掉瞬态接触。',
              '\n续研门槛预先设为吞吐提高≥10%、无净成功损失且至少两个任务一致。这仅决定是否投入下一轮，不能证明成功率不下降。未达门槛也不能排除局部调度收益；需要查看失败轨迹。',
              '\nB方向本轮只采集长任务阶段证据，未测试风险预算算法；C蒸馏未训练。下一步人工审查机制后，再决定是否做局部干预或独立确认。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if final:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,5))
        for s in summaries:
            x=s['simulation_s']/s['successes'] if s['successes'] else None
            if x is not None:ax.scatter(x,s['successes']/s['n']);ax.annotate(s['condition'],(x,s['successes']/s['n']),fontsize=8)
        ax.set(xlabel='Simulated seconds per success (includes failures)',ylabel='Success fraction',ylim=(0,1.05))
        ax.grid(alpha=.25);fig.tight_layout();fig.savefig(output/'screening_frontier.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(completed=len(rows),paired_blocks=len(groups),final=final)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--final',action='store_true');args=parser.parse_args();analyze(args.output,args.final)
