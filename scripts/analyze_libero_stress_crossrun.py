"""Pair new high-cap failures to immutable old baselines for mechanism review."""
import argparse
import json
from pathlib import Path

import numpy as np

from freespeed.libero_main import atomic_json, digest, initial_signature
from analyze_libero_stress import episode_diagnostics


def load(output):
    rows=[]
    for path in sorted((output/'episodes').glob('*/*/*/*/result.json')):
        if '.interrupted_' in str(path):continue
        row=json.loads(path.read_text());row['_directory']=str(path.parent)
        if digest(path.parent/'trace.npz')!=row['trace_sha256']:raise ValueError('trace integrity failure')
        rows.append(row)
    return rows


def pair_new_failures(new,base,conditions):
    refs={c['name']:c['matched_reference'] for c in conditions}
    index={(r['condition'],r['suite'],r['task_id'],r['episode']):r for r in base}
    pairs=[]
    for row in new:
        ref=index[(refs[row['condition']],row['suite'],row['task_id'],row['episode'])]
        if (initial_signature(row)!=initial_signature(ref) or row['first_prediction_sha256']!=ref['first_prediction_sha256'] or
            row['inference_canary_sha256']!=ref['inference_canary_sha256']):
            raise ValueError('cross-run paired identity mismatch')
        if ref['success'] and not row['success']:pairs.append((ref,row))
    return pairs


def analyze(campaign):
    combined=[];summaries=[]
    for group in ('wide','paper_delay'):
        output=campaign/f'D_{group}';p=json.loads((output/'protocol.json').read_text())
        new,base=load(output),load(Path(p['base_run']))
        if len(new)!=p['planned_episodes']:raise ValueError('incomplete high-cap grid')
        cases=[]
        for ref,row in pair_new_failures(new,base,p['conditions']):
            a,b=episode_diagnostics(ref),episode_diagnostics(row)
            cases.append(dict(condition=row['condition'],suite=row['suite'],task_id=row['task_id'],episode=row['episode'],
                task=row['task'],directory=row['_directory'],baseline_directory=ref['_directory'],
                baseline_video=(Path(ref['_directory'])/'rollout.mp4').exists(),baseline_metrics=a,candidate_metrics=b,
                deltas={key:b[key]-a[key] for key in ['mean_position_error_mm','mean_actual_speed_mm_s','gripper_switches',
                    'final_clip_fraction','torque_near_limit_fraction']}))
        for condition in p['conditions']:
            selected=[c for c in cases if c['condition']==condition['name']]
            if not selected:continue
            summaries.append(dict(group=group,condition=condition['name'],new_failures=len(selected),
                mean_gripper_switch_change=float(np.mean([c['deltas']['gripper_switches'] for c in selected])),
                mean_position_error_change_mm=float(np.mean([c['deltas']['mean_position_error_mm'] for c in selected])),
                mean_actual_speed_change_mm_s=float(np.mean([c['deltas']['mean_actual_speed_mm_s'] for c in selected])),
                any_final_clip_cases=sum(c['candidate_metrics']['final_clip_fraction']>0 for c in selected)))
        combined+=cases
    dest=campaign/'crossrun_failure_diagnosis';dest.mkdir(exist_ok=True)
    atomic_json(dest/'analysis.json',dict(status='completed',source_sha256=digest(__file__),summaries=summaries,cases=combined,
        interpretation='Only baseline-success/candidate-failure pairs; equal episode weights. Associations and purposive video review, not causal attribution.'))
    lines=['# 新增高倍率失败的跨运行配对诊断','',
        '仅比较匹配1x成功、加速条件失败的相同初始状态。初始图像/模型、首预测、canary全部核对；按回合等权。', '',
        '| 条件 | 新增失败数 | 夹爪切换次数变化 | 目标误差变化mm | 实测末端速度变化mm/s | 出现最终裁剪的失败回合 |',
        '|---|---:|---:|---:|---:|---:|']
    for x in summaries:
        lines.append(f'| {x["condition"]} | {x["new_failures"]} | {x["mean_gripper_switch_change"]:+.1f} | {x["mean_position_error_change_mm"]:+.2f} | {x["mean_actual_speed_change_mm_s"]:+.1f} | {x["any_final_clip_cases"]} |')
    lines+=['','这些差异描述失败轨迹的特征，不能自动判定唯一原因。完整案例、视频路径及对应基线见analysis.json。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(analyze(args.campaign.resolve()),ensure_ascii=False))
