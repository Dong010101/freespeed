"""Analyze a fixed high-cap grid without filtering failed or slow conditions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from freespeed.libero_main import SUITES, atomic_json, digest, initial_signature, json_hash
from freespeed.libero_confirmation import paired_inference, STATISTICS
from analyze_libero_stage import load_committed, plots


def family(c):
    return 'freespeed' if c['method'] == 'freespeed' else 'pts_k' if c['decoder'] == 'stochastic_10_step' else 'pts'


def select_followups(comparisons, conditions, new_names):
    """Compare old/new speed frontiers at fixed success budgets, and throughput."""
    scores = {r['condition']: r for r in comparisons if r['suite'] == 'pooled' and r['matched_decoder']}
    decisions = []
    for group in sorted({c['controller_group'] for c in conditions}):
        for method in ('pts_k', 'pts'):
            options = [c for c in conditions if c['method'] == 'pts' and family(c) == method and c['controller_group'] == group]
            if not options:
                continue
            triggers, frontiers = [], []
            for margin in (0., .02, .05):
                eligible = [c for c in options if c['name'] in scores and
                            scores[c['name']]['success_difference'] >= -margin-1e-12 and
                            scores[c['name']]['throughput_ratio'] is not None and scores[c['name']]['throughput_ratio'] >= 1 and
                            scores[c['name']]['paired_speedup'] is not None]
                old = [c for c in eligible if c['name'] not in new_names]
                new = [c for c in eligible if c['name'] in new_names]
                for metric in ('paired_speedup', 'throughput_ratio'):
                    key = lambda c: (scores[c['name']][metric], -c['rate'])
                    prior = max(old, key=key) if old else None
                    winner = max(eligible, key=key) if eligible else None
                    frontiers.append(dict(margin=margin, metric=metric, incumbent=prior, winner=winner))
                    if not prior:
                        continue
                    for candidate in new:
                        gain = scores[candidate['name']][metric] / scores[prior['name']][metric] - 1
                        if gain >= .03-1e-12:
                            triggers.append(dict(condition=candidate, incumbent=prior, margin=margin,
                                                 metric=metric, relative_gain=gain))
            # One frozen new condition per family/group; strict success budget first.
            chosen = min(triggers, key=lambda x: (x['margin'], -x['relative_gain'], x['condition']['rate'])) if triggers else None
            decisions.append(dict(group=group, family=method, triggered=bool(chosen), selected=chosen,
                                  frontiers=frontiers, all_triggers=triggers))
    return decisions


def merged_rows(output, final):
    p, own, excluded, saved = load_committed(output, final)
    rows, conditions = list(own), list(p['conditions'])
    if p.get('base_run'):
        base = Path(p['base_run'])
        bp, prior, _, _ = load_committed(base, final)
        if json_hash(bp) != p['base_protocol_sha256']:
            raise ValueError('base protocol mismatch')
        if final:
            receipt = json.loads((base/'watchdog/final_acceptance.json').read_text())
            if receipt['status'] != 'passed':
                raise ValueError('base acceptance missing')
            for path, expected in receipt['records'].items():
                if digest(base/path) != expected:
                    raise ValueError('base record changed')
        group = p['stress_group']
        rows = [r for r in prior if r['controller_group'] == group] + rows
        conditions = [c for c in bp['conditions'] if c['controller_group'] == group] + conditions
        groups = {}
        for row in rows:
            groups.setdefault((row['suite'], row['task_id'], row['episode']), []).append(row)
        for group_rows in groups.values():
            if len({initial_signature(r) for r in group_rows}) != 1:
                raise ValueError('cross-run initial mismatch')
            for decoder in {r['decoder'] for r in group_rows}:
                if len({r['first_prediction_sha256'] for r in group_rows if r['decoder'] == decoder}) != 1:
                    raise ValueError('cross-run prediction mismatch')
        if len({r['inference_canary_sha256'] for r in rows}) > 1:
            raise ValueError('cross-run inference canary mismatch')
    return p, rows, conditions, len(own), excluded, saved


def analyze(output, final=False):
    p, rows, conditions, own_count, excluded, saved = merged_rows(output, final)
    grouped = {}
    for row in rows:
        grouped.setdefault(row['condition'], {})[(row['suite'], row['task_id'], row['episode'])] = row
    comparisons, primary = [], []
    for c in conditions:
        refs = list(dict.fromkeys([c['matched_reference'], c['reference']]))
        refs += [x['reference'] for x in p.get('primary_comparisons', []) if x['condition'] == c['name']]
        for ref in dict.fromkeys(refs):
            a, b = grouped.get(ref, {}), grouped.get(c['name'], {})
            for suite in ('pooled', *SUITES):
                keys = sorted(k for k in a.keys() & b.keys() if suite == 'pooled' or k[0] == suite)
                if not keys:
                    continue
                aa, bb = [a[k] for k in keys], [b[k] for k in keys]
                stats = paired_inference(aa, bb, final=final and suite == 'pooled')
                steps = sum(r['steps'] for r in bb)
                comparisons.append(dict(condition=c['name'], reference=ref, suite=suite,
                    controller_group=c['controller_group'], matched_decoder=ref == c['matched_reference'],
                    clipped_step_fraction=sum(r['clipped_steps'] for r in bb)/steps,
                    above_native_step_fraction=sum(r['above_native_steps'] for r in bb)/steps, **stats))
    if final:
        for spec in p.get('primary_comparisons', []):
            row = next(r for r in comparisons if r['suite'] == 'pooled' and r['condition'] == spec['condition'] and r['reference'] == spec['reference'])
            entry = {**row, **spec}
            ci = row['adjusted']
            margin = spec['development_margin'] if spec['role'] == 'matched_1x' else .02
            metric = 'speed' if spec['selection_metric'] == 'paired_speedup' else 'throughput'
            entry['selected_budget_evidence'] = dict(margin=margin, metric=metric,
                passed=bool(ci['success']['lower'] >= -margin and ci['throughput']['lower'] > 1 and
                            (ci['speed']['lower'] > 1 if spec['role'] == 'matched_1x' else ci[metric]['lower'] > 1)),
                note='5pp is supplementary; old-frontier comparison uses 2pp success margin; strict2pp decision is retained separately.')
            primary.append(entry)
    report = dict(status='completed' if own_count == p['planned_episodes'] else 'partial', stage=p['stage'],
        completed_episodes=own_count, saved_episodes=saved, planned_episodes=p['planned_episodes'], combined_episodes=len(rows),
        excluded_groups=excluded, confidence_intervals_computed=final, comparisons=comparisons, primary=primary,
        statistics=STATISTICS, note='High-cap stress scan: all failures/timeouts retained; paired speed conditions on joint success; separate checkpoints.')
    if final and p['analysis_kind'] != 'confirmation':
        decisions = select_followups(comparisons, conditions, {c['name'] for c in p['conditions']})
        atomic_json(output/'candidates.json', dict(status='frozen_from_development', candidates=decisions,
            confirmation_states=p['confirmation_states'], rule=p['followup_rule']))
    if final:
        plots(output, report, conditions)
    atomic_json(output/'analysis.json', report)
    with (output/'scores.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['suite','task_id','episode','condition','success','steps','simulation_s','wall_s','protocol_sha256'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    lines = [f'# {p["stage"]}: PTS 高倍率实验', '', f'新增正式回合 {own_count}/{p["planned_episodes"]}。',
        '实际加速仅使用双方成功配对；吞吐计入全部失败和超时。所有档位完整保留。', '',
        '| 条件 | N | 成功率 | 基线成功率 | 共同成功数 | 实际加速 | 吞吐比 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        if r['suite'] == 'pooled' and r['matched_decoder']:
            speed = f'{r["paired_speedup"]:.3f}' if r['paired_speedup'] is not None else '不可估计'
            lines.append(f'| {r["condition"]} | {r["n"]} | {r["success_rate"]:.1%} | {r["reference_success_rate"]:.1%} | {r["joint_successes"]} | {speed} | {r["throughput_ratio"]:.3f} |')
    if final and p['analysis_kind'] != 'confirmation':
        lines += ['', '独立确认触发：固定成功率下降容差 0/2/5pp，吞吐≥1；新档位使同容差下旧最佳速度或吞吐提升至少3%。5pp单列补充。']
        for d in decisions:
            lines.append(f'- {d["family"]}: '+(json.dumps(d['selected'], ensure_ascii=False) if d['triggered'] else '未触发；没有达到预定的增益门槛。'))
    if primary:
        lines += ['', '独立确认：最多8个预定比较校正；严格2pp判定与选定容差的补充结果分列。', '',
                  '| 候选 | 对照 | 成功率差 | 实际加速 | 吞吐比 | 严格2pp判定 | 选定容差证据 |',
                  '|---|---|---:|---:|---:|---|---|']
        for r in primary:
            speed=f'{r["paired_speedup"]:.3f}' if r['paired_speedup'] is not None else '不可估计'
            lines.append(f'| {r["condition"]} | {r["reference"]} | {r["success_difference"]:.2%} | {speed} | {r["throughput_ratio"]:.3f} | {r["adjusted"]["decision"]} | {r["selected_budget_evidence"]["passed"]} |')
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return report


def episode_diagnostics(row):
    directory = Path(row['_directory'])
    with np.load(directory/'trace.npz') as tr, np.load(directory/'tracking.npz') as tk:
        action, effective, state = tr['actions'], tr['effective_arm_actions'], tr['states']
        n = len(action)
        if len(tk['eef_pos']) != n:
            raise ValueError('tracking/action alignment mismatch')
        actual = tk['eef_pos'] - state[:, :3]
        goal = tk['goal_pos'] - state[:, :3]
        control = np.abs(tk['applied_ctrl'])
        limits = np.maximum(np.abs(row['controller']['actuator_min']), np.abs(row['controller']['actuator_max']))
        switches = np.r_[False, np.diff(np.sign(action[:, 6])) != 0]
        window = np.convolve(switches.astype(int), np.ones(11, int), mode='full')[:n] > 0
        gspeed = np.linalg.norm(np.diff(state[:, -2:], axis=0), axis=1)*20
        residual = tk['position_error']
        constraints = json.loads((directory/'constraints.json').read_text())
        metrics = dict(steps=n, mean_position_error_mm=float(np.mean(residual)*1000),
            p95_position_error_mm=float(np.quantile(residual, .95)*1000),
            mean_rotation_error_deg=float(np.rad2deg(tk['rotation_error']).mean()),
            mean_actual_speed_mm_s=float(np.linalg.norm(actual, axis=1).mean()*20000),
            mean_target_increment_mm=float(np.linalg.norm(goal, axis=1).mean()*1000),
            final_clip_fraction=float(np.any(np.abs(action[:, :6]-effective) > 1e-10, axis=1).mean()),
            torque_near_limit_fraction=float(np.any(control >= .99*limits, axis=1).mean()),
            gripper_switches=int(switches.sum()), gripper_motion_fraction=float((gspeed > .02).mean()) if len(gspeed) else 0.,
            position_error_near_gripper_switch_mm=float(residual[window].mean()*1000) if window.any() else None,
            position_error_outside_gripper_switch_mm=float(residual[~window].mean()*1000) if (~window).any() else None)
        for name in ('actuator', 'gripper', 'latency', 'tail', 'at_cap'):
            metrics[name+'_constraint_fraction'] = sum(bool(c.get(name)) for c in constraints)/n
        # For FreeSpeed rates[:,0] is the configured multiplier, not observed progress.
        metrics['mean_path_progress_per_step'] = float(tr['rates'][:, 0].mean()) if row['method'] == 'pts' else None
        metrics['evidence'] = 'descriptive trajectory diagnostics; no object/contact state or causal phase labels'
        return metrics


def diagnose(outputs, destination):
    destination.mkdir(parents=True, exist_ok=True)
    all_rows, metrics = [], []
    for output in outputs:
        p, rows, _, _ = load_committed(output, True)
        for row in rows:
            row['_source'] = str(output)
            m = episode_diagnostics(row)
            metrics.append(dict(source=str(output), condition=row['condition'], suite=row['suite'], task_id=row['task_id'],
                                episode=row['episode'], success=row['success'], **m))
        all_rows += rows
    aggregates = []
    for source, condition in sorted({(m['source'],m['condition']) for m in metrics}):
        for subset in ('all','success','failure'):
            selected = [m for m in metrics if m['source']==source and m['condition']==condition and
                        (subset=='all' or m['success']==(subset=='success'))]
            if not selected:
                continue
            fields = [k for k,v in selected[0].items() if isinstance(v,(float,int)) and k not in ('task_id','episode','success','steps')]
            result = dict(source=source, condition=condition, subset=subset, n=len(selected))
            for field in fields:
                values = [m[field] for m in selected if m[field] is not None]
                result[field] = float(np.mean(values)) if values else None
            aggregates.append(result)
    paired = []
    index = {(r['_source'],r['condition'],r['suite'],r['task_id'],r['episode']):r for r in all_rows}
    metric_index = {(r['source'],r['condition'],r['suite'],r['task_id'],r['episode']):r for r in metrics}
    for output in outputs:
        p = json.loads((output/'protocol.json').read_text())
        for c in p['conditions']:
            if c['method']=='reference':
                continue
            failures = []
            for r in all_rows:
                if r['_source']!=str(output) or r['condition']!=c['name'] or r['success']:
                    continue
                key = (str(output), c['matched_reference'], r['suite'], r['task_id'], r['episode'])
                ref = index.get(key)
                if ref and ref['success']:
                    m = metric_index[(str(output),r['condition'],r['suite'],r['task_id'],r['episode'])]
                    bm = metric_index[key]
                    failures.append(dict(suite=r['suite'],task_id=r['task_id'],episode=r['episode'],directory=r['_directory'],
                        baseline_directory=ref['_directory'], position_error_change_mm=m['mean_position_error_mm']-bm['mean_position_error_mm'],
                        clip_fraction=m['final_clip_fraction'], torque_near_limit_fraction=m['torque_near_limit_fraction']))
            if failures:
                paired.append(dict(source=str(output),condition=c['name'],new_failures=len(failures),cases=failures))
    atomic_json(destination/'diagnostics.json',dict(status='completed', episodes=len(metrics), aggregates=aggregates,
        paired_new_failures=paired, limitation='Tracking residual and gripper proximity are associations, not proven causes. No contact/object labels.'))
    atomic_json(destination/'episode_metrics.json',metrics)
    lines = ['# 高倍率轨迹诊断', '', f'已检查 {len(metrics)} 个回合的动作和跟踪数据。',
        '按回合等权汇总。目标误差是控制步结束时目标与末端的残差；较大目标本身会增大误差，不能单独证明控制失效。',
        '夹爪窗口是指令切换后11步的描述性窗口，不是接触或抓取成功标签。扭矩接近限值以采样时刻≥99%计，不能排除步内饱和。', '',
        '| 条件 | 子集 | N | 平均位置误差mm | 平均实际速度mm/s | 裁剪步比例 | 动作边界约束 | 夹爪约束 | 扭矩近限值 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in aggregates:
        lines.append(f'| {a["condition"]} | {a["subset"]} | {a["n"]} | {a["mean_position_error_mm"]:.2f} | {a["mean_actual_speed_mm_s"]:.1f} | {a["final_clip_fraction"]:.1%} | {a["actuator_constraint_fraction"]:.1%} | {a["gripper_constraint_fraction"]:.1%} | {a["torque_near_limit_fraction"]:.1%} |')
    lines += ['', '## 基线成功、加速条件失败的配对案例', '', '完整清单和视频路径见 diagnostics.json；后续视频核查应单列观察及不确定原因。']
    for group in paired:
        lines.append(f'- {group["condition"]}: {group["new_failures"]} 个新增失败。')
    (destination/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return len(metrics)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--final',action='store_true')
    parser.add_argument('--diagnose',type=Path,nargs='+')
    args=parser.parse_args()
    if args.diagnose:
        print(diagnose([p.resolve() for p in args.diagnose],args.output.resolve()))
    else:
        result=analyze(args.output.resolve(),args.final)
        print(json.dumps({k:result[k] for k in ('status','completed_episodes','planned_episodes')}))
