"""Analyze independent native/wide grids and freeze development-only candidates."""
import argparse
import csv
import json
from pathlib import Path

from freespeed.libero_main import SUITES, atomic_json, paired_groups, paired_statistics


def select_candidates(comparisons, conditions, margin=.02):
    pooled = {r['condition']: r for r in comparisons if r['suite'] == 'pooled' and r['matched_decoder']}
    selected = []
    for group in ('native', 'wide'):
        for family, method, decoder in [('freespeed', 'freespeed', 'stochastic_10_step'),
                                         ('pts_k', 'pts', 'stochastic_10_step'),
                                         ('pts', 'pts', 'zero_noise_one_step')]:
            options = [c for c in conditions if c['controller_group'] == group and
                       c['method'] == method and c['decoder'] == decoder]
            eligible = [c for c in options if c['name'] in pooled and
                        pooled[c['name']]['success_difference'] >= -margin - 1e-12 and
                        pooled[c['name']]['throughput_ratio'] >= 1 and pooled[c['name']]['paired_speedup'] is not None]
            if eligible:
                fastest = max(pooled[c['name']]['paired_speedup'] for c in eligible)
                shortlist = [c for c in eligible if pooled[c['name']]['paired_speedup'] >= fastest / 1.02]
                chosen = min(shortlist, key=lambda c: (c['rate'], -pooled[c['name']]['throughput_ratio']))
            else:
                chosen = next(c for c in conditions if c['controller_group'] == group and
                              c['method'] == 'reference' and c['decoder'] == decoder)
            selected.append({'group': group, 'family': family, 'condition': chosen,
                             'accelerated_candidate_found': bool(eligible), 'eligible': [c['name'] for c in eligible]})
    return selected


def analyze(output, final=False):
    p = json.loads((output / 'protocol.json').read_text())
    saved = [json.loads(f.read_text()) for f in sorted((output / 'episodes').glob('*/*/*/*/result.json'))
             if '.interrupted_' not in str(f)]
    if len({r['inference_canary_sha256'] for r in saved}) > 1:
        raise ValueError('different inference canaries')
    records, excluded = paired_groups(saved, p)
    complete = len(records) == p['planned_episodes']
    if final and not complete:
        raise ValueError('cannot freeze candidates from an incomplete grid')
    groups = {}
    for r in records:
        groups.setdefault(r['condition'], {})[(r['suite'], r['task_id'], r['episode'])] = r
    comparisons, per_task = [], []
    for c in p['conditions']:
        refs = list(dict.fromkeys([c['reference'], c['matched_reference']]))
        if c['controller_group'] == 'wide' and c['method'] == 'freespeed':
            refs.append('native__reference_1x')
        for base in refs:
            for suite in ('pooled', *SUITES):
                a, b = groups.get(base, {}), groups.get(c['name'], {})
                keys = sorted(k for k in a.keys() & b.keys() if suite == 'pooled' or k[0] == suite)
                if not keys:
                    continue
                aa, bb = [a[k] for k in keys], [b[k] for k in keys]
                stats = paired_statistics(aa, bb, bootstrap=20000 if final else 0)
                den = stats['reference_successes_per_1000_control_steps']
                stats['throughput_ratio'] = stats['successes_per_1000_control_steps'] / den if den else None
                steps = sum(r['steps'] for r in bb)
                stats['clipped_step_fraction'] = sum(r['clipped_steps'] for r in bb) / steps
                stats['above_native_step_fraction'] = sum(r['above_native_steps'] for r in bb) / steps
                comparisons.append(dict(condition=c['name'], reference=base, controller_group=c['controller_group'],
                                        matched_decoder=base == c['matched_reference'], suite=suite, **stats))
        a, b = groups.get(c['matched_reference'], {}), groups.get(c['name'], {})
        for task in p['tasks']:
            keys = sorted(k for k in a.keys() & b.keys() if k[:2] == (task['suite'], task['task_id']))
            if keys:
                per_task.append(dict(condition=c['name'], reference=c['matched_reference'], suite=task['suite'], task_id=task['task_id'],
                                     **paired_statistics([a[k] for k in keys], [b[k] for k in keys], bootstrap=0)))
    report = dict(status='completed' if complete else 'partial', completed_episodes=len(records), saved_episodes=len(saved),
                  planned_episodes=p['planned_episodes'], excluded_groups=excluded, comparisons=comparisons, per_task=per_task,
                  confidence_intervals_computed=final, notes=['Development scan; selected rates require independent confirmation.',
                  'Native and wide are separate controller interventions; d=0 H=10, not PTS paper settings.',
                  'Speed uses joint successes; throughput includes all failures and timeouts.'])
    atomic_json(output / 'analysis.json', report)
    if final:
        atomic_json(output / 'candidates.json', {'status': 'frozen_from_development', 'margin': p['selection_margin'],
                    'confirmation_states': p['confirmation_states'],
                    'candidates': select_candidates(comparisons, p['conditions'], p['selection_margin'])})
    if records:
        with (output / 'scores.csv.tmp').open('w') as stream:
            fields = ['suite', 'task_id', 'episode', 'condition', 'controller_group', 'success', 'steps',
                      'simulation_s', 'wall_s', 'inference_s', 'clipped_steps', 'above_native_steps']
            w = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            w.writeheader(); w.writerows(records)
        (output / 'scores.csv.tmp').replace(output / 'scores.csv')
    lines = ['# 加速边界开发扫描', '', f"状态：{report['status']}；完整配对 {len(records)} / {p['planned_episodes']}；已保存 {len(saved)}。",
             '', '12 任务 ×5 初始状态；每个控制器 14 条件。20 Hz、H=10、d=0。',
             '原生 ±1 与同比放宽 ±4 分组报告；夹爪、增益和单位动作映射保持原约定。',
             '表中每项相对同控制器、同解码的 1×；其他参考对比见 analysis.json。', '',
             '| 条件 | N | 成功率 | 基线 | 实际加速 | 吞吐比 | 控制步限幅比例 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in comparisons:
        if r['suite'] == 'pooled' and r['matched_decoder']:
            speed = f"{r['paired_speedup']:.3f}×" if r['paired_speedup'] is not None else '—'
            throughput = f"{r['throughput_ratio']:.3f}×" if r['throughput_ratio'] is not None else '—'
            lines.append(f"| {r['condition']} | {r['n']} | {r['success_rate']:.1%} | {r['reference_success_rate']:.1%} | {speed} | {throughput} | {r['clipped_step_fraction']:.1%} |")
    lines += ['', '成功率 0/2/5 个百分点容差用于分别观察边界；本表不能证明成功率等效。',
              '完成后按预先规则冻结候选。失败不重跑，旧实验不并入。确认状态 20–29 尚未用于此扫描。']
    (output / 'REPORT.md.tmp').write_text('\n'.join(lines) + '\n')
    (output / 'REPORT.md.tmp').replace(output / 'REPORT.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    r = analyze(args.output.resolve(), args.final)
    print(json.dumps({k: r[k] for k in ('status', 'completed_episodes', 'planned_episodes')}))
