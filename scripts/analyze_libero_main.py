"""Paired task-stratified analysis; never mistake partial counts for a full benchmark."""
import argparse
import csv
import json
from pathlib import Path

from freespeed.libero_main import SUITES, atomic_json, paired_groups, paired_statistics


def analyze(output, final=False):
    protocol = json.loads((output / 'protocol.json').read_text())
    saved = [json.loads(p.read_text()) for p in sorted((output / 'episodes').glob('*/*/*/*/result.json'))
             if '.interrupted_' not in str(p)]
    if protocol['version'] >= 3 and len({r['inference_canary_sha256'] for r in saved}) > 1:
        raise ValueError('cannot combine different inference canaries')
    records, excluded = paired_groups(saved, protocol)
    expected = protocol['planned_episodes']
    groups = {}
    for record in records:
        key = (record['suite'], record['task_id'], record['episode'])
        group = groups.setdefault(record['condition'], {})
        if key in group:
            raise ValueError(f'duplicate trial {key}')
        group[key] = record
    per_condition = len(protocol['tasks']) * len(protocol['initial_states'])
    complete = (len(records) == expected and all(len(groups.get(c['name'], {})) == per_condition for c in protocol['conditions']))
    if final and not complete:
        raise ValueError(f'incomplete matrix: {len(records)}/{expected}')
    comparisons = []
    for c in protocol['conditions']:
        name = c['name']
        # Full method vs original baseline; one-step methods also vs own decoder.
        bases = ['reference_1x']
        if c['decoder'] == 'zero_noise_one_step' and name != 'one_step_1x':
            bases.append('one_step_1x')
        for base in bases:
            for suite in ('pooled', *SUITES):
                a, b = groups.get(base, {}), groups.get(name, {})
                keys = sorted(k for k in set(a) & set(b) if suite == 'pooled' or k[0] == suite)
                if not keys:
                    continue
                stats = paired_statistics([a[k] for k in keys], [b[k] for k in keys],
                                          bootstrap=20000 if final else 0)
                comparisons.append({'condition': name, 'reference': base, 'suite': suite, **stats})
    task_results = []
    for c in protocol['conditions']:
        a, b = groups.get('reference_1x', {}), groups.get(c['name'], {})
        for task in protocol['tasks']:
            keys = sorted(k for k in set(a) & set(b) if k[:2] == (task['suite'], task['task_id']))
            if keys:
                stats = paired_statistics([a[k] for k in keys], [b[k] for k in keys], bootstrap=20000 if final else 0)
                task_results.append({'condition': c['name'], 'suite': task['suite'], 'task_id': task['task_id'], **stats})
    report = {'status': 'completed' if complete else 'partial', 'completed_episodes': len(records),
              'saved_episodes': len(saved), 'excluded_groups': excluded, 'profile': protocol['profile'],
              'planned_episodes': expected, 'confidence_intervals_computed': final,
              'comparisons': comparisons, 'per_task': task_results,
              'notes': ['Simulation time only; no injected latency, no hardware speed claim.',
                        'PTS native d=0 is a 10-step adaptation, not the H=50 PTS paper setting.',
                        'Success-conditioned speedup excludes discordant failures; throughput includes all attempts.',
                        'Development benchmark; report the whole grid. Later ideas require independent evaluation.',
                        'Intervals are per comparison, unadjusted for multiple comparisons; best-rate selection is exploratory.']}
    atomic_json(output / 'analysis.json', report)
    if records:
        with (output / 'scores.csv.tmp').open('w', newline='') as stream:
            fields = ['suite', 'task_id', 'episode', 'condition', 'success', 'steps', 'simulation_s', 'wall_s', 'inference_s', 'clipped_steps']
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)
        (output / 'scores.csv.tmp').replace(output / 'scores.csv')
    lines = ['# 原生 LIBERO 评测', '', f"协议：{protocol['profile']}；状态：{report['status']}；有效配对 {len(records):,} / {expected:,} 回合，已保存 {len(saved):,} 回合。", '',
             f"{len(protocol['tasks'])} 个任务 × {len(protocol['initial_states'])} 个初始状态 × {len(protocol['conditions'])} 个条件；原生 ±1 控制器，20 Hz，10 步预测，8 步重规划窗口。",
             'PTS 为原生限幅、无注入延迟的适配版本；不是 PTS 论文的 50 步预测和延迟设置。', '',
             '下表只统计全部条件齐全且初始物理状态、场景几何、双相机图像严格一致的回合。',
             '这是开发预实验；不能据此宣称论文全量复现或成功率等效。', '',
             '| 条件 | 已配对回合 | 成功率 | 原始基线成功率 | 双方成功加速比 | 成功数/1000步 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in comparisons:
        if row['suite'] != 'pooled' or row['reference'] != 'reference_1x':
            continue
        speed = '—' if row['paired_speedup'] is None else f"{row['paired_speedup']:.3f}×"
        lines.append(f"| {row['condition']} | {row['n']} | {row['success_rate']:.1%} | {row['reference_success_rate']:.1%} | {speed} | {row['successes_per_1000_control_steps']:.3f} |")
    lines += ['', '逐任务和逐套件结果见 analysis.json，逐回合分数见 scores.csv。',
              '完成后计算 20,000 次任务分层的配对 bootstrap 95% 区间；未完成时不做统计结论。',
              '成功率差区间仅用于探索；少量回合或相同成功标签不能证明总体成功率等效。',
              '所有失败和超时计入吞吐量。挑选测试集上最优倍率仅作探索，不作为已独立验证的配置。',
              '模拟秒数与主机运行耗时分别保留；本实验不测真实控制延迟或真机速度。']
    temporary = output / 'REPORT.md.tmp'
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(output / 'REPORT.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    report = analyze(args.output.resolve(), args.final)
    print(json.dumps({k: report[k] for k in ['status', 'completed_episodes', 'planned_episodes']}))
