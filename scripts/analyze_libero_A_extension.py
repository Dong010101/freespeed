"""Combine the preregistered A cap=4 extension with its immutable base scan."""
import argparse
import json
from pathlib import Path

from freespeed.libero_main import atomic_json, digest, initial_signature, json_hash, paired_statistics
from analyze_libero_speed_limits import select_candidates


def analyze(output, final=False):
    protocol = json.loads((output/'protocol.json').read_text())
    base = Path(protocol['base_run'])
    base_protocol = json.loads((base/'protocol.json').read_text())
    assert json_hash(base_protocol) == protocol['base_protocol_sha256']
    accepted = json.loads((base/'watchdog/final_acceptance.json').read_text())
    assert accepted['status'] == 'passed' and accepted['episodes'] == 1680
    rows = []
    for root, p in [(base, base_protocol), (output, protocol)]:
        for path in sorted((root/'episodes').glob('*/*/*/*/result.json')):
            if '.interrupted_' in str(path):
                continue
            row = json.loads(path.read_text())
            assert row['protocol_sha256'] == json_hash(p)
            assert row['trace_sha256'] == digest(path.parent/'trace.npz')
            if root == base:
                assert accepted['records'][str(path.relative_to(base))] == digest(path)
            rows.append(row)
    added = sum(r['protocol_sha256'] == json_hash(protocol) for r in rows)
    complete = added == protocol['planned_episodes']
    if final and not complete:
        raise ValueError('extension is incomplete')
    assert len({r['inference_canary_sha256'] for r in rows}) == 1
    paired = {}
    for row in rows:
        key = row['suite'], row['task_id'], row['episode']
        paired.setdefault(key, []).append(row)
    for group in paired.values():
        assert len({initial_signature(r) for r in group}) == 1
        for decoder in {r['decoder'] for r in group}:
            assert len({r['first_prediction_sha256'] for r in group if r['decoder'] == decoder}) == 1
    matrix = base_protocol['conditions'] + protocol['conditions']
    groups = {}
    for row in rows:
        groups.setdefault(row['condition'], {})[(row['suite'], row['task_id'], row['episode'])] = row
    comparisons = []
    for condition in matrix:
        group = groups.get(condition['name'], {})
        reference = groups[condition['matched_reference']]
        keys = sorted(group.keys() & reference.keys())
        if not keys:
            continue
        stats = paired_statistics([reference[k] for k in keys], [group[k] for k in keys],
                                  bootstrap=20000 if final else 0)
        stats['throughput_ratio'] = stats['successes_per_1000_control_steps'] / stats['reference_successes_per_1000_control_steps']
        comparisons.append(dict(condition=condition['name'], reference=condition['matched_reference'],
                                suite='pooled', matched_decoder=True, **stats))
    report = dict(status='completed' if complete else 'partial', completed_episodes=added,
                  planned_episodes=protocol['planned_episodes'], base_episodes=1680,
                  combined_episodes=len(rows), excluded_groups=[], confidence_intervals_computed=final,
                  comparisons=comparisons, source_runs=[str(base), str(output)],
                  note='Preregistered cap=4 development extension; no confirmation data used.')
    atomic_json(output/'analysis.json', report)
    if final:
        atomic_json(output/'candidates.json', dict(status='frozen_from_development',
                    candidates=select_candidates(comparisons, matrix, .02), confirmation_states=list(range(20,30)),
                    margin=.02, source_protocols=[json_hash(base_protocol),json_hash(protocol)]))
    import csv
    with (output/'scores.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['condition','suite','task_id','episode','success','steps','protocol_sha256'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    lines = ['# A 阶段预注册 cap=4 扩展', '', f'新增 {added}/{protocol["planned_episodes"]} 回合；原扫描 1,680 回合，合计 {len(rows)}。',
             '原始文件保持不变；跨运行初始状态、图像、模型、首预测及推理指纹一致才合并。', '',
             '| 条件 | N | 成功率 | 实际加速 | 吞吐比 |', '| --- | ---: | ---: | ---: | ---: |']
    for r in comparisons:
        speed = f'{r["paired_speedup"]:.3f}×' if r['paired_speedup'] is not None else '—'
        lines.append(f'| {r["condition"]} | {r["n"]} | {r["success_rate"]:.1%} | {speed} | {r["throughput_ratio"]:.3f}× |')
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args(); result=analyze(args.output.resolve(),args.final)
    print(json.dumps({k:result[k] for k in ('status','completed_episodes','planned_episodes')}))
