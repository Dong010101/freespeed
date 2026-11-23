"""Freeze only the cap=4 branches triggered by the original development rule."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from freespeed.libero_main import atomic_json, digest, json_hash

ROOT=Path(__file__).resolve().parents[1]


def prepare(base, output):
    old=json.loads((base/'protocol.json').read_text())
    report=json.loads((base/'analysis.json').read_text())
    scores={r['condition']:r for r in report['comparisons'] if r['suite']=='pooled' and r['matched_decoder']}
    triggers=[]; conditions=[]
    for group in ('native','wide'):
        evidence=[]
        for family in ('pts_k','pts'):
            hi=scores[f'{group}__{family}_3x'];lo=scores[f'{group}__{family}_2.5x']
            passes=(hi['success_difference']>=-.02 and hi['throughput_ratio']>=1 and
                    hi['paired_speedup'] is not None and lo['paired_speedup'] is not None and
                    hi['paired_speedup']/lo['paired_speedup']>=1.03 and hi['throughput_ratio']>=lo['throughput_ratio'])
            evidence.append(dict(family=family,triggered=passes,relative_speed_gain=hi['paired_speedup']/lo['paired_speedup']-1,
                                 success_difference=hi['success_difference'],throughput_ratio=hi['throughput_ratio']))
        triggered=any(r['triggered'] for r in evidence)
        triggers.append(dict(group=group,triggered=triggered,evidence=evidence))
        if triggered:
            for family in ('pts_k','pts'):
                c=copy.deepcopy(next(c for c in old['conditions'] if c['name']==f'{group}__{family}_3x'))
                c.update(name=f'{group}__{family}_4x',rate=4.)
                conditions.append(c)
    if not conditions:
        raise ValueError('no preregistered extension branch triggered')
    output.mkdir(parents=True,exist_ok=False)
    p=copy.deepcopy(old)
    p.update(run_id=output.name,conditions=conditions,planned_episodes=len(old['tasks'])*5*len(conditions),
             base_run=str(base),base_protocol_sha256=json_hash(old),extension_triggers=triggers,
             analysis_kind='preregistered_development_extension',analyzer='analyze_libero_A_extension.py')
    p['probe_conditions']=[c['name'] for c in conditions]
    for job in p['parallel_check_jobs']:
        job['condition_names']=p['probe_conditions']
    for path in [Path(__file__),ROOT/'scripts/analyze_libero_A_extension.py']:
        p['sources'][str(path.resolve())]=digest(path)
    for name,expected in p['sources'].items():
        assert digest(name)==expected
        source=Path(name);dest=output/'source_snapshot'/source.relative_to(ROOT.parent)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    shutil.copy2(base/'checkpoint_verified.json',output/'checkpoint_verified.json')
    atomic_json(output/'protocol.json',p)
    (output/'protocol.sha256').write_text(json_hash(p)+'\n')
    print(json.dumps(dict(output=str(output),episodes=p['planned_episodes'],triggers=triggers)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();prepare(a.base.resolve(),a.output.resolve())
