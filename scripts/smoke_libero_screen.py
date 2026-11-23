"""Tiny real-MuJoCo adapter/resume test with a fake policy, never formal evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from freespeed.libero_main import atomic_json, digest, json_hash
from freespeed.libero_screening import screening_conditions
from freespeed.libero_screen_episode import run_screen_episode
import libero_next_worker as base
from prepare_libero_screen import BASE


class FakeClient:
    def __init__(self,*args):self._ws=self;self.index=0
    def close(self):pass
    def get_server_metadata(self):return dict(run_id='screen_smoke',inference_canary_sha256='fake-policy-not-scientific-evidence')
    def infer(self,obs):
        if '_libero_reset_seed' in obs:
            self.index=0
            return dict(reset=True,decoder=obs['_decoder'])
        action=np.zeros((50,7),dtype=np.float32);action[:,0]=.01;action[:,6]=-1
        r=dict(actions=action,request_index=self.index,decode_wall_s=0.,noise_sha256=hashlib.sha256(action.tobytes()).hexdigest())
        self.index+=1;return r


def main(output):
    output.mkdir(parents=True,exist_ok=False)
    old=json.loads((BASE/'protocol.json').read_text())
    chosen=[('libero_spatial',0),('libero_object',0),('libero_goal',0),('libero_goal',4),('libero_10',0),('libero_10',4)]
    tasks=[{**next(t for t in old['auxiliary_tasks'] if (t['suite'],t['task_id'])==(s,i)),'max_steps':6} for s,i in chosen]
    cs=screening_conditions()
    p=dict(run_id='screen_smoke',profile='topic_screening',sources={},tasks=tasks,
           conditions=[cs[0],cs[-1]],jobs=[dict(suite=s,task_id=i,episodes=[47]) for s,i in chosen],
           settle_steps=10,initial_image_attempts=3)
    atomic_json(output/'protocol.json',p);(output/'protocol.sha256').write_text(json_hash(p))
    partial=output/'episodes/libero_spatial/task_00/episode_047'/cs[0]['name']
    partial.mkdir(parents=True);(partial/'partial.txt').write_text('simulate interrupted worker')
    base.Client=FakeClient;base.run_episode=run_screen_episode
    for i in range(6):base.run_job(output,i,0,False)
    committed=list((output/'episodes').glob('*/*/*/*/result.json'))
    assert len(committed)==12
    hashes={str(f):digest(f) for path in committed for f in path.parent.iterdir() if f.is_file()}
    def forbidden(*args,**kwargs):raise AssertionError('resume attempted to rerun a committed episode')
    base.run_episode=forbidden
    for i in range(6):base.run_job(output,i,0,False)
    assert all(digest(path)==sha for path,sha in hashes.items())
    assert len(list(partial.parent.glob(cs[0]['name']+'.interrupted_*')))==1
    atomic_json(output/'SMOKE_PASSED.json',dict(status='passed',tasks=6,fake_policy_episodes=12,
                checks=['actual native MuJoCo reset/step','paired images/model/state','goal predicates','contact/pose schema',
                        'resume leaves committed files byte-identical','interrupted attempt retained'],
                limitation='fake policy and six-step timeouts; not scientific outcomes'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
