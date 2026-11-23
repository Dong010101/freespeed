"""Compare repeated resets and camera reads without policy inference."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from run_libero import observation_input,prepare_paths
from freespeed.libero_reset import reset_environment,model_geometry
from freespeed.libero_main import json_hash,atomic_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--mode',choices=['hard','soft','no_dither'],default='hard')
parser.add_argument('--repeats',type=int,default=20)
args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
prepare_paths()
from libero.libero.envs import OffScreenRenderEnv
source=Path('artifacts/libero_dev_native_20261119')
protocol=json.loads((source/'protocol.json').read_text())
task=next(t for t in protocol['tasks'] if t['suite']=='libero_goal' and t['task_id']==3)
state=torch.load(task['initial_file'],weights_only=False)[0]
base=source/'episodes/libero_goal/task_03/episode_000'
traces=[np.load(p/'trace.npz')['actions'] for p in sorted(base.iterdir()) if (p/'result.json').exists()]
env=OffScreenRenderEnv(bddl_file_name=task['bddl'],camera_heights=256,camera_widths=256)
reference=None;rows=[]
try:
 for iteration in range(args.repeats):
  if args.mode=='soft':
   env.env.hard_reset=False
   random.seed(203007);np.random.seed(203007);env.seed(203007);env.reset()
  else:reset_environment(env,203007)
  if args.mode=='no_dither':
   from OpenGL import GL
   GL.glDisable(GL.GL_DITHER)
  obs=env.set_init_state(state)
  for _ in range(10):obs,*_=env.step([0.]*6+[-1.])
  inputs=observation_input(obs,task['prompt'])
  actual={'state':inputs['observation/state'],'sim':env.get_sim_state().copy(),
          'image':inputs['observation/image'],'wrist_image':inputs['observation/wrist_image'],**model_geometry(env)}
  if reference is None:reference=actual
  differences={key:{'count':int(np.count_nonzero(reference[key]!=value)),
                    'max':float(np.max(np.abs(reference[key].astype(float)-value.astype(float))))}
               for key,value in actual.items() if not np.array_equal(reference[key],value)}
  row={'iteration':iteration,'different_arrays':differences}
  rows.append(row)
  print(json.dumps(row),flush=True)
  if differences:np.savez_compressed(args.output/f'difference_{iteration:03d}.npz',**actual)
  for action in traces[iteration%len(traces)]:env.step(action.tolist())
 atomic_json(args.output/'report.json',{'mode':args.mode,'repeats':len(rows),'equal':sum(not r['different_arrays'] for r in rows),'rows':rows})
finally:env.close()
