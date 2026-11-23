"""Replay the identical recorded action prefix and inspect live input rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from freespeed.libero_reset import reset_environment
from freespeed.libero_main import trial_seed
from run_libero import observation_input, prepare_paths


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--disable-dither',action='store_true')
    p.add_argument('--repeats',type=int,default=6)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    prepare_paths()
    from libero.libero.envs import OffScreenRenderEnv
    root=Path(__file__).resolve().parents[1]/'artifacts/libero_speed_limits_A_20261119'
    protocol=json.loads((root/'protocol.json').read_text())
    task=next(t for t in protocol['tasks'] if t['suite']=='libero_goal' and t['task_id']==0)
    init=torch.load(task['initial_file'],weights_only=False)[49]
    source=root/'parallel_1/libero_goal/task_00/episode_049/native__freespeed_4x/trace.npz'
    with np.load(source) as z:actions=z['actions'][:32].copy()
    env=OffScreenRenderEnv(bddl_file_name=task['bddl'],camera_heights=256,camera_widths=256)
    signatures=[]
    try:
        for repeat in range(a.repeats):
            reset_environment(env,trial_seed('libero_goal',0,49))
            if a.disable_dither:
                from OpenGL import GL
                env.sim._render_context_offscreen.gl_ctx.make_current()
                GL.glDisable(GL.GL_DITHER)
            obs=env.set_init_state(init)
            for _ in range(10):obs,_,_,_=env.step([0.]*6+[-1.])
            for action in actions:obs,_,_,_=env.step(action.tolist())
            for redraw in range(3):
                if redraw:
                    env.env._update_observables(force=True)
                    obs=env.env._get_observations()
                inp=observation_input(obs,task['prompt'])
                arrays={'image':inp['observation/image'],'wrist':inp['observation/wrist_image'],
                        'state':inp['observation/state'],'sim':env.get_sim_state().copy()}
                np.savez_compressed(a.output/f'{repeat}_{redraw}.npz',**arrays)
                signatures.append({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})
        (a.output/'hashes.json').write_text(json.dumps(signatures,indent=2))
        print(json.dumps({k:len({s[k] for s in signatures}) for k in signatures[0]}))
    finally:env.close()
