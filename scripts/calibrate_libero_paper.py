"""Document local single-axis pulse response without tuning the paper box."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from freespeed.libero_main import atomic_json, digest, json_hash, trial_seed
from freespeed.libero_render import configure_rendering
from freespeed.libero_reset import reset_environment
from freespeed.libero_speed_limits import configure_controller, tracking_snapshot
from run_libero import prepare_paths


def run(base, output):
    output.mkdir(parents=True, exist_ok=False)
    os.environ['LIBERO_CONFIG_PATH'] = str(output/'libero_config')
    prepare_paths()
    from libero.libero.envs import OffScreenRenderEnv
    protocol = json.loads((base/'protocol.json').read_text())
    task = next(t for t in protocol['auxiliary_tasks'] if t['suite']=='libero_spatial' and t['task_id']==0)
    plan = dict(task=task, state=49, seed=trial_seed(task['suite'],0,49),
                levels=[.5,1.,1.5,2.,2.5,3.,4.], axes=[0,1,2], signs=[-1,1], pulse_steps=[1,4,8],
                control_hz=20, initial_settle=40, lift_steps=12, lift_command=.5, rest_steps=40,
                nominal_gain_m=.0128, tolerance=.05, controller_limit=4.,
                source_sha256=digest(__file__),
                note='Paper does not specify pulse duration. These three durations are local diagnostics; no box retuning. Native torque limits retained. Contact and workspace effects are recorded.')
    atomic_json(output/'protocol.json',plan)
    (output/'protocol.sha256').write_text(json_hash(plan)+'\n')
    states=torch.load(task['initial_file'],map_location='cpu',weights_only=False)
    env=OffScreenRenderEnv(bddl_file_name=task['bddl'],camera_heights=256,camera_widths=256)
    records=[]
    try:
        for ticks in plan['pulse_steps']:
            for axis in plan['axes']:
                for sign in plan['signs']:
                    for level in plan['levels']:
                        reset_environment(env,plan['seed']);configure_rendering(env)
                        env.set_init_state(states[49])
                        for _ in range(plan['initial_settle']):env.step([0.]*6+[-1.])
                        controller=configure_controller(env.robots[0].controller,4.)
                        for _ in range(plan['lift_steps']):env.step([0.,0.,plan['lift_command'],0.,0.,0.,-1.])
                        for _ in range(plan['rest_steps']):env.step([0.]*6+[-1.])
                        before=tracking_snapshot(env);velocity=np.array(env.sim.data.qvel,copy=True)
                        trace=[];command=np.zeros(7);command[6]=-1;command[axis]=sign*level
                        for _ in range(ticks):
                            env.step(command.tolist());trace.append(tracking_snapshot(env))
                        displacement=trace[-1]['eef_pos']-before['eef_pos']
                        actual=float(sign*displacement[axis]);nominal=ticks*level*plan['nominal_gain_m']
                        directory=output/f'pulse_{len(records):03d}';directory.mkdir()
                        np.savez_compressed(directory/'trace.npz',start_qvel=velocity,
                            start_eef=before['eef_pos'],**{k:np.array([r[k] for r in trace]) for k in trace[0]})
                        row=dict(axis=axis,sign=sign,level=level,ticks=ticks,displacement=displacement.tolist(),
                                 actual_m=actual,nominal_m=nominal,ratio=actual/nominal,
                                 gain_m_per_action=actual/(ticks*level),inside_paper_tolerance=abs(actual/nominal-1)<=.05,
                                 start_joint_speed=float(np.max(np.abs(velocity[env.robots[0]._ref_joint_vel_indexes]))),
                                 max_tracking_error_m=max(float(r['position_error']) for r in trace),
                                 peak_abs_ctrl=np.max(np.abs([r['applied_ctrl'] for r in trace]),axis=0).tolist(),
                                 controller=controller,trace_sha256=digest(directory/'trace.npz'))
                        atomic_json(directory/'result.json',row);records.append(row)
                        atomic_json(output/'status.json',dict(status='running',completed=len(records),planned=126))
        atomic_json(output/'analysis.json',dict(status='completed',pulses=records,
                    interpretation='Local open-loop response only. Paper pulse length is unspecified; paper box remains unchanged. These data do not establish multi-axis/contact linearity.'))
        lines=['# 本地 LIBERO 脉冲辨识','',
               '20 Hz；先抬高手臂、保持后，从相同初态分别发送 1/4/8 控制步单轴脉冲。',
               '论文 κ=12.8 mm/动作；原生力矩限幅。论文未指定脉冲时长，本结果不用于静默修改论文 box。','',
               '| 步数 | 轴 | 符号 | 幅值 | 实测/论文名义位移 | 初始最大关节速度 |',
               '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in records:lines.append(f'| {r["ticks"]} | {r["axis"]} | {r["sign"]} | {r["level"]} | {r["ratio"]:.4f} | {r["start_joint_speed"]:.5f} |')
        (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
        atomic_json(output/'status.json',dict(status='completed',completed=len(records),planned=126))
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.base.resolve(),a.output.resolve())
