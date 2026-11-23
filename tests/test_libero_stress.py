"""Scientific gates for the unconditional high-cap followup."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from analyze_libero_stress import select_followups, episode_diagnostics


def condition(rate):
    return dict(name=f'wide__pts_{rate:g}x',rate=rate,method='pts',decoder='zero_noise_one_step',controller_group='wide')


def score(rate,sr_delta,speed,tp):
    return dict(condition=condition(rate)['name'],suite='pooled',matched_decoder=True,
                success_difference=sr_delta,paired_speedup=speed,throughput_ratio=tp)


def choose(rows):
    conditions=[condition(x) for x in (2.5,3,4,5,6)]
    return select_followups(rows,conditions,{condition(x)['name'] for x in (4,5,6)})[0]


def test_speed_from_survivors_cannot_trigger_when_throughput_collapses():
    d=choose([score(2.5,0,1.8,1.6),score(3,-.02,1.9,1.5),score(4,-.25,3.,.7)])
    assert not d['triggered']


def test_new_speed_frontier_triggers_with_frozen_old_comparator():
    d=choose([score(2.5,0,1.8,1.6),score(3,-.02,1.9,1.5),score(4,-.02,2.1,1.5)])
    assert d['triggered'] and d['selected']['margin']==.02
    assert d['selected']['incumbent']['rate']==3


def test_five_point_budget_is_separate_and_strict_budget_is_preferred():
    d=choose([score(2.5,0,1.8,1.6),score(3,-.02,1.9,1.5),score(4,-.02,2.,1.5),score(5,-.05,2.6,1.8)])
    assert d['selected']['condition']['rate']==4 and d['selected']['margin']==.02
    assert any(x['margin']==.05 for x in d['all_triggers'])


def test_no_joint_success_does_not_become_a_speed_record():
    assert not choose([score(2.5,0,1.8,1.6),score(4,-.9,None,0)])['triggered']


def test_throughput_improvement_can_trigger_without_speed_improvement():
    d=choose([score(2.5,0,1.8,1.6),score(4,0,1.75,1.7)])
    assert d['triggered'] and d['selected']['metric']=='throughput_ratio'


def test_trajectory_alignment_and_command_rate_not_mistaken_for_actual(tmp_path):
    n=3;states=np.zeros((n,8));states[:,0]=[0,.01,.02]
    actions=np.zeros((n,7));actions[:,0]=2;actions[:,6]=[-1,1,1]
    np.savez(tmp_path/'trace.npz',actions=actions,effective_arm_actions=np.clip(actions[:,:6],-1,1),
        states=states,rates=np.ones((n,4))*4)
    pos=states[:,:3].copy();pos[:,0]+=.01
    np.savez(tmp_path/'tracking.npz',eef_pos=pos,goal_pos=pos+.005,position_error=np.ones(n)*.01,
        rotation_error=np.zeros(n),applied_ctrl=np.zeros((n,7)))
    (tmp_path/'constraints.json').write_text('[]')
    row=dict(_directory=str(tmp_path),method='freespeed',controller=dict(actuator_min=[-1]*7,actuator_max=[1]*7))
    m=episode_diagnostics(row)
    assert m['mean_actual_speed_mm_s']==pytest.approx(200)
    assert m['final_clip_fraction']==1 and m['mean_path_progress_per_step'] is None
    assert m['gripper_switches']==1


def test_caps_4_to_6_remain_finite_and_bounded_for_h10_and_paper_h50():
    from freespeed.libero_speed_limits import speed_pts_engine
    from freespeed.libero_main import pts_path
    from pts.libero_timing import PaperExecutor, paper_conditions
    for cap in (4.,5.,6.):
        raw=np.zeros((10,7));raw[:,:3]=.2;raw[:,6]=-1
        engine=speed_pts_engine(cap,4.)
        for _ in range(30):
            if engine.request_due:engine.accept(engine.begin_request(),pts_path(raw))
            cmd=engine.step(gripper_speed=0)
            assert np.isfinite(cmd.arm).all() and np.abs(cmd.arm).max()<=4+1e-9
        for decoder in ('stochastic_10_step','zero_noise_one_step'):
            c=dict(next(c for c in paper_conditions() if c['controller_group']=='paper_delay' and c['method']=='pts' and c['decoder']==decoder),rate=cap)
            executor=PaperExecutor(c);pred=np.tile(raw,(5,1))
            for _ in range(60):
                action,detail,*_=executor.step({},lambda obs:pred,0.)
                assert np.isfinite(action).all() and np.abs(action[:6]).max()<=4+1e-9
            assert all(e['arrival_step']-e['observation_step']==c['latency_steps'] for e in executor.acceptances)
