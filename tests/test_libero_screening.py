import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from freespeed.libero_screening import ScreeningExecutor, screening_conditions

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_libero_screen import pair_stats, complete_blocks


@pytest.mark.parametrize('delay',[1,3])
def test_delayed_observation_ownership_and_native_rotation_bound(delay):
    condition=dict(latency_steps=delay,execution_mode='async',rate=2.5)
    executor=ScreeningExecutor(condition)
    raw=np.zeros((50,7));raw[:,0]=.05;raw[:,3]=.7;raw[:,6]=-1
    for step in range(45):
        action,detail,request,accepted,_=executor.step(None,lambda _:raw,0.)
        assert np.max(np.abs(action[:6]))<=1+1e-8
        if step<delay:
            assert detail['observation_age_steps'] is None and detail['rate']==0
        else:
            assert detail['observation_age_steps']>=delay
        if accepted:
            assert accepted['arrival_step']-accepted['observation_step']==delay
            assert detail['observation_age_steps']==delay
            assert accepted['entry_progress']==accepted['consumed_at_arrival']-accepted['consumed_at_observation']
    assert any(e['entry_progress']>0 for e in executor.acceptances[1:])


def test_gripper_change_protection_survives_native_box():
    executor=ScreeningExecutor(dict(latency_steps=1,execution_mode='async',rate=2.5))
    raw=np.zeros((50,7));raw[:,0]=.05;raw[:,6]=1
    saw_window=False
    for _ in range(15):
        _,d,_,_,_=executor.step(None,lambda _:raw,.04)
        if d['gripper']:
            saw_window=True;assert d['rate']<=1
    assert saw_window


def test_same_noise_stream_across_step_counts():
    import torch
    from freespeed.libero_screen_model import ScreeningModel
    model=ScreeningModel.__new__(ScreeningModel)
    model.device='cpu';model.generators={}
    model.preprocess=lambda observation:observation
    seen=[]
    def predict(batch,noise,num_steps):
        seen.append((noise.clone(),num_steps));return noise[:,:,:7]
    model.policy=SimpleNamespace(predict_action_chunk=predict)
    model.post=lambda a:a
    for decoder in ('stochastic_10_step','stochastic_2_step'):
        model.reset(decoder,42)
        for _ in range(3):model.predict({},decoder,decoder)
    for i in range(3):
        assert torch.equal(seen[i][0],seen[i+3][0])
        assert (seen[i][1],seen[i+3][1])==(10,2)
    assert not torch.equal(seen[0][0],seen[1][0])


def test_failed_attempts_reverse_apparent_speed_gain():
    a=[dict(success=True,steps=100) for _ in range(5)]
    b=[dict(success=True,steps=50)]+[dict(success=False,steps=300) for _ in range(4)]
    s=pair_stats(a,b)
    assert s['speedup']==2 and s['throughput_ratio']<1 and s['losses']==4
    assert pair_stats(a,[dict(success=False,steps=300)]*5)['speedup'] is None
    assert pair_stats([],[])['throughput_ratio'] is None


def test_incomplete_blocks_excluded_instead_of_cherry_picked():
    rows=[dict(suite='s',task_id=0,episode=0,condition=c) for c in ('a','b')]
    rows.append(dict(suite='s',task_id=0,episode=1,condition='b'))
    complete,excluded=complete_blocks(rows,['a','b'])
    assert len(complete)==1 and excluded[0]['missing']==['a']
    with pytest.raises(AssertionError):complete_blocks(rows+[rows[0]],['a','b'])


def test_grid_has_separable_compute_delay_motion_contrasts():
    cs=screening_conditions();assert len(cs)==6
    by={c['name']:c for c in cs}
    for rate in ('1','2.5'):
        a,b,c=[by[f'n{n}_d{d}_r{rate}'] for n,d in ((10,3),(2,3),(2,1))]
        assert a['latency_steps']==b['latency_steps']
        assert b['decoder']==c['decoder']
        assert a['input_limit']==b['input_limit']==c['input_limit']==1
