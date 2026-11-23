"""Protocol-selected session and trajectory reproducibility checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from freespeed.libero_main import atomic_json
from libero_next_worker import Client, verify_protocol
from check_libero_parallel import check_trajectories as native_trajectories


def check_trajectories(output):
    native_trajectories(output)
    protocol=verify_protocol(output)
    if protocol.get('backend')!='lerobot_pi05':return
    source=output/'parallel_1'
    for path in source.glob('*/*/*/*/result.json'):
        if '.interrupted_' in str(path):continue
        for count in (2,4):
            other=output/f'parallel_{count}'/path.relative_to(source)
            for name in ('timing.json','constraints.json'):
                assert json.loads((path.parent/name).read_text())==json.loads((other.parent/name).read_text()), f'{other}: {name}'
            with np.load(path.parent/'trace.npz') as a,np.load(other.parent/'trace.npz') as b:
                np.testing.assert_array_equal(a['ledger'],b['ledger'])
    report=json.loads((output/'parallel_equivalence.json').read_text())
    report['timing_ledger']='bitwise/equal request, arrival, consumed progress, holds and constraints at 1/2/4 workers'
    atomic_json(output/'parallel_equivalence.json',report)


def check_preflight(output):
    protocol=verify_protocol(output)
    if protocol.get('backend')!='lerobot_pi05':return
    checks=0
    for directory in (output/'pilot').glob('*/*/episode_*'):
        sync=directory/'zero_delay__sync_1x'
        asynchronous=directory/'zero_delay__async_1x'
        if sync.exists() and asynchronous.exists():
            with np.load(sync/'trace.npz') as a,np.load(asynchronous/'trace.npz') as b:
                for key in ('actions','states','rates','predictions','chunk_control_steps','ledger'):
                    np.testing.assert_array_equal(a[key],b[key],err_msg=str(directory))
            checks+=1
        for timing_path in directory.glob('*/timing.json'):
            if '.interrupted_' in str(timing_path):continue
            timing=json.loads(timing_path.read_text())
            row=json.loads((timing_path.parent/'result.json').read_text())
            assert sum(timing['steps_by_phase'].values())==row['steps']
            for event in timing['acceptances']:
                assert event['arrival_step']-event['observation_step']==timing['latency_steps']
                assert event['entry_progress']==event['consumed_at_arrival']-event['consumed_at_observation']
    atomic_json(output/'timing_acceptance.json',dict(status='passed',zero_delay_exact_pairs=checks,
                checks='zero-delay sync/async actions; request/arrival and consumed progress; all waits counted'))


def check_sessions(output,port):
    protocol=verify_protocol(output)
    if protocol.get('backend')!='lerobot_pi05':
        from check_libero_parallel import check_sessions as native
        return native(output,port)
    from pts.lerobot_libero import synthetic_observation
    clients=[Client('127.0.0.1',port) for _ in range(3)]
    for index,client in enumerate(clients):client.session_id=f'isolation:{index}'
    obs={**synthetic_observation(),'_run_id':protocol['run_id']}
    decoders=['stochastic_10_step','zero_noise_one_step']
    def reset(client,decoder,seed):
        client.infer(dict(_run_id=protocol['run_id'],_libero_reset_seed=seed,_decoder=decoder))
    try:
        for decoder in decoders:
            reset(clients[0],decoder,103)
            expected=[clients[0].infer(obs)['actions'] for _ in range(3)]
            reset(clients[0],decoder,103);reset(clients[1],decoders[1-decoders.index(decoder)],301);reset(clients[2],decoder,203)
            for index in range(3):
                clients[1].infer(obs);clients[2].infer(obs)
                actual=clients[0].infer(obs)
                assert actual['request_index']==index
                np.testing.assert_array_equal(expected[index],actual['actions'])
        atomic_json(output/'session_isolation.json',dict(status='passed',decoders=decoders,
                    checks='interleaved H=50 predictions exactly match isolated same-seed sessions'))
    finally:
        for client in clients:client._ws.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--port',type=int,default=8043)
    parser.add_argument('--trajectories',action='store_true');parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.trajectories:check_trajectories(args.output.resolve())
    elif args.preflight:check_preflight(args.output.resolve())
    else:check_sessions(args.output.resolve(),args.port)
    print('stage checks passed',flush=True)
