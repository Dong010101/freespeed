"""Strict H=50 server with isolated RNG streams and an exact cold-start canary."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from freespeed.libero_main import atomic_json, digest
from pts.lerobot_libero import synthetic_observation
from freespeed.libero_screen_model import ScreeningModel


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(16*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args();protocol=json.loads((args.output/'protocol.json').read_text())
    manifest=json.loads((args.output/'checkpoint_verified.json').read_text())
    assert manifest['revision']==protocol['checkpoint_revision']
    for record in manifest['files']:
        path=args.checkpoint/record['path']
        if path.stat().st_size!=record['bytes'] or file_hash(path)!=record['sha256']:
            raise ValueError(f'checkpoint hash mismatch: {path}')
    for name,expected in protocol['tokenizer_files'].items():
        if file_hash(Path(protocol['tokenizer'])/name)!=expected:
            raise ValueError(f'tokenizer hash mismatch: {name}')
    policy=ScreeningModel(args.checkpoint,protocol['tokenizer'])
    arrays={};timings={}
    for decoder in ('stochastic_10_step','stochastic_2_step'):
        policy.reset('canary',1337)
        begin=time.monotonic()
        for index in range(2):
            arrays[f'{decoder}_{index}']=policy.predict(synthetic_observation(),decoder,'canary')
        timings[decoder]=(time.monotonic()-begin)/2
    path=args.output/'inference_canary.npz'
    canary_status='created'
    if path.exists():
        with np.load(path) as old:
            for key,value in arrays.items():np.testing.assert_array_equal(value,old[key])
        canary_status='matched'
    else:np.savez_compressed(path,**arrays)
    calibration={}
    for decoder in timings:
        policy.reset('latency', 42)
        samples=[]
        for _ in range(10):
            torch.cuda.synchronize(); start=time.monotonic()
            policy.predict(synthetic_observation(),decoder,'latency')
            torch.cuda.synchronize(); samples.append(time.monotonic()-start)
        calibration[decoder]=dict(samples_s=samples,p50_s=float(np.median(samples)),p95_s=float(np.percentile(samples,95)))
    metadata=dict(calibration=calibration, latency_note='synthetic warmed synchronized inference; simulation delay is independently injected',run_id=args.run_id,config='lerobot_pi05_libero_v044',action_shape=[50,7],
                  checkpoint=str(args.checkpoint),checkpoint_revision=manifest['revision'],
                  decoders=list(timings),warmup_s=timings,episode_rng_reset=True,session_isolation=True,
                  inference_scheduling='serialized; per-session RNG; deterministic injected control-step latency',
                  backend='torch_deterministic',inference_canary_sha256=digest(path),
                  inference_canary=dict(status=canary_status,sha256=digest(path)),
                  model_load=policy.load_evidence,server_sha256=digest(__file__))
    class Service:
        def __init__(self):self.sessions={}
        def infer(self,observation):
            if observation.pop('_run_id',None)!=args.run_id:raise ValueError('wrong experiment identity')
            session=observation.pop('_session_id')
            if '_libero_reset_seed' in observation:
                decoder=observation['_decoder']
                if decoder not in timings:raise ValueError('unknown decoder')
                policy.reset(session,int(observation['_libero_reset_seed']))
                self.sessions[session]=dict(decoder=decoder,index=0)
                return dict(reset=True,decoder=decoder)
            record=self.sessions[session];torch.cuda.synchronize();begin=time.monotonic()
            actions=policy.predict(observation,record['decoder'],session)
            torch.cuda.synchronize()
            result=dict(noise_sha256=policy.noise_hashes[session], actions=actions,request_index=record['index'],decode_wall_s=time.monotonic()-begin)
            record['index']+=1
            return result
    atomic_json(args.output/'server_metadata.json',metadata)
    history=args.output/'server_launches';history.mkdir(exist_ok=True)
    atomic_json(history/f'{time.time_ns()}_{os.getpid()}.json',metadata)
    print('LIBERO_MAIN_READY '+json.dumps(metadata),flush=True)
    WebsocketPolicyServer(Service(),host='127.0.0.1',port=args.port,metadata=metadata).serve_forever()


if __name__=='__main__':
    logging.basicConfig(level=logging.WARNING);main()
