"""Replay saved initial inputs across fresh policy processes without simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from libero_main_worker import Client
from freespeed.libero_main import atomic_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--port',type=int,default=8043)
parser.add_argument('--run-id',default='consistency-diagnosis')
args=parser.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
client=Client('127.0.0.1',args.port);client.session_id='diagnosis'
seen=set();rows=[];arrays={}
try:
 for path in sorted((args.source/'episodes').glob('*/*/*/*/result.json')):
  if '.interrupted_' in str(path):continue
  record=json.loads(path.read_text())
  key=(record['suite'],record['task_id'],record['episode'],record['decoder'])
  if key in seen:continue
  seen.add(key)
  initial=np.load(path.parent/'initial.npz')
  inputs={'observation/image':initial['image'],'observation/wrist_image':initial['wrist_image'],
          'observation/state':initial['state'],'prompt':next(t['prompt'] for t in json.loads((args.source/'protocol.json').read_text())['tasks'] if (t['suite'],t['task_id'])==key[:2]),'_run_id':args.run_id}
  expected=np.load(path.parent/'trace.npz')['predictions'][0]
  got=[]
  for _ in range(2):
   client.infer({'_run_id':args.run_id,'_libero_reset_seed':record['seed'],'_decoder':record['decoder']})
   got.append(client.infer(inputs)['actions'])
  diff=np.abs(expected-got[0]); label=f'p{len(rows):04d}'
  arrays[label]=got[0]
  row={'trial':key,'source':str(path),'array':label,'seed':record['seed'],
       'same_process_equal':bool(np.array_equal(*got)), 'old_equal':bool(np.array_equal(expected,got[0])),
       'max_absolute_error':float(diff.max()), 'different_components':int(np.count_nonzero(diff)),
       'old_sha256':hashlib.sha256(expected.tobytes()).hexdigest(),
       'new_sha256':hashlib.sha256(got[0].tobytes()).hexdigest()}
  rows.append(row)
 atomic_json(args.output/'comparison.json',{'count':len(rows),'old_exact':sum(r['old_equal'] for r in rows),
             'within_process_exact':sum(r['same_process_equal'] for r in rows),'max_absolute_error':max(r['max_absolute_error'] for r in rows),'comparisons':rows})
 np.savez_compressed(args.output/'predictions.npz',**arrays)
 print(json.dumps({'count':len(rows),'old_exact':sum(r['old_equal'] for r in rows),'within_process_exact':sum(r['same_process_equal'] for r in rows),'max_absolute_error':max(r['max_absolute_error'] for r in rows)}),flush=True)
finally:client._ws.close()
