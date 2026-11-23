"""Validate H=50 in two cold processes after stage-A scheduling measurements."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/pts_libero_model_check_20261119'
CHECKPOINT = '/mnt/ntfs_p4/noe_tmp123/shidong_workspace/weights/lerobot/pi05_libero_finetuned_v044'
TOKENIZER = '/mnt/ntfs_p4/noe_tmp123/shidong_workspace/weights/lerobot/paligemma_public_tokenizer'


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    child = None
    def status(state, **extra):
        (OUT/'status.json').write_text(json.dumps(dict(status=state,pid=os.getpid(),time=time.time(),**extra),indent=2))
    def stop(signum, frame): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        status('waiting_for_parallel_check')
        while not (ROOT/'artifacts/libero_speed_limits_A_20261119/parallel_equivalence.json').exists():
            state=json.loads((ROOT/'artifacts/libero_speed_limits_A_20261119/status.json').read_text())
            if state['status'] in ('failed','stopped'): raise RuntimeError('stage A stopped before parallel check')
            time.sleep(5)
        command=['/home/noe_tmp123/miniconda3/envs/pts_libero/bin/python',
                 str(ROOT.parent/'pts/scripts/check_libero_model.py'), '--checkpoint', CHECKPOINT,
                 '--tokenizer',TOKENIZER,'--output',str(OUT)]
        env=dict(os.environ, PYTHONPATH=str(ROOT.parent/'pts/src'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        for index in range(2):
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free<14000: raise RuntimeError('insufficient free GPU memory for isolated model check')
            status('checking_cold_process',index=index)
            with (OUT/f'process_{index}.log').open('w') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                code=child.wait()
            if code: raise RuntimeError(f'model check {index} exited {code}')
        checks=[json.loads(p.read_text()) for p in sorted(OUT.glob('check_*.json'))]
        if checks[-1]['status']!='matched': raise RuntimeError('missing exact cold restart match')
        status('passed',action_shape=[50,7],cold_processes=2)
    except KeyboardInterrupt:
        status('stopped')
    except Exception as e:
        status('failed',error=repr(e)); raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
