"""Persistent bounded supervisor recovery; only experiment-owned processes."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from freespeed.libero_main import atomic_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8045);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    path=args.output/'queue_attempts.json'
    attempts=json.loads(path.read_text()) if path.exists() else []
    child=None
    def stop(signum,frame):
        # Unwind Popen.wait before reaping: waiting again inside its signal
        # handler deadlocks on Popen's non-reentrant waitpid lock.
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while sum(a.get('outcome')!='manual_stop' for a in attempts)<3:
        attempts.append(dict(start=time.time(),returncode=None))
        atomic_json(path,attempts)
        child=subprocess.Popen(['bash',str(root/'scripts/libero_python.sh'),str(root/'scripts/run_libero_screen.py'),
                                '--output',str(args.output),'--port',str(args.port)],cwd=root)
        attempts[-1].update(pid=child.pid);atomic_json(path,attempts)
        try:
            rc=child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:child.terminate()
            rc=child.wait(timeout=90)
            attempts[-1].update(returncode=rc,end=time.time(),outcome='manual_stop')
            atomic_json(path,attempts)
            raise SystemExit(130)
        attempts[-1].update(returncode=rc,end=time.time());atomic_json(path,attempts)
        if rc==0:return
        if rc in (130,-signal.SIGTERM):raise SystemExit(rc)
        if len(attempts)<3:time.sleep(20)
    raise SystemExit('three supervisor attempts exhausted; inspect preserved logs')

if __name__=='__main__':main()
