"""Exercise actual SIGTERM during Popen.wait, including child ownership."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def test_stop_reaps_child_without_reentrant_wait_deadlock(tmp_path):
    scripts=tmp_path/'scripts';scripts.mkdir()
    output=tmp_path/'output';output.mkdir()
    (scripts/'libero_python.sh').write_text('exec "$LIBERO_PYTHON" "$@"\n')
    (scripts/'run_libero_screen.py').write_text('import time\ntime.sleep(60)\n')
    source=Path(__file__).resolve().parents[1]/'scripts/queue_libero_screen.py'
    code='''import importlib.util,sys
spec=importlib.util.spec_from_file_location('queue_under_test',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.__file__=sys.argv[2]
sys.argv=['queue','--output',sys.argv[3]]
module.main()
'''
    process=subprocess.Popen([sys.executable,'-c',code,str(source),str(scripts/'queue.py'),str(output)],
                             env={**os.environ,'LIBERO_PYTHON':sys.executable})
    child_pid=None
    try:
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            path=output/'queue_attempts.json'
            if path.exists():
                attempts=json.loads(path.read_text())
                if attempts and attempts[-1].get('pid'):
                    child_pid=attempts[-1]['pid'];break
            time.sleep(.05)
        assert child_pid is not None
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5)==130
        assert not Path(f'/proc/{child_pid}').exists()
        assert json.loads(path.read_text())[-1]['outcome']=='manual_stop'
    finally:
        if process.poll() is None:process.kill();process.wait()
        if child_pid and Path(f'/proc/{child_pid}').exists():os.kill(child_pid,signal.SIGKILL)
