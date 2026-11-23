"""Continue registered stages sequentially, with bounded per-stage recovery."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_libero_stage import CAMPAIGN, ROOT, PTS, OPENPI, accepted
from watch_libero_stage import audit, runtime_processes, stop_runtime, owned_process, read, save

SERVICE='libero-speed-limits-remaining.service'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--port',type=int,default=8043);args=parser.parse_args()
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    lock=(CAMPAIGN/'campaign.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    child=None;active=None
    def status(state,**extra):
        value=dict(status=state,time=datetime.now().astimezone().isoformat(),pid=os.getpid(),
                   stage=active.name if active else None,service=SERVICE,
                   stop_command=f'systemctl --user stop {SERVICE}',**extra)
        save(CAMPAIGN/'campaign_status.json',value);print(json.dumps(value),flush=True)
    def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    def prepare(stage,output=None,base=None,a_final=None):
        command=['bash',str(ROOT/'scripts/libero_python.sh'),str(ROOT/'scripts/prepare_libero_stage.py'),'--stage',stage]
        if output:command+=['--output',str(output)]
        if base:command+=['--base',str(base)]
        if a_final:command+=['--a-final',str(a_final)]
        subprocess.run(command,cwd=ROOT,env={**os.environ,'LIBERO_PYTHON':PTS},check=True)
    def execute(output):
        nonlocal child,active
        active=output
        if (output/'watchdog/final_acceptance.json').exists():audit(output,final=True);return
        protocol=read(output/'protocol.json')
        old=read(output/'coordinator_status.json',{})
        if old.get('status')=='stopped' and not args.resume:raise RuntimeError('stage explicitly stopped; resume is required')
        if (output/'watchdog/ATTENTION.md').exists():raise RuntimeError(f'stage needs inspection: {output}/watchdog/ATTENTION.md')
        if not runtime_processes(output):
            # On an ordinary campaign restart, let the stage watchdog classify a
            # prior failure. Fresh stages and an explicit resume may launch here.
            if not (output/'status.json').exists() or old.get('status')=='stopped' and args.resume:
                with (output/'coordinator.log').open('a') as log:
                    child=subprocess.Popen([OPENPI,str(ROOT/'scripts/start_libero_stage.py'),
                        '--output',str(output),'--port',str(args.port)],cwd=ROOT,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+30
                while not runtime_processes(output):
                    if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('coordinator failed to attach')
                    time.sleep(.2)
        save(ROOT/'artifacts/LIBERO_CURRENT.json',dict(run_id=output.name,output=str(output),port=args.port,
             stage=protocol['stage'],planned_episodes=protocol['planned_episodes'],watchdog_service=SERVICE,
             stop_command=f'systemctl --user stop {SERVICE}'))
        status('running',output=str(output),planned_episodes=protocol['planned_episodes'])
        watchdog_pid=read(output/'watchdog/launch.json',{}).get('pid')
        if owned_process(watchdog_pid,'watch_libero_stage.py',output):
            while owned_process(watchdog_pid,'watch_libero_stage.py',output):time.sleep(10)
        else:
            with (output/'watchdog.log').open('a') as log:
                child=subprocess.Popen([OPENPI,str(ROOT/'scripts/watch_libero_stage.py'),
                    '--output',str(output),'--port',str(args.port)],cwd=ROOT,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    time.sleep(10)
                if child.returncode:raise RuntimeError(f'watchdog exited {child.returncode}; inspect {output}/watchdog.log')
        if not (output/'watchdog/final_acceptance.json').exists():
            if read(output/'watchdog/status.json',{}).get('status')=='stopped':raise KeyboardInterrupt('stage explicitly stopped')
            raise RuntimeError(f'stage acceptance incomplete: {output}/watchdog/status.json')
        audit(output,final=True)
    try:
        extension=CAMPAIGN/'A_extension'
        while not (extension/'watchdog/final_acceptance.json').exists():
            w=read(extension/'watchdog/status.json',{})
            if w.get('status') in ('requires_attention','stopped'):raise RuntimeError(f'A extension not ready: {w}')
            status('waiting_A_extension',output=str(extension));time.sleep(30)
        accepted(extension)
        b=CAMPAIGN/'B'
        if not (b/'protocol.json').exists():prepare('B',output=b)
        execute(b)
        decision=read(b/'extension_decision.json')
        b_final=b
        if any(r['triggered'] for r in decision['triggers']):
            b_final=CAMPAIGN/'B_extension'
            if not (b_final/'protocol.json').exists():prepare('B_extension',output=b_final,base=b)
            execute(b_final)
        else:save(CAMPAIGN/'B_extension_skipped.json',dict(reason='preregistered trigger not met',decision=decision))
        if not (CAMPAIGN/'confirmation_freeze.json').exists():prepare('C',base=b_final,a_final=extension)
        confirmation=read(CAMPAIGN/'confirmation_freeze.json')
        for name,expected in confirmation['protocols'].items():
            from freespeed.libero_main import digest
            if digest(Path(name)/'protocol.json')!=expected:raise ValueError('confirmation protocol changed')
        for name in confirmation['outputs']:execute(Path(name))
        outputs=[str(extension),str(b_final),*confirmation['outputs']]
        reports=[read(Path(name)/'analysis.json') for name in confirmation['outputs']]
        summary=dict(status='completed',outputs=outputs,primary=[{**r,'stage':report['stage']}
                     for report in reports for r in report['primary']])
        save(CAMPAIGN/'final_summary.json',summary)
        lines=['# FreeSpeed / PTS 加速边界实验','',
               '全部预注册开发扫描、条件触发扩展和 40 任务独立确认已完成。',
               '原生、放宽边界、LeRobot 论文设置分别报告；正式判定校正 8 个主比较。','',
               '| 设置 | 方法 | N | 成功率 | 实际加速 | 吞吐比 | 校正判定 |','| --- | --- | ---: | ---: | ---: | ---: | --- |']
        for r in summary['primary']:
            speed=f'{r["paired_speedup"]:.3f}×' if r['paired_speedup'] is not None else '—'
            tp=f'{r["throughput_ratio"]:.3f}×' if r['throughput_ratio'] is not None else '—'
            lines.append(f'| {r["stage"]} | {r["family"]} | {r["n"]} | {r["success_rate"]:.1%} | {speed} | {tp} | {r["adjusted"]["decision"]} |')
        lines+=['','详细区间、每套件/任务结果、限制原因和图表见各阶段 REPORT.md / analysis.json / figures。',
                '本结论限于固定平台、40 个任务和已扫描倍率，不能当作算法绝对上限。']
        (CAMPAIGN/'REPORT.md').write_text('\n'.join(lines)+'\n');status('completed',outputs=outputs)
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=90)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        if active:stop_runtime(active)
        status('stopped',note='committed results preserved; no automatic resurrection after explicit stop')
        return 0
    except Exception:
        import traceback
        error=traceback.format_exc();(CAMPAIGN/'ATTENTION.md').write_text(error)
        if active:stop_runtime(active)
        status('requires_attention',error=error)
        # A scientific/integrity gate must not turn into an unbounded service retry.
        return 0
    return 0


if __name__=='__main__':sys.exit(main())
