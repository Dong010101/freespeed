"""Finish cross-run failure diagnostics after the two frozen scans are accepted."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import time

from freespeed.libero_main import atomic_json
from analyze_libero_stress_crossrun import analyze


def main(campaign):
    lock=(campaign/'postprocess.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(value,**extra):
        atomic_json(campaign/'postprocess_status.json',dict(status=value,time=datetime.now().astimezone().isoformat(),**extra))
    try:
        while True:
            state=json.loads((campaign/'campaign_status.json').read_text()) if (campaign/'campaign_status.json').exists() else {}
            if state.get('status') in ('stopped','requires_attention'):
                status('stopped',reason=state['status']);return
            if all((campaign/f'D_{g}/watchdog/final_acceptance.json').exists() for g in ('wide','paper_delay')):
                break
            status('waiting_for_both_scans');time.sleep(10)
        status('analyzing_crossrun_failures')
        if not (campaign/'crossrun_failure_diagnosis/analysis.json').exists():
            analyze(campaign)
        while True:
            state=json.loads((campaign/'campaign_status.json').read_text())
            if state['status']=='completed':break
            if state['status'] in ('stopped','requires_attention'):
                status('stopped',reason=state['status']);return
            status('crossrun_complete_waiting_for_campaign');time.sleep(10)
        report=campaign/'REPORT.md'
        text=report.read_text()
        marker='## 失效定位证据'
        if marker not in text:
            text+='\n'+marker+'\n\n'
            text+='- [已有3000回合的诊断解释](DIAGNOSIS_INTERPRETATION.md)\n'
            text+='- [新增高倍率失败与旧基线的配对诊断](crossrun_failure_diagnosis/REPORT.md)\n'
            text+='- [6组失败视频核查](visual_cases/REVIEW.md)\n'
            text+='- [所有3720回合的轨迹统计](diagnostics_all/REPORT.md)\n'
            text+='\n诊断中的误差、夹爪切换和力矩统计是关联证据；未记录完整接触和对象状态，不能宣称已经证明单一因果机制。\n'
            report.write_text(text)
        status('completed',report=str(report))
    except Exception:
        import traceback
        error=traceback.format_exc();(campaign/'POSTPROCESS_ATTENTION.md').write_text(error);status('requires_attention',error=error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args();main(args.campaign.resolve())
