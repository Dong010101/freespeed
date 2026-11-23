"""Freeze an explicitly small screening grid without modifying historical runs."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
from freespeed.libero_main import MAX_STEPS, atomic_json, digest, json_hash
from freespeed.libero_screening import screening_conditions

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_topic_screen_20261121')
BASE=Path('/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_speed_stress_20261121/D_paper_delay')


def prepare(output):
    prior=json.loads((BASE/'protocol.json').read_text())
    selected=[('libero_spatial',0),('libero_object',0),('libero_goal',0),('libero_goal',4),('libero_10',0),('libero_10',4)]
    tasks=[{**next(t for t in prior['auxiliary_tasks'] if (t['suite'],t['task_id'])==(s,i)),
            'max_steps':MAX_STEPS[s]} for s,i in selected]
    for t in tasks:
        assert digest(t['bddl'])==t['bddl_sha256'] and digest(t['initial_file'])==t['initial_sha256']
    matrix=screening_conditions()
    p={k:prior[k] for k in ('python','checkpoint','checkpoint_revision','tokenizer','tokenizer_files',
                           'checkpoint_manifest_sha256','commits','settle_steps','initial_image_attempts')}
    jobs=[dict(suite=s,task_id=i,episodes=[e]) for e in range(5) for s,i in selected]
    # Each process owns one complete paired block; short jobs make resume bounded.
    p.update(version=1, profile='topic_screening', backend='lerobot_pi05', run_id=output.name,
             server_script='serve_libero_screen.py', analyzer='analyze_libero_screen.py',
             tasks=tasks, auxiliary_tasks=tasks, jobs=jobs, conditions=matrix,
             initial_states=list(range(5)), confirmation_states=list(range(30,40)), planned_episodes=180,
             preflight_jobs=[dict(suite=s,task_id=i,episodes=[49]) for s,i in selected],
             parallel_check_jobs=[dict(suite=s,task_id=i,episodes=[48],condition_names=[name]) for s,i,name in
                                  [('libero_spatial',0,'n10_d3_r2.5'),('libero_goal',0,'n2_d1_r2.5')]],
             probe_conditions=[c['name'] for c in matrix], prediction_horizon=50, execution_horizon=8,
             control_hz=20, controller='native OSC +/-1 input and original output, kp/kd/torque unchanged',
             raw_policy_clipping='all six arm dimensions preclipped +/-1; final native controller bound +/-1',
             inference_backend='Torch deterministic algorithms; seeded Gaussian for both N2/N10; isolated sessions',
             timing='host inference blocks; simulation advances exactly injected d; 50ms is a controlled scenario, not guaranteed real-time',
             noise='same seed and request-index Gaussian noise; observation trajectories may diverge',
             development_note='states0-4 previously used for speed scans; no unbiased generalization or noninferiority claim',
             task_selection='six task types fixed before new outcomes; native timeouts 220/280/300/520',
             diagnostics='evaluation-only object poses, contacts sampled at20Hz, goal predicates, qpos/qvel, tracking and observation age',
             statistics=dict(pairing='complete six-condition blocks only', speed='sum baseline steps / sum candidate steps on joint successes',
                             throughput='successes / total simulation time, including failures and timeout',
                             inference='synchronized server latency separately; simulation speed is not host wall throughput',
                             selection='exploratory resource gate: >=10% throughput gain, no net success loss, consistent gain in >=2 tasks; not statistical proof'),
             primary_comparisons=[dict(label=label,reference=a,candidate=b) for label,a,b in [
                 ('compute_at_1x','n10_d3_r1','n2_d3_r1'),('compute_at_2.5x','n10_d3_r2.5','n2_d3_r2.5'),
                 ('delay_at_1x','n2_d3_r1','n2_d1_r1'),('delay_at_2.5x','n2_d3_r2.5','n2_d1_r2.5'),
                 ('motion_n10_d3','n10_d3_r1','n10_d3_r2.5'),('motion_n2_d3','n2_d3_r1','n2_d3_r2.5'),
                 ('motion_n2_d1','n2_d1_r1','n2_d1_r2.5')]])
    local=['freespeed/libero_screening.py','freespeed/libero_screen_model.py','freespeed/libero_screen_episode.py',
           'freespeed/libero_main.py','freespeed/libero_consistency.py','freespeed/libero_render.py',
           'freespeed/libero_reset.py','freespeed/libero_speed_limits.py',
           'scripts/libero_screen_worker.py','scripts/libero_next_worker.py','scripts/run_libero.py',
           'scripts/libero_python.sh','scripts/serve_libero_screen.py','scripts/run_libero_screen.py',
           'scripts/prepare_libero_screen.py','scripts/check_libero_screen.py','scripts/analyze_libero_screen.py',
           'scripts/queue_libero_screen.py', '../pts/src/pts/core.py','../pts/src/pts/paths.py',
           '../pts/src/pts/libero_timing.py','../pts/src/pts/lerobot_libero.py']
    # Include all earlier external runtime fingerprints as well as screening-specific sources.
    paths={Path(x).resolve() for x in prior['sources']}|{(ROOT/x).resolve() for x in local}
    p['sources']={str(x):digest(x) for x in sorted(paths)}
    p['versions']={n:importlib.metadata.version(n) for n in prior['versions']}
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(BASE/'checkpoint_verified.json',output/'checkpoint_verified.json')
    for i,path in enumerate(sorted(paths)):
        dest=output/'source_snapshot'/f'{i:03d}_{path.name}';dest.parent.mkdir(exist_ok=True)
        shutil.copy2(path,dest)
    atomic_json(output/'protocol.json',p)
    (output/'protocol.sha256').write_text(json_hash(p)+'\n')
    for n in ('freespeed','pts'):
        (output/f'{n}_existing.diff').write_bytes(subprocess.check_output(['git','-C',str(ROOT.parent/n),'diff']))
    print(json.dumps(dict(output=str(output),episodes=180,preflight=36,parallel_probes=4,sha256=json_hash(p))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT)
    prepare(parser.parse_args().output.resolve())
