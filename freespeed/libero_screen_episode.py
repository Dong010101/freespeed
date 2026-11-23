"""H=50 LIBERO episodes with deterministic injected inference delay."""
from collections import Counter
import hashlib
import json
import time

import imageio.v2 as imageio
import numpy as np

from freespeed.libero_consistency import capture_paired_start
from freespeed.libero_main import atomic_json, digest, initial_signature, json_hash, trial_seed
from freespeed.libero_render import configure_rendering
from freespeed.libero_reset import model_geometry, reset_environment
from freespeed.libero_speed_limits import configure_controller, tracking_snapshot
from freespeed.libero_screening import ScreeningExecutor, DiagnosticRecorder


OBS_KEYS = ('agentview_image', 'robot0_eye_in_hand_image', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos')


def policy_observation(obs, prompt):
    return {**{k: np.ascontiguousarray(obs[k]) for k in OBS_KEYS}, 'prompt': prompt}


def state_vector(obs):
    return np.concatenate([obs[k] for k in OBS_KEYS[2:]])


def needs_video(directory, condition, success):
    if not success:
        return True
    for path in directory.parent.parent.glob(f'episode_*/{condition["name"]}/result.json'):
        row=json.loads(path.read_text())
        if row['success'] and row['video']:
            return False
    return True


def run_screen_episode(env, state, task, episode, condition, client, protocol, directory, paired=None, first_predictions=None):
    directory.mkdir(parents=True, exist_ok=False)
    seed=trial_seed(task['suite'],task['task_id'],episode)
    def capture():
        reset_environment(env,seed);configure_rendering(env)
        obs=env.set_init_state(state)
        for _ in range(protocol['settle_steps']):
            obs,_,_,_=env.step([0.]*6+[-1.])
        geometry=model_geometry(env);sim=env.get_sim_state().copy()
        return dict(obs=obs,geometry=geometry,sim_state=sim,
                    initial_hash=json_hash({'state':state_vector(obs).tolist(),'sim':sim.tolist()}),
                    initial_image_hash=hashlib.sha256(obs[OBS_KEYS[0]].tobytes()+obs[OBS_KEYS[1]].tobytes()).hexdigest(),
                    initial_model_hash=hashlib.sha256(b''.join(v.tobytes() for v in geometry.values())).hexdigest())
    def save_initial(snapshot,path):
        np.savez_compressed(path,benchmark_state=state,sim_state=snapshot['sim_state'],
                            **{k:snapshot['obs'][k] for k in OBS_KEYS},**snapshot['geometry'])
    retries=[]
    def mismatch(snapshot,attempt):
        save_initial(snapshot,directory/f'initial_mismatch_{attempt:02d}.npz')
        retries.append(dict(attempt=attempt,expected=paired,actual=initial_signature(snapshot)))
        atomic_json(directory/'initial_retries.json',retries)
    snapshot,attempts=capture_paired_start(capture,paired,mismatch,protocol['initial_image_attempts'])
    obs=snapshot['obs'];save_initial(snapshot,directory/'initial.npz')
    controller=configure_controller(env.robots[0].controller,1.)
    rendering=configure_rendering(env)
    reset=client.infer({'_run_id':protocol['run_id'],'_libero_reset_seed':seed,'_decoder':condition['decoder']})
    assert reset['reset'] and reset['decoder']==condition['decoder']
    executor=ScreeningExecutor(condition)
    diagnostics=DiagnosticRecorder(env)
    predictions=[];chunks=[];requests=[];actions=[];states=[];rates=[];ledger=[];tracking=[];frames=[]
    def predict(observation):
        begin=time.monotonic()
        result=client.infer({**observation,'_run_id':protocol['run_id']})
        elapsed=time.monotonic()-begin
        assert result['request_index']==len(predictions)
        raw=np.asarray(result['actions'])
        if not predictions:
            np.savez_compressed(directory/'first_prediction.npz',actions=raw)
            if first_predictions is not None:
                expected=first_predictions.setdefault(condition['decoder'],raw.copy())
                if not np.array_equal(expected,raw):
                    np.savez_compressed(directory/'prediction_mismatch.npz',expected=expected,actual=raw)
                    raise RuntimeError('same-decoder initial predictions differ')
        predictions.append(raw);requests.append(elapsed)
        chunks.append(dict(index=len(predictions)-1,control_step=executor.step_index,request_s=elapsed,
                           decode_wall_s=result['decode_wall_s'], noise_sha256=result['noise_sha256'],
                           input_sha256={k:hashlib.sha256(observation[k].tobytes()).hexdigest() for k in OBS_KEYS},
                           preclipped_components=int(np.sum(np.abs(raw[:,:6])>1))))
        if any(part.startswith('parallel_') for part in directory.parts):
            np.savez_compressed(directory/f'input_{len(predictions)-1:04d}.npz',**{k:observation[k] for k in OBS_KEYS})
        return raw
    started=time.monotonic()
    for step in range(task['max_steps']):
        inputs=policy_observation(obs,task['prompt'])
        frames.append(np.ascontiguousarray(obs[OBS_KEYS[0]][::-1,::-1]))
        velocity=env.sim.data.qvel[env.robots[0]._ref_gripper_joint_vel_indexes]
        action,detail,request,accepted,raw=executor.step(inputs,predict,float(np.max(np.abs(velocity))))
        if request is not None:
            chunks[-1].update(request)
        assert action.shape==(7,) and np.isfinite(action).all()
        states.append(state_vector(obs));actions.append(action)
        rates.append([detail['rate'],detail['start'],detail['end'],float(detail['gripper'])]);ledger.append(detail)
        obs,_,done,_=env.step(action.tolist())
        tracking.append(tracking_snapshot(env))
        diagnostics.sample()
        if done:
            if not env.check_success():
                raise RuntimeError('environment ended before success or protocol timeout')
            break
    success=bool(env.check_success());wall=time.monotonic()-started
    frames.append(np.ascontiguousarray(obs[OBS_KEYS[0]][::-1,::-1]))
    actions=np.asarray(actions)
    np.savez_compressed(directory/'trace.npz',actions=actions,effective_arm_actions=np.clip(actions[:,:6],-1,1),
                        states=np.asarray(states),rates=np.asarray(rates),predictions=np.asarray(predictions),
                        chunk_control_steps=np.asarray([r['control_step'] for r in chunks]),inference_s=np.asarray(requests),
                        ledger=np.asarray([r['ledger_code'] for r in ledger]))
    np.savez_compressed(directory/'tracking.npz',**{k:np.asarray([r[k] for r in tracking]) for k in tracking[0]})
    atomic_json(directory/'constraints.json',ledger)
    atomic_json(directory/'timing.json',dict(requests=executor.requests,acceptances=executor.acceptances,
                pending_at_terminal=executor.pending is not None,steps_by_phase=dict(Counter(r['ledger'] for r in ledger)),
                latency_steps=condition['latency_steps'],horizon=50,control_hz=20))
    with (directory/'chunks.jsonl').open('w') as stream:
        for chunk in chunks:stream.write(json.dumps(chunk)+'\n')
    diagnostics.save(directory)
    video=True
    if video:imageio.mimwrite(directory/'rollout.mp4',frames,fps=20)
    else:imageio.imwrite(directory/'final.png',frames[-1])
    record=dict(status='completed',suite=task['suite'],task_id=task['task_id'],task=task['task'],episode=episode,seed=seed,
                condition=condition['name'],method=condition['method'],decoder=condition['decoder'],rate=condition['rate'],
                success=success,termination='success' if success else 'timeout',steps=len(actions),simulation_s=len(actions)/20,
                wall_s=wall,inference_s=sum(requests),chunks=len(chunks),identity_checks=0,
                clipped_steps=int(np.sum(np.any(np.abs(actions[:,:6])>1+1e-8,axis=1))),
                above_native_steps=int(np.sum(np.any(np.abs(actions[:,:6])>1+1e-8,axis=1))),
                controller_group=condition['controller_group'],controller=controller,video=video,rendering=rendering,
                initial_hash=snapshot['initial_hash'],initial_image_hash=snapshot['initial_image_hash'],
                initial_model_hash=snapshot['initial_model_hash'],initial_capture_attempts=attempts,
                inference_canary_sha256=client.get_server_metadata()['inference_canary_sha256'],
                first_prediction_sha256=hashlib.sha256(predictions[0].tobytes()).hexdigest(),
                protocol_sha256=json_hash(protocol),trace_sha256=digest(directory/'trace.npz'),initial_file_sha256=task['initial_sha256'],
                num_steps=condition['num_steps'], backend='lerobot_pi05',latency_steps=condition['latency_steps'],execution_mode=condition['execution_mode'],
                steps_by_phase=dict(Counter(r['ledger'] for r in ledger)))
    assert sum(record['steps_by_phase'].values())==record['steps']
    record['artifact_sha256']={p.name:digest(p) for p in directory.iterdir() if p.is_file()}
    atomic_json(directory/'result.json',record)
    return record
