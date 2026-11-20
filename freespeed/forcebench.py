"""Synchronous FreeSpeed execution using existing ForceBench device interfaces.

All inference waits hold the current pose. Exactly M processed waypoints are
executed before the next observation. No DTW, asynchronous queue replacement,
padding, or second time-scale factor is applied.
"""

import asyncio
from dataclasses import asdict, replace
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from forcebench.runner.adapters import ActionAdapter, ActionWaypoint, ObservationAdapter
from forcebench.runner.execution import MotionExecutor, ScheduledPose, quaternion_slerp
from forcebench.runner.lifecycle import (
    StandardRunner, RunnerResult, _HookDispatcher,
    _oldest_observation_timestamp,
    _reject_stale_observation,
    _validate_policy_waypoints,
    _validate_scheduled_poses,
)

from .core import FreeSpeed, paper_rate
from .pose import process_absolute


async def invoke(function, *args):
    if inspect.iscoroutinefunction(function):
        return await function(*args)
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        result = await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
    return await result if inspect.isawaitable(result) else result


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def interpolate_waypoints(state, waypoints, *, waypoint_hz, control_hz):
    """Linear position / SO(3) interpolation with an exact final endpoint.

    The final short control interval avoids dropping the last waypoint/gripper
    event when M / waypoint_hz is not a multiple of 1 / control_hz.
    Gripper events occur at the first control tick at/after their waypoint.
    """
    if not waypoints or not 0 < waypoint_hz <= control_hz:
        raise ValueError("need waypoints and 0 < waypoint_hz <= control_hz")
    duration = len(waypoints) / waypoint_hz
    times = np.arange(1, int(math.floor(duration * control_hz + 1e-9)) + 1) / control_hz
    if not len(times) or duration - times[-1] > 1e-9:
        times = np.append(times, duration)
    else:
        times[-1] = duration
    positions = [state.position, *(point.position for point in waypoints)]
    rotations = [state.quaternion, *(point.quaternion for point in waypoints)]
    scheduled, emitted = [], 0
    for at in times:
        progress = min(at * waypoint_hz, len(waypoints))
        segment = min(int(progress), len(waypoints) - 1)
        fraction = progress - segment
        extras = {}
        crossed = min(int(math.floor(progress + 1e-9)), len(waypoints))
        for index in range(emitted, crossed):
            extras.update(waypoints[index].extras)
        emitted = crossed
        scheduled.append(ScheduledPose(
            position=(1 - fraction) * positions[segment] + fraction * positions[segment + 1],
            quaternion=quaternion_slerp(rotations[segment], rotations[segment + 1], fraction),
            offset=float(at), extras=extras,
        ))
    return scheduled


class FreeSpeedRunner(StandardRunner):
    """Runner for already positioned hardware; does not home or reset a scene."""

    def __init__(self, *, robot, camera_hub, transport, profile, policy_config,
                 processor=None, rate=1.0, method="freespeed", rate_provider=None,
                 output_dir, inference_timeout=30.0, max_lateness=0.1,
                 recorder_hook=None, state_recorder_hook=None, policy_action_recorder_hook=None,
                 managed_mode=False):
        super().__init__(robot=robot, camera_hub=camera_hub, transport=transport,
                         profile=profile, config=policy_config, recorder_hook=recorder_hook,
                         state_recorder_hook=state_recorder_hook,
                         policy_action_recorder_hook=policy_action_recorder_hook)
        if profile.action_control_mode != "position":
            raise ValueError("this adapter supports absolute Cartesian position policies only")
        if not math.isclose(profile.trajectory_time_scale, 1.0):
            raise ValueError("trajectory_time_scale must be 1: FreeSpeed already changes timing")
        if not all(math.isfinite(v) and v > 0 for v in (inference_timeout, max_lateness)):
            raise ValueError("inference_timeout and max_lateness must be finite and positive")
        self.robot, self.camera_hub, self.transport = robot, camera_hub, transport
        self.original_profile = profile
        self.profile = replace(profile, dropout_enabled=False, dropout_policy="none",
                               pause_motion_during_inference=True)
        self.policy_config = policy_config
        self.processor = processor or FreeSpeed()
        self.rate = paper_rate(rate)
        if method not in ("freespeed", "wo_cr", "reference"):
            raise ValueError("unknown method")
        if method == "reference" and (self.rate != 1 or rate_provider is not None):
            raise ValueError("reference uses a constant rate of 1")
        self.method, self.rate_provider = method, rate_provider
        self.output_dir = Path(output_dir)
        self.output_created = False
        self.inference_timeout, self.max_lateness = inference_timeout, max_lateness
        self._log = None
        self._inference = None
        self.command_count = 0
        self.managed_mode = managed_mode
        self.trial = None

    @classmethod
    def from_standard(cls, runner, *, output_dir, **kwargs):
        return cls(robot=runner.robot, camera_hub=runner.camera_hub, transport=runner.transport,
                   profile=runner.profile, policy_config=runner.config, output_dir=output_dir,
                   recorder_hook=runner.recorder_hook, state_recorder_hook=runner.state_recorder_hook,
                   policy_action_recorder_hook=runner.policy_action_recorder_hook,
                   managed_mode=True, **kwargs)

    async def robot_call(self, name, *args):
        async with self._robot_lock:
            return await invoke(getattr(self.robot, name), *args)

    def event(self, kind, **values):
        if self._log is not None:
            self._log.write(json.dumps({"event": kind, "monotonic_s": time.monotonic(),
                                        **values}, default=json_value, allow_nan=False) + "\n")

    async def command(self, executor, pose, *, phase, cycle):
        if self._sampler is not None and self._sampler.done():
            self._sampler.result()
            raise RuntimeError("state sampling stopped unexpectedly")
        await executor.execute_pose(pose)
        self.command_count += 1
        state = await self.robot_call("get_state")
        self.event("command", phase=phase, cycle=cycle, offset_s=pose.offset,
                   commanded_xyz=pose.position, commanded_xyzw=pose.quaternion,
                   extras=pose.extras, actual_xyz=state.position,
                   actual_xyzw=state.quaternion, wrench=state.force_torque,
                   robot_timestamp=state.timestamp, robot_extras=state.extras)

    async def infer_while_holding(self, observation, state, executor, cycle):
        started = time.monotonic()
        self._inference = asyncio.create_task(self.transport.infer(observation))
        hold = ScheduledPose(state.position.copy(), state.quaternion.copy(), 0, {})
        while not self._inference.done():
            if time.monotonic() - started > self.inference_timeout:
                raise TimeoutError("policy inference exceeded configured timeout")
            await self.command(executor, hold, phase="hold", cycle=cycle)
            await asyncio.wait({self._inference}, timeout=1 / self.profile.control_hz)
        result = await self._inference
        self._inference = None
        return result, time.monotonic() - started

    async def run(self, *, cycles=None, max_planner_steps=None):
        cycles = cycles if cycles is not None else max_planner_steps
        if cycles is not None and (type(cycles) is not int or cycles < 1):
            raise ValueError("cycles must be a positive integer")
        self.output_dir.mkdir(parents=True, exist_ok=self.managed_mode)
        self.output_created = True
        self._log = (self.output_dir / "events.jsonl").open("x", buffering=65536)
        started = time.monotonic()
        started_wall = time.time()
        completed, waypoint_count = 0, 0
        status, error = "failed", None
        robot_touched, camera_touched = self._robot_prestarted, self._camera_prestarted
        self._robot_lock = asyncio.Lock()
        self._sampler = None
        hooks = _HookDispatcher()
        hooks.start()
        try:
            self.event("configuration", method=self.method, rate=self.rate,
                       processor=asdict(self.processor.config),
                       source_profile=asdict(self.original_profile),
                       effective_profile=asdict(self.profile), policy_config=self.policy_config,
                       timing="hold-infer-execute-full-variable-chunk",
                       inference_hz_ignored=True)
            capabilities = self._preflight_capabilities
            if capabilities is None:
                capabilities = await self.transport.connect()
                accepted = await self.transport.configure(self.policy_config)
            else:
                accepted = self._preflight_config or self.policy_config
            self.event("server", metadata=getattr(self.transport, "server_metadata", {}),
                       endpoint=getattr(self.transport, "url", None))
            observation_adapter = ObservationAdapter(protocol=capabilities, runner=accepted)
            action_adapter = ActionAdapter(protocol=capabilities, runner=accepted)
            if action_adapter.control_mode != "position":
                raise ValueError("policy must output absolute position targets")
            if not camera_touched:
                camera_touched = True
                await invoke(self.camera_hub.start)
            # Check cameras before configuring/enabling robot hardware.
            await invoke(self.camera_hub.read)
            if not robot_touched:
                robot_touched = True
                await self.robot_call("configure", self.profile)
                await self.robot_call("start")
                await self.robot_call("connect_gripper")
                if self.profile.ft_zero_before_trial:
                    await self.robot_call("zero_ft_sensor")
                    await self.robot_call("configure", self.profile)

            first_state = asyncio.Event()
            async def sample_states():
                period = 1 / (self.profile.state_sample_hz or self.profile.control_hz)
                while True:
                    state = await self.robot_call("get_state")
                    if self.state_recorder_hook:
                        hooks.submit(self.state_recorder_hook, state)
                    first_state.set()
                    await asyncio.sleep(period)

            self._sampler = asyncio.create_task(sample_states())
            first_wait = asyncio.create_task(first_state.wait())
            try:
                done, _ = await asyncio.wait((self._sampler, first_wait), timeout=self.inference_timeout,
                                            return_when=asyncio.FIRST_COMPLETED)
                if self._sampler in done:
                    self._sampler.result()
                if not first_state.is_set():
                    raise TimeoutError("robot did not provide an initial state")
            finally:
                first_wait.cancel()
                await asyncio.gather(first_wait, return_exceptions=True)

            owner = self
            class DriverProxy:
                async def command_pose(self, *args):
                    return await owner.robot_call("command_pose", *args)

            def record_control(pose, measured):
                if self.recorder_hook:
                    pose = replace(pose, extras={**pose.extras, "_recorded_monotonic_s": time.monotonic(),
                                                 "_recorded_wall_s": time.time()})
                    hooks.submit(self.recorder_hook, pose, measured)

            executor = MotionExecutor(DriverProxy(), self.profile, recorder_hook=record_control)
            if self.trial is not None:
                self.trial.start()
            cycle = 0
            while cycles is None or cycle < cycles:
                rate = paper_rate(self.rate_provider() if self.rate_provider else self.rate)
                frames = await invoke(self.camera_hub.read)
                state = await self.robot_call("get_state")
                observation = observation_adapter.adapt(state.as_mapping(), frames,
                                                        runtime={"planner_step": cycle})
                observed_at = _oldest_observation_timestamp(state, frames)
                _reject_stale_observation(observed_at, limit_s=self.profile.max_input_age_s,
                                          context="FreeSpeed input")
                raw, latency = await self.infer_while_holding(observation, state, executor, cycle)
                _reject_stale_observation(observed_at, limit_s=self.profile.max_observation_age_s,
                                          context="FreeSpeed completed inference")
                predicted = action_adapter.adapt(raw)
                if self.policy_action_recorder_hook:
                    hooks.submit(self.policy_action_recorder_hook, raw, predicted,
                                 {"infer_latency_ms": latency * 1000, "recorded_monotonic_s": time.monotonic(),
                                  "recorded_wall_s": time.time()})
                if any(set(point.extras) - {"gripper"} for point in predicted):
                    raise ValueError("only xyz/rotation/gripper actions are supported")
                if any("gripper" not in point.extras for point in predicted):
                    raise ValueError("each predicted waypoint must provide a gripper command")
                state_gripper = state.extras.get("gripper_state")
                if state_gripper is None:
                    raise ValueError("robot must expose gripper_state")
                state7 = np.r_[state.position, Rotation.from_quat(state.quaternion).as_rotvec(),
                               float(state_gripper)]
                absolute = np.array([np.r_[p.position, Rotation.from_quat(p.quaternion).as_rotvec(),
                                           float(p.extras["gripper"])] for p in predicted])
                targets, result = process_absolute(self.processor, absolute, state7,
                                                    rate, method=self.method)
                waypoints = [ActionWaypoint(row[:3], Rotation.from_rotvec(row[3:6]).as_quat(),
                                             {"gripper": float(row[6])}) for row in targets]
                current = await self.robot_call("get_state")
                _validate_policy_waypoints(self.profile, current.position, current.quaternion, waypoints)
                schedule = interpolate_waypoints(current, waypoints,
                    waypoint_hz=self.profile.action_waypoint_hz, control_hz=self.profile.control_hz)
                _validate_scheduled_poses(self.profile, current.position, current.quaternion, schedule)
                np.savez_compressed(self.output_dir / f"chunk_{cycle:05d}.npz",
                    state=state7, predicted_absolute=absolute, executed_absolute=targets,
                    executed_increments=result.actions, source_indices=result.source_indices)
                self.event("chunk", cycle=cycle, inference_s=latency,
                           observed_at=observed_at, observation_age_s=time.monotonic() - observed_at,
                           scheduled_s=schedule[-1].offset, **result.metadata())
                execution_start = time.monotonic()
                for pose in schedule:
                    deadline = execution_start + pose.offset
                    await asyncio.sleep(max(0.0, deadline - time.monotonic()))
                    lateness = time.monotonic() - deadline
                    if lateness > self.max_lateness:
                        raise TimeoutError(f"control deadline missed by {lateness:.3f}s")
                    await self.command(executor, pose, phase="execute", cycle=cycle)
                waypoint_count += len(waypoints)
                completed += 1
                cycle += 1
                self._log.flush()
            status = "completed"
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            self.event("cancelled" if isinstance(exc, asyncio.CancelledError) else "error", detail=error)
            raise
        finally:
            if self._inference is not None:
                self._inference.cancel()
                await asyncio.gather(self._inference, return_exceptions=True)
                self._inference = None
            if self._sampler is not None:
                self._sampler.cancel()
                await asyncio.gather(self._sampler, return_exceptions=True)
                self._sampler = None
            cleanup_errors = []
            cleanup = []
            if robot_touched:
                cleanup.append(self.robot.safe_stop)
            if camera_touched:
                cleanup.append(self.camera_hub.stop)
            cleanup.append(self.transport.close)
            for function in cleanup:
                try:
                    await invoke(function)
                except Exception as exc:
                    cleanup_errors.append(f"{function.__name__}: {exc}")
            try:
                await hooks.close()
            except BaseException as exc:
                cleanup_errors.append(f"recorders: {exc}")
            if cleanup_errors:
                status = "failed"
            summary = {"status": status, "error": error, "completed_cycles": completed,
                       "waypoints_executed": waypoint_count, "commands_sent": self.command_count,
                       "wall_duration_s": time.monotonic() - started,
                       "nominal_execution_s": waypoint_count / self.profile.action_waypoint_hz,
                       "task_success": None, "cleanup_errors": cleanup_errors}
            self.event("summary", **summary)
            self._log.close()
            self._log = None
            (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            if cleanup_errors:
                raise RuntimeError("cleanup failed: " + "; ".join(cleanup_errors))
        return RunnerResult(completed, self.command_count, started_wall, time.time()) if self.managed_mode else summary


class MockPolicyTransport:
    """Deterministic 50-target policy; never connects to a model or robot."""

    def __init__(self, capabilities, *, latency=0.02):
        self.capabilities, self.latency = capabilities, latency
        self.closed = False

    async def connect(self):
        return self.capabilities

    async def configure(self, config):
        return config

    async def infer(self, observation):
        await asyncio.sleep(self.latency)
        state = np.asarray(observation["observation/state"])
        actions = np.tile(state, (50, 1)).astype(float)
        actions[:, 0] += np.arange(1, 51) * 0.0005
        return {"actions": actions}

    async def close(self):
        self.closed = True
