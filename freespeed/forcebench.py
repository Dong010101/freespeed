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
    result = await asyncio.to_thread(function, *args)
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


class FreeSpeedRunner:
    """Runner for already positioned hardware; does not home or reset a scene."""

    def __init__(self, *, robot, camera_hub, transport, profile, policy_config,
                 processor=None, rate=1.0, method="freespeed", rate_provider=None,
                 output_dir, inference_timeout=30.0, max_lateness=0.1):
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

    def event(self, kind, **values):
        if self._log is not None:
            self._log.write(json.dumps({"event": kind, "monotonic_s": time.monotonic(),
                                        **values}, default=json_value, allow_nan=False) + "\n")

    async def command(self, executor, pose, *, phase, cycle):
        await executor.execute_pose(pose)
        self.command_count += 1
        state = await invoke(self.robot.get_state)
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

    async def run(self, *, cycles):
        if type(cycles) is not int or cycles < 1:
            raise ValueError("cycles must be a positive integer")
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.output_created = True
        self._log = (self.output_dir / "events.jsonl").open("w", buffering=65536)
        started = time.monotonic()
        completed, waypoint_count = 0, 0
        status, error = "failed", None
        robot_touched = camera_touched = False
        try:
            self.event("configuration", method=self.method, rate=self.rate,
                       processor=asdict(self.processor.config),
                       source_profile=asdict(self.original_profile),
                       effective_profile=asdict(self.profile), policy_config=self.policy_config,
                       timing="hold-infer-execute-full-variable-chunk",
                       inference_hz_ignored=True)
            capabilities = await self.transport.connect()
            self.event("server", metadata=getattr(self.transport, "server_metadata", {}),
                       endpoint=getattr(self.transport, "url", None))
            accepted = await self.transport.configure(self.policy_config)
            observation_adapter = ObservationAdapter(protocol=capabilities, runner=accepted)
            action_adapter = ActionAdapter(protocol=capabilities, runner=accepted)
            if action_adapter.control_mode != "position":
                raise ValueError("policy must output absolute position targets")
            camera_touched = True
            await invoke(self.camera_hub.start)
            # Check cameras before configuring/enabling robot hardware.
            await invoke(self.camera_hub.read)
            robot_touched = True
            await invoke(self.robot.configure, self.profile)
            await invoke(self.robot.start)
            await invoke(self.robot.connect_gripper)
            if self.profile.ft_zero_before_trial:
                await invoke(self.robot.zero_ft_sensor)
                # Sensor zeroing may change the device control mode.
                await invoke(self.robot.configure, self.profile)
            executor = MotionExecutor(self.robot, self.profile)
            for cycle in range(cycles):
                rate = paper_rate(self.rate_provider() if self.rate_provider else self.rate)
                frames = await invoke(self.camera_hub.read)
                state = await invoke(self.robot.get_state)
                observation = observation_adapter.adapt(state.as_mapping(), frames,
                                                        runtime={"planner_step": cycle})
                observed_at = _oldest_observation_timestamp(state, frames)
                _reject_stale_observation(observed_at, limit_s=self.profile.max_input_age_s,
                                          context="FreeSpeed input")
                raw, latency = await self.infer_while_holding(observation, state, executor, cycle)
                _reject_stale_observation(observed_at, limit_s=self.profile.max_observation_age_s,
                                          context="FreeSpeed completed inference")
                predicted = action_adapter.adapt(raw)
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
                current = await invoke(self.robot.get_state)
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
                self._log.flush()
            status = "completed"
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.event("error", detail=error)
            raise
        finally:
            if self._inference is not None:
                self._inference.cancel()
                await asyncio.gather(self._inference, return_exceptions=True)
                self._inference = None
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
            if cleanup_errors and error is None:
                raise RuntimeError("cleanup failed: " + "; ".join(cleanup_errors))
        return summary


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
