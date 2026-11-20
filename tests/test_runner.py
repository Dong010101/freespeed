import asyncio
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pytest
from websockets.asyncio.server import serve

from forcebench.config import load_run_configuration
from forcebench.runner.adapters import ActionWaypoint
from forcebench.runner.execution import ExecutionProfile, MockRobotDriver, RobotState
from forcebench.runner.transport import OpenPIWebSocketPolicyClient, openpi_packb, openpi_unpackb
from freespeed.forcebench import FreeSpeedRunner, MockPolicyTransport, interpolate_waypoints


class Cameras:
    def __init__(self, fail=False):
        self.fail = fail
        self.stopped = False

    def start(self):
        pass

    async def read(self):
        if self.fail:
            raise RuntimeError("camera unavailable")
        return {name: {"image": np.zeros((224, 224, 3), dtype=np.uint8),
                       "monotonic_timestamp": time.monotonic()} for name in ("global", "wrist")}

    def stop(self):
        self.stopped = True


@pytest.fixture
def resolved():
    return load_run_configuration(Path(__file__).resolve().parents[2] /
        "ForceBenchWeb/configs/runs/peg_in_hole_v2_200sets_15hz_pi05.yaml")


def make_runner(tmp_path, resolved, **overrides):
    profile = replace(resolved.runner_execution_profile(), action_waypoint_hz=100,
                      control_hz=200, max_input_age_s=None, max_observation_age_s=None)
    options = dict(robot=MockRobotDriver(), camera_hub=Cameras(),
        transport=MockPolicyTransport(resolved.policy_protocol_config(), latency=0.002),
        profile=profile, policy_config=resolved.policy_runtime_config(),
        rate=2, output_dir=tmp_path / "trial", max_lateness=1)
    options.update(overrides)
    return FreeSpeedRunner(**options)


def read_events(runner):
    return [json.loads(line) for line in (runner.output_dir / "events.jsonl").read_text().splitlines()]


def test_interpolation_keeps_final_endpoint_and_gripper():
    state = RobotState(np.zeros(3), np.array([0, 0, 0, 1]))
    points = [ActionWaypoint(np.array([i * 0.001, 0, 0]), state.quaternion, {"gripper": i / 100})
              for i in range(1, 5)]
    schedule = interpolate_waypoints(state, points, waypoint_hz=15, control_hz=100)
    assert len(schedule) == 27
    assert schedule[-1].offset == pytest.approx(4 / 15)
    np.testing.assert_allclose(schedule[-1].position, points[-1].position)
    assert [p.extras["gripper"] for p in schedule if p.extras] == [.01, .02, .03, .04]
    assert all(b.offset > a.offset for a, b in zip(schedule, schedule[1:]))


def test_complete_each_variable_chunk_before_next_observation(tmp_path, resolved):
    rates = iter([2, .5])
    runner = make_runner(tmp_path, resolved, rate_provider=lambda: next(rates))
    summary = asyncio.run(runner.run(cycles=2))
    assert summary["status"] == "completed"
    assert summary["waypoints_executed"] == 20
    assert summary["nominal_execution_s"] == pytest.approx(.20)
    assert summary["task_success"] is None
    assert runner.robot.safely_stopped and runner.camera_hub.stopped and runner.transport.closed
    events = read_events(runner)
    chunks = [e for e in events if e["event"] == "chunk"]
    assert [c["output_horizon"] for c in chunks] == [4, 16]
    first_commands = [e for e in events if e["event"] == "command" and e["phase"] == "execute"
                      and e["cycle"] == 0]
    assert len(first_commands) == 8
    assert chunks[1]["monotonic_s"] > first_commands[-1]["monotonic_s"]
    for cycle, expected in ((0, 4), (1, 16)):
        with np.load(runner.output_dir / f"chunk_{cycle:05d}.npz") as data:
            assert data["executed_absolute"].shape == (expected, 7)


def test_camera_failure_does_not_start_robot_and_closes_resources(tmp_path, resolved):
    runner = make_runner(tmp_path, resolved, camera_hub=Cameras(fail=True))
    with pytest.raises(RuntimeError, match="camera unavailable"):
        asyncio.run(runner.run(cycles=1))
    assert not runner.robot.started
    assert runner.camera_hub.stopped and runner.transport.closed


def test_inference_timeout_cancels_request_and_stops_robot(tmp_path, resolved):
    class HangingPolicy(MockPolicyTransport):
        cancelled = False
        async def infer(self, observation):
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled = True
    transport = HangingPolicy(resolved.policy_protocol_config())
    runner = make_runner(tmp_path, resolved, transport=transport, inference_timeout=.02)
    with pytest.raises(TimeoutError, match="inference"):
        asyncio.run(runner.run(cycles=1))
    assert transport.cancelled and transport.closed and runner.robot.safely_stopped
    summary = json.loads((runner.output_dir / "summary.json").read_text())
    assert summary["completed_cycles"] == 0 and summary["status"] == "failed"


def test_large_transformed_step_is_rejected_before_execution(tmp_path, resolved):
    runner = make_runner(tmp_path, resolved)
    runner.profile = replace(runner.profile, max_policy_step_m=.0008)
    with pytest.raises(Exception, match="step"):
        asyncio.run(runner.run(cycles=1))
    assert runner.robot.safely_stopped
    assert all(e["phase"] == "hold" for e in read_events(runner) if e["event"] == "command")


def test_cleanup_failure_is_reported_and_other_resources_close(tmp_path, resolved):
    class FailingStop(MockRobotDriver):
        def safe_stop(self):
            raise RuntimeError("stop failed")
    runner = make_runner(tmp_path, resolved, robot=FailingStop())
    with pytest.raises(RuntimeError, match="cleanup failed"):
        asyncio.run(runner.run(cycles=1))
    assert runner.camera_hub.stopped and runner.transport.closed
    summary = json.loads((runner.output_dir / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["cleanup_errors"]


def test_nonunit_time_scale_is_rejected(tmp_path, resolved):
    with pytest.raises(ValueError, match="trajectory_time_scale"):
        make_runner(tmp_path, resolved, profile=ExecutionProfile(trajectory_time_scale=2))


def test_state_sampler_keeps_recording_during_observation_wait(tmp_path, resolved):
    samples = []
    class SlowCameras(Cameras):
        reads = 0
        async def read(self):
            self.reads += 1
            if self.reads == 2:
                before = len(samples)
                await asyncio.sleep(.08)
                assert len(samples) > before + 3
            return await super().read()
    runner = make_runner(tmp_path, resolved, camera_hub=SlowCameras(),
                         state_recorder_hook=lambda state: samples.append(state))
    asyncio.run(runner.run(cycles=1))
    assert samples and runner.robot.safely_stopped


def test_real_openpi_wire_protocol_on_loopback_only(tmp_path, resolved):
    received = []
    async def scenario():
        async def handler(socket):
            await socket.send(openpi_packb({"test": "frozen mock policy"}))
            async for message in socket:
                observation = openpi_unpackb(message)
                received.append(observation)
                actions = np.tile(observation["observation/state"], (50, 1))
                actions[:, 0] += np.arange(1, 51) * .0005
                await socket.send(openpi_packb({"actions": actions}))
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            transport = OpenPIWebSocketPolicyClient(f"ws://127.0.0.1:{port}",
                capabilities=resolved.policy_protocol_config(), timeout=2)
            runner = make_runner(tmp_path, resolved, transport=transport)
            result = await runner.run(cycles=1)
            assert result["waypoints_executed"] == 4
            metadata = next(e["metadata"] for e in read_events(runner) if e["event"] == "server")
            assert metadata["test"] == "frozen mock policy"
    asyncio.run(scenario())
    assert len(received) == 1
    assert received[0]["observation/global"].shape == (224, 224, 3)
    assert received[0]["observation/left_wrist"].dtype == np.uint8
    assert received[0]["observation/state"].shape == (7,)
