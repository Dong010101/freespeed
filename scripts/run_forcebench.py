"""Run a scored flip/polish trial using the ForceBench recording lifecycle."""

import argparse
import asyncio
from dataclasses import asdict, replace
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from _bootstrap import PROJECT, WORKSPACE
from forcebench.config import load_run_configuration
from forcebench.orchestrator.runtime import build_standardized_runtime
from forcebench.runner.adapters import ActionAdapter, ObservationAdapter
from forcebench.runner.execution import MockRobotDriver, RobotState
from forcebench.runner.transport import OpenPIWebSocketPolicyClient
from freespeed.core import FreeSpeed, FreeSpeedConfig, paper_rate
from freespeed.forcebench import FreeSpeedRunner, MockPolicyTransport
from freespeed.trial import (Trial, add_trial_arguments, atomic_json, install_interrupt,
                            remove_interrupt, session_name, supervise)


class FreshMockRobot(MockRobotDriver):
    def get_state(self):
        return replace(self.state, timestamp=time.monotonic(), wall_timestamp=time.time())

    def command_pose(self, position, quaternion, extras=None):
        super().command_pose(position, quaternion, extras)
        if extras and "gripper" in extras:
            self.state = replace(self.state, extras={**self.state.extras, "gripper_state": extras["gripper"]})


def check_model(metadata, task, hz):
    if metadata.get("task") != task:
        raise ValueError(f"model server task must match {task}; use the verified PTS server with stochastic_10_step")
    if "absolute_tcp_pose" not in metadata.get("action", ""):
        raise ValueError("model server must declare absolute TCP/axis-angle actions")
    if not math.isclose(float(metadata.get("control_frequency_hz", 0)), hz):
        raise ValueError("model control_frequency_hz must match the task")
    if metadata.get("pts", {}).get("num_steps", 10) != 10:
        raise ValueError("FreeSpeed comparisons require the original 10-step decoder")


async def warmup(managed, task, timeout):
    capabilities = await managed.transport.connect()
    check_model(managed.transport.server_metadata, task, managed.profile.action_waypoint_hz)
    accepted = await managed.transport.configure(managed.policy_config)
    frames = {str(c["name"]): {"image": np.zeros((224, 224, 3), np.uint8)}
              for c in managed.resolved.layers["platform"]["cameras"]}
    state = RobotState(np.zeros(3), np.array([0, 0, 0, 1]), extras={"gripper_state": 0.0})
    observation = ObservationAdapter(protocol=capabilities, runner=accepted).adapt(state.as_mapping(), frames)
    start = time.monotonic()
    raw = await asyncio.wait_for(managed.transport.infer(observation), timeout)
    points = ActionAdapter(protocol=capabilities, runner=accepted).adapt(raw)
    if len(points) != 50:
        raise ValueError("flip/polish model must return 50 actions")
    atomic_json(managed.artifact_dir / "warmup.json", {
        "duration_s": time.monotonic() - start, "input": "synthetic_black_images_zero_pose",
        "used_for_control": False, "server": managed.transport.server_metadata})


async def run(args):
    config_path = args.config or PROJECT / "configs" / f"{args.task}.json"
    document = json.loads(config_path.read_text())
    task = document.get("task", args.task)
    if task != args.task:
        raise ValueError("--task and FreeSpeed config do not match")
    run_name = {"flip": "flipping_pi05.yaml", "polish": "polish_curve_v4_pi05.yaml"}[task]
    run_path = (args.run_config or (args.forcebench_root / "configs/runs" / run_name
                if args.forcebench_root else (config_path.parent / document["forcebench_run"]).resolve()))
    resolved = load_run_configuration(run_path)
    if resolved.layers["task"]["name"] != {"flip": "flipping", "polish": "polish_curve_v4"}[task]:
        raise ValueError("ForceBench configuration does not match --task")
    resolved.layers["baseline"].setdefault("visualizer", {})["enabled"] = False
    resolved.layers["execution"]["dropout"].update(enabled=False, type="none")
    resolved.layers["execution"]["pause_motion_during_inference"] = True
    config = FreeSpeedConfig(**document.get("algorithm", {}))
    rate = paper_rate(document.get("rate", 1) if args.rate is None else args.rate)
    method = args.method or document.get("method", "freespeed")
    if method == "reference" and (rate != 1 or args.rate_file):
        raise ValueError("reference requires constant --rate 1")
    profile = resolved.runner_execution_profile()
    limits = {name: min(float(document[name]), getattr(profile, name) or float("inf"))
              for name in ("max_policy_step_m", "max_policy_step_rad") if name in document}
    profile = replace(profile, **limits)
    if not math.isclose(profile.action_waypoint_hz, 15):
        raise ValueError("flip/polish checkpoints require 15 Hz actions")
    endpoint = args.server_url or resolved.layers["baseline"]["transport"]["endpoint"]
    report = {"task": task, "method": method, "rate": rate, "algorithm": asdict(config),
              "profile": asdict(profile), "forcebench_run": str(run_path), "server_url": endpoint,
              "duration_s": args.duration, "mode": args.mode, "debug_cycles": args.cycles}
    print(json.dumps(report, indent=2), flush=True)
    if args.mode == "inspect":
        return
    if args.mode == "real":
        missing = [name for name in ("easyrobot", "flexivrdk", "pyrealsense2")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError("Use the robot control Python; missing SDKs: " + ", ".join(missing))
    if args.mode == "mock":
        transport = MockPolicyTransport(resolved.policy_protocol_config(), latency=args.mock_latency)
        transport.server_metadata = {"task": task, "control_frequency_hz": 15,
                                     "action": "absolute_tcp_pose_and_gripper[7]", "synthetic": True}
    else:
        transport = OpenPIWebSocketPolicyClient(endpoint, capabilities=resolved.policy_protocol_config(),
                                               timeout=args.warmup_timeout)
    bundle = build_standardized_runtime(resolved, storage_dir=args.output,
        robot=FreshMockRobot() if args.mode != "real" else None,
        transport=transport, dry_run=args.mode != "real", max_planner_steps=args.cycles)
    managed = bundle.runner
    managed.profile = profile
    stop = install_interrupt()
    method_label = f"{method}_{rate:g}x" + ("_variable" if args.rate_file else "")
    mode = {"real": "hardware", "dry-run": "dry_run"}.get(args.mode, args.mode)
    session = {"session_id": session_name(args.session, method_label), "task": task,
               "method": method_label, "mode": mode, "setup_id": args.setup_id, "repeat_id": args.repeat_id}
    trial = None
    try:
        await managed.prepare(session)
        trial = Trial(managed.artifact_dir, task=task, method=method_label, mode=mode,
                      duration_s=args.duration, action_hz=profile.action_waypoint_hz,
                      setup_id=args.setup_id, repeat_id=args.repeat_id,
                      criteria=args.criteria or f"manual_{task}_v1; see docs/REAL_ROBOT.md")
        managed.runner = FreeSpeedRunner.from_standard(managed.runner, output_dir=managed.artifact_dir,
            processor=FreeSpeed(config), rate=rate, method=method,
            rate_provider=(lambda: paper_rate(json.loads(args.rate_file.read_text())["rate"])) if args.rate_file else None,
            inference_timeout=document.get("inference_timeout_s", 30),
            max_lateness=document.get("max_control_lateness_s", 0.1))
        atomic_json(managed.artifact_dir / "launch.json", report)
        atomic_json(managed.artifact_dir / "freespeed_config.json", document)
        await warmup(managed, task, args.warmup_timeout)
        transport.timeout = document.get("inference_timeout_s", 30)
        if stop.is_set():
            trial.finish("aborted", "operator_interrupt_before_ready")
            return
        print(f"FreeSpeed {args.mode}: ready; output {managed.artifact_dir}", flush=True)
        await managed.ready()
        if stop.is_set():
            trial.finish("aborted", "operator_interrupt_before_start")
            return
        result = await supervise(managed, trial, interrupt=stop)
        print(json.dumps({"artifact_dir": str(managed.artifact_dir), **result}, indent=2), flush=True)
    except BaseException as exc:
        if trial is not None and trial.document["outcome"] in {"prepared", "running"}:
            trial.finish("error", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            await managed.close()
        finally:
            await transport.close()
            remove_interrupt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("flip", "polish"), default="flip")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-config", type=Path)
    parser.add_argument("--forcebench-root", type=Path, default=os.environ.get("FREESPEED_FORCEBENCH_ROOT"))
    parser.add_argument("--mode", choices=("inspect", "mock", "dry-run", "real"), default="inspect")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--method", choices=("freespeed", "wo_cr", "reference"))
    parser.add_argument("--cycles", type=int, help="Debug-only cycle limit; finishing it leaves the trial unscored")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts", help="Parent directory for unique trial sessions")
    parser.add_argument("--server-url")
    parser.add_argument("--rate-file", type=Path)
    parser.add_argument("--mock-latency", type=float, default=0.12)
    parser.add_argument("--warmup-timeout", type=float, default=300)
    add_trial_arguments(parser)
    args = parser.parse_args()
    if (not math.isfinite(args.duration) or args.duration <= 0
            or not math.isfinite(args.mock_latency) or args.mock_latency < 0
            or not math.isfinite(args.warmup_timeout) or args.warmup_timeout <= 0
            or (args.cycles is not None and args.cycles < 1)):
        parser.error("invalid duration, latency, warmup timeout or debug cycle count")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
