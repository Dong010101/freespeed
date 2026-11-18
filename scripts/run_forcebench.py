"""Inspect, mock-run, or execute FreeSpeed using the existing ForceBench stack."""

import argparse
import asyncio
from dataclasses import asdict, replace
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import uuid

from _bootstrap import PROJECT, WORKSPACE

from forcebench.config import load_run_configuration
from forcebench.orchestrator.runtime import build_standardized_runtime
from forcebench.runner.transport import OpenPIWebSocketPolicyClient
from freespeed.core import FreeSpeed, FreeSpeedConfig, paper_rate
from freespeed.forcebench import FreeSpeedRunner, MockPolicyTransport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/peg_in_hole.json")
    parser.add_argument("--mode", choices=("inspect", "mock", "real"), default="inspect")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--method", choices=("freespeed", "wo_cr", "reference"))
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--server-url", help="override OpenPI WebSocket endpoint, e.g. ws://GPU_HOST:8015")
    parser.add_argument("--rate-file", type=Path,
                        help='optional JSON {"rate": 2}; read once per replan')
    args = parser.parse_args()
    document = json.loads(args.config.read_text())
    run_path = (args.config.parent / document["forcebench_run"]).resolve()
    resolved = load_run_configuration(run_path)
    config = FreeSpeedConfig(**document.get("algorithm", {}))
    rate = paper_rate(document.get("rate", 1) if args.rate is None else args.rate)
    method = args.method or document.get("method", "freespeed")
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if method == "reference" and (rate != 1 or args.rate_file):
        parser.error("reference requires constant --rate 1")
    profile = resolved.runner_execution_profile()
    # Appendix C.3 hardware step bounds; retain stricter local bounds.
    limits = {}
    for name in ("max_policy_step_m", "max_policy_step_rad"):
        if name in document:
            existing = getattr(profile, name)
            requested = float(document[name])
            limits[name] = requested if existing is None else min(requested, existing)
    profile = replace(profile, **limits)
    report = {"implementation": "independent arXiv:2610.05734v1 reproduction",
              "python": sys.executable, "forcebench_run": str(run_path),
              "mode": args.mode, "method": method, "rate": rate, "algorithm": asdict(config),
              "waypoint_hz": profile.action_waypoint_hz, "control_hz": profile.control_hz,
              "step_limits": limits,
              "server_url_override": args.server_url,
              "hardware_modules": {name: importlib.util.find_spec(name) is not None
                                   for name in ("easyrobot", "flexivrdk", "pyrealsense2")},
              "execution": "synchronous, full processed prefix; no DTW or fixed inference timer",
              "source_checkouts": {"FreeSpeed": str(PROJECT), "ForceBenchWeb": str(WORKSPACE / "ForceBenchWeb")},
              "versions": {name: importlib.metadata.version(name)
                           for name in ("numpy", "scipy", "websockets", "PyYAML")}}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.mode == "inspect":
        return
    if args.mode == "real":
        missing = [name for name, available in report["hardware_modules"].items() if not available]
        if missing:
            parser.error("use the existing robot-control environment; missing modules: " + ", ".join(missing))
    transport = MockPolicyTransport(resolved.policy_protocol_config()) if args.mode == "mock" else None
    if args.mode == "real" and args.server_url:
        transport = OpenPIWebSocketPolicyClient(args.server_url,
            capabilities=resolved.policy_protocol_config(),
            timeout=document.get("inference_timeout_s", 30))
    bundle = build_standardized_runtime(resolved, dry_run=args.mode == "mock", transport=transport)
    components = bundle.runner
    if args.mode == "mock":
        components.robot.set_gripper_width(0.04)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or PROJECT / "artifacts" / f"{args.mode}_{stamp}_{uuid.uuid4().hex[:6]}"
    def read_rate():
        return paper_rate(json.loads(args.rate_file.read_text())["rate"])
    runner = FreeSpeedRunner(
        robot=components.robot, camera_hub=components.camera_hub, transport=components.transport,
        profile=profile, policy_config=resolved.policy_runtime_config(),
        processor=FreeSpeed(config), rate=rate, method=method,
        rate_provider=read_rate if args.rate_file else None, output_dir=output,
        inference_timeout=document.get("inference_timeout_s", 30),
        max_lateness=document.get("max_control_lateness_s", 0.1),
    )
    try:
        summary = asyncio.run(runner.run(cycles=args.cycles))
        print(json.dumps(summary, indent=2))
    finally:
        if runner.output_created:
            (output / "launch.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Artifacts: {output.resolve()}")


if __name__ == "__main__":
    main()
