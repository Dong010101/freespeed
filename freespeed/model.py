"""Frozen-policy service with an explicit checkpoint and original 10-step decoder."""

import argparse
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def task_spec(task):
    path = PROJECT / "configs" / f"{task}.json"
    document = json.loads(path.read_text())
    model = document["model"]
    if document["task"] != task or model["train_config"] != document["train_config"]:
        raise ValueError("task and checkpoint training configuration are inconsistent")
    return document


def check_model(metadata, task, hz, train_config=None):
    """Reject a model/decoder mismatch before enabling robot hardware."""
    if metadata.get("task") != task:
        raise ValueError(f"model server task must match {task}")
    if "absolute_tcp_pose" not in metadata.get("action", ""):
        raise ValueError("model server must declare absolute TCP/axis-angle actions")
    if not math.isclose(float(metadata.get("control_frequency_hz", 0)), hz):
        raise ValueError("model control_frequency_hz must match the task")
    if metadata.get("pts", {}).get("num_steps", 10) != 10:
        raise ValueError("FreeSpeed comparisons require the original 10-step decoder")
    if train_config is not None and metadata.get("pts", {}).get("config") != train_config:
        raise ValueError("model server checkpoint training config does not match the task profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("flip", "polish"), default="flip")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8025)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    # Reuse checked model transforms without importing PTS scheduler code into
    # the FreeSpeed execution path.
    try:
        from pts.model_contract import load_config
        from pts.openpi_policy import create_decoder
    except ImportError as exc:
        raise RuntimeError("Set PYTHONPATH to include the sibling pts/src model-service helpers") from exc
    spec = task_spec(args.task)
    checkpoint = args.checkpoint or spec["model"]["checkpoint"]
    config = load_config(spec["train_config"], checkpoint)
    if args.inspect:
        print(json.dumps({"task": args.task, "checkpoint": str(checkpoint),
                          "train_config": config.name, "decoder": "stochastic_10_step",
                          "metadata": config.policy_metadata}, indent=2))
        return

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    policy = create_decoder(spec["train_config"], checkpoint, decoder="stochastic_10_step")
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
