"""Offline transformation of NPZ actions/state; never opens a device."""

import argparse
import json
from pathlib import Path

from _bootstrap import PROJECT  # noqa: F401
import numpy as np

from freespeed import FreeSpeed, FreeSpeedConfig, process_absolute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with actions (N,7), plus state (7,) for absolute")
    parser.add_argument("output", type=Path)
    parser.add_argument("--representation", choices=("absolute", "increments"), required=True)
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--method", choices=("freespeed", "wo_cr", "reference"), default="freespeed")
    args = parser.parse_args()
    processor = FreeSpeed(FreeSpeedConfig(execution_horizon=args.horizon))
    with np.load(args.input, allow_pickle=False) as data:
        if args.representation == "absolute":
            output, result = process_absolute(processor, data["actions"], data["state"],
                                              args.rate, method=args.method)
        else:
            result = processor.process(data["actions"], args.rate, method=args.method)
            output = result.actions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, actions=output, increments=result.actions,
                            metadata_json=json.dumps(result.metadata()))
    print(json.dumps(result.metadata(), indent=2))


if __name__ == "__main__":
    main()
