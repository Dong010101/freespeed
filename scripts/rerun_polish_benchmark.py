"""Re-run a frozen benchmark in a NEW directory, without touching its archive."""

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-python", default="/usr/bin/python3")
    args = parser.parse_args()
    source, out = args.source_run.resolve(), args.output.resolve()
    settings = json.loads((source / "settings.json").read_text())
    hashes = json.loads((source / "code_sha256.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((source / "code" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen code checksum mismatch: {name}")
    if hashlib.sha256((source / "fixed_inputs.npz").read_bytes()).hexdigest() != settings["fixed_inputs_sha256"]:
        raise RuntimeError("Fixed input checksum mismatch")
    if not Path(settings["checkpoint"]).is_dir():
        raise FileNotFoundError(settings["checkpoint"])
    out.mkdir(parents=True, exist_ok=False)
    for name in ("code", "cache"):
        shutil.copytree(source / name, out / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("fixed_inputs.npz", "fixed_observations.jpg", "code_sha256.json"):
        shutil.copy2(source / name, out / name)
    settings.update(source_run=str(source), created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    openpi_snapshot=str(out / "code/openpi"), freespeed_snapshot=str(out / "code/FreeSpeed"))
    (out / "settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
    environment = {"python": sys.version, "executable": sys.executable,
                   "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                                           if d.metadata.get("Name")))}
    (out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    command = shlex.join([sys.executable, str(out / "code/FreeSpeed/scripts/rerun_polish_benchmark.py"),
                          "--source-run", str(out), "--analysis-python", args.analysis_python])
    (out / "reproduce.sh").write_text('#!/usr/bin/env bash\nset -euo pipefail\n' + command + ' --output "${1:?Specify a NEW result directory}"\n')
    for condition in ("baseline", "freespeed_1x", "freespeed_2x", "paired"):
        print(f"Running {condition}; log: {out / (condition + '.log')}", flush=True)
        with (out / f"{condition}.log").open("x") as log:
            subprocess.run([sys.executable, "-u", str(out / "code/FreeSpeed/scripts/benchmark_polish.py"),
                            "--run", str(out), "--condition", condition], stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([args.analysis_python, str(out / "code/FreeSpeed/scripts/analyze_polish_benchmark.py"),
                    "--run", str(out)], check=True)
    print(f"Completed: {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
