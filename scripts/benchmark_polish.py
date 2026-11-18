"""Run isolated memory measurements or paired JAX inference comparisons.

All outputs are synchronized host NumPy arrays before the timer stops. Disk
writes, metric computation and seed reset are outside the timed interval.
FreeSpeed runs after OpenPI's unnormalization and absolute-pose conversion.
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


class GpuMemory:
    def __init__(self, uuid, period):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.pid = os.getpid()
        self.period = period
        self.phase = "load"
        self.records = []
        self.errors = []
        self.initial_processes = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle)]
        if self.initial_processes:
            raise RuntimeError(f"Benchmark GPU already has compute processes: {self.initial_processes}")
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        nv = self.nv
        processes = nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
        self.records.append({
            "monotonic_s": time.monotonic(), "phase": self.phase,
            "total_process_bytes": int(sum(p.usedGpuMemory for p in processes)),
            "device_bytes": int(nv.nvmlDeviceGetMemoryInfo(self.handle).used),
            "nvml_processes": [{"pid": p.pid, "bytes": int(p.usedGpuMemory)} for p in processes],
        })

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.sample()
            except Exception as error:
                self.errors.append(str(error))
            self.stop_event.wait(self.period)

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        self.nv.nvmlShutdown()


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"count": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--condition", choices=("baseline", "freespeed_1x", "freespeed_2x", "paired"), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    cfg = json.loads((run / "settings.json").read_text())
    out = run / args.condition
    out.mkdir(exist_ok=False)
    conditions = ("baseline", "freespeed_1x", "freespeed_2x") if args.condition == "paired" else (args.condition,)
    directories = {c: out / c if args.condition == "paired" else out for c in conditions}
    if args.condition == "paired":
        for directory in directories.values():
            directory.mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg["cuda_visible_devices"]
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = cfg["xla_preallocate"]
    os.environ["OPENPI_DATA_HOME"] = str(run / "cache")
    sys.path[:0] = [str(Path(cfg["openpi_snapshot"]) / "src"),
                    str(Path(cfg["openpi_snapshot"]) / "packages/openpi-client/src"),
                    cfg["freespeed_snapshot"]]
    memory = GpuMemory(cfg["gpu_uuid"], cfg["memory_sampling_period_s"])
    memory.thread.start()
    began = time.perf_counter()
    try:
        import jax
        from openpi.policies import policy_config
        from openpi.training import config
        from freespeed.core import FreeSpeed, FreeSpeedConfig
        from freespeed.pose import process_absolute

        device = jax.devices()[0]
        if device.platform != "gpu":
            raise RuntimeError(f"Expected GPU, got {device}")
        train_config = config.get_config(cfg["config"])
        write_json(out / "launch.json", {
            "condition": args.condition, "pid": os.getpid(), "argv": sys.argv,
            "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "python": sys.executable, "device": str(device), "model": repr(train_config.model),
            "data": repr(train_config.data), "checkpoint": cfg["checkpoint"],
            "environment": {k: os.environ.get(k) for k in (
                "CUDA_VISIBLE_DEVICES", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR",
                "OPENPI_DATA_HOME", "XLA_FLAGS", "JAX_PLATFORMS")},
            "sample_kwargs": {"num_steps": cfg["num_steps"]},
        })
        print(f"[{args.condition}] loading checkpoint on {device}", flush=True)
        policy = policy_config.create_trained_policy(
            train_config, cfg["checkpoint"], sample_kwargs={"num_steps": cfg["num_steps"]},
            default_prompt=cfg["prompt"],
        )
        load_s = time.perf_counter() - began
        print(f"[{args.condition}] model loaded in {load_s:.2f} s", flush=True)
        fixed = np.load(run / "fixed_inputs.npz", allow_pickle=False)
        observations = [{"observation/state": state,
                         "observation/global": fixed["global_images"][i],
                         "observation/left_wrist": fixed["wrist_images"][i], "prompt": cfg["prompt"]}
                        for i, state in enumerate(fixed["states"])]
        processor = FreeSpeed(FreeSpeedConfig(execution_horizon=cfg["execution_horizon"], decay=cfg["decay"]))
        key = jax.random.key(cfg["seed"])
        noise = fixed["noise"]

        def infer(index, condition):
            policy._rng = key  # Fixed key, plus the identical explicit initial noise.
            observation = observations[index]
            rate = 2.0 if condition == "freespeed_2x" else 1.0
            start = time.perf_counter_ns()
            response = policy.infer(observation, noise=noise)
            inferred = time.perf_counter_ns()
            if condition == "baseline":
                actions = response["actions"][:cfg["execution_horizon"]].copy()
                diagnostic = {"method": "baseline", "rate": 1.0, "scale": 1.0,
                              "source_horizon": cfg["execution_horizon"], "output_horizon": len(actions),
                              "source_indices": list(range(len(actions)))}
            else:
                actions, result = process_absolute(processor, response["actions"],
                                                   observation["observation/state"], rate)
                diagnostic = result.metadata()
            ended = time.perf_counter_ns()
            timing = {"inference_ms": (inferred - start) / 1e6,
                      "postprocess_ms": (ended - inferred) / 1e6, "total_ms": (ended - start) / 1e6,
                      "model_reported_ms": response["policy_timing"]["infer_ms"]}
            return response["actions"], actions, timing, diagnostic

        memory.phase = "warmup"
        warmups = {c: [] for c in conditions}
        for repeat in range(cfg["warmup_rounds"]):
            for i in range(len(observations)):
                for condition in conditions:
                    _, _, timing, _ = infer(i, condition)
                    warmups[condition].append({"round": repeat, "observation": i, **timing})
                    if repeat == 0 and i == 0:
                        print(f"[{args.condition}/{condition}] first inference {timing['total_ms']:.2f} ms", flush=True)
        for condition in conditions:
            write_json(directories[condition] / "warmup.json", warmups[condition])
        memory.phase = "measure"
        before = device.memory_stats()
        records = {c: {"rows": [], "raw": [], "executed": []} for c in conditions}
        for repeat in range(cfg["repetitions_per_observation"]):
            for i in range(len(observations)):
                offset = (repeat + i) % len(conditions)
                for order, condition in enumerate(conditions[offset:] + conditions[:offset]):
                    prediction, actions, timing, diagnostic = infer(i, condition)
                    if not np.isfinite(prediction).all() or not np.isfinite(actions).all():
                        raise FloatingPointError("Non-finite actions")
                    records[condition]["raw"].append(prediction.copy())
                    records[condition]["executed"].append(actions.copy())
                    records[condition]["rows"].append({
                        "repeat": repeat, "observation": i, "frame": cfg["frames"][i],
                        "condition_order_in_pair": order, **timing, "freespeed": diagnostic})
        memory.sample()
        after = device.memory_stats()
        memory.phase = "save"
        peaks = {phase: max((r["total_process_bytes"] for r in memory.records if r["phase"] == phase), default=0)
                 for phase in ("load", "warmup", "measure")}
        device_peaks = {phase: max((r["device_bytes"] for r in memory.records if r["phase"] == phase), default=0)
                        for phase in ("load", "warmup", "measure")}
        common = {
            "status": "completed", "mode": args.condition, "load_seconds": load_s,
            "nvml_total_process_peak_bytes": peaks,
            "nvml_device_peak_bytes": device_peaks,
            "nvml_peak_note": "GPU initially idle. Sum of NVML process resident allocations, sampled every 20 ms; only attributable to worker when a single process is present. NVML PIDs can differ from local namespace. Not active tensor bytes.",
            "jax_memory_before_measurement": before, "jax_memory_after_measurement": after,
            "nvml_active_pids": sorted({p["pid"] for r in memory.records for p in r["nvml_processes"]}),
            "max_simultaneous_gpu_processes": max(len(r["nvml_processes"]) for r in memory.records),
            "memory_sampling_errors": memory.errors,
            "ended_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        }
        for condition in conditions:
            directory = directories[condition]
            rows, raw, executed = (records[condition][k] for k in ("rows", "raw", "executed"))
            np.savez_compressed(directory / "outputs.npz", raw_actions=np.stack(raw),
                                executed_actions=np.stack(executed),
                                observation_indices=np.asarray([r["observation"] for r in rows]),
                                repeats=np.asarray([r["repeat"] for r in rows]))
            (directory / "timings.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            report = dict(common, condition=condition, output_horizon=len(executed[0]), num_inferences=len(rows),
                          timing_ms={k: stats([r[k] for r in rows]) for k in (
                              "inference_ms", "postprocess_ms", "total_ms", "model_reported_ms")})
            write_json(directory / "summary.json", report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    except BaseException as error:
        write_json(out / "failure.json", {"type": type(error).__name__, "error": str(error)})
        raise
    finally:
        memory.finish()
        (out / "gpu_memory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in memory.records))


if __name__ == "__main__":
    main()
