"""Freeze source, environment and real observations for the polish comparison."""

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def git_record(root, output):
    # This Git version only accepts safe.directory in a protected config.
    # Use a temporary config, without changing either user's global Git config.
    with tempfile.TemporaryDirectory() as directory:
        safe = Path(directory) / "gitconfig"
        safe.write_text(f'[safe]\n\tdirectory = {root}\n')
        env = dict(os.environ, GIT_CONFIG_GLOBAL=str(safe))
        result = {}
        for name, args in {
            "head": ["rev-parse", "HEAD"],
            "status": ["status", "--short"],
            "diff": ["diff", "--binary", "HEAD"],
            "commit": ["log", "-1", "--format=fuller"],
        }.items():
            call = subprocess.run(["git", "-C", str(root), *args], env=env,
                                  capture_output=True, text=True, check=True)
            (output / f"git_{name}.txt").write_text(call.stdout)
            if name != "diff":
                result[name] = call.stdout.strip()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--openpi-root", type=Path, default=Path("/mnt/work/shirun/repos/openpi"))
    parser.add_argument("--dataset", type=Path, default=Path(
        "/mnt/work/shirun/data/huggingface/huggingface/lerobot/magikonki/polish_curve_v4_15hz"))
    parser.add_argument("--tokenizer", type=Path, default=Path(
        "/mnt/work/shidong/models/openpi/big_vision/paligemma_tokenizer.model"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = args.openpi_root.resolve()
    snapshot = out / "code/openpi"
    snapshot.mkdir(parents=True)
    version = git_record(source, snapshot)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".git", "artifacts", ".pytest_cache")
    for relative in ("src", "packages/openpi-client"):
        shutil.copytree(source / relative, snapshot / relative, ignore=ignore)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(source / name, snapshot / name)
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project, out / "code/FreeSpeed", ignore=ignore)
    code_hashes = {str(p.relative_to(out / "code")): digest(p)
                   for p in sorted((out / "code").rglob("*")) if p.is_file()}
    write_json(out / "code_sha256.json", code_hashes)
    env = {
        "python": sys.version, "executable": sys.executable,
        "resolved_executable": str(Path(sys.executable).resolve()),
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                                if d.metadata.get("Name"))),
    }
    write_json(out / "environment.json", env)
    gpu = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, check=True)
    (out / "nvidia_smi_before.txt").write_text(gpu.stdout)
    tokenizer = out / "cache/big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True)
    shutil.copy2(args.tokenizer, tokenizer)

    sys.path.insert(0, str(snapshot / "packages/openpi-client/src"))
    from openpi_client.image_tools import resize_with_pad

    parquet = args.dataset / "data/chunk-000/episode_000000.parquet"
    frames = [50, 200, 350, 500, 650]
    columns = ["state", "actions", "images.global", "images.left_wrist", "timestamp", "task_index"]
    data = pq.read_table(parquet, columns=columns).to_pydict()
    tasks = {t["task_index"]: t["task"] for t in
             (json.loads(line) for line in (args.dataset / "meta/tasks.jsonl").read_text().splitlines())}
    prompt = tasks[data["task_index"][frames[0]]]
    arrays = {"states": np.asarray([data["state"][i] for i in frames], dtype=np.float32),
              "demonstration_actions": np.asarray([data["actions"][i:i + 50] for i in frames], dtype=np.float32),
              "noise": np.random.default_rng(42).standard_normal((50, 32), dtype=np.float32),
              "frame_indices": np.asarray(frames), "prompt": np.asarray(prompt)}
    for key, column in (("global_images", "images.global"), ("wrist_images", "images.left_wrist")):
        images = []
        for frame in frames:
            image = Image.open(io.BytesIO(data[column][frame]["bytes"])).convert("RGB")
            images.append(resize_with_pad(np.asarray(image), 224, 224))
        arrays[key] = np.stack(images)
    np.savez_compressed(out / "fixed_inputs.npz", **arrays)
    contact = Image.new("RGB", (224 * len(frames), 224 * 2 + 30), "white")
    draw = ImageDraw.Draw(contact)
    for j, frame in enumerate(frames):
        draw.text((224 * j + 5, 8), f"episode 0 / frame {frame}", fill="black")
        contact.paste(Image.fromarray(arrays["global_images"][j]), (224 * j, 30))
        contact.paste(Image.fromarray(arrays["wrist_images"][j]), (224 * j, 254))
    contact.save(out / "fixed_observations.jpg")
    settings = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_archive_manifest": str(args.checkpoint.resolve().with_name(args.checkpoint.name + ".archive.json")),
        "source_openpi": str(source), "source_version": version,
        "version_note": "Current inference source plus dirty diff; original training commit is not recorded in this checkpoint.",
        "openpi_snapshot": str(snapshot), "freespeed_snapshot": str(out / "code/FreeSpeed"),
        "config": "pi05_flexiv_1arm_2cam_polish_curve_v4_15hz",
        "dataset": str(args.dataset), "dataset_split": "train", "episode": 0,
        "frames": frames, "timestamps_s": [data["timestamp"][i] for i in frames],
        "parquet": str(parquet), "parquet_sha256": digest(parquet),
        "ground_truth_alignment": "actions[frame:frame+50], matching training delta_timestamps 0..49 / 15",
        "fixed_inputs_sha256": digest(out / "fixed_inputs.npz"),
        "tokenizer_sha256": digest(tokenizer), "prompt": prompt,
        "input_resolution": [224, 224], "source_resolution": [256, 256],
        "resize": "OpenPI resize_with_pad, PIL bilinear, RGB uint8; done once before all conditions",
        "seed": 42, "noise_shape": [50, 32], "noise_generator": "numpy.default_rng(42).standard_normal(dtype=float32)",
        "reset_policy_rng_each_inference": True, "batch_size": 1, "num_steps": 10,
        "prediction_horizon": 50, "model_action_dim": 32, "output_action_dim": 7,
        "execution_horizon": 8, "decay": 50.0, "rates": [1.0, 2.0], "action_hz": 15,
        "warmup_rounds": 3, "repetitions_per_observation": 20,
        "cuda_visible_devices": "0", "xla_preallocate": "false",
        "gpu_uuid": "GPU-2502c34f-71a5-3d7c-194f-b83d8650fc80",
        "memory_sampling_period_s": 0.02,
        "comparison_design": "Primary latency/actions: same loaded and compiled policy, rotating condition order. Memory: separate processes on an initially idle GPU.",
        "quality_scope": "Five fixed training observations from one demonstration; offline action proxies only, no robot success/force/surface quality measurement.",
    }
    write_json(out / "settings.json", settings)
    for filename in ("info.json", "tasks.jsonl", "episodes.jsonl"):
        shutil.copy2(args.dataset / "meta" / filename, out / f"dataset_{filename}")
    print(json.dumps({"output": str(out), "openpi_head": version["head"], "input_sha256": settings["fixed_inputs_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
