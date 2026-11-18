"""Analyze saved actions and timings; this does not measure robot task quality."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def pose_at_progress(state, actions, progress):
    poses = np.vstack((state, actions))
    grid = np.arange(len(poses))
    xyz = np.stack([np.interp(progress, grid, poses[:, j]) for j in range(3)], axis=-1)
    rotations = Slerp(grid, Rotation.from_rotvec(poses[:, 3:6]))(progress).as_rotvec()
    grip = poses[np.ceil(progress).astype(int), 6:7]
    return np.column_stack((xyz, rotations, grip))


def errors(actual, expected):
    xyz = np.linalg.norm(actual[:, :3] - expected[:, :3], axis=-1) * 1000
    angle = (Rotation.from_rotvec(actual[:, 3:6]) * Rotation.from_rotvec(expected[:, 3:6]).inv()).magnitude()
    return {"position_mean_mm": float(xyz.mean()), "position_rmse_mm": float(np.sqrt(np.mean(xyz**2))),
            "position_max_mm": float(xyz.max()), "rotation_mean_deg": float(np.rad2deg(angle).mean()),
            "rotation_max_deg": float(np.rad2deg(angle).max()),
            "gripper_max_abs_m": float(np.max(np.abs(actual[:, 6] - expected[:, 6])))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    settings = json.loads((run / "settings.json").read_text())
    fixed = np.load(run / "fixed_inputs.npz", allow_pickle=False)
    conditions = ("baseline", "freespeed_1x", "freespeed_2x")
    saved = {name: np.load(run / "paired" / name / "outputs.npz", allow_pickle=False) for name in conditions}
    summaries = {name: json.loads((run / "paired" / name / "summary.json").read_text()) for name in conditions}
    memory_summaries = {name: json.loads((run / name / "summary.json").read_text()) for name in conditions}
    diagnostics = {name: [json.loads(line) for line in (run / "paired" / name / "timings.jsonl").read_text().splitlines()]
                   for name in conditions}
    n, horizon = len(settings["frames"]), settings["execution_horizon"]
    baseline = saved["baseline"]
    quality = {}
    all_checks = True
    for name, summary in memory_summaries.items():
        if summary["max_simultaneous_gpu_processes"] != 1 or len(summary["nvml_active_pids"]) != 1:
            raise RuntimeError(f"Cannot attribute GPU memory to one worker: {name}")
        if summary["memory_sampling_errors"] or summary["nvml_total_process_peak_bytes"]["measure"] <= 0:
            raise RuntimeError(f"Incomplete GPU memory measurements: {name}")
    for name in conditions:
        values = saved[name]
        same_raw = np.array_equal(values["raw_actions"], baseline["raw_actions"])
        deterministic = all(np.array_equal(values["raw_actions"][r], values["raw_actions"][r % n])
                            for r in range(len(values["raw_actions"])))
        identity = None if name == "freespeed_2x" else np.array_equal(
            values["executed_actions"], baseline["executed_actions"])
        all_checks &= same_raw and deterministic and identity is not False
        per_observation, actual_all, reference_all, demo_all = [], [], [], []
        for i in range(n):
            actions = values["executed_actions"][i]
            state = fixed["states"][i]
            rate = diagnostics[name][i]["freespeed"]["rate"]
            progress = np.minimum((np.arange(len(actions)) + 1) * rate, horizon)
            reference = pose_at_progress(state, baseline["raw_actions"][i][:horizon], progress)
            demonstration = pose_at_progress(state, fixed["demonstration_actions"][i][:horizon], progress)
            poses = np.vstack((state, actions))
            translations = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=-1) * 1000
            rotations = Rotation.from_rotvec(poses[:, 3:6])
            angles = (rotations[1:] * rotations[:-1].inv()).magnitude() * 1000
            detail = diagnostics[name][i]["freespeed"]
            per_observation.append({
                "frame": settings["frames"][i], "diagnostic": detail,
                "nominal_source_progress_steps": progress.tolist(),
                "vs_baseline_at_nominal_progress": errors(actions, reference),
                "vs_demonstration_at_nominal_progress": errors(actions, demonstration),
                "endpoint_difference_from_baseline_mm": float(np.linalg.norm(actions[-1, :3] - baseline["executed_actions"][i, -1, :3]) * 1000),
                "max_translation_step_mm": float(translations.max()),
                "max_rotation_step_mrad": float(angles.max()),
                "path_length_mm": float(translations.sum()),
                "steps_over_35mm": int(np.count_nonzero(translations > 35)),
                "steps_over_60mrad": int(np.count_nonzero(angles > 60)),
            })
            actual_all.append(actions)
            reference_all.append(reference)
            demo_all.append(demonstration)
        quality[name] = {
            "raw_model_outputs_bitwise_equal_to_baseline": same_raw,
            "repeated_inferences_bitwise_equal": deterministic,
            "executed_output_identity_at_1x": identity,
            "raw_model_max_abs_difference": float(np.max(np.abs(values["raw_actions"] - baseline["raw_actions"]))),
            "all_finite": bool(np.isfinite(values["executed_actions"]).all()),
            "aggregate_vs_baseline_at_nominal_progress": errors(np.vstack(actual_all), np.vstack(reference_all)),
            "aggregate_vs_demonstration_at_nominal_progress": errors(np.vstack(actual_all), np.vstack(demo_all)),
            "per_observation": per_observation,
        }
    isolated = {name: np.load(run / name / "outputs.npz", allow_pickle=False) for name in conditions}
    cross_process = {}
    paired_latency_delta = {}
    for name in conditions:
        a, b = isolated[name]["raw_actions"], isolated["baseline"]["raw_actions"]
        cross_process[name] = {"bitwise_equal": bool(np.array_equal(a, b)),
                               "max_position_difference_mm": float(np.linalg.norm(a[..., :3] - b[..., :3], axis=-1).max() * 1000),
                               "max_absolute_component_difference": float(np.max(np.abs(a - b)))}
        delta = np.asarray([r["total_ms"] for r in diagnostics[name]]) - np.asarray([r["total_ms"] for r in diagnostics["baseline"]])
        paired_latency_delta[name] = {"mean_ms": float(delta.mean()), "median_ms": float(np.median(delta)),
                                      "p05_ms": float(np.percentile(delta, 5)), "p95_ms": float(np.percentile(delta, 95))}
    report = {
        "consistency_checks_passed": bool(all_checks), "quality": quality,
        "paired_summaries": summaries, "isolated_memory_summaries": memory_summaries,
        "cross_process_raw_output_variation": cross_process,
        "paired_total_latency_difference_from_baseline": paired_latency_delta,
        "limitations": [
            "Five observations from the training split of a single demonstration; not a held-out task evaluation.",
            "Trajectory errors are aligned at nominal source progress (k+1)*rho, not equal wall-clock time; adaptive scaling can change actual progress.",
            "Smaller execution horizon is not measured task speedup. Model sampling steps remain 10 in every condition.",
            "No robot execution, force, tracking, polishing surface quality, or success measurements.",
            "Primary latency/actions use the same compiled policy with interleaved conditions; separate-process runs measure memory and have small raw output/allocator differences.",
        ],
    }
    (run / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Polish π0.5 / FreeSpeed 固定输入对比", "",
             "已复制、校验并只读归档原 checkpoint；以下是离线 GPU 实测。FreeSpeed 不修改模型权重。", "",
             "## 固定配置", "",
             f"- checkpoint：`{settings['checkpoint']}`（step 49999）。",
             f"- 推理源码：OpenPI `{settings['source_version']['head']}` + 保存的工作区 diff；不将其当作已确认的原训练 commit。",
             "- 原有 forcevla/OpenPI Python 环境；NVIDIA H20 GPU 0；JAX 0.5.3；权重恢复为 bfloat16。",
             f"- 真实输入：polish v4 15 Hz，episode 0，frame {settings['frames']}；属于训练集。",
             "- 双相机 RGB 224×224、prompt `polish the curve`、batch 1、seed 42、同一份显式高斯噪声、10 步采样。",
             "- 模型输出 50×7；原执行前缀 H=8；FreeSpeed decay=50；1×/2× 输出分别为 8/4 个目标。",
             "- 主对比在同一已加载、已编译模型中交错运行三组，轮换先后顺序；每组预热 15 次，随后 5 个观测各测 20 次，共 100 次。",
             "- 显存另用三个独立进程测量，各预热 15 次后测 100 次。", "",
             "## 耗时与显存", "",
             "总耗时包含输入变换、模型推理、同步复制回 CPU、输出变换和 FreeSpeed；不含保存文件和机器人控制。", "",
             "| 条件 | 推理 median ms | 后处理 median ms | 总 median ms | 总 p95 ms | 稳态进程显存峰值 GiB | JAX 全程峰值 GiB | 输出长度 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in conditions:
        s = summaries[name]
        m = memory_summaries[name]
        t = s["timing_ms"]
        lines.append(f"| {name} | {t['inference_ms']['median']:.3f} | {t['postprocess_ms']['median']:.3f} | "
                     f"{t['total_ms']['median']:.3f} | {t['total_ms']['p95']:.3f} | "
                     f"{m['nvml_total_process_peak_bytes']['measure'] / 2**30:.3f} | "
                     f"{m['jax_memory_after_measurement']['peak_bytes_in_use'] / 2**30:.3f} | {s['output_horizon']} |")
    lines += ["", "NVML 每 20 ms 采样 GPU 上所有进程的驻留分配之和；开始时 GPU 无计算进程，运行时确认仅一个进程。NVML PID 与当前环境 PID 不同，因此不按本地 PID 过滤。JAX 峰值从进程启动累计，包含模型加载与编译，两者口径不同。",
              "独立进程的编译及分配布局会产生显存差异；FreeSpeed 本身只在 CPU 做 NumPy/SciPy 后处理。不能据此声称它降低了模型显存或加速了模型推理。", "",
              "## 输出一致性与离线动作变化", "",
              f"固定输入重复推理、各条件原始模型输出一致性、1× 动作一致性：**{'全部通过（逐元素精确相等）' if all_checks else '存在失败，见 comparison.json'}**。", "",
              "2× 不同长度的动作按名义原轨迹进度 2、4、6、8 步对齐。下表是几何变化和示范偏差，不是任务成功率或打磨质量。", "",
              "| 条件 | 相对 baseline 平均位置差 mm | 相对 baseline 平均姿态差 deg | 相对示范平均位置差 mm | 最大单步平移 mm | 最大单步旋转 mrad |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in conditions:
        q = quality[name]
        b = q["aggregate_vs_baseline_at_nominal_progress"]
        d = q["aggregate_vs_demonstration_at_nominal_progress"]
        lines.append(f"| {name} | {b['position_mean_mm']:.3f} | {b['rotation_mean_deg']:.3f} | {d['position_mean_mm']:.3f} | "
                     f"{max(o['max_translation_step_mm'] for o in q['per_observation']):.3f} | "
                     f"{max(o['max_rotation_step_mrad'] for o in q['per_observation']):.3f} |")
    lines += ["", "2× 每个观测的自适应缩放：", "",
              "| frame | CI | scale f | 相对 baseline 末端位置差 mm | 超过 35 mm / 60 mrad 的步数 |",
              "|---|---:|---:|---:|---:|"]
    for q in quality["freespeed_2x"]["per_observation"]:
        d = q["diagnostic"]
        lines.append(f"| {q['frame']} | {d['inconsistency']:.6f} | {d['scale']:.6f} | "
                     f"{q['endpoint_difference_from_baseline_mm']:.3f} | {q['steps_over_35mm']} / {q['steps_over_60mrad']} |")
    lines += ["", "独立进程即使使用相同 seed 和噪声，也观察到小幅原始输出差异；同一进程内重复推理一致。",
              f"其中 1× 独立进程相对 baseline 的最大位置差为 {cross_process['freespeed_1x']['max_position_difference_mm']:.6f} mm，"
              "因此主动作比较使用同一编译实例，避免把跨进程数值变化归因于 FreeSpeed。根因未在本轮单独定位。", "",
              "## 结论边界与真机分析", "",
              "FreeSpeed 在原策略完成推理后修改相邻位姿增量、采样索引和执行块长度；本轮未训练或修改 checkpoint。",
              "8→4 个目标只表示本次开环执行块变短。自适应缩放可能使实际位移也变短，闭环到达任务终点所需的重规划次数必须实测。",
              "正式真机对比应固定起点、工件、轨迹、控制频率和成功判据，交错运行 reference/2×，记录成功率、成功配对的总墙钟时间、推理次数、路径/姿态跟踪误差、接触力峰值与波动以及表面完成质量。",
              "当前只对一个训练示范中的五帧做固定输入回放，不能判断泛化能力，也未测真实接触或表面质量。", "",
              "## 保存内容", "",
              "- `settings.json`、`environment.json`、`code_sha256.json`：参数、依赖版本、源码哈希。",
              "- `code/`：实际推理源码快照及 OpenPI commit/diff。",
              "- `fixed_inputs.npz`、`fixed_observations.jpg`：冻结观测、噪声和示范动作。",
              "- `paired/<condition>/outputs.npz`、`timings.jsonl`、`warmup.json`、`summary.json`：主要动作及耗时结果。",
              "- 顶层每个条件的同名文件与 `gpu_memory.jsonl`：独立进程显存测量，原始输出可用于分析跨进程变化。",
              "- `comparison.json`：逐观测 CI、缩放、几何误差、动作步长与一致性检查。",
              "- `comparison.png`、`comparison.pdf`：耗时和固定观测动作图。",
              "- `reproduce.sh`：在新结果目录中重跑的命令。", ""]
    (run / "REPORT.md").write_text("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (run / "analysis_environment.json").write_text(json.dumps({
        "python": sys.version, "executable": sys.executable,
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
    }, indent=2) + "\n")

    fig = plt.figure(figsize=(15, 13), constrained_layout=True)
    grid = fig.add_gridspec(3, 3, height_ratios=(0.8, 1, 1))
    latency = fig.add_subplot(grid[0, :2])
    latency.boxplot([[r["total_ms"] for r in diagnostics[name]] for name in conditions],
                    tick_labels=["Baseline", "FreeSpeed 1x", "FreeSpeed 2x"], showfliers=True)
    latency.set_ylabel("Policy + postprocessing latency (ms)")
    latency.set_title("100 synchronized inferences per condition; warmup excluded")
    latency.grid(axis="y", alpha=.25)
    mem = fig.add_subplot(grid[0, 2])
    mem.bar(["Baseline", "FS 1x", "FS 2x"], [memory_summaries[c]["nvml_total_process_peak_bytes"]["measure"] / 2**30 for c in conditions])
    mem.set_ylabel("Process GPU memory (GiB)")
    mem.set_title("NVML resident peak (isolated processes)", fontsize=11)
    for i, frame in enumerate(settings["frames"]):
        ax = fig.add_subplot(grid[1 + i // 3, i % 3], projection="3d")
        state = fixed["states"][i]
        for name, label, color in (("baseline", "Baseline", "C0"), ("freespeed_2x", "FS 2x", "C1")):
            path = np.vstack((state, saved[name]["executed_actions"][i]))[:, :3]
            path = (path - state[:3]) * 1000
            ax.plot(*path.T, marker="o", markersize=3, label=label, color=color)
        demo = np.vstack((state, fixed["demonstration_actions"][i, :horizon]))[:, :3]
        demo = (demo - state[:3]) * 1000
        ax.plot(*demo.T, "--", color="gray", label="Demonstration")
        ax.set_title(f"Frame {frame}")
        ax.set_xlabel("dx (mm)"); ax.set_ylabel("dy (mm)"); ax.set_zlabel("dz (mm)")
        if i == 0:
            ax.legend(fontsize=7)
    note = fig.add_subplot(grid[2, 2])
    note.axis("off")
    note.text(0.05, 0.8, "Action comparison at fixed observations\n\n"
              "Baseline: first 8 targets\nFreeSpeed 2x: 4 transformed targets\n"
              "FS 1x exactly preserves baseline\n\n"
              "Paths are relative to observed TCP pose.\n"
              "Axes have different ranges.\n\n"
              "Offline trajectory differences do not measure\n"
              "task speedup, success, force or surface quality.", va="top", fontsize=12, linespacing=1.5)
    fig.suptitle("Polish v4 / step 49999: fixed training observations, seed 42, 10 sampling steps")
    fig.savefig(run / "comparison.png", dpi=160)
    fig.savefig(run / "comparison.pdf")
    plt.close(fig)
    print(json.dumps({"run": str(run), "consistency_checks_passed": bool(all_checks), "report": str(run / "REPORT.md")}))
    if not all_checks:
        sys.exit(1)


if __name__ == "__main__":
    main()
