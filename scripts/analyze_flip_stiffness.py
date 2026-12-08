"""Offline stiffness diagnostics for recorded real-robot ForceBench flip trials.

This does not identify the box or fingertip-pad material stiffness.  It computes
the command-side, quasistatic apparent stiffness of the complete contact chain.
All source recordings are opened read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import butter, sosfiltfilt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ROOT = Path("/home/noematrix/data/forcebench_datasets/eval_results/flipping")
STANDARD_RUN = "pi05_flipping"
NATIVE_RUN = "togethertrained_pi05_rlt1024_100k_fp2_batch240_20k_global_mean_no_wrist_flip"
ADAPTIVE_RUN = "acp_flipping"
ARM_STIFFNESS_N_M = 10000.0


def quantiles(values, qs=(0.25, 0.5, 0.75)):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return np.quantile(values, qs).tolist()


def read_json(path):
    return json.loads(path.read_text())


def inventory(root):
    runs = sorted(path for path in root.iterdir() if path.is_dir())
    trials = sorted(root.glob("*/trial_*"))
    complete = 0
    scores = []
    created = []
    for trial in trials:
        if (trial / "lowdim.h5").exists():
            with h5py.File(trial / "lowdim.h5", "r") as h5:
                complete += bool(h5.attrs.get("complete", False))
        if (trial / "result.json").exists():
            scores.append(read_json(trial / "result.json").get("score"))
        if (trial / "run_manifest.json").exists():
            created.append(read_json(trial / "run_manifest.json").get("created_at"))
    return {
        "root": str(root),
        "runs": len(runs),
        "trial_folders": len(trials),
        "complete_lowdim_h5": complete,
        "successful_trials": sum(score == 1 for score in scores),
        "failed_trials": sum(score == 0 for score in scores),
        "missing_results": len(trials) - len(scores),
        "created_utc_min": min(created),
        "created_utc_max": max(created),
        "video_bytes": sum(p.stat().st_size for p in root.glob("*/trial_*/*.mp4")),
        "h5_bytes": sum(p.stat().st_size for p in root.glob("*/trial_*/*.h5")),
        "incomplete_trials": [
            str(p.relative_to(root)) for p in trials if not (p / "lowdim.h5").exists()
        ],
    }


def load_trial(path):
    with h5py.File(path / "lowdim.h5", "r") as h5:
        t = h5["timestamp_monotonic_s"][:]
        pose = h5["tcp_pose"][:]
        wrench = h5["measured_wrench"][:]
        velocity = h5["tcp_velocity"][:]
    with h5py.File(path / "control.h5", "r") as h5:
        target_key = "tcp_target_after_guard" if "tcp_target_after_guard" in h5 else "tcp_target"
        target = h5[target_key][:]
        tc = h5["timestamp_monotonic_s"][:]
        valid = np.isfinite(target).all(axis=1) & np.isfinite(tc)
        target, tc = target[valid], tc[valid]
        extras = {}
        for key in ("cartesian_stiffness", "force_frame"):
            if key in h5 and h5[key].ndim == 2:
                extras[key] = h5[key][:][valid]
        actual_control_hz = float(1.0 / np.median(np.diff(tc)))
    use = (t >= tc[0] + 0.1) & (t <= tc[-1] - 0.1)
    t, pose, wrench, velocity = t[use], pose[use], wrench[use], velocity[use]
    target_at_t = np.column_stack([np.interp(t, tc, target[:, i]) for i in range(3)])
    error = target_at_t - pose[:, :3]
    force_filter = butter(2, 5, fs=1.0 / np.median(np.diff(t)), output="sos")
    force_tcp = sosfiltfilt(force_filter, wrench[:, :3], axis=0)
    rotations = Rotation.from_quat(pose[:, 3:])
    force_base = rotations.apply(force_tcp)
    error_norm = np.linalg.norm(error, axis=1)
    force_norm = np.linalg.norm(force_base, axis=1)
    speed = np.linalg.norm(velocity[:, :3], axis=1)
    angular_speed = np.linalg.norm(velocity[:, 3:], axis=1)
    direction_cos = -np.sum(force_base * error, axis=1) / (force_norm * error_norm + 1e-12)
    contact = (
        (force_norm > 8)
        & (speed < 0.03)
        & (angular_speed < 0.3)
        & (error_norm > 0.0005)
        & (error_norm < 0.015)
        & (direction_cos > 0.75)
    )
    free = (force_norm < 2) & (speed < 0.08) & (t > tc[0] + 1.0)
    result = {
        "trial": path.name,
        "actual_state_hz": float(1.0 / np.median(np.diff(t))),
        "actual_control_hz": actual_control_hz,
        "contact_samples": int(contact.sum()),
        "contact_force_N_median": float(np.median(force_norm[contact])) if contact.any() else None,
        "tracking_error_mm_median": float(np.median(error_norm[free]) * 1000) if free.any() else None,
        "tracking_error_mm_p95": float(np.quantile(error_norm[free], 0.95) * 1000) if free.any() else None,
    }
    if contact.sum() >= 15:
        k_samples = -np.sum(force_base[contact] * error[contact], axis=1) / error_norm[contact] ** 2
        k_trial = float(np.median(k_samples))
        result.update({
            "identifiable": True,
            "apparent_stiffness_N_m": k_trial,
            "apparent_stiffness_N_m_iqr": quantiles(k_samples, (0.25, 0.75)),
            "contact_error_mm_median": float(np.median(error_norm[contact]) * 1000),
            "residual_environment_stiffness_N_m": float(1.0 / (1.0 / k_trial - 1.0 / ARM_STIFFNESS_N_M))
            if 0 < k_trial < ARM_STIFFNESS_N_M else None,
        })
    else:
        result["identifiable"] = False
    series = {
        "t": t - tc[0], "pose": pose, "target": target, "tc": tc - tc[0],
        "force_norm": force_norm, "error_norm": error_norm, "contact": contact,
    }
    if "cartesian_stiffness" in extras and "force_frame" in extras:
        index = np.argmin(np.abs(t[:, None] - tc[None, :]), axis=1)
        frame_wxyz = extras["force_frame"][index]
        interaction = rotations * Rotation.from_quat(frame_wxyz[:, 3:][:, [1, 2, 3, 0]])
        error_local = interaction.inv().apply(error)
        force_local = interaction.inv().apply(force_base)
        command_k = extras["cartesian_stiffness"][index, 0]
        local = (
            (np.abs(force_local[:, 0]) > 8)
            & (speed < 0.04)
            & (np.abs(error_local[:, 0]) > 0.003)
            & (force_local[:, 0] * error_local[:, 0] < 0)
        )
        low = local & (command_k <= 300)
        result["low_command_samples"] = int(low.sum())
        result["low_command_ratio_N_m_median"] = (
            float(np.median(-force_local[low, 0] / error_local[low, 0])) if low.any() else None
        )
        series.update({
            "command_k": extras["cartesian_stiffness"][:, 0], "local_ratio": -force_local[:, 0] / error_local[:, 0],
            "local": local,
        })
    return result, series


def analyze_run(root, run):
    results = []
    representative = None
    for path in sorted((root / run).glob("trial_*")):
        if not (path / "result.json").exists() or read_json(path / "result.json").get("score") != 1:
            continue
        result, series = load_trial(path)
        results.append(result)
        if path.name == "trial_0006" or (run == ADAPTIVE_RUN and path.name == "trial_0001"):
            representative = series
    identifiable = [row["apparent_stiffness_N_m"] for row in results if row["identifiable"]]
    residual = [row["residual_environment_stiffness_N_m"] for row in results
                if row.get("residual_environment_stiffness_N_m") is not None]
    summary = {
        "successful_trials": len(results),
        "identifiable_trials": len(identifiable),
        "apparent_stiffness_N_m_quartiles": quantiles(identifiable),
        "residual_environment_stiffness_N_m_quartiles": quantiles(residual),
        "trials": results,
    }
    if run == ADAPTIVE_RUN:
        summary["low_command_trial_ratios_N_m"] = {
            row["trial"]: row["low_command_ratio_N_m_median"] for row in results
        }
    return summary, representative


def adaptive_safety(root):
    trials_with_excess = 0
    samples = 0
    maxima = np.zeros(6)
    for path in (root / ADAPTIVE_RUN).glob("trial_*"):
        with h5py.File(path / "lowdim.h5", "r") as h5:
            force = h5["measured_wrench"][:]
        excess = np.any(np.abs(force[:, :3]) > 50, axis=1)
        trials_with_excess += bool(excess.any())
        samples += int(excess.sum())
        maxima = np.maximum(maxima, np.max(np.abs(force), axis=0))
    return {"trials_with_force_component_over_50N": trials_with_excess,
            "force_component_samples_over_50N": samples,
            "maximum_abs_wrench": maxima.tolist()}


def recording_integrity(root):
    issues = []
    video_errors = []
    nonfinite_targets = 0
    checked = 0
    required_low = ("tcp_pose", "tcp_velocity", "measured_wrench", "joint_position", "joint_velocity")
    for path in sorted(root.glob("*/trial_*")):
        if not (path / "lowdim.h5").exists():
            continue
        checked += 1
        with h5py.File(path / "lowdim.h5", "r") as h5:
            t = h5["timestamp_monotonic_s"][:]
            if len(t) < 2 or not np.all(np.diff(t) > 0):
                issues.append(f"{path}: lowdim timestamps")
            for key in required_low:
                if key not in h5 or not np.isfinite(h5[key][:]).all():
                    issues.append(f"{path}: lowdim {key}")
        with h5py.File(path / "control.h5", "r") as h5:
            t = h5["timestamp_monotonic_s"][:]
            if len(t) < 2 or not np.all(np.diff(t) > 0):
                issues.append(f"{path}: control timestamps")
            nonfinite_targets += not np.isfinite(h5["tcp_target"][:]).all()
        manifest = read_json(path / "video_manifest.json")
        if manifest.get("error") or manifest.get("transcode_errors"):
            video_errors.append(str(path))
        for camera in ("global", "wrist", "front"):
            if not (path / f"{camera}.mp4").exists() or (path / f"{camera}.mp4").stat().st_size == 0:
                issues.append(f"{path}: {camera} video")
    return {
        "checked_complete_trials": checked,
        "issues": issues,
        "video_manifest_errors": video_errors,
        "trials_with_nonfinite_control_target_rows": nonfinite_targets,
        "handling": "Nonfinite control-target rows are discarded before interpolation; lowdim channels are finite.",
    }


def adaptive_command_summary(root):
    values = []
    for path in (root / ADAPTIVE_RUN).glob("trial_*"):
        with h5py.File(path / "control.h5", "r") as h5:
            stiffness = h5["cartesian_stiffness"][:]
        values.append(stiffness[np.isfinite(stiffness).all(axis=1)])
    values = np.concatenate(values)
    return {
        "local_x_N_m_quantiles_0_25_50_75_100": quantiles(values[:, 0], (0, 0.25, 0.5, 0.75, 1)),
        "fraction_local_x_below_500_N_m": float(np.mean(values[:, 0] < 500)),
        "other_axes_unique": np.unique(values[:, 1:], axis=0).tolist(),
    }


def plot(path, standard, standard_series, native, adaptive, adaptive_series):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    ax = axes[0, 0]
    if standard_series is not None:
        s = standard_series
        for index, name in ((1, "y"), (2, "z")):
            ax.plot(s["tc"], s["target"][:, index], "--", label=f"target {name}")
            ax.plot(s["t"], s["pose"][:, index], label=f"measured {name}")
    ax.set(title="Standard pi0.5, trial_0006: TCP tracking", xlabel="control time (s)", ylabel="base position (m)")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[0, 1]
    if standard_series is not None:
        s = standard_series
        ax.plot(s["t"], s["force_norm"], label="filtered |force|")
        ax.set(xlabel="control time (s)", ylabel="force (N)", title="Contact and command-side error")
        right = ax.twinx()
        right.plot(s["t"], s["error_norm"] * 1000, color="tab:orange", alpha=0.6, label="|target - TCP|")
        right.scatter(s["t"][s["contact"]], s["error_norm"][s["contact"]] * 1000,
                      s=4, color="tab:green", label="selected quasistatic")
        right.set_ylabel("position error (mm)")
        right.set_ylim(0, 60)  # Clip transient spikes so the quasistatic contact region remains readable.
        ax.legend(loc="upper left")
        right.legend(loc="upper right")

    ax = axes[1, 0]
    values = [[r["apparent_stiffness_N_m"] / 1000 for r in group["trials"] if r["identifiable"]]
              for group in (standard, native)]
    ax.boxplot(values, tick_labels=["standard pi0.5", "native FP2"], showmeans=True)
    ax.axhline(10, linestyle="--", color="black", label="nominal arm K")
    ax.set(ylabel="apparent stiffness (kN/m)", title="Per-trial quasistatic contact-chain estimate")
    ax.legend()

    ax = axes[1, 1]
    if adaptive_series is not None:
        s = adaptive_series
        ax.plot(s["tc"], s["command_k"], label="commanded local Kx")
        ratio = np.where(s["local"], s["local_ratio"], np.nan)
        ax.plot(s["t"], ratio, ".", markersize=2, alpha=0.35, label="local -Fx/ex")
        ax.set_yscale("log")
    ax.set(title="ACP, trial_0001: varying local-axis stiffness", xlabel="control time (s)", ylabel="stiffness (N/m)")
    ax.legend()
    fig.suptitle("Flip real-robot recordings: apparent, not isolated material stiffness")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts/flip_stiffness")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    standard, standard_series = analyze_run(args.root, STANDARD_RUN)
    native, _ = analyze_run(args.root, NATIVE_RUN)
    adaptive, adaptive_series = analyze_run(args.root, ADAPTIVE_RUN)
    result = {
        "scope": "Command-side quasistatic apparent stiffness; no independent box/pad identification.",
        "force_processing": "TCP wrench rotated to base; zero-phase second-order Butterworth low-pass at 5 Hz.",
        "contact_selection": "|F|>8 N; |v|<0.03 m/s; |omega|<0.3 rad/s; 0.5<|e|<15 mm; -F.e/(|F||e|)>0.75; >=15 samples/trial.",
        "time_alignment": "Linear target interpolation onto state timestamps; no dynamic lag correction. Contact estimates are quasistatic only.",
        "nominal_arm_stiffness_N_m": ARM_STIFFNESS_N_M,
        "inventory": inventory(args.root),
        "recording_integrity": recording_integrity(args.root),
        "standard_pi05": standard,
        "native_fp2_crosscheck": native,
        "adaptive_acp": adaptive,
        "adaptive_commands": adaptive_command_summary(args.root),
        "adaptive_safety": adaptive_safety(args.root),
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, group in (("standard_pi05", standard), ("native_fp2", native), ("adaptive_acp", adaptive)):
        rows = group["trials"]
        with (args.output / f"{name}_trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
            writer.writeheader()
            writer.writerows(rows)
    plot(args.output / "diagnostics.png", standard, standard_series, native, adaptive, adaptive_series)
    print(json.dumps({
        "inventory": result["inventory"],
        "recording_integrity": result["recording_integrity"],
        "standard_pi05": {key: value for key, value in standard.items() if key != "trials"},
        "native_fp2": {key: value for key, value in native.items() if key != "trials"},
        "adaptive_commands": result["adaptive_commands"],
        "adaptive_safety": result["adaptive_safety"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
