# π0.5 flip / polish checkpoint 检查

检查日期：2026-11-16。重点目录为当前服务器可访问的 `/mnt/work/shirun`。下列时间统一为北京时间（UTC+8）。

训练启动时间来自对应训练日志；最终保存时间来自 Orbax `_CHECKPOINT_METADATA` 的 `commit_timestamp_nsecs`，并与日志结束信息核对。不能把外层目录整理时间视为训练时间。

## 已确认存在的原始 π0.5 策略

| 模型 | 训练进程启动 | 最终 checkpoint 保存 | 步数 |
|---|---|---|---|
| flip_fp2_v3_selected_fixed_15hz | 2026-08-10 15:49:36 | 2026-08-11 01:14:33 | 49999，约 50k |
| polish_curve_v4_15hz | 2026-09-07 00:26:08 | 2026-09-07 09:49:47 | 49999，约 50k |
| togethertrained_pi05 / four_tasks_15hz | 2026-09-12 02:56:07 | 2026-09-12 21:47:02 | 99999，约 100k |

**Flip 完整 checkpoint 目录：**

```text
/mnt/work/shirun/logs/projects/pi05/pi05/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz/flip_fp2_v3_selected_fixed_15hz/49999
```

- 配置名：`pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz`。
- 配置代码：`/mnt/work/shirun/repos/openpi/src/openpi/training/config.py:2669`。
- 训练日志：`/mnt/work/shirun/logs/projects/misc/train_log/pi05_flip_fp2_v3_selected_fixed_15hz_launcher.log`。
- W&B run ID：`c4vzjm9w`，与 checkpoint 上级目录的 `wandb_id.txt` 一致。
- 自带归一化文件：`assets/magikonki/flip_fp2_v3_selected_fixed_15hz/norm_stats.json`。

**Polish 完整 checkpoint 目录：**

```text
/mnt/work/shirun/logs/projects/pi05/pi05/pi05_flexiv_1arm_2cam_polish_curve_v4_15hz/polish_curve_v4_15hz/49999
```

- 配置名：`pi05_flexiv_1arm_2cam_polish_curve_v4_15hz`。
- 配置代码：`/mnt/work/shirun/repos/openpi/src/openpi/training/config.py:2827`。
- 训练日志：`/mnt/work/shirun/logs/projects/misc/train_log/polish_curve_v4_15hz_pi05_train.log`。
- W&B run ID：`oaqf9cuh`，与 checkpoint 上级目录的 `wandb_id.txt` 一致。
- 自带归一化文件：`assets/magikonki/polish_curve_v4_15hz/norm_stats.json`。

**包含 flip / polish 的四任务模型：**

```text
/mnt/work/shirun/logs/projects/together/togethertrained_pi05/pi05/togethertrained_pi05/four_tasks_15hz/99999
```

- 配置名：`togethertrained_pi05`，配置代码 `config.py:3683`。
- 四任务为 flip、peg、evcharger、polish v4；`data_manifest.json` 与配置记录一致。
- 日志：`/mnt/work/shirun/logs/projects/together/togethertrained_pi05/pi05_100k.log`；同目录 `pipeline.log` 第 3、4 行记录训练进程启动与完成时间。
- 自带归一化文件：`assets/four_tasks_15hz/norm_stats.json`，不可替换为某个单任务的统计。

三套目录都具有 `params/`、`train_state/`、`assets/` 和完成写入的 `_CHECKPOINT_METADATA`；参数目录各约 12.44 GB，存在 OCDBT manifest 和非空数据文件。本次只检查目录结构、文件大小和元数据，没有将参数加载到 GPU 做推理或逐文件校验。

## 有历史训练日志，但未在已检查目录找到权重

| 历史模型 | 日志记录的训练时段 | 最终步数 |
|---|---|---|
| flip_v3_fp2 | 2026-07-24 13:46 → 07-25 03:02 | 99999 |
| flip_fp2_v3_selected | 2026-07-25 22:19 → 07-26 19:16 | 99999 |
| flip_fp2_v3_selected_fixed，不带 15hz | 2026-08-08 16:58 → 08-09 02:23 | 49999 |
| polish_curve_v1_15hz | 2026-08-20 13:33 → 22:58 | 49999 |
| polish_curve_v2_15hz | 2026-08-29 16:08 → 08-30 01:46 | 49999 |
| polish_curve_v3_15hz | 2026-09-05 20:22 → 09-06 05:46 | 49999 |

日志位于 `/mnt/work/shirun/logs/projects/misc/train_log/`。旧日志中的 `/data/shirun/logs/pi05/...` 是当时的路径，当前 `/data` 不存在；不能仅凭旧路径宣称权重仍在本机。RTC 训练脚本和配置存在，但此次未在可访问目录发现 flip/polish 的 RTC checkpoint。

## 同名相关权重

以下为 RLT 配套模型，不作为本次 FreeSpeed 的原始 π0.5 策略候选：

- Flip RLT：`/mnt/work/shirun/logs/projects/rlt/rlt/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz_rlt_20k_scratch/flip_fp2_v3_selected_fixed_15hz_rlt_20k_scratch/19999`，最终保存于 2026-08-19 01:26:58。
- Polish RLT：`/mnt/work/shirun/logs/projects/rlt/rlt/pi05_flexiv_1arm_2cam_polish_curve_v4_15hz_rlt_20k_scratch/polish_curve_v4_15hz_rlt_20k_scratch/19999`，最终保存于 2026-09-07 14:57:09。
- `logs/projects/fp2/` 和 `logs/projects/together/` 下还有配套 FP2/RLT 实验；目录名中出现 pi05 不表示它是可直接替代原始 π0.5 的 checkpoint。

## 后续 FreeSpeed 使用

优先用上述两个单任务 checkpoint 分别建立 flip / polish 的原策略基线；对应模型服务应使用 shirun OpenPI 中匹配的训练配置及 checkpoint 自带 assets。当前 FreeSpeed 的示例配置指向 peg 插孔任务，尚未替换为这两个任务。

扫描范围为本机可访问的挂载目录。`/home/shirun` 权限拒绝，`/mnt/data` 报 Transport endpoint is not connected；未尝试绕过权限或修复挂载。其他服务器和不可访问挂载上的模型不在此次确认范围内。

shirun 的目标 checkpoint、训练日志与多任务目录已完成核对；对 `/mnt/work`、`/mnt/model` 的补充全盘目录遍历出现长时间文件系统等待后停止，因此本报告不是全服务器的穷尽清单。

# 2026-11-20 更正

当时遗漏了本机已有的专用 flip checkpoint：
`/home/noematrix/data/forcebench_datasets/checkpoints/flip_fp2_v3_selected/pi0.5/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz/flip_fp2_v3_selected_fixed_15hz/49999`。
当前复现入口使用该目录，不使用旧 `flip_fp2_v3_selected/pi05/99999`。
