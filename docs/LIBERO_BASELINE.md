# 原生 LIBERO / π₀.₅ 起步验证

本入口用于公开 `pi05_libero` checkpoint 的原始 1× 闭环检查。模型冻结，不训练。
使用 LIBERO 的 Panda / OSC_POSE 增量动作，不调用 Flexiv 设备或绝对位姿包装器。

## 共享环境

本机复用 `conda activate openpi`，解释器为
`/home/noe_tmp123/miniconda3/envs/openpi/bin/python`。FreeSpeed、PTS 的数值核心和 OpenPI
可共用这个环境；测试入口通过 `PYTHONPATH` 加载两个仓库，不需要重复安装模型依赖。
PTS 的完整 LIBERO 闭环适配不在本轮范围内。

在 PTS 目录使用同一个环境：

```bash
PTS_PYTHON=/home/noe_tmp123/miniconda3/envs/openpi/bin/python \
  bash scripts/python.sh -m pytest tests/test_core.py tests/test_policy.py -q
```

本轮使用 Python 3.11、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.7.1+cu128、
JAX 0.5.3、MuJoCo 2.3.7、robosuite 1.4.1、bddl 1.0.1、gym 0.26.2。
补装时用已有包版本作为 pip constraints，保存前后包清单及安装日志；没有升级或移除已有包。
不要直接安装 LIBERO 原始的全部训练 requirements：其中 Python 3.8 时代的 NumPy / Torch
版本与当前 OpenPI 环境不匹配。

## 源码和权重

- LIBERO：`third_party/LIBERO`，固定到 OpenPI submodule 的
  `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`。
- 权重：`../../weights/openpi/pi05_libero`，公开源
  `gs://openpi-assets/checkpoints/pi05_libero`，两份复现共享同一份权重。
- 设置记录：`artifacts/libero_setup_20261118_220313/`。
  `checkpoint_gcs_metadata.json` 是官方文件清单，`checkpoint_verified.json` 在全部文件通过
  官方 MD5 / CRC32C 校验后生成，同时保存本地 SHA-256 并核对镜像 LFS SHA-256。
  六个大型 GCS composite 对象没有 MD5，使用官方 CRC32C。没有完成清单时不应开始模型评测。
- 本地 OpenPI 已有任务配置修改。本轮不修改 OpenPI 源码；使用其中原有的 `pi05_libero`
  配置，并在运行记录中保存版本、源码 diff 和配置来源。

## 运行

以下命令均从本仓库目录运行。每个 `--output` 必须是不存在的新目录。
`LIBERO_PYTHON` 和 `LIBERO_ROOT` 可覆盖解释器和 LIBERO 源码位置。

先检查原生环境、两路相机和默认控制器；该模式不产生任务成功率：

```bash
bash scripts/libero_python.sh scripts/run_libero.py --mode env-smoke \
  --task-ids 0 --episodes-per-task 1 --output artifacts/libero_env_new
```

终端 1 启动公开模型服务，仅监听本机 8041；按 `Ctrl+C` 停止：

```bash
bash scripts/libero_python.sh scripts/serve_libero.py \
  --checkpoint ../../weights/openpi/pi05_libero --port 8041
```

出现 `LIBERO_POLICY_READY` 后，终端 2 执行三任务、每任务两个初始状态的基线：

```bash
bash scripts/libero_python.sh scripts/run_libero.py \
  --suite libero_spatial --task-ids 0 1 2 --episodes-per-task 2 \
  --horizon 8 --seed 7 --port 8041 --output artifacts/libero_baseline_new
```

## 评测约定

- 原始模型预测 10×7 动作，每次执行前 8 步，与 FreeSpeed 论文 π₀.₅ reference 的执行窗口一致。
  这与 OpenPI 示例默认的执行 5 步不同。
- 保留原生 20 Hz 控制、默认 `[-1,1]` 动作裁剪与输出尺度，不放宽动作限制。
- 双相机渲染 256×256，按官方 OpenPI 示例旋转 180 度后缩放到 224×224。
  状态是位置 3D、轴角 3D、双指关节位置 2D，共 8D；模型输出是原生 7D OSC 增量。
- 每回合恢复 benchmark 初始状态并等待 10 个空动作；恢复模型 RNG，使用 10 步随机采样。
  首次编译预热不进入回合计时。
- 每个模型输出同时经过 `reference` 和 `freespeed(rate=1)`，均须逐元素等于原预测的前 8 步。
- 直接执行原动作，由默认原生控制器裁剪；记录超出默认裁剪界限的步数，不在上层额外改变动作。
- 每任务最多 220 / 280 / 300 / 520 步，分别对应 Spatial / Object / Goal / Long。
  使用环境的成功判定；超时是失败，异常另记，不把正常退出当成功。
- 仿真在同步推理期间不推进。分别报告控制步数/仿真秒数、墙钟时间和推理时间；此测试不证明
  真机实时执行速度，也不注入真实控制延迟。

每次运行保存 `manifest.json`、`summary.json`，每回合保存 `result.json`、视频、初始双相机图片、
初始状态、`trajectory.npz`，以及每次推理的输入和原始输出 `chunk_*.npz` / `chunks.jsonl`。
这是少量任务的接入检查，不是四套件完整基准成绩。

共享环境的现有算法测试：

```bash
bash scripts/libero_python.sh -m pytest tests/test_algorithm.py \
  ../pts/tests/test_core.py ../pts/tests/test_policy.py -q
```

## 本次等待与完成结果

用户要求保留正在运行的插孔实验。因此本次基线使用
`scripts/queue_libero_baseline.py` 等待公开权重完整校验、GPU 0 无计算进程且空闲显存至少
18000 MiB。连续三次检查通过后才启动模型。该脚本不停止任何已有进程；完成后只清理自己
启动的策略服务和评测客户端。

本次于 2026-11-18 22:51:31（北京时间）自动完成：Spatial 任务 0、1、2 各两个初始状态，
6/6 成功；80 个输出块的 reference / FreeSpeed 1× 恒等检查通过。保存的轨迹、预测、输入和
逐回合结果已独立复核，六份视频齐全。这是少量任务的接入验证。

结果见 [闭环报告](../artifacts/libero_baseline_20261118/REPORT.md)、同目录的
`rollouts/summary.json` 和 `artifact_verification.json`。`status.json` 为 `completed`；队列及其
模型服务、评测客户端均已退出，无需重启等待进程，也不要对 `launch.json` 中的历史 PID
执行停止命令。等待日志保留在 `artifacts/libero_setup_20261118_220313/queue.log`。

后续新队列运行时，`waiting_checkpoint` / `waiting_gpu` 表示尚未开始闭环；出现 `failed` 时
查看对应输出目录中的 `error.txt`。复跑应使用新的输出目录。
