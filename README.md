# FreeSpeed：冻结 OpenPI 策略的动作后处理

本机新增原生 LIBERO / 公开 π₀.₅ 的 1× 起步验证入口，复用现有 `openpi` conda 环境，
与 PTS 共用数值依赖和公开权重。运行步骤、增量动作约定和结果记录见
[LIBERO_BASELINE.md](docs/LIBERO_BASELINE.md)。下面保留原 Flexiv 迁移复现的说明和历史验证记录。

当前使用 [缩小版开发预实验](docs/LIBERO_DEVELOPMENT.md)：40 任务 ×5 回合 ×8 条件，共 1,600 回合，实测选择 1/2/4 路并行。

2026-11-19 已加入 [跨重启一致性修复](docs/LIBERO_RESTART.md)：固定 GPU 编译参数、启动预测核验和推理前精确图像重采集；新版结果单独保留。

历史 40 任务、每条件 50 回合的大矩阵说明见 [LIBERO_MAIN.md](docs/LIBERO_MAIN.md)：
18 个预设条件、原生控制器、配对统计、逐回合断点续跑。

基于论文 arXiv:2610.05734v1 的独立实现，支持 Flexiv 的原始 π0.5 flip / polish 15 Hz checkpoint。权重和原策略后处理保持不变。

完整模型身份、专用 flip checkpoint 和复现步骤见 [复现协议](docs/REPRODUCTION.md)。
与 PTS/M-VELA 对齐的 25 场景评测见 [flip25 对照设计](docs/FLIP_EVALUATION.md)。

## Flip / polish 真机试次

**默认任务已改为 flip。完整部署、模型服务、成功停止、评分和数据导出见 [真机操作说明](docs/REAL_ROBOT.md)。**

配置分别为 `configs/flip.json` 和 `configs/polish.json`；`--task polish` 同时选择 polish 的 ForceBench 任务、平台和提示词。默认 `--mode inspect` 不连接设备。

```bash
# 使用已有控制环境；示例解释器沿用本机 OpenPI 环境
../openpi/.venv/bin/python scripts/run_forcebench.py --task flip --mode inspect
../openpi/.venv/bin/python scripts/run_forcebench.py --task polish --mode mock \
  --duration 3 --session polish_mock_01
../openpi/.venv/bin/python -m pytest
```

`--mode real` 通过 ForceBench 执行任务 ready pose、夹爪准备和传感器清零，随后运行策略；不再要求像旧入口一样人工预先移动至起点。`--mode dry-run` 使用真实模型与模拟机器人/相机。

所有试次先做不计时的合成输入模型预热，再完成设备准备；首个任务观测前开始计时，包含首次真实推理等待。默认任务超时 60 秒，运行中用显式判定信号停止。`--cycles` 仅保留用于调试，达到循环数不会记为成功。`--output` 现在表示试次父目录，实际结果在 `<output>/<session>/`。

算法保持同步：取预测前 8 步，按倍率重采样为 M 步，计算 `f = fc + (fs-fc)*exp(-50*CI)` 并缩放平移/旋转增量，完整执行 M 步后重新观察。保留 15 Hz 动作时基和 100 Hz 下发；不叠加 DTW、固定 2 Hz 推理或时间缩放。

| rho | 0.2 | 0.3 | 0.5 | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| fs | 0.20 | 0.30 | 0.50 | 1.00 | 1.35 | 1.80 | 2.70 | 3.60 |
| fc | 0.35 | 0.50 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| H=8 时的 M | 40 | 27 | 16 | 8 | 5 | 4 | 3 | 2 |

`--method reference --rate 1` 为同步原前缀基线，`--method wo_cr` 为固定 f=rho 的消融；`--rate-file` 在每次重规划时读取 JSON `{"rate": 2}`，应原子更新。

控制环境需要匹配的 ForceBench 源码、NumPy/SciPy、WebSocket、HDF5、视频编码依赖，真机环境另需已部署的机器人/相机 SDK。`FREESPEED_FORCEBENCH_ROOT` 可覆盖默认同级 `ForceBenchWeb` 源码路径。核心算法本身仍只依赖 NumPy/SciPy。

每个试次保存双相机视频和时间戳、`lowdim.h5`、`control.h5`、`trial_result.json`，以及原有 `events.jsonl`、`chunk_*.npz`、`summary.json`。状态/力独立采样目标为 200 Hz，实际频率以记录的时间戳为准。**任务评分读取 `trial_result.json` 和可选 `trial_score.json`，不用算法级 `summary.json` 推断成功。**

## 复现选择与边界

论文没有完整规定非整数采样核、四舍五入中点和零范数余弦的处理。本实现将这些选择固定为：

- 零基索引 `floor(k*rho)` 左保持采样，边界限制到前缀末尾；减速时重复原动作方向。没有额外一次除以 rho 的缩放。
- `M=floor(H/rho+0.5)`，至少 1；例如 8/3 取 3、8/0.3 取 27。
- 任一相邻平移长度 ≤1e-9 m 时，该对 CI 取 1；单步前缀也取 1。纯旋转/静止段由此采用保守端的缩放。
- 本地 OpenPI 服务已输出反归一化的**绝对** TCP 位置、旋转向量、夹爪宽度。先计算相邻平移差和世界坐标旋转增量 `log(R_i R_prev^-1)`，缩放后左乘积分回绝对姿态。不会直接缩放绝对位置或相减绝对旋转向量。1× 保留原绝对表示。
- 只接受本文表中的倍率和 `(N,7)` 的单臂 xyz/rotvec/gripper 动作。不自动解释关节、双臂、力控或标准化 latent action。

这是一项 **π0.5 + 本地 Flexiv 任务的迁移复现**：论文中的 π0.5 评估在 LIBERO，论文真机使用 task-specific Flow Matching、另一平台和 30 Hz 动作时基。本目录沿用本地策略的 15 Hz，不能直接声称复现论文的真机成功率。

## Polish v4 固定输入对比（2026-11-18）

原始 `polish_curve_v4_15hz/49999` 完整 checkpoint 已从 shirun 复制到
`/mnt/work/shidong/models/openpi/checkpoints/pi05/pi05_flexiv_1arm_2cam_polish_curve_v4_15hz/polish_curve_v4_15hz/49999`。
46 个文件共 44,745,781,897 字节，逐文件 SHA-256 校验后设为只读；相邻的 `49999.archive.json` 保存源路径、时间戳与哈希。

实验位于 `/mnt/work/shidong/results/freespeed/20261118_202654_polish_v4_49999/`，
结果见 [REPORT.md](/mnt/work/shidong/results/freespeed/20261118_202654_polish_v4_49999/REPORT.md)。
使用原有 OpenPI/forcevla 环境及 shirun OpenPI 的源码快照，不安装依赖、不修改共享源码或权重。
快照保存当前 commit 和未提交 diff；原训练 commit 未记录在 checkpoint 中，不能从当前 HEAD 推断。

冻结 polish v4 训练集 episode 0 的 5 个真实观测（frame 50/200/350/500/650）、双相机 224×224、seed 42、同一份初始噪声和 10 步采样。
baseline、FreeSpeed 1×、FreeSpeed 2× 在同一个已加载并编译的模型中交错比较，各预热 15 次后测 100 次，保存原始预测、执行动作和逐次耗时；另用三个独立进程测 NVML/JAX 显存。
独立进程在相同 seed 和噪声下仍出现小幅模型输出差异，因此用同一编译实例做主要动作比较，避免混入这部分数值变化。
1× 必须逐元素保持 baseline 输出；2× 按名义原轨迹进度对齐计算动作偏差。
这些是一个训练示范上的离线检查，不代表真机成功率、实际任务加速或表面打磨质量。

在新的结果目录重跑同一份冻结代码和输入：

```bash
bash /mnt/work/shidong/results/freespeed/20261118_202654_polish_v4_49999/reproduce.sh \
  /mnt/work/shidong/results/freespeed/polish_repeat_01
```

输出目录必须不存在，GPU 0 必须空闲。推理复用只读 checkpoint；新运行不会覆盖原实验。
`scripts/archive_checkpoint.py` 负责完整归档，`prepare_polish_benchmark.py` 冻结实验输入与源码，
`benchmark_polish.py` 运行单个条件，`analyze_polish_benchmark.py` 汇总动作与性能，
`rerun_polish_benchmark.py` 校验哈希后创建新实验。

## 日志与实验比较

每次运行新建 `artifacts/<session>/`；`--output` 指定父目录，`--session` 指定唯一试次名。算法日志如下：

| 文件 | 内容 |
|---|---|
| `launch.json` | 解释器、依赖版本、配置来源、模式和倍率 |
| `events.jsonl` | 原始/有效执行配置、server 元数据、每块 CI/f/M/采样索引、推理时延、命令/实际位姿/力、错误与结束状态 |
| `chunk_*.npz` | 推理输入时的状态、原始绝对预测、变换后的绝对目标与增量 |
| `summary.json` | 完成块数、执行目标数、名义动作时间、总墙钟时间和清理状态 |

算法级 `summary.json` 中 `status=completed` 只表示调试循环完成，`task_success` 始终留空。正式评分使用统一的 `trial_result.json` / `trial_score.json`。报告同一初始布置下的成功率，并在双方都成功的配对试验中计算「参考试验执行步数 / FreeSpeed 试验执行步数」；墙钟加速比另列，包含推理与通信等待。固定循环数的 mock 不用于评价任务加速。

离线处理已有动作：输入 NPZ 包含 `actions (N,7)`，绝对表示还需 `state (7,)`。

```bash
../openpi/.venv/bin/python scripts/process_chunk.py input.npz output.npz \
  --representation absolute --rate 2 --horizon 8
```

主要代码：`freespeed/core.py`（算法）、`pose.py`（SO(3) 适配）、`policy.py`（进程内策略包装）、`forcebench.py`（同步执行）、`scripts/run_forcebench.py`（检查/模拟/真机入口）。
