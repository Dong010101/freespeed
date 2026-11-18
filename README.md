# FreeSpeed：基于现有 OpenPI / Flexiv 的独立复现

本目录与 `LaWAM`、`openpi`、`ForceBenchWeb` 并列，实现 [FreeSpeed 论文 v1](https://arxiv.org/html/2610.05734v1) 的动作后处理，支持本地 π0.5 插孔策略接口，并已为 polish v4 建立固定输入的 GPU 推理对比。它是按论文描述编写的独立实现。截至 2026-11-16，[作者项目页](https://yuxuanhu9.github.io/FreeSpeed/) 仍标注 Code soon；此处不是作者代码。

复用现有两个环境：GPU 侧继续运行原 OpenPI 策略服务器；控制侧在原 ForceBench 真机环境运行本目录脚本。FreeSpeed 的计算只用 NumPy / SciPy，不加载另一份模型，不需要新建 conda 环境。本次没有安装或升级依赖。

## 已实现的流程

```text
双相机 + 实测 TCP / 夹爪状态
        ↓
原 OpenPI WebSocket 服务：冻结的 π0.5，输出 50 个绝对位姿
        ↓
截取 H=8 → 转相邻位姿增量 → 计算 CI → 重采样 → 自适应缩放
        ↓
积分回 M 个绝对目标 → 原 15 Hz 动作时基 / 100 Hz 位姿插值
        ↓
完整执行 M 个目标 → 重新采集观测、推理
```

核心对应论文 Eq. (2)–(6)、Appendix C.2。CI 是原执行前缀中相邻平移增量方向差的最大值；输出长度为 `M = nearest_integer(H / rho)`。缩放系数为 `f = fc + (fs - fc) * exp(-50 * CI)`，仅作用于平移和旋转增量，夹爪只随重采样选择。系数取自 Table A4：

| rho | 0.2 | 0.3 | 0.5 | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| fs | 0.20 | 0.30 | 0.50 | 1.00 | 1.35 | 1.80 | 2.70 | 3.60 |
| fc | 0.35 | 0.50 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| H=8 时的 M | 40 | 27 | 16 | 8 | 5 | 4 | 3 | 2 |

支持 `freespeed`、`reference`（固定 1×）、`wo_cr`（同样重采样，`f=rho` 消融）。`--rate-file` 可在每次重规划时读取新的倍率。`rho` 是指令倍率，实际任务加速比需要实验测量。

## 环境与快速验证

本机已经验证的解释器为 `/home/shidong/code/openpi/.venv/bin/python`，继承现有 `forcevla` 环境；Python 3.11.15、NumPy 1.26.4、SciPy 1.15.3、websockets 15.0.1。代码要求 Python ≥3.10，以兼容现有 `forcebench-runtime`。脚本自动引用同级源码，不要求执行 `pip install` 或 `uv sync`。

```bash
cd /home/shidong/code/FreeSpeed

# 仅检查配置、解释器和依赖；不连接模型或设备
../openpi/.venv/bin/python scripts/run_forcebench.py --mode inspect

# 完整模拟链路；不连接模型或设备
../openpi/.venv/bin/python scripts/run_forcebench.py --mode mock --rate 2 --cycles 2

# 算法、位姿、执行时序、异常清理、本地 WebSocket 协议验证
../openpi/.venv/bin/python -m pytest
```

当前 GPU 开发机的上述 Python **没有** `easyrobot`、`flexivrdk`、`pyrealsense2`。这不影响算法与模拟验证；真机入口要在已装这些组件的原控制环境运行。本机离线验证不能证明机器人 SDK、设备连接或真实控制时延已经验证。

## 在现有真机系统中运行

1. GPU 端按已有方式启动该任务的 OpenPI 服务，沿用已验证的 checkpoint、训练配置、归一化统计和相机预处理。FreeSpeed 不训练模型，也不启动/下载模型。默认复用 `ws://127.0.0.1:8015`；异机部署可用 `--server-url ws://GPU_HOST:8015`。
2. 控制端保留 `FreeSpeed` 与 `ForceBenchWeb` 的同级目录关系，激活现有控制环境（通常为 `forcebench-runtime`），先运行 `--mode inspect`。默认配置引用原 `peg_in_hole_v2_200sets_15hz_pi05.yaml`，读取其中的机器人、相机、任务提示词和动作格式。
3. 使用原准备流程将场景与机器人置于该任务起始状态，并停止原 runner 对设备的占用。本入口从当前位姿开始，不执行任务 YAML 的自动回初始关节位/开夹爪流程。若原执行配置启用力传感器清零，本入口会在启动时清零并恢复控制配置，因此应从正常的无接触准备状态启动。
4. 先跑同样 H=8、同样同步时序的 1× reference，再在相同初始条件下对比其他倍率。下面的 `real` 命令会驱动机器人，需在控制机上手动执行。

```bash
conda activate forcebench-runtime
cd /path/to/workspace/FreeSpeed
python scripts/run_forcebench.py --mode inspect

# 使用与策略服务匹配的 endpoint；同机时可省略 --server-url
python scripts/run_forcebench.py --mode real --server-url ws://GPU_HOST:8015 \
  --method reference --rate 1 --cycles 10
python scripts/run_forcebench.py --mode real --server-url ws://GPU_HOST:8015 \
  --method freespeed --rate 2 --cycles 10
```

`--cycles` 是重规划次数，不是动作数或任务成功判定。默认 10 次后停止；按任务长度调整。配置文件 `configs/peg_in_hole.json` 可以复制为其他任务配置，通过 `forcebench_run` 指向对应 YAML；该路径相对于 JSON 文件所在目录解析。

变速示例：先创建 `artifacts/rate.json`，内容为 `{"rate": 1}`，运行时加 `--rate-file artifacts/rate.json`。使用临时文件加原子重命名更新该文件，下一次重规划生效；非法/缺失倍率会报错并清理设备。

## 与原执行器的关系

- 复用 ForceBench 的观测/动作转换、相机、机器人驱动、夹爪阈值、控制增益和速度/加速度参数。FreeSpeed 代码全部位于本目录。
- 同步执行变长块：推理期间保持实测位姿，执行完整个块后才重新观察。不使用原来的固定 2 Hz 推理调度、DTW 丢点或异步替换，也不把 M 补回 8/50。
- 原动作时基为 15 Hz，驱动命令为 100 Hz；最后一个插值目标保留精确时间与夹爪事件。`trajectory_time_scale` 必须为 1，避免叠加另一种倍速。
- 默认按论文 Appendix C.3 添加目标间平移 35 mm、旋转 60 mrad 的检查；若原配置更严格则保留原值。超限报错停止，不静默裁剪动作。实际控制器限速仍可能限制加速效果。
- 沿用配置中的观测时效限制，增加推理超时和控制迟到检测。正常结束及异常都会尝试停止机器人、相机和网络连接，并记录清理结果。
- 此入口独立于 ForceBench Web trial 调度。记录采用下述 JSONL/NPZ，不自动写入 Web 排行榜，也不启动原来的 200 Hz 独立状态采样、视频录制或力历史线程。此 π0.5 配置仅使用图像与 7 维状态；状态/力在本入口每次命令后记录。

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

每次运行新建 `artifacts/<mode>_<UTC>_<id>/`，也可传入尚不存在的 `--output` 路径：

| 文件 | 内容 |
|---|---|
| `launch.json` | 解释器、依赖版本、配置来源、模式和倍率 |
| `events.jsonl` | 原始/有效执行配置、server 元数据、每块 CI/f/M/采样索引、推理时延、命令/实际位姿/力、错误与结束状态 |
| `chunk_*.npz` | 推理输入时的状态、原始绝对预测、变换后的绝对目标与增量 |
| `summary.json` | 完成块数、执行目标数、名义动作时间、总墙钟时间和清理状态 |

`status=completed` 只表示指定循环完成，`task_success` 始终留空，需要按任务规则人工标注。报告同一初始布置下的成功率，并在双方都成功的配对试验中计算「参考试验执行步数 / FreeSpeed 试验执行步数」；墙钟加速比另列，包含推理与通信等待。固定循环数的 mock 不用于评价任务加速。

离线处理已有动作：输入 NPZ 包含 `actions (N,7)`，绝对表示还需 `state (7,)`。

```bash
../openpi/.venv/bin/python scripts/process_chunk.py input.npz output.npz \
  --representation absolute --rate 2 --horizon 8
```

主要代码：`freespeed/core.py`（算法）、`pose.py`（SO(3) 适配）、`policy.py`（进程内策略包装）、`forcebench.py`（同步执行）、`scripts/run_forcebench.py`（检查/模拟/真机入口）。
