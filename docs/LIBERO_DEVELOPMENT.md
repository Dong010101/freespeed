# 原生 LIBERO 开发预实验

> 当前使用 [版本 3：跨重启一致性修复](LIBERO_RESTART.md)，输出目录为 `artifacts/libero_dev_native_v3_20261119`。下面保留初版开发方案说明；新版额外固定 GPU 编译参数、检查服务重启、保留初始图像重采集证据，并扩展到 64 回合接入预检。旧版 530 回合单独保留。

2026-11-19：用户决定缩小实验，同时保留 FreeSpeed 与 PTS 对比。复用 conda `openpi` 和已校验的公开 OpenPI `pi05_libero` 权重。LIBERO 使用 MuJoCo/Panda、离屏渲染。

## 固定矩阵

Spatial、Object、Goal、Long 四套件，共 40 任务；每任务使用初始状态 0–4，每条件 5 回合。共 **1,600 回合**。

| 条件 | 倍率/上限 | 解码 | 数量 |
| --- | --- | --- | ---: |
| reference | 1× | 随机 10 步 | 1 |
| FreeSpeed | 1.5、2× | 随机 10 步 | 2 |
| PTS-K native d=0 | 1.5、2 | 随机 10 步 | 2 |
| 单步 reference | 1× | 零噪声单步 | 1 |
| PTS native d=0 | 1.5、2 | 零噪声单步 | 2 |

保留原生 OSC ±1 控制器、20 Hz、10 步预测和 8 步重规划进度；推理期间仿真暂停。PTS 上限不是 FreeSpeed 的固定倍率，应比较实际控制步数、成功率和所有尝试的吞吐量。单步 PTS 同时与原始基线和单步基线比较。

这是开发基准，供复现排错、方法筛选和后续想法对比。不是两篇论文全量复现，也不能以每任务 5 次证明成功率等效。完整适配边界见 [LIBERO_MAIN.md](LIBERO_MAIN.md)。方法冻结后使用未参与开发的初始状态评估；状态 0–4 已用于开发，49 已用于预检，5–48 尚预留。正式 50 回合方案需要另外确定独立初始状态/种子，不能把反复查看的开发数据当成独立验证。

旧的 `artifacts/libero_main_native_20261118` 保留为历史数据。本次修复了场景重置，使用新协议和目录，旧结果不拼入新统计。预实验完成后不会自动继续 36,000 回合。

## 场景一致性修复

固定的 LIBERO f78abd6 在硬重置时，会向 `object_property_initializers` 重复追加柜门/开关采样器。额外随机数消耗使固定柜体、支架的位置随重置次数改变；这些位置位于 MuJoCo model，未包含在 benchmark 的动态状态向量中。

本地 `freespeed/libero_reset.py` 在每次硬重置前清空待重建的属性采样器列表，保留 LIBERO 原生构建和采样流程。外部 LIBERO 仓库没有修改。重置最多重试 100 次，放置失败作为基础设施错误停止。

每次推理前严格检查：动态状态、model 几何/相机位置、两路 224 像素输入图像哈希相同。同解码条件的首次预测必须逐字节一致。检查失败时不写完成标记；异常证据保留，不当作策略失败。初始 NPZ 保存 model 几何数组供复核。

## 并行与验证

多个仿真进程共用一个 8042 策略服务。每个 worker 有独立的随机数流、解码模式和请求序号；PTS 历史状态在各仿真进程中隔离。当前模型推理请求按序处理，仿真、渲染和推理可重叠；未引入批量模型推理。

启动时依次执行：

1. 三个会话交错请求，检查两种解码的预测与独立请求逐字节一致。
2. 同一组 8 个控制回合分别以 1、2、4 个环境运行，共 24 个计时回合。核对初始观测、预测、轨迹、动作、重规划位置及成功结果逐字节相同。
3. 按实际总耗时选并行度；差距小于 5% 时选较少环境。计时含 worker 启动开销，属于短测，不保证整套固定加速比。
4. 四套件各任务 0/状态 49，以及曾失败的 Long 任务 3/状态 0，全部 8 条件，共 40 个接入预检回合。通过后自动运行 1,600 回合。

计时与接入预检均不计入主结果。预检通过指接口和一致性检查通过，不要求全部任务成功。并行负载下的墙钟推理耗时不用于宣称方法实时延迟优势。

## 启停与结果

在 `policy/freespeed` 中运行：

```bash
bash scripts/libero_python.sh scripts/libero_main_worker.py \
  --prepare --profile development --output artifacts/libero_dev_native_20261119
bash scripts/libero_python.sh scripts/run_libero_main.py \
  --output artifacts/libero_dev_native_20261119 --port 8042
```

主管进程等待空闲显存至少 14 GiB、GPU 利用率不高于 20%，连续三次后启动自己的服务。保留用户原有 8041 服务。前台 Ctrl+C 或 `launch.json` 里的 `kill -TERM PID` 会清理本主管启动的子进程，保留已完成回合。不要对历史退出 PID 执行停止命令。相同启动命令可断点续跑；源码/协议改变时必须新建目录。

- `protocol.json`、`protocol.sha256`、`source_snapshot/`：固定来源、任务与参数。
- `status.json`、`main_progress/`、`logs/`：当前阶段、并行进程及进度。
- `session_isolation.json`、`parallel_equivalence.json`、`parallel_performance.json`：隔离、轨迹一致性和实测速率。
- `preflight.json`、`pilot/`、`parallel_1/`、`parallel_2/`、`parallel_4/`：排除于主统计的验证。
- `episodes/`：完整轨迹、预测、初始图像/几何及结果；状态 0 和失败回合保存视频。
- `REPORT.md`、`analysis.json`、`scores.csv`：每四个任务批次更新，最后计算 20,000 次配对 bootstrap 区间。

统计只纳入全部 8 条件齐全、初始签名一致的配对组，部分组单列。失败/超时计入吞吐量；加速比用双方成功的配对控制步数总和。区间用于探索，不作总体成功率等效证明，不按开发结果事后挑选最优条件作为独立结论。
