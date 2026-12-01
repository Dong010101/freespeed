# 本地验证记录

## 2026-11-20：flip 原始权重与复现入口

- 最初误选的旧 `flip_fp2_v3_selected/pi05/99999` 已不再被任何入口引用。
  后续发现并使用专用 `fixed_15hz/49999`：
  `/home/noematrix/data/forcebench_datasets/checkpoints/flip_fp2_v3_selected/pi0.5/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz/flip_fp2_v3_selected_fixed_15hz/49999`。
- 新增训练配置/decoder 握手校验、冻结模型服务入口和任务配置测试。
- 当前 M-VELA 客户端环境运行 46 项自动化测试；flip 2 秒完整 mock 试次正常超时并清理。
- 当前可访问环境没有 OpenPI/JAX 推理运行时，未加载权重到 GPU、未做真实模型推理或真机验证。

日期：2026-11-16。目录：`/home/shidong/code/FreeSpeed`。

使用已有 `/home/shidong/code/openpi/.venv/bin/python`，Python 3.11.15，NumPy 1.26.4，SciPy 1.15.3，websockets 15.0.1。没有创建环境或安装/升级依赖。

| 检查 | 结果 |
|---|---|
| `python -m pytest` | 35 passed，2.06 s |
| 核心数值与 SO(3) 适配 | 表中八个倍率、原前缀 CI、非整数重采样、零增量、夹爪、1× 恒等、旋转非交换性与 π 分支通过 |
| 同步执行与故障清理 | 变长块完成后重规划、最终插值端点、相机失败、推理超时、动作超限、停止异常通过 |
| OpenPI WebSocket 协议 | 仅在 127.0.0.1 临时端口使用模拟策略服务器；双相机/状态发送和动作接收通过 |
| `--mode mock --rate 2 --cycles 2` | 两块共 8 个目标，正常清理；算法与运行入口初次集成验证 |
| `--mode mock --rate 0.5 --cycles 2` | 两块共 32 个目标，名义动作时间 2.1333 s，正常清理；最终配置验证 |
| 离线 NPZ CLI | absolute / increments 两种输入均输出 4×7 动作，绝对位置结果符合已知合成轨迹 |
| Python 3.10 兼容性 | 所有包与入口脚本通过 3.10 语法解析；未做 Python 3.10 运行时测试 |

本次未运行真实 π0.5 checkpoint 推理、未连接机器人/相机、未测量实际任务成功率或加速比。本机所用环境没有 easyrobot / flexivrdk / pyrealsense2；真实设备部分需在已有控制环境中运行。

模拟日志位于 `artifacts/`；该目录被 `.gitignore` 忽略。自动化测试日志使用 pytest 临时目录。所有 `task_success` 均未填入推断值。


## 2026-11-20：flip / polish 统一真机入口

本次只执行 CPU/模拟验证，没有打开真实机器人/相机，没有加载 checkpoint 参数到 GPU，也未进行硬件标定。

- 两个任务的真实 OpenPI 训练配置、TCP 输入/输出变换和 checkpoint 自带 norm_stats 经 `pts.server --inspect` 检查通过；只在进程内补充元数据，共享训练源码与 checkpoint 未改动。
- FreeSpeed / flip：2 秒模拟超时试次，结果 timeout / false，349 条状态、200 条控制/策略记录，global/wrist 视频均正常生成。
- PTS / polish：2 秒模拟超时试次，结果 timeout / false，347 条状态、254 条控制/策略记录，双相机视频正常生成。
- FreeSpeed / polish：通过真实 CLI 发成功停止信号，2.568 秒后停止，452 条状态、255 条控制/策略记录；双相机各 78 帧采集记录。
- PTS / flip：通过真实 CLI 发成功停止信号，2.996 秒后停止，521 条状态、381 条控制/策略记录；global/wrist 各 87 帧采集记录。首次使用硬件同步容差的 mock 因初始化抖动被拒绝；随后只调整默认模拟模式容差，硬件限制未放宽。
- 上述 HDF5 的 complete 标志、时间戳顺序、位姿/力/原始预测字段及视频 manifest 已核验。成功信号仅为模拟接口测试，不代表实际任务成功。
- 成功试次经统一 exporter 导出 CSV，再经 metrics 汇总；按 task/mode/method 分组。超时、待评分、重复试次、旧控制 token、清理失败和取消在自动化测试中覆盖。
- 自动化测试：FreeSpeed 42 项通过。

## 2026-11-20：ForceBenchWeb 上游更新兼容

ForceBenchWeb 更新至 upstream `a8fe9b2` 后，polish 默认 run 配置改用
`polish_curve_v4_pi05.yaml`，任务名校验同步为 `polish_curve_v4`。
旧工作区中的图像裁剪和姿态分支扩展已与上游合并保留。

- FreeSpeed 自动化测试：42 项通过。
- flip 模拟超时试次：timeout / false；347 条独立状态、193 条控制/策略记录，global/wrist 各 58 帧。
- polish 模拟显式成功停止：2.791 秒；493 条状态、277 条控制/策略记录，双相机各 85 帧。
- HDF5 完成标记、时间戳、视频文件及评分导出/汇总通过检查。
- 本次没有连接机器人或加载真实模型；模拟成功信号只用于验证接口。
