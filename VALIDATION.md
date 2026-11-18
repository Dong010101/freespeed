# 本地验证记录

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
