# FreeSpeed 复现协议

本目录复现的是论文的**冻结策略、动作块重采样和一致性缩放**，不是 M-VELA 的 RTC
或定时接管。Flexiv flip 是迁移评估，不是论文 LIBERO/真机结果的等价复现。

## 固定实验身份

`configs/flip.json` 固定原策略、`H=8`、`lambda=50`、15 Hz 动作时基和十步随机解码。
当前本地权重是专用 flip 原始非 RTC 的 50k 配置：

```text
train_config: pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz
checkpoint:   /home/noematrix/data/forcebench_datasets/checkpoints/flip_fp2_v3_selected/pi0.5/pi05_flexiv_1arm_2cam_flip_fp2_v3_selected_fixed_15hz/flip_fp2_v3_selected_fixed_15hz/49999
assets:       magikonki/flip_fp2_v3_selected_fixed_15hz
```

该目录已经包含完整 Orbax 参数和任务统计，直接只读使用，不再重复复制。
它不是 RTC/RLT 或联合训练权重；不得只换 assets 或修改配置名冒充其他模型。
模型和调度配置均随试次保存，服务握手
再次检查 task、15 Hz、训练配置和十步 decoder。

## 启动

在已有 OpenPI/JAX 推理环境中启动冻结策略。默认路径可通过
`FREESPEED_OPENPI_ROOT`、`FREESPEED_FORCEBENCH_ROOT` 和 `FREESPEED_PTS_ROOT`
覆盖；PTS 在这里仅提供模型契约和 decoder 服务工具，不参与 FreeSpeed 调度。

```bash
python scripts/serve_policy.py --task flip --inspect
python scripts/serve_policy.py --task flip --port 8025
```

另一个终端使用控制环境：

```bash
# 不发运动命令，核对配置
python scripts/run_forcebench.py --task flip --mode inspect

# 算法、时序和完整试次生命周期；合成成功不代表任务成功
python scripts/run_forcebench.py --task flip --mode mock --duration 3

# 真实设备：先阅读 REAL_ROBOT.md，确认动作范围和停止条件
python scripts/run_forcebench.py --task flip --mode real --method reference --rate 1
python scripts/run_forcebench.py --task flip --mode real --method freespeed --rate 2
```

每次策略调用只处理预测前八步，完整执行 `M=round(H/rho)` 个动作后重新观测。
推理期间保持当前位姿；不补回 H，不再次除以 rho，不使用 DTW、RTC 或异步接管。
支持论文表内的倍率及每次重规划时更新 `--rate-file`。

## 测试任务与对照

1. `reference, 1x`：原十步 decoder，同步八步前缀，无重采样。
2. `freespeed, rho`：相同 checkpoint/初始场景，应用重采样及 CI 缩放。
3. `wo_cr, rho`：相同重采样，固定 `f=rho`，隔离一致性缩放的作用。
4. 加速和减速都要测试；变倍率单独记录，不能与固定倍率混合汇总。

每个任务使用相同 checkpoint、平台、控制频率和初始场景。成功由显式评估信号决定，
超时和失败均保留。除了成功率，比较任务完成秒数与名义 15 Hz 控制步数；不能用
推理耗时或 100 Hz 驱动指令数替代任务速度。离线 mock 只验证实现，不证明物理成功率。

