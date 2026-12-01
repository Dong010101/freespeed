# FreeSpeed / PTS / M-VELA flip25 对照设计

## 固定条件

- 25 个初始布置依次使用 ForceBenchWeb `setup_0.png` 至 `setup_24.png`；图片仅用于人工复位。
- 专用非 RTC `flip_fp2_v3_selected_fixed_15hz/49999`，同一 prompt、15 Hz 动作时基、控制器和安全限制。
- 每种方法先完成全部 setup，再换方法；建议按 setup 轮换方法顺序，降低场景复位漂移。
- Ready、模型预热和复位不计时；首个任务观测开始计时，包含第一次真实推理。
- 60 秒超时。成功/失败由同一评估者显式停止；aborted/error 单独列出，不能当作成功。
- 首轮每组 `25 setup x 1 repeat`。正式统计建议三次独立重复，不把 setup 当作独立同分布样本来夸大显著性。

## 对照矩阵

| 组 | decoder | 执行方式 | 倍率 |
| --- | --- | --- | --- |
| S10 | 十步随机 | FreeSpeed `reference` | 1 |
| F10 | 十步随机 | FreeSpeed 完整算法 | 1.5 / 2 / 3 |
| A10 | 十步随机 | FreeSpeed `wo_cr` | 2，消融 CI |
| K10 | 十步随机 | PTS-K 异步路径保真 | 1 / 1.5 / 2 |
| P1 | 单步零噪声 | PTS 异步路径保真 | 1 / 1.5 / 2 |

S10/F10/A10/K10 隔离执行器差异；P1 内部比较单步 PTS 的加速效果。P1 与 F10
同时改变 decoder 和执行器，不是严格消融。M-VELA 结果只能作为额外系统对照，
其 RTC/DTW/控制器组合不能写成 FreeSpeed 或 PTS 的算法消融。

## 指标

1. 全部有效试次的成功率；失败、超时、aborted、error 分开报告。
2. 成功试次平均完成时间；同时报告双方均成功 setup 的配对时间差和 `T_S10/T_method`。
3. 所有已尝试试次的成功数/小时及名义 15 Hz 控制步吞吐量；Ready/reset 另列。
4. 按 M-VELA 口径复算 2 mm/1° 点到达率、位置/姿态误差、jerk RMS 和 SPARC。
5. 按 setup 给出原始结果及缺失原因，不只汇报成功子集。

现有 `trial.py export` + `metrics.py` 直接支持前三项中的试次导出和汇总；几何指标
需用各 Runner 已执行动作与实测 TCP 时间戳离线复算，不能用发送进度代替到达。

## 配置路径

- 参考图：`/home/noematrix/forcebench_workspace/ForceBenchWeb/datasets/tasks/flipping/reference_images`
- ForceBench run：`/home/noematrix/forcebench_workspace/ForceBenchWeb/configs/runs/flipping_pi05.yaml`
- FreeSpeed：`/home/noematrix/shidong_workspace/freespeed/configs/flip.json`
- PTS：`/home/noematrix/shidong_workspace/pts/configs/flip_15hz.yaml`
- M-VELA 同步参考：`/home/noematrix/shirun_workspace/M-VELA/configs/flip_pi_sync.yaml`
- PTS 标定后配置（生成前不存在）：`/home/noematrix/shidong_workspace/pts/configs/flip_calibrated.yaml`

PTS cap 大于 1 必须从实测脉冲 CSV 生成 actuator box。不得把 mock box 当成真机标定。

