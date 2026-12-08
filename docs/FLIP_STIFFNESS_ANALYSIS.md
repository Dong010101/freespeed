# Flip 真机录制与接触刚度分析

分析日期：2026-12-01。数值来自本地离线录制，不包含新的机器人运动或在线控制。

## 结论摘要

1. 标准 flip 部署的笛卡尔位置标称刚度为
   `K = [10000, 10000, 10000, 1500, 1500, 1500]`，前三维单位 N/m、后三维
   Nm/rad，阻尼比为 0.7。ready 阶段的 `0.3/1.0 K_q_nom` 不是执行 flip 时的
   笛卡尔刚度。
2. 标准 π0.5 成功试次中，8 个满足准静态辨识条件的 trial 给出指令侧接触综合刚度
   **6.81 kN/m**，trial 四分位数为 **6.59–7.26 kN/m**。它不是机械臂本体刚度，也不是
   盒子材料刚度。
3. 在一维、线性、无预紧、串联弹簧近似下扣除 10 kN/m 的机械臂柔度，盒子、软垫和支撑
   合在一起的剩余等效刚度约 **21.44 kN/m**（19.38–27.71 kN/m）。只能将其作为
   环境组合项；不能从现有数据唯一拆出盒体或软垫。
4. 现有录制没有软垫有/无的 A/B 对照，也没有独立测量盒体形变，因此没有“软垫带来的
   实测刚度差”。在简化模型下，软垫最多只能占尚未分配的剩余柔度，条件性上限见下文。
5. 当前本地主从采集数据不含主手位姿，`ee_command`/`ee_state` 是零占位符，原始采集目录
   不在本机；因此无法由数据计算主从跟随刚度。现有 teleop 配置还关闭了显式从手刚度设置，
   不能把其中的示例数组当成实际生效值。

## 录制盘点

主目录：
`/home/noematrix/data/forcebench_datasets/eval_results/flipping`

| 项目 | 本地情况 |
| --- | --- |
| 时间范围 | 2026-08-14 至 2026-09-18（manifest UTC 时间） |
| 策略组 / trial 文件夹 | 32 / 783 |
| 完整 lowdim / 成功 / 失败 | 782 / 456 / 326 |
| 缺失记录 | `togethertrained_pi05_fp2_native_flip/trial_0000`，启动即 error，无 H5、视频和结果 |
| 每 trial 常规内容 | `lowdim.h5`、`control.h5`、global/wrist/front 三路视频、manifest、session |
| 数据体量 | 视频约 10.26 GiB，H5 约 2.01 GiB |
| 视频 | 目标 30 Hz；manifest 记录 captured 与补齐后 frames，二者不同不直接判为丢帧 |

普通 standardized 组状态流实际约 200 Hz、控制目标流约 100 Hz；native FP2 组实际约
100 Hz 与 50 Hz。后者和 native 参数 `telemetry_hz=100`、scheduler `planner_freq=50`
一致，不能用 session 中统一保留的 `state_sample_frequency_hz=200` 代替实际时间戳检查。
部分 RDP/implicitRDP 控制记录是 10–15 Hz，分析时同样以实际时间戳为准。

本地 `/home/noematrix/data/h5data/flip_testset_lowdim/` 有 25 个 H5，包含 TCP 位姿、速度、
关节与六维力。但 `ee_command_062046` 和 `ee_state_062046` 都是 `(N,1)` 的零数组，不是主手
或从手位姿轨迹。它可用来检查从手力/运动，不能提供主从误差。

对 782 个完整 trial 的自动检查结果：必需 lowdim 通道均为有限值，lowdim/control 时间戳均严格
递增，三路视频文件存在且视频 manifest 没有错误。375 个 trial 的 `tcp_target` 含 NaN 占位行，
分析按整行过滤这些控制样本，未将它们误当成零指令。此检查不等于逐帧人工验收所有视频内容。

## 部署刚度：标称命令与实测表观值分开

标准组使用 `NRT_SUPER_PRIMITIVE`，执行审计包含：

```text
SetCartesianImpedance([10000,10000,10000,1500,1500,1500],
                      [0.7,0.7,0.7,0.7,0.7,0.7])
SetMaxContactWrench([50,50,50,10,10,10])
```

普通 flip 是笛卡尔位置/阻抗执行，不能因为有六维力记录就把它写成全程力控。native 录制中的
力控掩码会按模型输出切换，应逐轴看 `force_control_mask`。

`flipping.yaml` 的 ready 动作先用 `0.3 K_q_nom` 柔顺到位，再以 `1.0 K_q_nom` 重发同一关节
目标；随后才配置上述笛卡尔参数。由于 SDK 调用日志不是物理增益读回，本文将其称为
**标称/已下发刚度**，不把它等同于实际结构刚度。

ACP 是单独的主动变刚度组，不与标准组混算：记录到的 TCP 交互坐标系局部 X 指令范围约
**0.20–10 kN/m**，其余五维保持标准值；全 25 个 trial 约 **26.6%** 控制样本低于
500 N/m。低指令段局部 `-Fx/ex` 的逐 trial 中位数除 `trial_0000` 外约 **190–230 N/m**，
与低指令基本相符；`trial_0000` 约 464 N/m，仍应保留为异常，而不是删除后掩盖。
后文的 6.81 kN/m 只针对筛选后的平移接触方向；1500 Nm/rad 的旋转标称值没有从这批数据
独立辨识。

## 接触综合刚度的计算方法

对控制流覆盖区间做时间对齐，TCP 坐标系外力旋转到底座坐标系：

```text
F_B(t) = R_TCP(t) F_TCP(t)
e(t) = p_command(t) - p_TCP(t)
k_app(t) = -F_B(t)^T e(t) / ||e(t)||²
```

力信号用 5 Hz、二阶零相位 Butterworth 滤波。只选 `|F|>8 N`、`|v|<0.03 m/s`、
`|omega|<0.3 rad/s`、误差 0.5–15 mm、力—误差方向余弦大于 0.75 的片段，且每 trial 至少
15 个样本。结果是 trial 内中位数，再对 trial 做四分位统计。没有进行动态时延补偿，因此这些
数值仅作**准静态诊断**，不用于快速翻转、冲击或起步的大误差段。

| 数据组 | 成功 trial | 可辨识 trial | `k_app` 中位数 [Q1,Q3]，kN/m | 扣除机械臂后的环境组合项，kN/m |
| --- | ---: | ---: | --- | --- |
| 标准 π0.5 `pi05_flipping` | 10 | 8 | **6.81 [6.59,7.26]** | **21.44 [19.38,27.71]** |
| native FP2 交叉检查组 | 24 | 10 | **5.65 [4.86,6.07]** | **13.00 [9.49,15.47]** |

标准 π0.5 可辨识 trial 的自由空间低速段位置误差，trial 中位数约 2.0 mm、95 分位约
6 mm。快速起步/退出的几十至上百毫米误差是动态调度与跟踪现象，不能拿它直接除接触力。
native FP2 较低的接触综合刚度更可能反映接触方向、阶段和策略轨迹不同；两组不是同轨迹、
同受力的刚度对照试验。

## 盒子与软垫：可以约束什么

设接触方向上一维线性串联近似成立：

```text
1/k_app = 1/k_arm + 1/k_box + 1/k_pad + 1/k_support
```

`k_support` 包括大盒/支撑和桌面的等效项。以标准 π0.5 的 6.81 kN/m 与标称机械臂
10 kN/m 为例：

- 总柔度为 **0.1467 mm/N**，机械臂标称柔度为 **0.1000 mm/N**。
- 尚未分配给机械臂的剩余柔度为 **0.0467 mm/N**，对应环境组合刚度 **21.4 kN/m**。
- 20 N 时，理想机械臂误差 2.00 mm；该综合模型总误差约 2.93 mm，环境组合变形/误差项
  约 0.93 mm。

若机械臂实际标称增益准确且近似成立，盒体不会比 21.4 kN/m 这个组合项更“刚性”；只有软垫和
支撑近似刚体时才接近此值。但这仍不是盒体材料参数，旋转接触、滑移、盒体翻转和支撑几何都
未由该一维模型描述。

对软垫，现有数据没有 `k_pad`。只能给出两种理想化边界：

- 若软垫近似刚体，剩余柔度来自盒体/支撑，去掉软垫不会使 `k_app` 改变。
- 若把全部剩余柔度都归给软垫，则它占总柔度约 **31.9%**；理想化去掉后 `k_app` 从 6.81
  升到 10 kN/m，增幅约 **46.7%**。

这两个端点是模型约束，不是软垫效果的实测置信区间。真实软垫还可能有非线性、滞回、面积变化
和转动柔度，不能用一次 flip 轨迹反演出唯一数值。

## 主从采集刚度：目前不可闭环核验

代码使用 Flexiv `TransparentCartesianTeleopLAN`。现有
`flexiv-policy-runner/configs/teleop/single_arm_teleop.yaml` 中：

- `enable_follower_stiffness_scale: false`
- `enable_follower_cart_stiff: false`
- `enable_wrench_feedback_scale: false`

因此 `follower_cart_stiff` 数组虽然存在，却没有通过 `SetRemoteCartStiff` 生效。且该文件的
从手序列号是 062703，本地 flip 元数据的机械臂是 062046，不能未经采集运行日志确认就套用。
禁用字段中的示例值是 `[10000,10000,10000,300,300,300]`，尤其不能据此声称采集时旋转
刚度实际为 300 Nm/rad。
`teleop_flip_paper.py` 默认原始目录 `/home/shidong/data/teleop_flip_raw` 以及其他原始采集
目录在本机均不存在。故主从刚度需要原始主手/从手目标、实测位姿和当时配置，不能用部署的
10 kN/m 代替。

## 力安全核查

ACP 的 25 个 trial 中有 **19 个**出现至少一个 TCP 力分量绝对值超过 50 N，共 648 个原始
样本，最大 Z 分量绝对值约 **163 N**。因此 `SetMaxContactWrench` 不能被解释成录数据的硬
饱和限幅。需要结合 RDK 的 Stop/减速语义、力控帧、传感器瞬态和停止延迟核查；这不是仅凭
离线数据即可定责为“安全功能失效”的证据，但属于明显的复核项。

## 建议的最小补测

1. 同一关节姿态与 10 kN/m 控制器下，先对固定刚体做 5/10/15 N 准静态压入，得到机械臂控制
   链的实际基线；再换同一盒体、同一位姿。
2. 每个力级保持约 5 s，软垫有/无各重复至少 5 次；除 TCP 外，用位移计/视觉标记独立测量
   盒体和支撑位移，才能用串联柔度分解软垫项。
3. 原始主从录制同时保存主手目标、从手目标、双方实测 TCP/力、统一时间戳及实际 TDK 刚度；
   部署与采集都记录增益读回或至少实际 SDK 返回和版本。

## 可复现产物

- 脚本：`scripts/analyze_flip_stiffness.py`
- 汇总：`artifacts/flip_stiffness/summary.json`
- 逐 trial CSV：`artifacts/flip_stiffness/*_trials.csv`
- 诊断图：`artifacts/flip_stiffness/diagnostics.png`

```bash
cd /home/noematrix/shidong_workspace/freespeed
python scripts/analyze_flip_stiffness.py
```
