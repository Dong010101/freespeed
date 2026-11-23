# 加速边界实验运行记录

## 2026-11-20 晚间：继续剩余阶段

- A 原扫描 1,680 回合已完成；按预注册规则触发的原生 PTS-K/PTS cap=4 共 120 回合，于 21:22 完成并通过最终验收。原始 A 数据不改写；合并开发分析位于 `artifacts/libero_speed_limits_A_extension_20261120`。
- cap=4 未替换最终候选。原生：FreeSpeed 1.5、PTS-K 3、PTS 2.5；放宽边界：FreeSpeed 1.5、PTS-K 2.5、PTS 2.5。候选仍需独立确认。
- 完成 126 次单轴开环脉冲（正负三轴、7 个幅值、1/4/8 控制步），起始关节速度约 0.00007 rad/s。短脉冲实测增益与论文 κ=12.8 mm/动作不同；论文未说明脉冲时长。保留论文 box，不据此静默重标定，不宣称本地完整复现了论文的线性范围。
- B 使用 conda `pts_libero`、公开 LeRobot H=50 checkpoint；22 条件 ×12 任务 ×5 初态，共 1,320 正式回合。包含 d=0 与论文 d10=3/d1=2，GPU 排队不决定仿真延迟。
- 新的同步/异步时间账本按已消耗计划进度接续；记录请求、观测、到达、保持和耗尽。预检要求零延迟同步/异步逐动作相同、1/2/4 worker 轨迹和时序相同、冷启动及真实断点续跑一致。
- 时序、配对非劣效统计、选参/扩展、完整性和恢复测试共 44 项通过，包含合成完整开发/确认数据生成最终 JSON、表格和图，以及确认协议一次冻结检查。原有 A 冻结实现未修改。
- 21:27 的首次 B 启动在正式结果为 0 时主动停止，用于修正区间标签和守护重接入。完整目录保留为 `B_prelaunch_review_20261120_2127`；21:28 重新冻结并启动 B。该目录不计入科学结果。
- 21:30 报告集成测试检出 NumPy 整数的 JSON 序列化问题；主动停止并修复。冷重启、会话隔离和已完成的状态 49 检查完整保留于 `B_preflight_report_fix_20261120_2130`，正式回合仍为 0。21:32 按通过 44 项测试的版本重新冻结并启动 B。
- 已保存的状态 49 闭环检查中，Spatial 同步/异步零延迟均成功且为 73 步；Object 论文延迟同步为 174 步、异步为 126 步，均成功。抽帧核对能看到抓取和目标放置；这只说明接口接入有效，不作为正式成功率或加速结论。
- 21:38 当前 B 协议通过真实冷启动、会话隔离和 1/2/4 worker 轨迹及时序一致性检查：每档 8 回合，16 个跨档配对逐字节相同；用时分别为 101.05 / 64.04 / 57.03 秒，选择 4 worker。已进入 176 回合的全条件接入预检，之后自动进入 1,320 回合正式开发扫描；这些预检不进入正式分母。
- 后续自动顺序：B → 若触发则 B cap=4 扩展 → 同时冻结三个 C 协议 → C 原生 2,000 → C 放宽边界 2,000 → C 论文延迟 2,000。只使用开发集选参，确认前审计状态 20–29 的历史使用情况。
- C 正式检验固定 8 个主比较 Bonferroni 校正；每项同时要求成功率差单侧下界 ≥−2pp、配对实际加速及吞吐比下界 >1。成功率使用不一致对 gain/loss 的保守 Bernoulli KL-Chernoff 界（每个分量尾概率 α/2），允许任务间概率不同，但依赖初始状态样本独立的推断假设。速度/吞吐为 20,000 次按任务分层配对 bootstrap。逐任务结果仅作描述。
- 所有新增输出放在 `/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_speed_limits_20261120`，原根分区仅保留代码和软链接；8 GiB 剩余空间保护继续有效。

后台执行：cwd=`/home/noe_tmp123/shidong_workspace/policy/freespeed`；协调器解释器 `/home/noe_tmp123/miniconda3/envs/openpi/bin/python`；B 的模型/worker 为 `/home/noe_tmp123/miniconda3/envs/pts_libero/bin/python`；策略端口 `8043`。

```bash
systemctl --user status libero-speed-limits-remaining.service
cat /mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_speed_limits_20261120/campaign_status.json
cat artifacts/LIBERO_CURRENT.json
journalctl --user -u libero-speed-limits-remaining.service -n 30 --no-pager
```

主命令由用户 systemd 服务执行：

```bash
bash scripts/libero_python.sh scripts/continue_libero_campaign.py --resume --port 8043
```

停止整个剩余队列（已提交回合保留）：

```bash
systemctl --user stop libero-speed-limits-remaining.service
```

显式恢复：`systemctl --user start libero-speed-limits-remaining.service`。每阶段工程恢复最多 3 次；未知错误、一致性/完整性失败和低磁盘空间会留下 `ATTENTION.md` 并停止。不能保证断电、驱动故障或退出全部用户会话后无人值守恢复；此用户 `Linger=no`。不重复运行协调器，也不改写已冻结的运行源码。

2026-11-19：用户授权开始实验。

## A：OpenPI 共用平台

- 当前输出：`artifacts/libero_speed_limits_A_v2_20261119`；全局指针 `artifacts/LIBERO_CURRENT.json`。
- 12 任务（四套件 task_id 0/4/8）×5 初始状态×28 条件，正式 1,680 回合。
- 28 条件为原生/放宽边界两组，每组：两个基线、FreeSpeed 1.5/2/3/4、PTS-K 和 PTS 各 1.5/2/2.5/3。
- 仍使用 conda `openpi`、原 OpenPI checkpoint、20 Hz、H=10、d=0。
- 所有条件同种子配对；保存 controller 参数、最终裁剪、每步跟踪、PTS 约束和输入哈希。
- 控制器边界同比缩放通过单元测试；与恢复/配对有关的 24 项测试通过。
- 并行检查为四套件各两回合：Spatial 两个 1×、Object 两个 PTS-K 3、Goal 两个 FreeSpeed 4、Long 两个 PTS 3，覆盖原生/放宽边界与两种解码。各以 1/2/4 worker 执行，动作/状态/预测逐字节比较。
- 2026-11-19 21:42 并行检查通过：8 回合分别以 1/2/4 worker 运行，16 个跨设置配对逐字节一致；包含 worker 启动的用时为 64.02/41.01/33.01 秒，自动选择 4 worker。证据见 `parallel_equivalence.json`、`parallel_performance.json`。
- 接入预检覆盖 8 个任务/状态组合、全部 28 条件，共 224 回合，不计入正式结果。
- 协调器先在至少 12 个正式回合提交后实际停止主管，再启动相同协议恢复；校验已提交文件不变及跨重启完整组的初始输入/首次预测。
- 运行结束自动汇总到 `REPORT.md`、`analysis.json`、`scores.csv`，按预先规则冻结 `candidates.json`。候选结果仍需独立确认。

启动命令（cwd=`/home/noe_tmp123/shidong_workspace/policy/freespeed`）：

```bash
bash scripts/libero_python.sh scripts/libero_main_worker.py \
  --prepare --profile speed_limits --output artifacts/libero_speed_limits_A_v2_20261119
python scripts/start_libero_speed_limits.py \
  --output artifacts/libero_speed_limits_A_v2_20261119 --port 8042
```

准备命令只能用于不存在的新目录。恢复运行只执行第二条；若正在运行不得重复启动。
实际 Python 为 `/home/noe_tmp123/miniconda3/envs/openpi/bin/python`。当前协调器 PID 与停止命令见 `coordinator_launch.json`，主管及服务 PID 见 `status.json`/`launch.json`。
停止协调器会清理其主管及主管启动的服务/worker，保留已提交结果；历史退出 PID 不作为停止目标。

## 2026-11-20：停机恢复故障与守护服务

- 昨晚 21:58 恢复主管在普通 socket bind 预检查处遇到 `EADDRINUSE`，协调器退出，正式结果停在 14/1,680；此前给出的完成时间因此失效。原错误、退出记录和日志全部保留。
- 旧服务及 worker 的退出记录完整；今天检查时没有遗留监听者。独立 TCP 连接实验复现了“进程退出后普通 bind 仍失败”，约 62 秒后释放，证据为 `port_recovery_validation.json`。这支持 TIME_WAIT 是本次故障机制，昨晚没有保存 TCP 状态快照。
- 修改外层协调器：使用与冻结主管相同的 bind 语义等待端口释放（最长 180 秒），增加协调器锁，保留每次运行状态历史；没有修改冻结评测源码或协议。
- 13:24 从原目录继续；14 个已提交结果和轨迹校验通过。`resume_acceptance.json` 随后通过，完整跨重启组的初始输入和同解码首次预测一致。
- 新增 `scripts/watch_libero_speed_limits.py`，由用户 systemd 服务 `libero-speed-limits-a.service` 管理。服务可接管当前运行，不需重启评测。
- 对端口暂时占用、连接断开、策略服务意外退出和指定工程超时，最多自动恢复 3 次；每次先保存现场并校验协议、源码、所有已提交轨迹和结果。显式停止不会被自动恢复；策略失败和超时结果继续保留。
- 正式运行 15 分钟没有新增提交时，终止并恢复属于本次实验的进程；等待 GPU 阶段不按无结果超时处理。无法识别的错误、一致性失败、低磁盘空间和数据完整性问题写入 `watchdog/ATTENTION.md`，停止自动重试。
- 守护进程自身崩溃由 systemd 在 15 秒后重启，10 分钟内最多启动 3 次。真实注入守护进程退出后已恢复，主管和策略服务 PID 未变，结果继续增加；证据为 `watchdog/service_restart_acceptance.json`。
- 17 项恢复测试通过，包含隔离目录中的故障注入、重试上限、失败回合保留、改写/损坏检测、预检进度独立计数、完整网格与最终统计验收。真实端口释放和真实跨重启验证单独记录。
- 只有完整的 1,680 个预注册回合、配对输入/首次预测、轨迹哈希、跨重启验收、最终区间报告及候选文件均通过，守护层才写 `watchdog/final_acceptance.json` 并标记完成。

运行监控：

```bash
systemctl --user status libero-speed-limits-a.service
cat artifacts/libero_speed_limits_A_v2_20261119/watchdog/status.json
journalctl --user -u libero-speed-limits-a.service -n 30 --no-pager
```

停止本次守护服务和其管理的评测：

```bash
systemctl --user stop libero-speed-limits-a.service
```

服务文件为 `/home/noe_tmp123/.config/systemd/user/libero-speed-limits-a.service`。该用户当前 `Linger=no`；服务运行依赖用户管理器存续，不宣称断电或退出所有登录会话后仍会自动完成实验。

## 高倍率预检发现的渲染波动

首次工程尝试保留在 `artifacts/libero_speed_limits_A_20261119`，正式结果为 0。
32 个控制回合分别以 1/2/4 worker 运行时，只有 Goal/task_00/state_49 的原生 FreeSpeed 4 在 2 worker 测试中发生轨迹分歧。
前 32 步的机械臂状态、关节状态、控制目标及控制输出一致；第 16 次重规划先出现预测差异，下一控制步之后物理轨迹才不同。

固定重放前 32 步动作确认：物理模拟状态完全相同，腕部输入偶发 4 个 uint8 通道偏差 1。
禁用 GL_DITHER 后进行 32 次同轨迹回放，输入逐字节一致。未修改像素、未引入图像容差，原多重采样设置保留。
该诊断不替代完整闭环验证；v2 重跑并行和接入预检后才进入正式统计。证据在旧目录 `render_diagnosis/`、`parallel_mismatch_diagnosis.json` 和新目录 `rendering_diagnosis.json`。
新并行检查另存每次推理输入 NPZ，全部正式回合记录输入哈希，以便直接定位新的分歧。

## B：PTS 论文设置的准备状态

- 新环境 `pts_libero` 从 `openpi` 克隆，依赖改动只发生在该环境；原环境未升级。
- LeRobot 0.4.4；按其 π₀.₅ 专用依赖安装 Hugging Face `fix/lerobot_openpi`，固定 commit `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`（transformers 4.53.3）。包清单见模型检查目录 `pip_freeze.txt`。
- 权重：`/mnt/ntfs_p4/noe_tmp123/shidong_workspace/weights/lerobot/pi05_libero_finetuned_v044`。
- Hugging Face revision：`7152f13e34c6c115d808aea0e5d08aca74eac14b`；9 个文件，模型文件 7,473,096,344 字节；全部检查大小/SHA256，LFS 文件与官方 SHA256 比对。相邻 `.download.json` 是校验清单。
- 分词器复用 Google 公开 `gs://big_vision/paligemma_tokenizer.model`，保存独立 Hugging Face 格式；40 个任务提示和状态字符串逐 token 等同原 SentencePiece，来源 SHA256 记录在 `paligemma_public_tokenizer/provenance.json`。
- 最终依赖 transformers 4.53.3 / tokenizers 0.21.4 下重新核验上述 40 个提示，仍逐 token 一致。
- 使用 LeRobot 自带环境处理器执行图像翻转与状态转换，保留 256 原图至原模型处理器缩放；使用 checkpoint 自带归一化/反归一化统计。
- `pts/lerobot_libero.py` 严格加载全部参数；避免上游加载函数捕获错误后返回未正确加载的模型。零噪声为完整 1×50×32 latent。
- 关闭编译自动调优、固定 PyTorch 确定性选项。两个独立进程、两种解码、重复和交错调用已通过精确检查，输出 50×7。证据：`artifacts/pts_libero_model_check_20261119`。
- 尚待实现并验证：B 的控制步延迟账本、异步接续、执行器脉冲辨识和闭环接入。模型检查不代表 B 的成功率或延迟实验完成。

## C：独立确认

初始状态 20–29 已与当前三个历史主要运行目录核对，无正式/预检记录重叠；清单见 A 输出 `historical_state_audit.json`。
候选冻结及 B 接入完成后，按方案另建确认协议。当前协调器自动运行范围为 A 的预检、恢复验证和 1,680 回合扫描，不会把准备中的 B/C 当作已排队实验。
