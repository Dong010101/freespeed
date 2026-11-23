# LIBERO 小规模选题筛选

2026-11-21。用户授权的小规模研究方向筛选；保持已有翻转实验。

## 固定配置

- 主统计180回合：6任务 × 开发初态0–4 × 6条件。
- 六条件：`n10_d3_r1`、`n10_d3_r2.5`、`n2_d3_r1`、`n2_d3_r2.5`、`n2_d1_r1`、`n2_d1_r2.5`。
- N为生成积分步数；d为20Hz控制周期数，d3=150ms、d1=50ms；r为PTS速率上限，不是保证实际任务倍率。
- 同一公开 LeRobot π0.5 H=50 权重。N2和N10均使用按回合／请求序号配对的高斯噪声，不能混入零噪声差异。
- PTS作为所有条件共用的异步执行层；按命令路径进度8请求新计划。原生OSC ±1输入及原始输出、增益、力矩限制。
- Spatial0（碗到盘）、Object0（汤罐到篮）、Goal0（开抽屉）、Goal4（碗到柜顶）、Long0（两物体到篮）、Long4（两杯到盘）。
- 原生超时Spatial220/Object280/Goal300/Long520控制步；同任务所有条件相同。
- 另有4次串／并行轨迹检查和36次全条件预检，不计入180回合。预检初态49；并行检查48；确认初态30–39保持不用。

## 能筛选什么

同d/r下N10→N2：减少计算是否破坏闭环质量；同N/r下d3→d1：更早收到新计划是否改善结果；同N/d下r1→r2.5：运动提速是否值得，以及失败在哪里发生。

模拟物理时间只按注入延迟推进，服务器等待不额外推进仿真。主机同步实测推理P50/P95另报。50ms属于控制场景，实际模型延迟若超过50ms，不得声称硬件可实时部署。改变d同时改变有效更新节奏，不能仅凭本实验把收益细分为纯观测年龄效应与更新频率效应。

报告成功率、双方成功的总耗时之比、包含全部失败的吞吐、实际路径与跟踪误差、观测年龄、动作边界／夹爪窗口占比、子目标达成及丢失。接触只采样每个控制周期末状态，不能当作完整力觉或精密接触证据。

本轮优先筛方向A（按瓶颈选择计算、更新或运动干预），同时采集方向B（长任务局部收益和后续代价）的机制材料。没有实现动态风险分配器，也没有训练方向C的蒸馏模型。固定条件的成功不自动证明动态方法有新颖性或额外收益。

预先设定投入门槛：含失败吞吐提高至少10%，无净成功损失，并在至少两个任务出现一致收益。该门槛仅用于筛选，不是显著性检验或成功率非劣证明。必须结合逐任务配对胜负和失败轨迹，防止总体平均掩盖任务相反反应。

## 运行与恢复

工作目录：`/home/noe_tmp123/shidong_workspace/policy/freespeed`

Python：`/home/noe_tmp123/miniconda3/envs/pts_libero/bin/python`，复用现有环境。

运行目录：`/mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_topic_screen_20261121`

服务：`libero-topic-screen.service`；策略端口8045。队列等待显存空闲≥14000MiB且GPU利用率≤20%，连续三个10秒采样后启动。只清理自己创建的子进程。每个任务块最多重试两次，整个监督程序最多三次；策略失败／超时不重试。

```bash
systemctl --user status libero-topic-screen.service --no-pager
cat /mnt/ntfs_p4/noe_tmp123/shidong_workspace/experiments/libero_topic_screen_20261121/status.json
journalctl --user -u libero-topic-screen.service -n 30 --no-pager
```

停止并保留结果：

```bash
systemctl --user stop libero-topic-screen.service
```

具体启动命令、PID、运行日志及配置哈希写入运行目录的 `queue_launch.json`、`launch.json`、`logs/`、`protocol.json`。源代码已冻结时不得直接改写后继续；需建立新版本并记录变更。

每回合最后写 `result.json` 作为提交标志。恢复时检查协议、轨迹和初始预测；不完整目录更名保留。正式结束生成 `REPORT.md`、`analysis.json`、`episode_diagnostics.json` 和 `screening_frontier.png`。部分报告每四个任务块更新。

筛选结束后先审查机制，再决定是否扩展；不自动进行40任务扫描或训练。
