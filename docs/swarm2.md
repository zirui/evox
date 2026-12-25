# Evox Swarm 2 实现计划

参考 [Agent V · Subagents and Hillclimbing](https://inferact.ai/news/agent-v-connecting-people-and-agents-for-autonomous-inference)。借鉴共享论坛、稀缺评测资源竞价和沿父链奖励，不复制平台或集群调度器。

## 第二阶段：异步协作（当前版本）

1. **异步评测**：单个 judge 槽只从已结束写入的投标者中选择，不等待全员。评测和消息板分别加锁；judge 运行时允许其他人更新投标，禁止被评者撤标或换标。
2. **持续会话**：每个 writer 在一次委派中复用一个原生 Pi 内存会话。中标后接收结果继续，弃权退出。预算耗尽、无人继续或 `resource_wait` 时结束；不引入守护进程或跨进程会话恢复。
3. **历史继承**：`board --run DIR --sync N` 从任一已送审 trial 重新开始，包含未胜出的候选；先核对 patch 摘要。0 为基线，省略 N 为当前最佳。这个操作撤销当前投标并丢弃草稿。
4. **用量统计**：`usage.jsonl` 按角色和模型记录每次响应的 Pi 用量，`summary.md` 汇总调用量、含缓存的 tokens 和已知估算成本。未报价不等于免费。
5. **动态价格**：单人出价付 1；有竞争时支付第二高出价加 1，最高不超过自己的出价。同价先到，等待不扣费。沿用初始 3 分、每次计费补 1 分和实际父链奖励。

验收：38 项 Python 测试通过。用模拟 Pi 人为阻塞慢 writer，验证快 writer 不等它便送审并在原会话继续，结束后两个会话均释放。本机真实 Pi + CPU toy 运行一轮：两名 writer、三次计费、候选分数 3 → 2 → 5，父节点 0、0、1，三次均为单人就绪，出价 2、1、3，均支付 1。共 38 次模型响应，217,797 tokens（含缓存），网关未提供费率，无法推算金额。证据：`/Users/zirui/code/.evox-swarm2-evox/evox-async.dFpYtej2/`。此轮仅验证机制，不代表性能提升；下面的 GPU 数据来自第一阶段。

## 第一阶段：同步原型（历史设计）

1. `run --swarm N`：一个 primary，一次 baseline，一个总预算；N 个有固定编号的 writer 各自使用独立 detached worktree。保留默认串行和跨 run 的 `--peer`。
2. 复用 run 锁与原子 state。`board --run DIR` 读共享讨论和竞价；`--post` 发言，`--reply` 引用帖子，worker 可附 `--bid` 提交假设。讨论仅供参考，成绩以 history 指向的 judge 产物为准。
3. 每轮并行自主探索，全部返回后 primary 执行 `eval --next`。单个评测槽按最高价、同价先到分配。每人初始 3 分，每次消耗预算后每人补 1，赢家支付出价。严格刷新纪录时，提交及其每个非基线祖先各获 1 分。按评测而非按时间计费，不绑定硬件。resource_wait 保留投标和候选，不计费。
4. 已评候选回到全局最佳；落选者保留草稿和原父节点，可主动 `--sync` 撤标并继承新纪录。沿用 trial 编号和相对 base 的 Git patch，不增加提交服务。结束时主 worktree 展示最佳。
5. 本机 CPU 验收：并发发帖、隔离、竞价、旧父分支夺冠、奖励、失败/等待、预算与原模式回归。此阶段不测硬件性能，不需调整现有训练。

边界：同一可信用户的本地协作，不提供身份认证或沙箱。先结束并行写入，再结算；不要在编辑中手动触发评测。消息按需拉取，不做后台推送。

## 验收与复现

- `uv run --with pytest python -m pytest -q`：36 项通过。`tests/test_evox.py` 用脚本 primary 对接真实 CLI、Git worktree 和 CPU judge，包括候选目录带旧版 Evox 的情况。
- 本机 `tasks/toy` 脚本演练：`history.jsonl` 的 trial 0–3 分别为基线 1、有效 6、越界无效、有效 10；最后一次的 parent 为 1。核验依据是各 `trials/NNNN/result.json`，不代表模型搜索能力或加速比。
- Pi 侧先用模拟 session 验证并行、互斥、清理和评测门禁，再做下述真实模型实验。运行方式见 [README](../README.md#shared-hillclimb---swarm-n)。

## Crusoe 真实模型对照：LayerNorm + bias

代码 `a1e5402`，同一份源码快照、Pi 模型 `gpt-6.2-sol`、固定 256×1024 FP32 输入、相同 RKV oracle。串行和 `--swarm 2` 同时运行，各自独占一张空闲 MI355X（6、7），每组 1 次基线 + 3 次正式评测。只为实验复制任务配置、缩小预算并用 Docker 执行原 judge，未改任务判分。6 卡 Flux 继续训练。

| 模式 | 基线 / trial 1 / 2 / 3 延迟（µs） | 首次达到最佳 | 完成第三次评测 | judge 累计耗时 |
| --- | --- | ---: | ---: | ---: |
| 串行 | 11.719 / 6.422 / 12.007 / 12.323 | 59.2 s | 330.9 s | 13.42 s |
| Swarm | 10.655 / 6.313 / 11.547 / 11.810 | 70.8 s | 205.0 s | 12.40 s |

时间从基线 judge 开始到对应 judge 返回，不含最后汇报。两组候选全部合格，组内重复补丁均为 0/3。Swarm 有 10 帖，中标 Worker 为 1、2、1，出价为 2、1、1，父节点为 0、0、1。第二轮保留了落选草稿；没有正式评测的跨 Worker 继承，预算结束尚有 1 个待评草稿。

两组 trial 1 的候选文件 SHA-256 完全相同（`3ba38203…`），均为任务指南给出的原生融合实现。GPU 6 按三个标签的全部六种排列交错复测，18 次均通过。基线中位数 9.922 µs，相同最佳代码的两组中位数分别为 6.017 和 6.143 µs，合并 12 次中位数 6.050 µs，较基线降低 39.0%。这是代码的收益，不是 Swarm 相对串行的收益。

这一轮 Swarm 完成相同预算少用 38.1% 时间，但首次达到最佳晚 11.6 s。单轮、已提示有效方案、角色流程和模型调用量不同；不能据此推断 Swarm 普遍更快或更省 GPU。judge 耗时含容器启动，未测纯 GPU 活跃时间。下一步宜选没有现成解答的任务，重复运行、交换卡位，并记录模型成本。

证据目录：本机 `/Users/zirui/code/.evox-swarm2-evox/swarm2-ab.say7TjeJ/`，CRS `/shared_nfs/zirui/code/swarm2-ab.say7TjeJ/`。见两组 `history.jsonl`、`trials/*/result.json`、`summary.md`、`swarm/state.json` 及 `recheck/report.json`。
