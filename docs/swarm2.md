# Evox Swarm 2 实现计划

参考 [Agent V · Subagents and Hillclimbing](https://inferact.ai/news/agent-v-connecting-people-and-agents-for-autonomous-inference)。借鉴共享论坛、稀缺评测资源竞价和沿父链奖励，不复制平台或集群调度器。

1. `run --swarm N`：一个 primary，一次 baseline，一个总预算；N 个有固定编号的 writer 各自使用独立 detached worktree。保留默认串行和跨 run 的 `--peer`。
2. 复用 run 锁与原子 state。`board --run DIR` 读共享讨论和竞价；`--post` 发言，`--reply` 引用帖子，worker 可附 `--bid` 提交假设。讨论仅供参考，成绩以 history 指向的 judge 产物为准。
3. 每轮并行自主探索，全部返回后 primary 执行 `eval --next`。单个评测槽按最高价、同价先到分配。每人初始 3 分，每次消耗预算后每人补 1，赢家支付出价。严格刷新纪录时，提交及其每个非基线祖先各获 1 分。按评测而非按时间计费，不绑定硬件。resource_wait 保留投标和候选，不计费。
4. 已评候选回到全局最佳；落选者保留草稿和原父节点，可主动 `--sync` 撤标并继承新纪录。沿用 trial 编号和相对 base 的 Git patch，不增加提交服务。结束时主 worktree 展示最佳。
5. 本机 CPU 验收：并发发帖、隔离、竞价、旧父分支夺冠、奖励、失败/等待、预算与原模式回归。此阶段不测硬件性能，不需调整现有训练。

边界：同一可信用户的本地协作，不提供身份认证或沙箱。先结束并行写入，再结算；不要在编辑中手动触发评测。消息按需拉取，不做后台推送。

## 验收与复现

- `uv run --with pytest python -m pytest -q`：36 项通过。`tests/test_evox.py` 用脚本 primary 对接真实 CLI、Git worktree 和 CPU judge，包括候选目录带旧版 Evox 的情况。
- 本机 `tasks/toy` 脚本演练：`history.jsonl` 的 trial 0–3 分别为基线 1、有效 6、越界无效、有效 10；最后一次的 parent 为 1。核验依据是各 `trials/NNNN/result.json`，不代表模型搜索能力或加速比。
- Pi 侧用模拟 session 验证并行、互斥、清理和评测门禁；未接真实模型。真实模式运行方式见 [README](../README.md#shared-hillclimb---swarm-n)。
