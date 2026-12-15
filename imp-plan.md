# Evox 轻量改进计划

本文只覆盖通用 campaign 与任务运营；编译器目标、证明边界及路线见 [ROCm 编译器主设计](rocm-compiler-plan.md)。

状态：Phase 1 与 AgentX MI355X task/judge 已实现；真实 AgentX runner 与 GPU workload 尚未执行。

## 1. 目标

在保持 Evox 极简、通用和 judge-authoritative 的前提下，依次解决：

1. 缺少 campaign 时间与等待证据；
2. 昂贵 judge 中重复执行 immutable baseline/reference；
3. E2E workload 反馈过慢；
4. 历史实验尚未系统影响后续探索；
5. 接入固定 trace 的 ROCm AgentX 风格 inference optimization。

成功标准不是 agent 数量，而是：单位 wall time 内产生更多由正式 judge 确认的有效改进。

## 2. 不可破坏的约束

- 核心不出现 GPU、ROCm、Slurm、模型、kernel 或具体 metric 分支。
- task judge 仍是 correctness、score、profile 的唯一权威。
- 一个 campaign 只有一个 Pi primary；一个 worktree 同时只有一个 writer。
- proxy/yardstick 不能直接成为正式 best；`eligible=true` 必须经过 true evaluation。
- agent 不得修改 trusted task、guide 或 judge。
- 不增加角色进程矩阵、backend matrix、fleet registry 或 evaluator 类层级。
- 每个改动独立交付、独立验证；不把多个阶段合并成一次大改。

## 3. 实施顺序

### Phase 1：通用 trial telemetry（唯一首要核心改动）

#### 目的

先判断时间究竟消耗在 agent、judge、resource wait 还是 trial 间空档，再决定是否需要并行化。

#### 修改范围

- `evox/cli.py`
- `tests/test_evox.py`
- `README.md`

不新增模块、类或配置项。

#### 具体改动

1. 在每条 `history.jsonl` record 中增加领域无关字段：
   - `evaluated_at`：UTC 时间；
   - `judge_duration_s`：本次正式 judge wall time，保留合理精度。
2. baseline trial `0000` 使用相同字段。
3. 未进入 judge 的 scope/no-change invalid candidate：
   - `judge_duration_s = 0`；
   - 不伪装成 judge 执行时间。
4. campaign 结束时在 `summary.md` 增加：
   - 各 status 数量；
   - judge 总时间；
   - `resource_wait` judge 时间；
   - 更新 best 的 trial 数；
   - 首末 trial 时间跨度。
5. trial 间空档从相邻 `evaluated_at` 与前一 trial duration 推导，不额外保存重复字段。

#### 明确不做

- 不记录 GPU utilization；
- 不理解 queue、Slurm 或设备；
- 不加入事件总线或 telemetry service；
- 不修改 judge result schema。

#### 验收

- baseline 和普通 trial 均写入新字段；
- scope invalid 的 duration 为 0；
- `resource_wait` 仍不消耗 budget；
- summary 聚合与 history 一致；
- 旧的 correctness/best/restore 行为不变；
- `python3 -m pytest` 通过。

#### 决策门

收集至少 2 个真实 GPU campaign 的时间数据后再进入并行调度讨论。没有证据时，默认不改调度架构。

---

### Phase 2：task-local evaluator 降本

#### 目的

先消除已知的重复 reference/baseline 工作，再考虑更复杂的 proxy。

#### 候选任务

按 telemetry 中的实际耗时排序，候选包括：

- `tasks/flux1/judge.py`
- `tasks/flux1-mxfp4/judge.py`
- `tasks/mxfp4_gemm/judge.py`

一次只改一个 judge。

#### 2A：immutable baseline/reference cache

缓存只能由 task judge 实现和验证。cache key 至少覆盖：

- base/source commit；
- judge 文件 hash；
- container image digest；
- model/data artifact hash；
- 硬件型号、数量与必要拓扑；
- benchmark recipe/config；
- seed、warmup、cache policy；
- 影响结果的环境变量。

每次 cache hit 必须：

- 验证 provenance 完整匹配；
- 在正式 artifacts 中保存 key、来源和命中状态；
- 不复用 candidate 侧结果；
- key 不完整或不匹配时安全回退到重跑。

#### 2B：cheap-to-expensive gate

在选定 judge 内按任务需要排列：

```text
parse/import -> compile -> small correctness -> short benchmark -> full evaluation -> profile
```

要求：

- cheap gate 失败仍由正式 judge 记录；
- 不把基础设施缺失误报为科学失败；
- full evaluation 之前的结果不能 `eligible=true`；
- profile cadence 由该任务决定，不提升为核心抽象。

#### 验收

- cache hit 与 clean rerun 的正式 baseline 结果在任务定义容差内一致；
- 修改任一 provenance 输入都会 cache miss；
- candidate correctness 仍由可信路径验证；
- raw logs、provenance 和 cache evidence 均可追溯；
- 正式 artifact 证明平均 judge wall time 下降；
- 若无实测下降，回退该优化，不扩展到其他 task。

---

### Phase 3：ROCm AgentX 风格 inference pilot

#### 目的

建立首个固定 trace、端到端、可重复的 MI355X serving 优化任务。

#### 前置输入

实施前必须明确：

- 目标 serving repo 与固定 base commit；
- 模型及 artifact hash；
- MI355X 数量和固定拓扑；
- AgentX/agentic request trace 及版本；
- benchmark 启动命令；
- 输出正确性或质量判定；
- TTFT/ITL/HBM/request-completion 约束；
- 容器 image digest；
- 可写代码路径。

缺少任一关键 provenance 时不创建模糊任务。

#### 第一版任务范围

优先建立高并发 throughput task，例如独立目录：

```text
tasks/agentx_rocm_c64/
  task.toml
  task.md
  judge.py
```

名称最终以实际 benchmark 契约为准。首版只包含：

- 单模型；
- 单节点；
- 固定 GPU 数量；
- 固定 trace；
- 一个主 score：normalized output throughput；
- latency、quality、HBM 和完成率全部作为 eligibility hard checks。

C@1/p90 interactivity 作为后续独立 task，不与 C@64 混成加权分数。

#### Judge 阶段

1. 环境和 provenance preflight；
2. server 启动与最小请求 smoke；
3. 输出等价/质量检查；
4. 短固定 trace；
5. 对通过阈值的 candidate 运行完整 true trace；
6. 对正式 improvement 做重复测量和 ROCm profile；
7. 写入 raw benchmark、server manifest、profile 和判断依据。

#### Eligibility

至少要求：

- 无 crash/OOM；
- 请求全部完成；
- 输出等价或质量不退化；
- TTFT/ITL/P99 不越过任务阈值；
- peak HBM 不越界；
- 完整 true trace 通过；
- runtime 与 artifact provenance 完整。

#### Writable scope

首版只开放一个窄区域，例如以下之一：

- scheduler/host overhead；
- KV/prefix cache；
- ROCm attention/MoE backend；
- graph capture/launch path；
- input preparation。

不要首版开放整个 vLLM/SGLang repository。

#### 验收

- baseline 可重复且 eligible；
- 故意破坏输出、丢请求、越过延迟或显存限制时会被拒绝；
- 短 trace winner 必须经完整 trace 才能成为 best；
- 连续重复测量的噪声范围被记录；
- score、checks、profile 和 raw artifacts 可从 `result.json` 追溯；
- 至少一个候选从 hypothesis 到正式结果的链路完整可复现。

---

### Phase 4：task-local yardstick fidelity

#### 进入条件

只有 AgentX pilot 已积累足够的 short/full 配对样本后实施；建议至少 6 个可比较 pair，并先估计 true evaluation noise。

#### 具体改动

在 AgentX judge 内保存：

- candidate hash；
- short/proxy score；
- full/true score；
- measurement noise；
- runtime；
- target/change family。

随后实现：

1. proxy reject 的确定性抽样 full-eval audit；
2. 排除低于噪声阈值的 pair；
3. 计算滑动窗口排序一致性；
4. fidelity 低于阈值时失效 yardstick；
5. yardstick 失效时回退 full evaluation；
6. 每个正式 winner 始终 true-confirm。

统计方法先使用任务内最小实现；不要建立共享 fidelity framework。

#### 验收

- 构造排序反转样本时 yardstick 会被失效；
- 未达到最小 pair 数时不声称 yardstick 已验证；
- proxy 漂移不会产生 `eligible=true` 的错误 winner；
- fidelity 报告作为正式 artifact 保存；
- 实测 evaluator cost 下降且未发现 false-positive winner。

---

### Phase 5：历史驱动的轻量探索策略

#### 目的

借鉴 Dream-RSI 的“历史影响探索”，但不实现 replay simulator。

#### 修改范围

优先只调整 `evox/cli.py::_prompt` 和对应测试，不增加 schema。

#### 具体改动

1. 要求 hypothesis 使用短结构化文本：

```text
target=<区域>; mechanism=<机制>; evidence=<result/profile>; risk=<风险>
```

2. primary 在以下情况要求 researcher 做一次 strategy retrospective：
   - 每 5 个 consumed trials；或
   - 连续 3 个 trial 未更新 best。
3. retrospective 只根据正式 history/result/profile 回答：
   - 已证伪 change family；
   - 已验证 bottleneck；
   - exploit 与扩大 target 的下一步；
   - 预期用什么正式证据判断。
4. 结论继续进入普通 hypothesis，不新增 policy 文件或 policy DSL。

#### 验收

- dry-run prompt 包含 evidence-backed retrospective 规则；
- 不允许 agent 把文字总结当成性能证据；
- 不改变一个 worker、正式 judge 和 best restore 语义；
- 多个 campaign 的 history 足够丰富后，再另行评估 branch replay。

---

### Phase 6：可选的外部 campaign 并行

#### 进入条件

只有 Phase 1 正式数据同时证明：

- evaluator 资源可并行；
- 存在持续 GPU idle 或长 queue；
- 有多个独立 task/shape/trace；
- 并行收益大于环境和复现成本。

#### 允许的形态

在 Evox 上层启动多个独立 run：

```text
run A -> own worktree, primary, judge, resource allocation
run B -> own worktree, primary, judge, resource allocation
```

Slurm/Kubernetes/裸机调度留在外层 launcher 或 task judge。

#### 明确不做

- 单 campaign 内的 writer swarm；
- 多 agent 修改同一 worktree；
- Evox 核心内的 GPU-aware scheduler；
- 跨 campaign 共享可变 candidate state。

## 4. 交付拆分

每项独立提交，禁止打包：

1. **PR/commit 1：** trial telemetry + tests + docs；
2. **PR/commit 2：** 一个现有昂贵 judge 的 baseline cache/gate；
3. **PR/commit 3：** AgentX ROCm C@64 pilot task；
4. **PR/commit 4：** 有配对证据后的 yardstick fidelity；
5. **PR/commit 5：** prompt-only history retrospective；
6. **单独决策：** 是否需要外部 campaign launcher。

每个阶段完成后先查看正式 artifacts，再决定是否进入下一阶段。

## 5. 验证阶梯

按成本从低到高：

1. `python3 -m pytest`；
2. `evox ... --dry-run` 检查 prompt/argv；
3. task judge 的本地静态/小样本测试；
4. 最便宜的正式 GPU smoke；
5. 固定短 trace；
6. 完整 true evaluation；
7. 重复测量和 profile；
8. 与 baseline/reference 的 provenance-locked 对比。

只有正式 judge artifacts 可支持性能结论。

## 6. 停止条件

出现以下任一情况立即停止当前阶段并回到设计：

- 需要在核心加入领域专用分支；
- 需要允许 agent 修改 judge；
- proxy 无法稳定预测 true ranking；
- cache provenance 无法完整定义；
- 并行方案会引入同 worktree 多 writer；
- 改动增加了较多抽象但没有正式 wall-time 或 score 证据；
- workload 无法固定 trace、环境或 correctness contract。

## 7. 当前实现状态与下一步

已落地：

- 通用 history 时间字段与 campaign summary 聚合；
- 固定 InferenceX commit、单一 MI355X recipe writable scope；
- AgentX 1,200 秒短筛选与 3,600 秒完整确认；
- full-only score、baseline provenance lock、trusted runner digest 和行为测试。

下一步只配置并审查 `EVOX_AGENTX_RUNNER`，再运行 baseline GPU qualification。baseline 成功前不扩展 yardstick、并行调度或更多 AgentX 拓扑。
