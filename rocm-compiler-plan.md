# Evox ROCm 编译器：硬件显式 IR、ISA 与 Lean

本文是 ROCm 编译器的唯一主设计。任务实现与运行契约看 [gfx950 HEIR task](tasks/gfx950_gemm/task.md)，历史结果和原始产物看[验证索引](tasks/gfx950_gemm/validation.md)。`imp-plan.md` 是通用 campaign 的运营计划，不是编译器路线图。早期三份 ROCm 设计的原稿保留在 CRS 007 的 `/shared_nfs/zirui/code/evox` 及本地 `docs.bak/` 备份，不再并行维护。

## 目标与分层

**“ROCm 版 CAKE + ISA”不是让 agent 多试几个 tile 参数，也不是让它默认手写汇编。** 默认让 agent 用薄的 HEIR（hardware-explicit IR）表达性能相关决策：wave/lane 分工、数据布局与搬运、MFMA、缓冲代际、依赖和同步。确定性 lowering 负责地址、ABI 和编码等机械细节。最终 gfx950 code object 既是实际验证和执行的对象，也是必要时直接控制指令的边界。初期复用 HIP/LLVM，不预建 MLIR dialect 或后端矩阵。借鉴 [CAKE §2、附录 A/B](https://arxiv.org/html/2608.12629v1#S2) 的自底向上方法：从实际 kernel 抽取可重用的资源、角色和依赖，不照搬 NVIDIA 的 TMA/TMEM/barrier，也不先造通用 layout 代数。HEIR 的语义和 lowering 不依赖 Lean；Lean 独立检查同一契约。

```text
冻结的算子规格 / 输入域 / 数值与 launch 契约
  → agent 写 HEIR → checker + Lean IR 义务 → 确定性 lowering
  → 最终 HSACO → Lean 检查限定的机器语义（copy 局部、sealed drain、grouped LDS 窗口）
  → 独立 oracle、实测计时与 profile → 下一轮 HEIR 搜索
                        ↑
         受控 ISA 路径（已接入实验任务；同一契约、验证和计时）
```

- **内循环**只改候选。Evox 管通用试次与记录，一个 Pi primary、一个 writer；任务 judge 独占正确性、score 和 profile。ROCm/Lean 逻辑留在 task，不进 Evox core。
- **外循环**改编译器的表示、lowering、检查或诊断。先由失败反例或正式 profile 定位缺口，再冻结修订前后版本，在同预算、同规格、同数值/计时 gate 下对独立保留集做比较。不能靠放宽验证晋升；一个 shape 的收益不是编译器能力变强的证据。
- **两种准入分开。** 现有实验任务保留 `experimental_tested_with_ir_proofs`。未来要求机器证明的任务必须预先冻结具体性质和覆盖范围：`Unknown`、`Unsupported`、超时或失败均不合格。只报告实际证明的性质和前提；ISA XML、hash 和实机测试各有用处，但不替代语义或证明。

## 当前实现到哪里

| 边界 | 已实现 | 不能由此声称 |
|---|---|---|
| HEIR / lowering | MI355X/gfx950/wave64；schema6 JSON 显式表达 wave 参与、向量搬运、LDS 布局、零等待与 publish/retire。固定 BF16 NT MFMA 家族及独立的位保持 copy；HIP/inline asm→LLVM→HSACO。受控两槽可由直接 ISA 源码替换，ABI 与窗外字节封闭。 | 通用硬件 schedule 语言；双缓冲、原生 masked tails 或任意 ISA。物理寄存器和最终排程仍交给 LLVM。逻辑 tails 由任务侧 pad/copy/crop。 |
| Lean | 对实际 plan 生成并核验地址/对齐、布局、ownership/coverage、K 分区等绑定；同步结论在给定的 issue/completion、zero-drain、workgroup barrier 和迭代前提下成立。审计 Lean 公理并运行正负例。 | 真实 GPU 满足这些前提；最终指令保留了访存、同步和数值语义；完整死锁自由、race freedom、GEMM 浮点语义或 adapter 组合正确性。 |
| 最终产物 / 实机 | 保存并关联 HSACO、反汇编、metadata 和 Lean 记录；加载所记录的 ELF。GEMM 主任务仍用助记符检查；受控 ISA 任务另锁定 parent、entry 和 offset，并核验证书。实机用独立 PyTorch oracle、边界/取消误差用例、MFMA litmus、交替 graph 计时和 dispatch trace；已有有限 Turbo/Primus 推理层验收。 | 对任意合法输入的正确性、训练/全模型加速、或 schedule→机器指令→硬件瓶颈的因果定位。当前 `machine_verified=false`。 |
| 搜索 | 历史 campaign clone 已跑成 plan-only 自主内循环，在各自契约改善 seed；两个模型来源 shape 的 best 仍比 Turbo 慢约 4.2–4.3 倍。 | 这些 shared-node 结果不是当前 launcher 的重跑、不是对 Turbo 的胜利，也不是盲 holdout 或一次 compiler 外循环。 |

关键断点在 **Lean 证明的 plan 和实际执行的机器码之间**。当前 judge 的助记符 smoke 仍不区分等待类别。独立的 [copy-window 检查](tasks/gfx950_gemm/validation.md#copy-window-proof) 已从历史正式 HSACO 的实际字节证明一个 load→store 顺序窗口，并拒绝字节负控；不改变 judge eligibility 或 `machine_verified=false`。[Primus 表达审计](tasks/gfx950_gemm/validation.md#primus-expressibility) 也用实机归档和同哈希源码确认了两个缺口：逐 tile 的逻辑 buffer 绑定，以及跨迭代的 LDS 代际。前者已作为任务侧有界行视图实现，并通过 [MI355X 上的 dense 与 DeepSeek-V3 导出 grouped 用例](tasks/gfx950_gemm/validation.md#tile-view-mi355x)；不改 schema6 或现有 campaign 准入。[真实 Primus grouped ABI 配对](tasks/gfx950_gemm/validation.md#primus-grouped-abi) 已从逻辑输入经 pack/HEIR/unpack 接回原模块。既有 C4 列复用使测得整调用缩短约三成，但主核仍是最大阶段且慢于 Triton 整调用；先定位核内瓶颈，再决定是否为跨代 LDS 搬运扩 IR，不把差距预先归因于流水线。

## Primus 主流 LLM 覆盖计划

第一阶段锁定 **MI355X、BF16 forward**：以 Llama/Qwen 类 dense + GQA 和 DeepSeek-V3 类 grouped FFN + MLA 为代表。模型名只用于选 workload；IR 不识别模型、路由策略、通信或训练图。先覆盖实际派发的算子，再谈模型收益；已有 dense projection 或 grouped probe 不等于覆盖整个模型。

| 顺序 | 要做的事 | 验收 / 何时才扩 IR |
|---|---|---|
| **P0：冻结 corpus 和核内诊断**（首轮完成） | 固定现有 BF16 dense / grouped C4 配对；再从实际 Primus 调用收独立 offsets 分布、一个 GQA forward 和一个 RMSNorm。保存 resolved config、实际 callable、输入 shape/stride/分布、编译器/HSACO 和 trace，区分来源于源码、合成、运行时捕获。对 C4 与可观察的生产 backend 做 `HEIR op id → ISA PC → profile`：分别核对访存量、VGPR/SGPR/LDS/occupancy、VM/LDS waits 和 barrier。黑盒仍可作 baseline，不推断其内部调度。 | 必须能区分「IR 不会表达」「后端没兑现」「checker 不覆盖」和「已有表达可调优」。以同一逻辑契约的重复和正式 profile 支持瓶颈判断。[首轮证据](tasks/gfx950_gemm/validation.md#primus-p0-p1) 已定位额外访存/搬运，尚未证明等待或 occupancy 主导。 |
| **P1：做深 BF16 GEMM**（先完成已有调度改进） | 若 P0 确认访存重叠受限，先只支持两代 LDS 和显式的 issue、等待、发布、退休，不先引入任意 pipeline；若实测某个调用族主要亏在 pack/tail，先实现有界 `valid_rows` 的 A 零填充 / C 受限写回，不混合两种改动。若问题在 lowering 或已有 schedule，先修原处。首轮保留 W4/C4 作为可复现候选，LDS swizzle 负结果不晋升；两者都不增加 IR 原语。 | 两种版本对相同输入重复配对，独立分布保留空专家、singleton、尾块和偏斜；错代、缺等待、提前复用或越界写对应负例必须拒绝。不能只让合成 microkernel 变快；整调用和实际 dispatch 也要核对。 |
| **P2：走出 GEMM，覆盖 BF16 forward**（已验证受限 RMSNorm / causal GQA） | 先移植一个 RMSNorm 的行内/跨 wave reduction，再用一条实际 GQA prefill 验证可组合的 loop state / online max-sum、受限 mask、明确输出 ownership；再选 MLA 或 decode 路径作为对照，按真实合约添加 paged/ragged 视图，而非预建通用 page/table DSL。 | 每次复用已有原语，只引入第一个不可表达的生产决策；保持 reduction 顺序、累加类型和数值误差契约，比较固定/变长和边界输入。未验证的 decode、paged KV 和 fusion 不计覆盖。 |
| **P3：生产训练和低精度扩展**（已验证 TP1 小形状 BF16 backward adapter） | 若目标 workload 启用低精度，先选真实派发的一种格式和 scale 粒度（如 FP8 blockwise）；显式区分 A/B 格式、scale 索引、packing/rounding。训练另做 BF16 grouped dgrad、变 K wgrad、`main_grad` 覆盖与累加；仅按测得热点扩到 MXFP4、融合和更广 ABI。 | 复用 [YAKK 台账](https://github.com/zirui/rocm-kernel-verifier/tree/main/docs/primus-yakk) 的空专家、混合格式和布局负例；用真实 adapter 对配对 forward/backward 或单步验证，分别报告无 token、累加前值、数值与并发。不能从 BF16 forward 外推训练或量化覆盖。 |
| **P4：推广和上线门槛**（已验证算子 heldout 和 fallback；未上线） | 每个成熟 kernel 先验证独立 shape/分布，再评估真实 dispatch、fallback、workspace 和完整 call；最后在冻结的 Primus recipe 上测覆盖的 kernel time 比例和模型吞吐。固定预算比较 HEIR 与直接 ROCm 编码，再在 holdout 上验证一项编译器外循环改动。 | 报告已支持/回退的调用和测量分母，不把未命中归为覆盖。保留无回归数值 gate、raw trace、测量协议；未跑完整 recipe 不报告模型收益，未过 holdout 不宣称 self-improving compiler。 |

**Lean / ISA 验证并行推进，不阻塞 P0。** 复用 [rocm-lean-verify](https://github.com/zirui/rocm-lean-verify/tree/b2bf58e62ee286857ffc81200fb06f4730c83e35) 已有的受限 transfer、两 wave LDS exchange 和 INT8 MFMA profile。先把逐 tile W/行边界及非重叠的输出证据绑定到实际表，再从 copy 的局部顺序证书扩到一个实际 GEMM 的 LDS 发布/读取/复用窗口；将字节、入口、PC、可达性/`EXEC` 和所有硬件前提写入记录。地址/功能、数值、并发分别给结论，未建模保持 unknown；不把已测样本晋升为机器证明，不派发负例。受控 ISA round-trip 独立验收；只有遇到无法由 HEIR lowering 兑现的实际热点才开放 ISA region，并核对 ABI、live-in/out、clobber、`EXEC` 和挂起访存。

[P2–P4 首轮证据](tasks/gfx950_gemm/validation.md#primus-p2-p4) 分别建立了 BF16 row schedule、真实 Primus backward ABI 和按实际派发核对的 heldout/fallback。当前 heldout GQA/RMSNorm 仍慢于原后端，因而不做默认切换或全模型吞吐宣称；MLA/paged、原生变 K 与低精度仍待资格化。

[首个完整模型分母](tasks/gfx950_gemm/validation.md#primus-llama32-production-baseline) 来自真实 Primus Llama 3.2 1B TP1/BF16 recipe；后 3 步每步 1006 次原生 GPU 派发。`decoder.final_layernorm` 先通过 HEIR shadow，随后完成[实际训练替换 pilot](tasks/gfx950_gemm/validation.md#primus-llama32-final-rms-pair)：训练消费 HEIR forward，原生 TE backward 复用保存的 FP32 inverse RMS；两轮通过限定数值、派发、步时门。只替换这个模块，不把 pilot 晋升为默认或生产覆盖。[独立 seed 的 16 步复验](tasks/gfx950_gemm/validation.md#primus-final-rms-heldout) 未通过原数值门，S256 的真实性能/派发回退检查通过。原生 A/A 逐步一致；同激活复现表明 saved inverse RMS 有细微偏差并可独立改变 TE 的 `dx`。下一门是对齐 forward 归约/舍入与 saved state，按原门槛复跑，不启用默认替换。

[CAKE 外循环首例](tasks/gfx950_gemm/validation.md#cake-view-loop) 已完成：冻结 dense/grouped/GQA/RMSNorm 调用与保留集，提炼一个共用的 `bf16_rows`，两版同预算验证有效 HIP/launch 不变、非法绑定拒绝更完整，且在 GPU 复验真实调用与 `.text`。这是编译器准入改进，不是自动搜索或生产晋升。[第二轮 MLA decode](tasks/gfx950_gemm/validation.md#cake-mla-pages-loop) 已用原生 AITER token-page capture 复用同一 BF16 视图与 online max/sum，新增受检 CSR/尾页；两版固定语料、实机共享页与保留分布均验收。它只证明静态只读分页表达能力；[第三轮 SGLang KV prefix commit](tasks/gfx950_gemm/validation.md#cake-mla-kvcommit-loop) 已把同一页绑定用到真实写入 → decode：仅提交后缀写入、旧共享前缀与保留区不变、同一 stream 的写读派发可追溯。[第四轮跨 stream 发布](tasks/gfx950_gemm/validation.md#cake-mla-handoff-loop) 又用真实 SGLang `LayerDoneCounter` 复用了两份写/读二进制，限定 record/wait 的 layer/epoch/slot，实机验证了槽位绕回。仍只覆盖单设备、受控 event reuse；后续从真实 DCP ownership 或跨代重叠回收选一项，不从静态读写外推完整 serving 覆盖。

[CAKE + ISA 的完整实验闭环](tasks/gfx950_gemm/validation.md#cake-direct-isa-loop) 已在 CRS 019/MI355X 验证：HEIR 生成的实际 ELF → 直接编写并组装 ISA → 封闭字节与 Lean 准入 → 同 oracle 实测开发/保留集 → 原生 Pi 读拒绝原因并提交下一候选。将其作为可重复扩展的入口，不把两槽编辑、局部机器证书或实验 task 等同于生产默认覆盖。Replay、编译器变更和生产晋升仍分别核对。

每次只改一个由真实 kernel 暴露的能力；shape、dispatch 和 oracle 留在任务侧。不预建通用 dialect、成本模型或多后端层。

设计参考：[CAKE](https://arxiv.org/abs/2608.12629)（硬件显式表示与反馈）、[AsmEvo](https://arxiv.org/html/2608.20711v1)（AMDGPU code object 实验路径）、[AMD machine-readable ISA](https://gpuopen.com/machine-readable-isa/)（解码资料，不是执行语义）。这些不是本仓库的性能或证明证据。
