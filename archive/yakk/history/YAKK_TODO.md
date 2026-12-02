# Primus gfx950 待办 · 2026-12-01 UTC

**100 项全部延后，非运行队列。** [冻结权威]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/REPORT.md`，未随档发布）维持 **822/922：803 仅过、19 仅差、100 未计分**。非 JAX 优先（**24 项：3 本地、21 分布式**，当前 822/846 已计分）；JAX **76 项：51 本地、25 分布式**，本轮不启动 JAX 构建、runtime 或冒烟。共 54 本地 + 46 分布式。还需 8 个合格完整键才达全库 90%，不是放宽门槛的理由。

**逐键机器清单：[TODO.tsv（100 数据行）]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual/TODO.tsv`，未随档发布）**，SHA-256 `8485ee29f0d9289b936a46cb2fd90ef5e9537930e2fab36d864ad439e7361110`。逐行保留 [RESIDUAL.tsv]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/RESIDUAL.tsv`，未随档发布） 原字段和顺序，增加证据基准、解析后的路径及下一道门槛。原相对 `evidence_path` 按 [keys.json]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/keys.json`，未随档发布） 指定的 [819 canonical-mx-vjp]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/REPORT.md`，未随档发布） 目录解析，不移动或改写 proof。下表是同一清单的分组；行号从目录首数据行起，拓扑为**条件下限**，不是已经分配的资源。

| 顺序 / 精确分组 | 键数 | 待满足的产物、rank 和运行门槛 |
|---|---:|---|
| 非 JAX · BF16 Ulysses×ring VJP（15） | 1 | 暂扣；需新的精度区分证据或独立复核的政策决定。以后如获准，1 主机 × 4 物理 gfx950/4 进程；A2A `(0,1)(2,3)`、ring `(0,2)(1,3)`，原 D128 V3、两轮 FP32 dKV。不能用双卡或原样重试。 |
| 非 JAX · AITER FP16 MXFP4（64/70/82） | 3 | 先取精确 ABI 配套、默认可选的 gfx950 FP16 CK 表/原生对象，才考虑 1 隔离卡。归档物理 CU256、有效键 `(gfx950,304)` 缺行；不能用覆盖环境变量或表项、BF16 cast 或 BF16 汇编回退。反向需合法同图 primal 和两条真实梯度 GEMM。 |
| 非 JAX · ODC host（354） | 1 | 1 主机 × 2 PE/物理卡；精确 pin 和 ROCm/rocSHMEM/MPI/provider ABI、host binding、私有 UID/对称堆。确切 host-only `rocshmem_barrier_all()` 不满足此键 GPU 分派门槛；辅助读写、`*_on_stream` 不替代。 |
| 非 JAX · ODC GDA（345–353） | 9 | 2 主机 × 1 PE/卡、匹配的 GPU-direct endpoint；同上 ABI，加 GDA device link/RDC/固定单 LTO 分区、实际完成边和字节/累加验证。353 有同样 host barrier 分派阻断；RCCL 不是等价传输。 |
| 非 JAX · 内置 Torch DeepEP internode（360/363/364/367/368） | 5 | 2 主机 × 各 8 连续物理 GPU/进程 rank；内置 rocSHMEM/IBGDA、机内真实 HIP IPC、对应 local rank 的 GPU-direct RDMA。按实际配置定 heap/NVL/RDMA buffer；查真实 fresh/cached/reused handle、返回和类型。 |
| 非 JAX · 外部 DeepEP（721/723/726/729/730） | 5 | **物理最小主机/卡数、进程/有效 rank 计划未知**；先验独立 gfx950 package/DSO、Buffer/Config/event 和 dtype ABI，再证明支持的拓扑/传输。两个逻辑 peer 不证明 EP2；不借内置 8+8。 |
| JAX · 本地 | 51 | 21 HIP + 30 CK。须另有不可变的 gfx950 Primus typed JAX FFI（CK-on `_C`），匹配 ROCm/JAX/jaxlib/PJRT；先无卡核对 ABI，再考虑 1 隔离卡的不计分冒烟。现有 Torch ABI 不代替。 |
| JAX · 双进程 IPC | 9 | 上述 ABI 后，1 主机 × 2 物理卡/2 进程，每进程可见 1 卡；真实 HIP IPC 与有序 rendezvous。 |
| JAX · cold INPROC | 9 | 上述 ABI 后，1 主机 × 8 物理 GPU participant / **1 进程**；固定八方原生冷屏障，不用 2/4 卡、暖路径或每卡进程替代。 |
| JAX · internode DeepEP | 7 | 上述 ABI 后，2 主机 × 各 8 连续物理 GPU/进程 rank；合格本地 IPC、同索引 GPU-direct、真正 EP bootstrap 与类型传输。 |
| **合计** | **100** | **24 非 JAX + 76 JAX。** |

入口：[非 JAX 前置门槛（819 切面中的 27 项，取当前差集）]（`raw-evidence:yakk-nonjax-20261201T070607Z-yRvmOL7K/REPORT.md`，未随档发布） · [冻结 peer 登记]（`raw-evidence:yakk-111-formal-20261126T083151Z-5LJlar2f/peers/PEERS.md`，未随档发布） · [JAX CI/构建元数据（不是制品收据）]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/JAX-BASE.md`，未随档发布）。优先审查已有不可变制品和锁定的 ABI；若以后另获批准，先用预置三 gitlink/SDK/锁定离线依赖的有界 CPU builder 验证编译、链接、加载和私有 scratch/跟踪容量。JAX CI 22m55s 是 gfx942 历史值，不是 gfx950 预算或实际 base digest；AITER 历史 600 s 及 ring 归档时限也不构成未来承诺或授权。各 cohort 最小资源是备选，不相加。

## BF16 ring 精度暂扣

行 15 的两个归档冷 CID 均有 **7/12** 个 dQ 差值未达严格 `>15 dB` 门槛，最低 **4.62025 dB**；首份绝对 dQ 最低 15.77837 dB，dK/dV 均过。保存的 O/LSE、内层 dS BF16 舍入、两块 typed dQ 与 FP32 和的模型，对首份 524,288 活跃 dQ 字匹配（±0 等价）；只做最终 cast 的模型没有这些差值失败。原生指令证据相容，不证明每一步逻辑操作数。重复归档具备原生轨迹及精确 CID 正常冷收尾，仍不改变数值 HOLD。当前 verifier 对首份 native 回放只多出 80 个通信对象的 `group_end_api` 字段，终态/其余记录相同；**不是逐字节相同**，没有用新版投影改旧证据。[离线算术/轨迹检查]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual/ring-check.log`，未随档发布） · [九项 CPU 测试]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual/ring-tests.log`，未随档发布）。留在未计分，不列入新缺陷，也不凭近似解释补分。

## 日期、权限与结案门槛

- **2026-12-02 UTC（建议材料复核点）**：由制品/ABI 负责人提交可核验的默认 AITER FP16 selector、exact-pin ODC/DeepEP 收据；若已有独立 JAX 制品，仅收证据，不新增 JAX 工作。没有新证据就保持延后。
- **2026-12-04 UTC（建议决策复核点）**：只有原阻断已改变，才由契约/数值复核方审阅最小实测计划与预算，再由独立平台/作业所有者授予指定设备/时间和隔离；ring 仍须先满足精度裁定前提。两日期不是运行截止、作业预约或获批开工，不设伪完成日期。
- **真有授权时才进入取证。** 核实 exact key、实际加载对象与物理 agent、PID/角色、类型化 base/probe/差值及实际负对照；分布式还核实逐 rank 真实交换。需每 rank/profiler 正常退出、同一 CID `wait=0`/`die(0)`、destroy、CID/名称/nonce 标签消失及两次作用域后检。授权、运行期限、scratch/跟踪容量不足或归属/收尾不明即停止；不能靠旧空闲样本、替代镜像、warmup 或相邻键补分。

## 三项既有签名的证据升级（不属于这 100 键）

[正确性复核](YAKK_CORRECTNESS_REVIEW.md)确认归档重复，并非本次实机重跑。**未来可单独申请一张隔离 gfx950 做新的单卡复现**（当前未分配，未执行），用归档确切 pin/镜像作原版复现，在新目录、独立冷 CID 下重复真实公开 fixture，收全量 typed 原始值、同输入负对照、角色/载入对象和现代收尾；诊断另开 CID，不代替原版票。优先补 grouped 10/16/17/74 的精确输入指纹及 14 个小用例的全输出；需要判修复范围时才为 FP16/FP8/NN/`dx` 做分别配对。Dense 补首/重复全梯度与角色到加载对象的证据，不把格式诊断当根因；norm 若要独立确认漏 rstd，设计 gamma 固定且 rstd 的改动能穿透量化、改变非零系数或 scale 的对照。新版是否修复，另取明确的本地/发布制品及同契约直接实测；不靠标签或源码变化，不声称已上游发布。

**只读核验（已通过）**：在 `yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual` 内 `set -o pipefail; python3 -B verify.py | cmp - verification.log` 验封存与 **922/19/100** 连接、100 个 TSV 原单元格、54 个本地下限及 46 个 peer 拓扑连接；不要加 `--write`。从非 JAX 前置目录 `python3 -B local/audit.py | cmp - local/audit.log` 重现 selector 审计。从 822 `fixture/` 以非 JAX 前置 `ring/` 为 `PYTHONPATH` 跑 `python3 -B -m unittest -q test_ring_rank test_ring_contract`（9 过），两份原始 dQ 算术日志也按 [复核命令]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual/REPORT.md#review-commands-and-artifact-boundary`，未随档发布）逐字节重现。没有新分数、代码、调度、装载或旧决议改写。
