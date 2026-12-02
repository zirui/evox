# YAKK 扫描台账

**2026-12-01 UTC · 正确性归档复核（不增分）。** [19 个既有差异键、三组签名及 CPU/实机证据边界](YAKK_CORRECTNESS_REVIEW.md) · [100 项延后 TODO（24 非 JAX + 76 JAX）](YAKK_TODO.md)。本次仅离线复核，仍为 822 / 922。

**2026-12-01 UTC · 086 原构建 Ulysses×ring：819 → 822 / 922。** 本次独立离线回放只新增目录数据行 16/19/20：FP16 反向、BF16 前向、FP16 前向。四个物理 gfx950 rank、两组正交 degree-2 RCCL A2A/环、D128 原生分派、完整数值与探针/禁区、确切 CID 收尾均已核验。FP16 两键共享 CID 但候选标记和数据完全分开。行 15 BF16 反向两次冷跑重现 7/12 个 dQ 差值不过（最低 4.62025 dB，门槛严格 >15 dB），按原条件暂扣，不是新增确认差异。累计 **803 仅过、19 既有仅差、100 未计分（46 分布式 + 54 本地）**。09:35 的 086 收尾是有界历史快照，不是当前授权或全局清洁证明。[独立裁定、逐键证据和新封存]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/REPORT.md`，未随档发布）。

**当前优先：24 项非 JAX（822 / 846 已计分），76 项 JAX 延后。** 剩余 1 项 BF16 ring VJP 需同机四卡四 rank、正交轴和 D128 V3 的同一冻结数值门槛；另 3 项本地 MXFP4 FP16 需原版默认 CK selector；1 ODC host + 9 GDA 需匹配 rocSHMEM（GDA 需 GPU-direct fabric）；5 内置 Torch internode + 5 外部 DeepEP 分别需同构 ABI/对等 RDMA 或独立 gfx950 DSO/ABI。再有 8 个合格完整键才到全库 90%。[100 个余项及拓扑/构建门槛]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/RESIDUAL.tsv`，未随档发布）。

**2026-12-01 UTC · 086 原构建 MXFP8 MegaMoE EP2 反向 817 → 819 / 922。** 两个新正常 CID 只新增 Stage2 和 Stage1 反向；独立回放确认同图 packed 状态、两次真实本地路由对照、84 个原生候选分派、完整数值与 FP32 courier（Stage1 的 `dgate` 与发送值按 token 对齐后逐位相同）。旧 136 秒诊断不计分。086 本轮新增共 10 个 MegaMoE 键，无新增确认差异；累计 **800 仅过、19 既有仅差、103 未计分（49 分布式 + 54 本地）**。[冻结裁定与剩余清单]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/REPORT.md`，未随档发布）。

**2026-12-01 UTC · 086 原构建 MXFP8 MegaMoE EP2 前向 815 → 817 / 922。** 两个新正常 CID 新增且只新增 Stage1、Stage2 两个前向键。实测两 rank 的 E4M3FN 载荷、E8M0 scale、BF16/FP32 完整数值与真实本地路由对照均过，按标记对应原生分派；Stage2 使用真实 Stage1 状态但不重复计分。累计 798 仅过、19 既有仅差、105 未计分（51 分布式 + 54 本地）。[冻结裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-forward/REPORT.md`，未随档发布）。

**2026-12-01 UTC · 086 原构建 BF16 MegaMoE EP2 反向 812 → 815 / 922。** 三个正常 CID 各新增一个精确反向键：Stage2、Stage1 和公开 monolithic。独立原始值与原生轨迹回放确认 96 次候选分派、实际跨 rank 梯度与真实本地路由控制；BF16 值精确匹配，FP32 route gradients 相对误差小于 `1.177e-7`。之前未发 MEASURE 的探针采集诊断不计分；累计 796 仅过、19 既有仅差、107 未计分（53 分布式 + 54 本地）。[冻结裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-vjp/REPORT.md`，未随档发布）。

**2026-12-01 UTC · 086 原构建 BF16 MegaMoE EP2 前向 809 → 812 / 922。** 两个正常 CID 新增且仅新增三个 BF16 前向完整键：Stage1、Stage2 和公开 monolithic。独立匹配实际加载的 FlyDSL code object、双物理 rank/HIP IPC、完整输出、扰动及实际本地路由对照。自然 autotune 选项可不同，已验证共享布局和跨 rank 发布计数不随本地分块而变；不是强制 knob，也不是 EP8 样例。累计 793 仅过、19 既有仅差、110 未计分（56 分布式 + 54 本地）。[冻结裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-forward/REPORT.md`，未随档发布）。

<a id="node135-stock-closeout-20261127"></a>

**2026-11-27 05:56:19 UTC · 135 后续原构建实测结案：771 / 922（未扫完）。** 在冻结的 111 累计 746 键上，物理卡 6/7 的 23 个合格试验新增 **25 个精确契约匹配**，均为真实分派、选定输出配对数值通过且确切 CID 正常收尾；累计 **752 仅过、19 仅差、0 混合、0 暂定、151 无合格分数**。旧 135 开跑前 NO-GO 仍是零启动、零新增的历史快照；不追认旧作废，也不把资格试验计入覆盖。[实测存档]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/live-20261127T030147Z/REPORT.md`，未随档发布） · [独立终局核对]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/canonical-live/REPORT.md`，未随档发布） · [逐族统计、稳定 CSV/JSON 与 peer/ABI 门槛](YAKK_GFX950_COVERAGE.md#node135-stock-coverage-20261127)。

余项为 **2 波次、55 其他本地、94 分布式**。两个 AITER dense BF16/FP16 反向在前向准备 JIT 达到时限，未取得反向分派或数值结论；[dense AITER 离线报告]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/dense-aiter-next/REPORT.md`，未随档发布）不是重跑授权。更新仅做本机离线核对，不启动任何试验。

<a id="node111-correctness-20261126"></a>

**2026-11-26 UTC · 111 原构建新增实测，累计 746 / 922（未扫完）。** 新授权只用于物理卡 6、7 上的新单卡试验：只按获准设备、同构建、真实分派、逐输出配对数值和精确 CID 正常收尾记分。KFD 逐 PID 记账仅作遥测；仍守真实外来占用、设备故障和安全收尾边界，旧 STOP/VOID 不回填。固定基线 599；选定用例加 143，两个同键 d64 RoPE 变体再加 2，波次侧为 744；独立的两个 Sparse MLA 本地键再加 2。合计新增 142 过、5 个独立冷重放确认的差异（均为已有 GROUPED-01 签名），无待确认差异；累计 **727 仅过、19 仅差、0 混合、176 无合格分数**。余项为 27 波次键、原 57 个非波次本地缺项中仍开 55、94 个多 rank 全未验。180 个精确 CID 均已清理，12:29:19 UTC 只读末检实验容器为零；作业及 FXL0–5 未改，记录成本不是性能。[独立核对、逐族结果与证据]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/REPORT.md`，未随档发布） · [覆盖台账](YAKK_GFX950_COVERAGE.md)。

**111 历史原构建实机快照：599 / 922**（2026-11-26T03:07:45Z；本轮新增 297 个完整键；累计仅过 585、仅差 14、混合 0、无合格分数 323）。[完整逐键 CSV]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/overlay.csv`，未随档发布）。生成器验收单列；未见全库完成。

**03:07 UTC 已停，无在跑队列。** 最后一批 8 个启动因物理卡 6 残留分配当时无法实时归属而全部作废（含 7 个拟通过），不因之后显存回到空闲底值或过去曾匹配 PID 而追认。结果不是全库完成：[111 结案与完整校验入口]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/CLOSEOUT.md`，未随档发布） · [终止与后检]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/SERIAL3-STOP.md`，未随档发布） · [165 真未启动与 7 作废待重跑等逐键去向]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/SNAPSHOT.md`，未随档发布）。

**2026-11-26 08:34 UTC · 111 正式资格试验作废（599 / 922 不变）。** 物理 GPU 6 仅获准执行一次资格试验（仅共享 `/dev/kfd` 与 `renderD176`，GPU 7 只观察、未暴露）。HIP 冒烟及 `quant[293]` 两相真实分派、逐字节数值均过，但 RELEASE 后 Docker 已不见 worker，最终 KFD 清单及重读仍有该 PID，作用域投影残留 **2,097,152 B**，未闭合实时归属。精确清理、`die(0)` 和两次空闲后检不补足证明；不是超时，也不是重启或多卡授权。无重试、21 个波次均未启动、新增 **0**；累计 **585 仅过、14 仅差、0 混合、323 无合格分数**（172 波次键 + 57 本地余项 + 94 多 rank）。[结案、哈希一致的逐键台账、原始收据与后续授权门槛]（`raw-evidence:yakk-111-formal-20261126T083151Z-5LJlar2f/REPORT.md`，未随档发布）

**2026-11-26 07:43 UTC · 111 FLUX 重建后只读复核：NO-GO（599 / 922 不变）。** 07:43:23–07:43:26 UTC 实查 `node-111`：作业 `job-C` 正在运行，属 `operator`（UID `<operator-uid>`），调度截止 13:06:40 UTC，当时剩 19,397→19,394 秒。旧 FLUX 容器已移除；替代容器 07:35:47 UTC 启动，非特权，GPU 设备授权从整套 `/dev/dri` 改为仅 `rw` 的共享 `/dev/kfd` 和物理卡 0–5 的六个 render 节点（`renderD128/136/144/152/160/168`）。FLUX 启动日志已记录无可见性掩码时 HIP 枚举到这六卡，并在 07:41:16 UTC 记录训练第 400 步；本次未重跑。

物理卡 6/7 两次 SMI 和原始 sysfs 均为每卡 **297,766,912 B、0% 忙**，与 07:41 交接一致；比旧基线 298,442,752 B 每卡低 675,840 B，只是跨时段观测，不是容差或对历史差额的解释。未获可核验的全客户端平台强制隔离及不变基线，也无与部署驱动及 SMI 匹配、能精确对账的归属计数。未启动任何 YAKK GPU 诊断、资格试验或候选用例，新增验收键 **0**。[只读报告与原始收据]（`raw-evidence:yakk-111-flux-isolation-20261126T074152Z-Uf76wPMc/REPORT.md`，未随档发布）

<a id="node111-remaining-20261126"></a>

**2026-11-26 UTC · 111 余项双线结案（599 / 922，不新增键）。** 07:22 两次只读采样中，物理卡 6/7 均为 298,442,752 B、0% 忙；FLUX 仍映射整套 `/dev/dri` 和 `/dev/kfd`，观察到的 0–5 rank 范围不等于整卡隔离。未获平台强制租约，未启动诊断、资格试验或用例。CK 的 `dA/dB` 按角色分派验证仅在离线回放中通过对照，未重判旧数值或增加覆盖。[正式结案：323 个未决键、证据与重启前提]（`raw-evidence:yakk-remaining-111-20261126T071951Z-ArTqjuIN/REPORT.md`，未随档发布）

<a id="node111-environment-20261126"></a>

**2026-11-26 06:00 UTC · 111 环境验证更新（599 / 922 不变）。** 在新的试验目录使用同一份冻结清单，两个无设备容器连续通过，核实了实际挂载、Docker 与容器内进程对应、profiler 结束、`die(0)` 和精确移除。随后 GPU 6 资格试验进入 `GO`，同一 PID 出现在 Docker 两侧采样及 KFD 注册中，但两种板卡读数都比空闲基线高 28,672 B，KFD 的逐 PID 显存、队列和 SMI 映射当时均无法归属这部分差额。候选阶段未执行到可取证，强制退出不算正常收尾。精确清理后两卡两次回到空闲基线；`quant/293` 未启动。[连续通过、实机停止和双后检]（`raw-evidence:yakk-continue-20261126T032549Z-RljT2MgZ/environment-repeat-20261126T055907Z/operator/REPORT.md`，未随档发布）

**已定位的计数口径问题：** 公开 Linux 6.8.12 的整卡 TTM 显存统计与 KFD 逐进程分配量不是同一账目，ROCm SMI 与 sysfs 对整卡读数一致也不是第二份归属证明。这解释了为何不能无条件要求两账相等，但不证明这次差额来自驱动内部，也不排除采样时序。保持旧拒绝，不把 28,672 B 设为容差。下次先做不含候选分派的独立启动诊断，取得与实际内核构建匹配的按归属计数，或由平台证明整卡访问隔离及系统开销归属后再验收。[驱动源码、原样离线回放与后续诊断方案]（`raw-evidence:yakk-continue-20261126T032549Z-RljT2MgZ/environment-repeat-20261126T055907Z/driver-accounting/REPORT.md`，未随档发布）

**2026-11-26 05:53 UTC · 111 环境复核（599 / 922 不变）。** 作业 job-C 上实际启动了五个无加速器容器：CPU4、CPU6 的同容器进程归属、CPU 标记、正常退出和精确清理均有证据，但两次使用不同清单；夹在中间的 CPU5 因退出与 Docker `top` 审计竞态弃判，修复只在离线回放中击中该分支。未达到同一清单连续两过的门槛。没有启动物理卡资格试验或 `quant/293` 科学用例，没有新增契约键，也不推定 GPU PID 归属。[环境根因、逐次实证、哈希及剩余门槛]（`raw-evidence:yakk-continue-20261126T032549Z-RljT2MgZ/environment-20261126T051654Z-H0JOxWxM/REPORT.md`，未随档发布）

**2026-11-26 03:31 UTC · 111 单例资格试验在 GO 前停止（599 / 922 不变）。** 作业 job-C 当时仍有效、物理卡 6/7 空闲，但未能实时绑定容器内外的进程身份；没有运行用例，清理后两卡回到空闲底值，不算通过资格验证。[资源、停止与剩余键核验]（`raw-evidence:yakk-continue-20261126T032549Z-RljT2MgZ/REPORT.md`，未随档发布） · [CK 离线补证]（`raw-evidence:yakk-continue-20261126T032549Z-RljT2MgZ/ck/REPORT.md`，未随档发布）：旧分派符号保留 E5M2/E4M3，固定版本的 CK 内层源码却以左操作数格式处理两侧；未取得指令级证据，不新增实机覆盖。

**2026-11-26 · 111 续扫**：[当前台账]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/keys.json`，未随档发布） · [作业 job-C、物理卡 6/7 的逐批收据]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/REPORT.md`，未随档发布）。新本地提交 [`40561e9` 有限单点赋值]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/methods/READY.json`，未随档发布） 保留默认换位；CPU 对照能检出冻结缩放的错误。61 项 YAKK 通过；全套 109 过、14 跳过，唯一失败在改动前亦复现。原 `de8fa6ca` 在 GPU 6 上[已完成新方法的真实设备验收]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/original/gpu6/trial-generated-0-e1fc8k40/case-0/raw.json`，未随档发布）：两相各有[实测 HIP 量化核]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/original/gpu6/trial-generated-0-e1fc8k40/case-0/dispatch.json`，未随档发布），缩放 0.5→1，4,096 个载荷中 4,095 个按预期变化；单列，不是新普查键。另一构建 `25fb2df6` 的同例数值符合但无合格设备分派，非新通过、非新缺陷；两进程通信与 JAX 不能用单卡或模拟结果补数。

**111 · DENSE-CK-HYBRID-01（高严重度，真实数值违规）：** 在原版 Turbo 的 CK blockwise FP8 HYBRID 反向，BF16/FP16 外部输入均有限，dA 的 131072 个元素有 1024 个 NaN、dB 的 262144 个元素有 2048 个 NaN；两者首处 `[0,17]` 均应为 0。首测、独立冷进程及实参字节捕捉均重现。用实际 E4M3FN/E5M2 载荷与真实 FP32 缩放独立解码、FP64 相乘得到有限值；CK 返回的 NaN 已与公共梯度逐字节相同。相同外部输入的 CK 同格式及 Triton 混合格式对照均过；原生风格 SNR 也拒绝这些失败样本，不记为原判漏检。4 个契约键，非 4 个根因。[逐项证据、源码范围及真实分派/字节对照]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/triage/DENSE-CK-HYBRID.md`，未随档发布）。

**111 · GROUPED-01 同类扩展（高严重度，非 4 个新缺陷）：** tensorwise E5M2 / 混合 E4M3-E5M2，各配 BF16 / FP16 输出的分组 hipBLASLt 反向，空专家后 `dx[127,189]` 在独立冷容器均得 0 而非 1，`dw` 三项误差数均为 0。按分量记 4 个仅差 dgrad、4 个仅过 wgrad；[八份原始首测/重放、输入字节校验和独立 FP64 模型]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/triage/REPORT.md`，未随档发布）。

**上一轮闭合覆盖：302 / 922。** 026 的 GPU 6/7 续扫取得 108 个此前未裁决的完整契约键（106 个仅通过、2 个仅见差异）；累计 296 个仅通过、6 个仅见差异、620 个无合格结论。新差异中的一个是以下非 GEMM 问题；另一个为已知 GROUPED-01 扩展到 tensorwise E4M3→FP16 输入梯度。计键不计重放，不把自动生成的对照次数加到分母。[完整分族统计与两卡逐键证据](YAKK_GFX950_COVERAGE.md)

## NORM-FP4-01 · 2026-11-25 UTC · 融合残差 RMSNorm 的列向 MXFP4 输出丢失归一化与增益

在 026 的 GPU 7、未改动的 Primus-Turbo `de8fa6ca`，`rmsnorm_residual_fp4` 前向（BF16，256×256，`eps=0`，`skip_y_store=True`，缩放模式 0）首测与独立进程重放均出现列向错误。固定残差和为 1，仅将 `gamma[32]` 从 +1 改为 −1：行向值按预期从 +1 变为 −1，而列向 Hadamard 变换的非零直流系数 `[32,0]` 应从 +4 变为 −4，实测始终为 +4。这里比较的是解码后的实际值，不是字节拼装或负零。完整对照中，融合列向的全部 65,536 个解码系数都符合**未归一化的残差和**；非融合路径对正确的 `y` 量化则全部符合预期。行向、列向在代码中调用同一量化子程序，但只有行向传入了 `rstd*gamma` 的缩放因子。实际设备记录同时确认 Triton residual RMSNorm 和 FlyDSL 双向量化的计算分派。[首测、重放、独立解码和源码位置]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu7/TRIAGE.md`，未随档发布）

**发现与复核分开记账：** 最先报警的是原有固定探针；新通用生成器随后独立选择两组不同的 `gamma` 交换，分别预测两个列系数应反号。融合实现两次均未改变任何系数，非融合对照两次都只改变了预期两项。是同一缺陷，不是额外两个。没有跑完整上游测试或训练，不记为已证实的上游测试漏检。[自动选择的位置、观测、两种子的分派证据]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu7/GENERATED-FINDINGS.md`，未随档发布）

**通用能力交付：** `kernel-evals` 本地分支 `feat/yakk-reference-probes`、实测提交 `42a68230`。提供可信 CPU 参考、合法样本、可交换的浮点参数与误差界后，`generate_probe` 在调用候选前寻找可分辨的交换；`verify_pair` 用同一输入对检查基线、扰动和差值。SwiGLU、残差 RMSNorm、加权 MoE 回收、FP8 载荷与缩放、因果 GQA 五类各两个种子均取得真实 GPU 计算分派与数值通过。20 个离线注入错误均被拒绝，10 次所有交换均被禁用的对照全部在调用候选前弃判。正对照、注入故障、同一缺陷的投影均不增加普查键数。[软件提交与测试]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/feature-ready.json`，未随档发布） · [覆盖台账](YAKK_GFX950_COVERAGE.md)

## 历史基线：首次全库普查与定向研究

**2026-11-25 11:12 UTC 普查终止快照 → [Primus-Turbo gfx950 全族覆盖台账、逐项矩阵及未测清单](YAKK_GFX950_COVERAGE.md)。** 922 个源码候选契约中，194 个有设备分派和配对数值证据（190 个仅通过、4 个仅见差异），728 个尚无合格数值结论。1,717 个主用例仅启动 151 个；另有 48 个补测用例全部启动，3 项原生对照单列。6 个可重现差异用例与下面已知的 GROUPED-01 一致，不新增 6 个缺陷。11:06 UTC 因 KFD 归属无法证实而作废末批全部 11 个已启动用例，清理后 11:06:44 UTC 回到空闲基线；此后没有 GPU 启动或 pooled 资格验证。**并非扫完。**

以下为历史定向研究，保持各次实测日期与原统计单位，不与普查相加。

**截至 2026-11-25（UTC），确认 1 项高严重度漏检：Primus-Turbo 的 HIPBLASLT 分组 GEMM 前向在空专家之后取错权重。** 两项上游数值判据均通过，独立重放复现了错误；同一用例的 TRITON 路径及后续补测的 FlyDSL、CK 路径均未见违规。另有 HEIR P4 数值违规已被原判据捕获，不计为漏检；Attention 的跨后端联合判定仍弃判。

**记账约定：** 每项扫描用稳定 ID、UTC 日期和契约标识；同一扫描按后端或制品分行，记录版本/哈希、形状与探针、原判据与 YAKK 各自的结果、可复核的证据。首测与重放合并，不因重复请求或运行增加发现数。`未见违规` 只针对所列探针；`弃判` 表示证据不足，`未运行` 表示没有测量，均不算通过。只在未改动的候选通过原测试、契约差异又经独立复核时，才记为新漏检；各研究的阈值不可互换。

**覆盖口径（含 2026-11-25 补测）：4 类算子，9 条非参考候选路径。** Primus-Turbo 占 7 条：Grouped GEMM（4/4 个指定后端：HIPBLASLT、TRITON、FlyDSL、CK）、causal Attention（AITER、FlyDSL）、RMSNorm backward（Primus）；另 2 条是 HEIR dense GEMM 的 P2、P4 两份 ELF。计入单列受检的 RMSNorm PyTorch 参考，共 10 条主实测路径。SDPA 参考复核、故障注入、修复前后重建、重放和底层 dispatch 不重复计数。Grouped GEMM 首测只选 HIPBLASLT、TRITON，当时未测 FlyDSL 不表示 gfx950 不支持它。

## GROUPED-01 · 2026-11-25 · 空专家不应改变后续专家的权重索引

实测未修改的 `primus_turbo.pytorch.ops.grouped_gemm`，BF16 NT 静态前向，仅节点 026 的物理 MI355X 6。安装栈为 Primus-Turbo `0.6.1.dev4`（基线 `de8fa6ca7f4986334070d5ee62beee07552f8ad8`）、PyTorch `2.16.0a0+rocm10.2.0a20261020`、HIP `7.17.26416`，镜像 `sha256:f4b1482a67c4cab4dc03ee5d4ed924e414e2eb3967a07c5c41daea415f4f1daa`。上游测试形状 **(专家数, 平均行数, N, K)=(16,128,7168,2048)**，输出 `[2048,7168]`；宽度来自 DeepSeek-V3 专家下投影，16 个本地专家对应 EP16/TP1。路由、激活和权重均为构造数据，未采集训练流量。[来源与软件版本]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/SOURCE.md`，未随档发布）

A 用上游随机输入生成器（种子 42、43）。B 令专家 1 为空、专家 2 仅一行，probe 只把 `W[3,7167,2047]` 从 0 改为 `1/256`。A 和 B 均用原判据 `assert_close(ref, out, rtol=.01, atol=.01)` **且** SNR > 45 dB。C 只用 B 的两个输出，分别精确检查 base、probe 及差值的全部 14,680,064 个坐标，不额外调用候选。[冻结契约]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/PROTOCOL.md`，未随档发布）

| 强制后端（B base 设备分派） | 原判据：A42 / A43；B base / probe 的 SNR（dB） | C：base / probe / 差值错误数（每次） |
|---|---|---|
| [HIPBLASLT · 14 次矩阵乘及 1 次单行 split-K]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/operator-v2/trial-grouped-hKG6jEBM/HIPBLASLT.device.json`，未随档发布） | 全过：88.3214 / 87.9713；65.9247 / 65.9179 | **3,842 / 3,848 / 6：高严重度，确认漏检** |
| [TRITON · `_grouped_bf16_persistent_gemm_kernel`]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/operator-v2/trial-grouped-hKG6jEBM/TRITON.device.json`，未随档发布） | 全过：88.7700 / 87.5636；173.6055 / 173.6055 | **0 / 0 / 0**：本例未见违规 |

**见证：** 应在专家 3 的第 128、192、256 行（全局行号，从 0 起）、第 7167 列看到 `+1/256、−1/256、+1/256` 的差值；HIPBLASLT 在这三处均为 0，却在专家 4 的第 257、384、511 行出现这三个变化。空专家后的全部 14 个活跃专家均按 `W[g−1]` 而非 `W[g]` 计算。此例中单点误差小于 `.01`，每行 112 个正确的大幅值列又使总体 SNR 仍高于阈值。

[首测逐坐标复核]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/triage-primary.json`，未随档发布）和[独立重放]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/triage-replay.json`，未随档发布）：每个后端各自的四份候选输出均逐字节重现；CPU FP64 对整张输出的核算显示，HIPBLASLT 完全符合错位索引的预测，TRITON 及两份原生参考完全符合正确索引。Turbo 的 `hipblaslt_grouped_gemm.cu:216–217` 跳过空专家时，也跳过了第 242 行的权重指针推进，与结果相符。[原始失败的 CPU 复核]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/certificate/README.md`，未随档发布）未拦截指针；错位发生在 Turbo 组装权重参数的路径，不能据此断言厂商微内核算错。

**首测未运行：** CK、FlyDSL、默认选择、反向、其他形状或构建；不推断这些路径有错、可用或通过。仅确认所选的两项前向判据漏检，不声称整个上游测试套件均漏检，也未估计真实训练影响。[报告与 CPU/GPU 复现命令]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/REPORT.md`，未随档发布） · [分项结果]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/results.json`，未随档发布） · [证据哈希]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/EVIDENCE.sha256`，未随档发布）

**本地修复验证：红 → 绿（同一 GROUPED-01）。** 在上述 MI355X 和安装栈上，强制 HIPBLASLT，以长度 `[2,0,1,2]`、`K=128`、`N=64` 连调两次公开算子，仅将 `W[2,2,0]` 从 0 改为 `1/256`。差值只应在 `(2,2)` 非零。同一份 pytest [`test_empty_expert_preserves_weight_index`]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/inputs/test_grouped_gemm_hipblaslt.py`，未随档发布） 在四种条件下各执行一个用例，无跳过：

| 实际执行的原生实现 | 实测 pytest 结果 |
|---|---|
| [原安装包]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/raw/narrow-new-liVMwe8J/bundle/stock/pytest.log`，未随档发布）；[原版单编译单元（TU）重建]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/raw/narrow-new-liVMwe8J/bundle/old/pytest.log`，未随档发布） | **红**：各 1 failed（退出 1）；精确差值均错 3/320，报告的最大绝对误差为 `1/256`（坐标 `(2,2)`）。 |
| [修复版 TU，同编译参数和依赖]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/raw/narrow-new-liVMwe8J/bundle/new/pytest.log`，未随档发布）；[单独链接的 67 对象修复版开发 DSO]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/raw/dev-new-bSXCyrgs/bundle/pytest.log`，未随档发布） | **绿**：各 1 passed（退出 0），差值和 base 两项精确断言均通过。 |

生产形状的合成 B 在**配对 TU** 上重测：base / probe / 差值错误数由 **3,842 / 3,848 / 6 → 0 / 0 / 0**；两版的 base、probe 均通过原 `assert_close` 与 SNR 判据。另对 B base 作独立跟踪，两版各见 15 次真实 hipBLASLt 计算分派。开发 DSO 只跑了小回归，未复现历史导出符号指纹；没有重建发布版 wheel，也不代表上游已发布修复。[结果与绑定记录]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/results.json`，未随档发布） · [213 项校验和]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/SHA256SUMS`，未随档发布）

**源码与复现：** [本地工作树]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/Primus-Turbo/`，未随档发布）从上述基线按顺序叠加仅测试提交 `eb96c39d70319c94b7b9b396b06d2daab3303a7c`、仅修复提交 `8b3b08001cc58ff613f1d2aacdc76a23cd39a86d`。后者只改 `hipblaslt_grouped_gemm.cu`：三维权重按逻辑专家编号寻址，变 K 的紧排权重仍按 token 数推进。[两份补丁、哈希及独立安装下的 pytest 命令]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/PATCH.md`，未随档发布）。从[证据目录]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/`，未随档发布）运行 `sha256sum --strict -c SHA256SUMS` 可离线核验。仅在重新获准使用报告指定作业、板卡和镜像后，才可从该目录运行 `bash operator/go.sh narrow new` 重建配对 TU 并复现红绿；[报告]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/REPORT.md#reproduce`，未随档发布）另列 CPU 数值重放和开发 DSO 命令。原验证的容器与临时目录已清理；[07:37:16 UTC 的末次检查]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/operator/raw/dev-new-bSXCyrgs/post.log`，未随档发布）记录 GPU 6 已回到空闲显存基线，无映射 PID、显存分配或队列。

### GROUPED-01 补测 · 2026-11-25 UTC · 强制 FlyDSL、CK：此例均未见违规

沿用上述原安装包 `de8fa6ca7f4986334070d5ee62beee07552f8ad8`、静态 BF16 NT 前向 `(16,128,7168,2048)` 与 A/B/C 契约（未加载 HIPBLASLT 修复）。仅对 B base 跟踪所选后端的设备分派，四个用例另在无跟踪进程评分。下表按实际执行顺序记录；SNR 顺序为 A42 / A43、B base / probe，C 每张图均查 14,680,064 个坐标。

| 补测轮次、强制后端（设备跟踪） | 原判据：`assert_close`；A、B 的 SNR（dB） | C：base / probe / 差值错误数 |
|---|---|---|
| 1 · [FlyDSL]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-oPgglZyH/FLYDSL.device.json`，未随档发布） | 跟踪解析器弃判；未评分 | 未运行，不记为零 |
| 1 · [CK]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-oPgglZyH/CK.device.json`，未随档发布） | 4/4 通过；88.76996 / 87.56364；173.60548 / 173.60548 | 0 / 0 / 0 |
| 2 · [FlyDSL]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-ymV5AE5z/FLYDSL.device.json`，未随档发布） | 4/4 通过；88.76996 / 87.56364；173.60548 / 173.60548 | 0 / 0 / 0 |
| 2 · [CK 独立重复]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-ymV5AE5z/CK.device.json`，未随档发布） | 4/4 通过；88.76996 / 87.56364；173.60548 / 173.60548 | 0 / 0 / 0 |

首轮解析器拒绝了预期的 `torch.arange` 建表符号（分派 106）的命名空间，并非编译、内核运行或数值失败；CK 随后独立完成跟踪和评分。首次 FlyDSL 评分前，[解析器修订]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/TRACE-REPAIR.md`，未随档发布）锁定了经核对的全部 27 个符号及顺序，未改输入、阈值或 CK 跟踪判据。第二轮 FlyDSL 的分派 100–125 建表，126 执行 `kernel_grouped_nt_0`；两轮 CK 的分派 74 构造描述符，75 执行 `ck_tile::GroupedGemmKernel`。合计 **FlyDSL 1 次、CK 2 次独立数值试验**；没有需重放的数值分歧。

三个已评分结果均在第 7167 列的全局行 128、192、256 得到 `+1/256、−1/256、+1/256`，其余 14,680,061 个坐标无变化。[共同参考复核]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-ymV5AE5z/common.json`，未随档发布）确认第二轮四例的候选输出在后端间一致，原生参考在后端间也一致；[独立 CPU 审计]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/cpu-audit.json`，未随档发布）重算了 B 的精确预期。此结论仅限登记的前向用例，不改变 HIPBLASLT 的漏检与本地红绿验证，也不外推到其他路由、形状或反向。

**证据与复现：** [分项结果]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/results.json`，未随档发布） · [证据清单]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/EVIDENCE.sha256`，未随档发布） · [报告及复现命令]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/REPORT.md`，未随档发布）。在报告目录可用 `sha256sum -c EVIDENCE.sha256` 离线核验，按报告命令重建 `cpu-audit.json`、`results.json` 并逐字节比较。原试验只用作业 `job-B`、节点 026 的 MI355X 6；两次容器及私有临时目录已清理。[09:22:43 UTC 末检]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/trial-grouped-ymV5AE5z/post.log`，未随档发布）记录显存回到空闲基线，无映射 PID 或目标队列；不是当前授权，GPU 复现须重新获准。

## ATTN-01 · 2026-11-25 · 因果 GQA 前向

训练配置推导的单卡形状 B/S/Hq/Hkv/D = **4/8192/32/8/128**，非采集到的激活。BF16，物理 SBHD、逻辑 BSHD，无 dropout，无反向。A 为 seed 42 随机输入；B 在等 logits 上用局部 V 脉冲构造 base/probe。A、B 都与各自的 BF16 原生 SDPA 比完整输出，严格要求 SNR > 40 dB。C 复用 B 的输出：支持域外的差值须为零，支持域内按坐标允许两个 BF16 上侧 ULP。以下均为同一 MI355X 上的 v26.9 衍生栈，Turbo `de8fa6ca`、镜像 `sha256:f4b1482a…`（[软件锁]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/supplementary-v1/source-lock.json`，未随档发布））。

| 强制后端（设备分派证据） | A：SNR 首测 / 重放（dB） | B：base / probe（dB） | C：违规数 / 检查数（每次） |
|---|---:|---:|---:|
| [AITER 0.1.27 · `aiter::fmha_fwd_hd128_bf16_causal`]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/supplementary-v1/trial-study-D7NLSafY/AITER.trace.json`，未随档发布） | 59.4623 / 58.3060 | 180.2060 / 180.2060 | 0 / 134,217,728 |
| [FlyDSL 0.3.4.1 · `flash_attn_dualwave_swp_gfx950_kernel_0`]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/supplementary-v1/trial-study-D7NLSafY/FLYDSL.trace.json`，未随档发布） | 49.6438 / 49.9234 | 180.2060 / 180.2060 | 0 / 134,217,728 |

两次 B 的输出均与参考逐位一致。**跨后端 A/B/C 联合结论：两次均弃判。** 字节相同的 A 输入在不同进程得到不同的原生 SDPA 参考；重放时有 516,656 / 134,217,728 个数值不同。[首个差异 `[0,640,30,0]`]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/supplementary-v1/trial-study-mh5qWt9v/A.common-refs.json`，未随档发布）：两参考为 −0.1337890625 / −0.1357421875，两候选均为 −0.1337890625。原因未证实，不归为候选内核错误。[报告与复核方法]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/REPORT.md`，未随档发布） · [原始分项结果]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/results.json`，未随档发布）

**参考实现复核（不重跑候选，不改判）：** 在两个新进程中加载同一份留存 A 输入，只启用 PyTorch `FLASH_ATTENTION`，两次跟踪均观察到 `attn_fwd`，输出仍有 451,194 / 134,217,728 个数值不同。原试验未跟踪参考分派，不能据此确定当时的后端或根因；原联合判定保持弃判。[复核结果与跟踪记录]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/attention-closure/summary.json`，未随档发布）

**原提交 `728e15ff`（单列，未运行）：** 缺少已验证的 AITER 0.1.14.post1 / FlyDSL 0.2.4 编译栈；两个后端均未观察到分派，A、B、C 数值为空，不是零违规。不能用上表替代。[原版本阻塞证据]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/ORIGINAL.md`，未随档发布）

## GEMM-01 · 2026-11-20 · HEIR GEMM 的 K 尾项

MI355X，镜像 `sha256:082afc32…`；BF16 NT，M/N/K = **8192/576/7168**。每个原始 ELF 各运行 3 次：高抵消 `cancel0_e17`、全零 A 的 base，以及只把 `A[0,-1]` 改为 `1/16` 的 probe；后两次 W 相同，预期输出第 0 行增加 `1/256`，其余行为零。原数值门与 BF16 Torch `A @ W.T` 比，`atol=rtol=0.01`；YAKK 检查解析误差界及成对差值。[冻结契约]（`raw-evidence:yakk-shadow-20261120T0819Z-DSi15sCT/PLAN.md`，未随档发布） · [执行报告]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/REPORT.md`，未随档发布） · [完整哈希与结果]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/results.json`，未随档发布）

| 制品（原判记录；ELF SHA256 前缀） | 原数值门：高抵消；base/probe | YAKK：高抵消；base/probe 与差值 |
|---|---|---|
| [HEIR P2]（`raw-evidence:gfx950-heir-geomcopy-5d2e9b14/p5c-gpu1/runs/projection/result.json`，未随档发布） `9fdb2dd7586a` | 通过（`C[0,0]` 与参考均为 `7/512`）；均通过 | 弃判（界宽于分辨率）；均通过，未见尾项违规 |
| [HEIR P4]（`raw-evidence:gfx950-heir-geomcopy-5d2e9b14/p5c-gpu1/runs/projection-p4/result.json`，未随档发布） `757677848de4` | **原判已拒绝**；重放 `C[0,0]` 为 `7/256`，Torch 为 `7/512`，绝对差 `0.013671875`；base/probe 均通过 | 同样因误差界过宽弃判；稀疏对均通过。这是历史原判违规，**不是新漏检** |

[完整输出的判定与首元素见证]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/fixed/run.out`，未随档发布）。两制品共 6 次调用；未重新评分，也未改变原资格。256 MiB `HOME` 的受控复现是在参考矩阵乘阶段报 ENOSPC，候选分派为 0；更早的未插桩失败没有记录分派数。两者均不另计一次内核扫描。

## RMS-01 · 2026-11-20 · RMSNorm 反向的末行梯度

同一 MI355X 和 `082afc32…` 镜像；PyTorch `2.12.0+rocm10.0.0`，HIP `7.15.26333`。单个 BF16 **[64,1024]** 用例，保存的 FP32 `rsigma=1/32`。base 在首行末列给上游梯度 `1/128`，probe 在末行末列再加同一脉冲；按 BF16 舍入后的解析值逐元素检查 base 及 `probe−base` 的 `dx`、`dweight`。实现（`kernel-evals:kernel_evals/yakk_rmsnorm_bwd.py`，未随档发布）与[运行时校验清单]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/repo-files.sha256`，未随档发布）（检查器 `b4e13cc4…`，后端适配 `3afcf81d…`）。

| 实测路径 | 原任务判据 | YAKK 独立试验 |
|---|---|---|
| PyTorch `reference_bwd`，在 ROCm GPU 上执行的参考实现 | 未运行任务评测器 | `dx`、`dweight` 均通过；不是独立的生产融合内核 |
| Primus `primus.rmsnorm` → `rmsnorm_bwd_impl`，无回退 | 未运行任务评测器 | `dx`、`dweight` 均通过；此用例未见违规 |

[两条 CLI 的输出与退出码]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/rms/run.out`，未随档发布） · [复现命令]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/rms-cli.sh`，未随档发布） · [机器结果]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/results.json`，未随档发布）。这不是原任务通过的证据，也不是 RMSNorm 在任意输入上的误差界。

## 对照（不计入真实 ROCm 内核发现）

- [分组 GEMM 的人工输出对照]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/results.json`，未随档发布）：人为抹去一个目标或增加一次跨专家响应，两项原判据均过，C 的错误数均为 `(0,1,1)`。在 base/probe 同一坐标各加相同偏差时为 `(1,1,0)`，说明只查差值会遗漏共同错误。三种注入均未改动真实候选输出。

- [Attention 的缩小 CPU 对照]（`raw-evidence:yakk-attention-abc-20261124T082907Z-GhZFML8Y/REPORT.md`，未随档发布）：正确 FP64→BF16 对照在 C 上 0/32,768 违规；仅从克隆输出抹去尾响应，B 仍过、C 报 4 处。两边都平移锚点时相反：B 失败，C 因差值抵消而通过。
- [GEMM 输出克隆对照]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/fixed/run.out`，未随档发布）：人为减去尾项 `1/256`，原 `.01/.01` 仍过、解析值和成对差值均失败；无额外分派。RMSNorm 的 CPU 缺陷注入也仅说明检查器对所注入错误敏感，不是上表两条 GPU 路径的实测错误（[试验说明]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/REPORT.md`，未随档发布））。

## 2026-11-26 UTC · 111 DRAIN 后续离线结案

**新增验收键 0；仍为 599/922（585 仅过、14 仅差、0 混合，323 未决）。** 上次 `qualify-1` 仍作废：RELEASE 后 Docker 已不见 worker，KFD 四次清单仍有该 PID（2,097,152 B），GPU6 忙度 3% sysfs / 4% SMI；后来空闲不能追认。新 DRAIN 守卫与逐键收据校验仅通过离线回放/CPU 测试，未启动资格试验或波次。作业 `job-C` 在 08:49:43 UTC 只读查询时到期 `13:06:40 UTC`，不等于授权；旧授权已用完，新单次 GPU6 资格窗口未获批（GPU7 只作未暴露守卫）。172 个串行键仍缺实机资格、经审阅的波次执行器和原始收据；57 个本地余项仍缺对应 JAX 构建/FFI、FlyDSL 分派、AITER FP16 能力或 DeepEP 双卡生命周期；94 个多 rank 键仍缺隔离授权与真实拓扑收据。[离线结案、校验和及精确门槛]（`raw-evidence:yakk-kfd-drain-20261126T084821Z-8l7P4Qwm/REPORT.md`，未随档发布）

## 2026-11-27 UTC · 135 原构建开跑前 NO-GO（离线结案）

**135 无实机试验、无新收据、无新增键；原构建累计仍为 746/922（727 仅过、19 仅差、0 混合、0 暂定、176 无合格分数）。** 按完整契约键独立核对：冻结 599 + 111 波次 145（含两个同键 d64 RoPE 替代试验，不证明 d128）+ 波次外 Sparse MLA 前后向 2 + 135 的 0；135 CSV 与 111 canonical 逐字节一致（SHA-256 `80f13daa3da590cbf18e67fbfae8ac238097523e2fa72dbfaad92660b8952e81`）。保留历史作废，不把 CPU 排练、旧收据或替换镜像/ABI 并入本轮。覆盖页未改。

作业 `job-D` 在当时只读核对中绑定节点 135、物理 6/7（`renderD176`/`renderD184`），非后续授权。精确原镜像不在本地；父级 XFS 有余量不等于 Docker tmp 和 containerd content/tmp/snapshot 的实际挂载已获证明，授权 UID 无权遍历，故未拉取、未启动、两卡均未完成 guest smoke。02:48:36 UTC 只读末检见本轮标签容器数 0、两目标卡均 0% 忙度，不是试验后检。[独立结案、复现命令与哈希]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/REPORT.md`，未随档发布） · [实地预检]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/REPORT.md`，未随档发布） · [离线排练]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/stage/REPORT.md`，未随档发布）。

仍缺 **27 波次**（10 个仅选 `dw` 未证、4 个分派未证、9 个角色保留、4 个有界中止）、**55 其他本地**（51 个缺已证 ROCm PJRT/Primus FFI ABI，3 个未证 AITER FP16 CK 选择，1 个需双活卡公共 DeepEP 生命周期）、**94 个真实多 rank**（须另获隔离授权并验证拓扑、传输及逐 rank 收据）。新计分必须有当前实际物理设备/原构建与分派、独立的选定输出配对数值、确切 CID 正常清理；三个已排练槽位仍不具备这些证据。

## 2026-11-27 UTC · 135 原构建双卡续扫、dense CPU 发现后的离线结案

**771 → 777 / 922（758 仅过、19 仅差、0 混合、0 暂定、145 无合格分数；未扫完）。** 对[冻结的 771 overlay]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/live-20261127T030147Z/overlay.csv`，未随档发布）和[实际 922 行新 overlay]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/overlay.csv`，未随档发布）独立按完整源码契约键连接，校验 347 项捕获哈希并重放六个原始收据。仅六个原无分数的 Extra 键新增通过：同机物理 6/7 上两个真实 RCCL rank 的 `FP8AllToAll` 前向 E4M3 / 不量化、反向 E4M3 / E5M2 / 不量化（实际分派与逐元素 base/probe/远端差值），以及内置 DeepEP 公共 `Buffer.get_dispatch_layout`（真实 IPC 初始化/销毁及逐 rank 类型布局输出；不是 dispatch/combine）。失败诊断与作废不重判，无新差异、无替换构建分数。[实际设备结案]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/REPORT.md`，未随档发布） · [独立结案、收据与校验和]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/REPORT.md`，未随档发布）。

**145 = 89 分布式 + 54 其他本地（51 JAX ABI/FFI、3 AITER MXFP4 FP16 原形状选择）+ 2 dense 波次。** 已证 public Buffer 布局原属本地生命周期，未扣入原 94 分布式分母；分布式余项不因一次双卡通信自动合格。[同构建 dense CPU 收据]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/dense-evidence.json`，未随档发布）只证明 core 编译/链接；其映射失败，四个 dense 模块均未进入生成/编译，无 dense ABI、GPU 或数值结论，BF16/FP16 反向仍保留原裁决。此结案只读核验已有证据，不启动、不构建、不改存档或放宽验收门槛。

## 2026-11-27 UTC · 135 原构建双卡续扫的规范离线结案

**777 → 792 / 922（773 仅过、19 继承仅差、0 混合、0 暂定、130 无合格分数；未扫完）。** 本机只读重放 23 个原始双 rank 收据（先前 6、本轮提案 17），核对完整键与确切 CID，规范合并逐字节复现归档 CSV/JSON。[历史 794 执行方提案]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/next-peer-20261127T070433Z/overlay.csv`，未随档发布）原样保留，不是当前计分依据；只收录独立审计支持的 15 个原无分数键：内置 Buffer TURBO 同机 6、公共 TURBO MoE 7（含真实 VJP）、BF16/FP16 `IPC+aten.mm-pipeline` 2（2-D、dim 0，非 B8 或 tile）。冻结的 777/771 不变；自 771 共新增 21，无新差异，作废、暂存和 Ulysses 连接失败均不计分。[规范结案]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/REPORT.md`，未随档发布） · [922 行规范 CSV]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/overlay.csv`，未随档发布） · [独立审计]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/audit/REPORT.md`，未随档发布） · [逐族与余项要求](YAKK_GFX950_COVERAGE.md#node135-peer-canonical-20261127)。

**两项收尾正常仍无分：** `SymmetricMemory.barrier` 缺屏障前 peer 可见性与受控非对称到达，不能排除屏障前已可见；BF16 `fused_all_gather_matmul` 的连续化副本未记录原始 gathered 返回 `stride()`，正确逻辑值不能补该字段。已有默认禁用的 [TP rank 适配器]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/tp-next/fixture.py`，未随档发布）及 [CPU 检查与后续取证要求]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/tp-next/REPORT.md`，未随档发布）：无启动器、未集成，不是运行授权或补分。**130 = 74 分布式 + 56 本地**；两项保留均在 24 个同机双 rank 余项中，本地为 51 个 JAX runtime/FFI、3 个 AITER MXFP4 FP16 形状选择、2 个 dense AITER BF16/FP16 反向波次。

**调度终态与清理边界：** [归档记账]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/receipt/AUTH-OBSERVATIONS.txt`，未随档发布）记录节点 `node-135` 作业 `job-D` 为 `CANCELLED / AdminCancel`，退出 `143:0`，实际结束 **2026-11-27 08:56:08 UTC**（原计划 13:36:18 UTC）。[归档续扫收尾表]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/receipt/ARCHIVED-CLOSURE.tsv`，未随档发布）只证明各确切 CID 当时的作用域收尾：29 条中 28 条正常、首次 BF16 gather 非正常，末次正常后检 07:21:34.761 UTC（未计分的 scaled replicated）。没有作业取消后的最终实况清理见证；自有残留 CID、Docker 与作用域 GPU/KFD 状态未知，不宣告已清。此次只做本机离线核验与记账；不查询调度、不 SSH、不使用 GPU、不执行清理、不改存档。

## 2026-11-30 UTC · 133 原构建资格验证前 NO-GO（规范离线结案）

**新增合格键 0；仍为 792 / 922（773 仅过、19 继承仅差、0 混合、0 暂定）。** 实际 922 行原源码/规范 CSV、typed JSON 和 94 键分布式登记册按完整键独立连接，余项仍为原集合 **130 − 0 = 130（74 分布式 + 56 本地）**。重验归档的 23 个真实正常双 rank 收据（21 已纳入、2 保留），规范合并验 887 项双 rank 文件哈希且逐字节复现 135 CSV/JSON。133 无试验、无新 CID、无逐 rank 数值或计分 overlay；无 794 提案、历史 VOID 或暂存回填。两项 TP 保留均未有新原生采集：barrier 仍缺屏障前可见性与非对称到达；BF16 gather/mm 仍缺 B8/dim-1 返回张量的原始 stride 和对应原生分派。[133 规范结案与精确余项资源]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/REPORT.md`，未随档发布） · [设备报告]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/device/REPORT.md`，未随档发布） · [独立 TP 收据要求]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/review/REPORT.md`，未随档发布）。

**仅归档前检：** 133 作业 `job-E` 当时 RUNNING、计划结束 14:02:39 UTC，本轮保守截止 06:48:37 UTC；物理 6/7（`renderD176`/`renderD184`）双采样均无作用域忙度或 KFD 队列，03:00:47 UTC 自有标签无 CID。不是试验后检、全客户端隔离或后续授权。精确原 OCI index 与 amd64 member 均不在本地；Docker/containerd 实际写路径权限拒绝，父级余量未证暂存路径有保护储备之外的 ≥150 GB，未拉取、未触碰 FLUX。先由平台预置原镜像并另行授权同机独立双 gfx950 和私有 RCCL/HIP IPC，再验 stock ABI、可执行 scratch 与 JIT/跟踪上限；dense AITER CPU-only 发现另请无 GPU 设备授权的独立窗口。其他拓扑按精确键分别请求，不调度、不 SSH、不使用 GPU、不编译、不修改历史收据。

## 2026-11-30 UTC · 133 复检与 YAKK 探针修复（正式覆盖不变）

**03:06:22 UTC · 792 / 922 不变。** [新实查]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/lease/REPORT.md`，未随档发布）确认 133 当时仍为本人的 `job-E`，但 OCI index 和 amd64 member 仍未找到；没有启动容器或实机用例。需在有效授权窗口预置原镜像，再跑双卡资格验证与两项 TP 补测。

**YAKK 本地提交 `dd44cb4`（基于 `40561e9`）：** 复现独立复制让步长切片或非零存储偏移悄悄变成密集零偏移输入而误报通过；现在复制改变步长或偏移时弃判，不调用该阶段的候选。两项 CPU 回归由失败变通过，63 项 YAKK 测试通过；全套仍只有改动前后均复现的 DeepSeek FLOPs 失败。提交在独立本地工作树，未推送、未改历史评分。[修复、命令与结果]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/library.md`，未随档发布）

**纯 Ulysses E4M3 block64 两项仍无分：** [离线两 rank 校验]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/ulysses/REPORT.md`，未随档发布）补了独立 FP64 前向/VJP、远端与禁区响应及实际 FP8 payload / descale 见证，6 项 CPU 测试通过；该轮尚未采集原生双卡证据，无计分。

## 2026-11-30 UTC · 133 原构建双卡实测，中间裁定 799 / 922

原镜像已就位，物理卡 6/7 的真实双 rank RCCL 归约、双向 HIP IPC 和正常收尾通过非计分资格验证。之后 **7 个精确键**经独立原始回放纳入：3 个 B8 E4M3 scaled gather 布局、2 个 B8 Triton tile reduce-scatter（BF16/FP16）、2 个纯 Ulysses E4M3 block64 前向/反向。保留旧 19 个确认差异和所有旧 VOID；两项早期 TP 暂扣不变。累计 **780 仅过、19 仅差、123 未计分（67 分布式 + 56 本地）**。逐键实测和哈希、正常 CID 见证及精确剩余分组见[独立中间裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/INTERIM.md`，未随档发布）。此为运行中的中间切片，不宣告全部完成或所有资源已清理。

**133 原生 TP 冷复测 · 799 → 801 / 922。** 通过新的两个严格许可 CID 以及实测 ROCprofiler SDK 的事件/传输/流 operands，独立确认 `SymmetricMemory.barrier` 与 B8/dim-1 BF16 `fused_all_gather_matmul`。各 rank 的实际返回布局、完整独立数值、通信与正常收尾通过；旧两条暂扣采集不改。此前 7 键的冻结冷复测均通过，仅作复现。累计 **782 仅过、19 既有仅差、121 未计分（65 分布式 + 56 本地）**，无新确认差异。[独立原生 TP 裁定、哈希和逐键余项]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/REPORT.md`，未随档发布）。

**133 BF16 varlen Ulysses 前向 · 801 → 802 / 922。** 360 秒未完成的是 stock JIT，不是 GPU 数值故障；新有界 CID 中原模块在 688.2 秒构建并导入，两个真实 rank 和两阶段均有实际 CK Tile group-mode 以及前后两个 RCCL A2A。逐坐标核对 524,288 项，跨 rank 扰动和文档禁区通过；冻结输入与正常收尾通过。仅加 1 键，累计 **783 仅过、19 既有仅差、120 未计分（64 分布式 + 56 本地）**。配对反向未入此切片。[原始证据与独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-fwd/REPORT.md`，未随档发布）。

**YAKK 本地提交 `1cc1310`（基于 `dd44cb4`）：** 即使原 stride/offset 都保留，独立复制也会拆开同一阶段的共享底层存储，让只在真实 alias 上出错的 candidate 被误判通过。两个 base/probe 回归已从误报通过变为在该阶段调用前弃判；跨阶段复用同一 tensor 的非 alias 对照仍过。65 项 YAKK 测试通过；全套 113 过、14 跳过、同一个原有 DeepSeek FLOPs 失败。未推送，不涉及正式 GPU 分数。[复现、提交与测试]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/alias-guard.md`，未随档发布）。

**133 AITER 后续诊断，不计分。** BF16 与 FP16 dense backward 的原版 `mha_bwd` 均完成 162/162 个编译/链接步骤，并分别在无 GPU 容器加载；这只证明 loader ABI，不证明公开反向路径已在 GPU 分派。三个 MXFP4 FP16 键在实际安装的合并表中均无默认 CK 选项，落到仅支持 BF16 输出的 assembly；不覆盖 selector，也不运行替代。[精确 selector 收据]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/operator/aiter-next/mxfp4-selector-17cf87d23ea5558fe4f1d7802b1d7093/review-selector.log`，未随档发布） · [逐次诊断与 varlen VJP 记录]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/operator/aiter-next/checkpoint.json`，未随档发布）。

**133 BF16 varlen Ulysses 反向 · 802 → 803 / 922。** 修复只在发起线程采集的问题后，新的冻结 CID 捕捉到实际 autograd 工作线程、原版保存状态、两次真实 A2A 和四个 CK Tile 反向核；独立回放全部 786,432 个 dQ/dK/dV 元素，128 个远端 dV 坐标按预期方向变化，禁区为零，CID 正常收尾。只新增反向键，旧收据及前向计分不变。累计 **784 仅过、19 既有仅差、119 未计分（63 分布式 + 56 本地）**。[封存逐键裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-bwd/REPORT.md`，未随档发布）。

**两项本地 AITER causal backward 已备好独立取证，仍不计分。** 冻结的 BF16/FP16 wave 分别需 `mask` 版本；与双 rank dense Ulysses 的 `nmask` 版 JIT 不同，不能复用 DSO。新适配器复用原 wave 输入并独立核验实际保存状态、原生角色和完整梯度；8 项 CPU 测试通过，待以新 CID 实测。[本地两键取证]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/dense-local-prep/REPORT.md`，未随档发布）。

**133 dense BF16 Ulysses 前向及反向 · 803 → 805 / 922。** 保持原资源上限的新有界 CID 完成原版 nmask 前向 352/352 和反向 166/166 编译/链接步骤。两个方向各自按阶段捕捉到真实 RCCL 两次 A2A 与命名 CK Tile batch-mode 计算，反向使用匹配的真实保存状态。独立复算 524,288 个 BF16 元素，远端和禁区通过，CID 正常收尾。旧超时不补分，累计 **786 仅过、19 既有仅差、117 未计分（61 分布式 + 56 本地）**。[冻结逐键裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-bf16/REPORT.md`，未随档发布）。

**133 dense FP16 Ulysses 前向及反向 · 805 → 807 / 922。** 独立复核同一新 CID 的两个候选阶段，确认 FP16 原生 batch-mode CK、真实的前向保存状态以及按实际类型与地址匹配的 RCCL 二次 A2A。复算 524,288 个 FP16 元素；1,536 个前向坐标验证是真 FP16，不是 BF16 舍入。只新增两个键、CID 正常收尾，累计 **788 仅过、19 既有仅差、115 未计分（59 分布式 + 56 本地）**。[冻结逐键裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-fp16/REPORT.md`，未随档发布）。

**133 单卡 causal BF16 AITER 原版反向 · 807 → 808 / 922。** 新 CID 实测 `w19-05` mask JIT、真实前向保存状态与原生反向，原始 ROCpd 无 RCCL。冻结 wave 的 `group+1` 独立确定 head 5；保留旧比较器对原始输入的失败，只修正展开索引、不改数据或容差，786,432 梯度元素及差值精确通过。累计 **789 仅过、19 既有仅差、114 未计分（59 分布式 + 55 本地）**。[冻结逐键裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-bf16/REPORT.md`，未随档发布）。

**133 单卡 causal FP16 AITER 原版反向 · 808 → 809 / 922。** 新 CID 实测 `w19-08`、atomic0、FP16 专属 causal `mask` 模块、真实保存状态和原生反向，原始 ROCpd 无 RCCL。独立复算 786,432 个梯度元素及配对差值，精确通过；准备前向的 784 个坐标确认了 FP16 而非 BF16 舍入。两项本地 dense 反向波次均已补齐；累计 **790 仅过、19 既有仅差、113 未计分（59 分布式 + 54 本地）**。[冻结逐键裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-fp16/REPORT.md`，未随档发布）。

**133 全轮审核与 YAKK `1cc1310` 实机验收（单列）。** [全轮审计]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/CLOSEOUT.md`，未随档发布）确认 792 → 809，恰有 17 个新通过键、15 个正常收尾 CID、旧 19 差异不改；[113 个剩余完整键]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/RESIDUAL.tsv`，未随档发布）逐一注明前置资源和 ABI。GPU6 用提交 `1cc1310` 跑同一已知 32×128 BF16 tensorwise FP8 fixture，两相均有命名的原版 HIP 量化核。4095 个载荷码变化，`scale_inv` 0.5→1.0，完整输出与差值精确通过；新 CID 正常收尾、两次作用域后检通过，FLUX 映射不变。这是防误报补丁未破坏已知正确路线的实机回归，不是新普查键，也不代替已在 CPU 验证的 alias 负例。[实机回归与原始收据]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/operator/method-1cc1310-fixed/REPORT.md`，未随档发布）。

**本地 JAX 的 51 键准备完成（不计分）。** 21 个 HIP FFI 与 30 个 CK FFI 均有不依赖 Torch 的完整键参考和受控适配器；独立核对 102 个 base/probe CPU 场景，10 项 CPU 测试通过，无重叠或漏键。RMSNorm 反向还核实 `dgamma` 末级归约属于 XLA，不应期待第二个命名的 Primus HIP 核。未运行 JAX/Primus 或 GPU；需另行预置相容 gfx950 JAX/PJRT/CK-on Primus FFI，之后用一张获授权卡资格验证并逐键取证。正式覆盖仍 **809 / 922**。[取证包与复现]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/jax-prep-dbv3E2ys/REPORT.md`，未随档发布）。

**2026-12-01 UTC · 086 启动前阻断，新增 0 键。** 精确原镜像的本地查询两次未找到；本地 `jaxstack` 缺少可信构建出处，未运行。离线校验冻结证据及完整键后仍为 **809 / 922（790 仅过、19 既有仅差；113 未计分：59 分布式 + 54 本地，含 76 项 JAX）**。先核实或预置 ABI 匹配的 JAX 构建，再单独申请一张隔离卡做不计分资格验证；不改历史裁决，不宣告扫完。[独立结案与余项门槛]（`raw-evidence:yakk-086-20261201T023325Z-7yfiY5kM/REPORT.md`，未随档发布）。

**2026-12-01 UTC · 086 原镜像补证：新增 0 键。** 03:21 的精确 `verl-qat` digest/amd64 成员检查解除 02:35 的缺镜像阻断，不是 JAX 镜像到位。03:29 双进程 IPC 预检因私有 SHM 文件限额失败；03:30 有界重试核对 6/7 上的双向 cached/uncached HIP IPC 值、确切 CID 的 `die(0)`/销毁/缺席及双后检，仅属资格验证。源码将 718（BF16 MegaMoE Stage1 前向）列为首个 EP2 试验候选；未取得可计分的目标分派、输出和候选收尾。冻结 **809 / 922** 不变，无旧裁决回填。若优先单卡，先提供可核验的独立 JAX/CK/PJRT 构建；若跑 718，则须先单独核实双卡隔离、授权和原生 JIT/跟踪条件。[离线独立核对]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/REPORT.md`，未随档发布） · [覆盖增补](YAKK_GFX950_COVERAGE.md#node086-stock-followup-20261201)。
