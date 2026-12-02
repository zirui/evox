# Primus-Turbo gfx950 全库覆盖台账（本机存档）

**2026-12-01 UTC · 822 / 922 冻结不变。** [19 键正确性复核与证据边界](YAKK_CORRECTNESS_REVIEW.md) · [全部 100 个未计分键的延后清单、前置条件与权限](YAKK_TODO.md)。

## 2026-12-01 UTC · 086 原构建 Ulysses×ring，当前 822 / 922

**822 / 922（89.15%）：803 仅过、19 既有仅差、100 未计分（46 分布式 + 54 本地）；非 JAX 822 / 846。** 仅新增目录数据行 16、19、20（FP16 VJP、BF16 前向、FP16 前向）。同机四个物理 gfx950 rank，A2A `(0,1)(2,3)` 和 ring `(0,2)(1,3)`，D128/GQA；复核两轴互传、BF16 V3 / FP16 CK 前向、FP16 V3 VJP 与两轮 FP32 dKV、逐值/差值和禁区、分键证据及两个正常 CID 收尾。行 15 BF16 VJP 正常收尾但 7/12 个 dQ 差值未过原门槛，最低 4.62025 dB；BF16 中间舍入模型和匹配的原生指令相容，不判通用内核缺陷、不放宽容差、不计分。早期尝试、资格试验和历史 D64 纯 A2A 仅作对照；09:35 的 086 终检只覆盖当时的作业和选定设备，不证明全局或当前状态。[独立裁定]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/keys.json`，未随档发布） · [100 个余项]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/RESIDUAL.tsv`，未随档发布）。

**优先 24 项非 JAX（3 本地 + 21 分布式），另 76 项 JAX 延后。** BF16 ring VJP 仍需四卡四进程的正交轴和原版 D128 V3 下的数值裁定；3 项本地 MXFP4 FP16 先需原构建默认 CK selector，再考虑单卡。ODC host 1 项需 host rocSHMEM 和私有对称堆（同机两 PE），GDA 9 项需匹配 rocSHMEM / GPU-direct fabric（两机各一 PE）；内置 Torch internode DeepEP 5 项需匹配 ABI、HIP IPC 和同索引 GPU-direct RDMA（两机各八 rank），外部 DeepEP 5 项先需独立 gfx950 DSO/ABI。JAX 另需匹配 ROCm/PJRT/jaxlib 和 CK-on typed Primus FFI。距全库 90% 仍差 8 个合格完整键。

<a id="node086-ep2-mxfp8-bwd-20261201"></a>

## 2026-12-01 UTC · 086 原构建，EP2 MegaMoE 十键补齐，819 / 922

**819 / 922（88.8%）：800 仅过、19 既有仅差、103 未计分（49 分布式 + 54 本地）。** 两个正常收尾的新 CID 新增 MXFP8 Stage2 和 Stage1 反向；独立复核了同一前向图的实际 packed 梯度状态、E4M3FN/E8M0 数值、84 个原生候选分派、真实本地路由负对照、FP32 courier 及回传梯度。Stage1 的返回 `dgate` 与按源 token 对齐的发送值逐位相同。至此全部 **10 个 MegaMoE 完整键**有实测 EP2 证据，不外推到 EP8。旧诊断、warmup 或阶段准备未计分。[独立裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/keys.json`，未随档发布） · [103 个剩余完整键]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/RESIDUAL.tsv`，未随档发布）。当前 `verl-qat` 缺 JAX/PJRT/Primus JAX FFI；其余待扫范围为 76 个 JAX、3 个 MXFP4 FP16 selector、5 个 Torch internode DeepEP、5 个外部 DeepEP、4 个 Ulysses×ring 和 10 个 ODC，不能用当前双卡原镜像替代。

<a id="node086-ep2-mxfp8-fwd-20261201"></a>

## 2026-12-01 UTC · 086 原构建、EP2 MXFP8 MegaMoE 前向 817 / 922

**817 / 922（88.6%）：798 仅过、19 既有仅差、105 未计分（51 分布式 + 54 本地）。** 两个正常 CID 新增 MXFP8 Stage1 和 Stage2 前向。真实双 rank 的 E4M3FN、E8M0、BF16/FP32 输出与保存数据按实际布局独立逐值通过，含真实本地路由负对照；两段标记内有对应的原生 FlyDSL 分派。Stage2 准备的 Stage1 与 warmup 不重复计分。[独立裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-forward/REPORT.md`，未随档发布） · [逐键 CSV]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-forward/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-forward/keys.json`，未随档发布）。

<a id="node086-ep2-bf16-bwd-20261201"></a>

## 2026-12-01 UTC · 086 原构建、EP2 BF16 MegaMoE 反向 815 / 922

**815 / 922（88.4%）：796 仅过、19 既有仅差、107 未计分（53 分布式 + 54 本地）。** Stage2、Stage1 和公开 monolithic 的三个 BF16 反向键各用一个正常收尾的新 CID。独立核对真实保存状态、跨 rank 梯度与远端回传、FP32 route gradient、完整梯度及实际本地路由负对照；确认 96 个原生候选分派，BF16 值精确，FP32 梯度相对误差低于 `1.177e-7`。候选与准备阶段分别标记，不重复计前向。[独立裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-vjp/REPORT.md`，未随档发布） · [逐键 CSV]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-vjp/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-vjp/keys.json`，未随档发布）。

<a id="node086-ep2-bf16-fwd-20261201"></a>

## 2026-12-01 UTC · 086 原构建、EP2 BF16 MegaMoE 前向 812 / 922

**812 / 922（88.1%）：793 仅过、19 既有仅差、110 未计分（56 分布式 + 54 本地）。** 新增 `fused_mega_moe_stage1`、`fused_mega_moe_stage2` 以及真实公开 `fused_mega_moe` 的三个 BF16 前向键。两张物理卡实际互传，按原生标记区分 staged/monolithic；完整输出、远端依赖、实际本地路由负对照与两个新 CID 的正常收尾均经独立复核。EP2 是源码支持的真实拓扑，不冒充上游 EP8 样例；之前的资格验证、旧失败和未发 MEASURE 的尝试都未计分。[独立裁定]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-forward/REPORT.md`，未随档发布） · [逐键 CSV]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-forward/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-forward/keys.json`，未随档发布）。

<a id="node086-stock-followup-20261201"></a>

## 2026-12-01 UTC · 086 原镜像就绪，双卡 IPC 资格验证不计分

**维持 809 / 922：790 仅过、19 既有仅差、113 未计分（59 分布式 + 54 本地，其中 76 项需 JAX）。** 03:21 的本地检查确认精确 `verl-qat` 原镜像及 amd64 成员，取代下方 02:35 的缺镜像快照。零设备收据核对原 Primus pin、三个 gitlink、FlyDSL 0.3.4.1，同时显示此 venv 未装 JAX/JAXLIB 和 Primus JAX `_C`；不推断另一个 `jaxstack` 的内容。GPU6/7 的同机双进程资格重试交换了真实 cached/uncached HIP IPC peer 值，且确切 CID 正常收尾；没有 MegaMoE 分派或新增契约。源审计给出 10 项条件 EP2 方案，首选 718（BF16 Stage1 前向）；未取得两 rank 的候选分派、独立全量值及确切收尾，不改冻结拓扑或计分。单卡最小前提仍是可信的独立 gfx950 JAX/PJRT/CK-on typed FFI 镜像，先无卡核验；718 须另行确认两张物理卡的访问隔离、限定授权及真实 JIT/跟踪能力。空闲读数不代替这些条件。[范围、原始收据及下一门槛]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/REPORT.md`，未随档发布）。

## 2026-12-01 UTC · 086 启动前阻断，覆盖不变

**仍为 809 / 922：790 仅过、19 既有仅差、113 未计分（59 分布式 + 54 本地，其中 76 项需 JAX）。** 086 两次本地元数据查询均找不到精确原镜像；本地 `jaxstack` 的身份已核对，但无可信的源码和 ABI 构建收据，不判定 JAX 缺失。执行方记录未启动；无合格新键、无 CSV/JSON 变更。归档 GPU6/7 前检不证明当前隔离或授权。最小下一步是预置或证明原源码 pin 的 gfx950 CK-on Primus typed JAX FFI 与匹配的 ROCm/PJRT，先无卡核验，再单独授权一张隔离卡做不计分的资格冒烟。[086 独立离线结案及逐拓扑门槛]（`raw-evidence:yakk-086-20261201T023325Z-7yfiY5kM/REPORT.md`，未随档发布）。

<a id="node133-local-aiter-fp16-20261130"></a>

## 2026-11-30 UTC · 133 原构建，单卡 causal FP16 AITER 反向 809 / 922

**809 / 922（87.7%）：790 仅过、19 既有仅差、113 未计分（59 分布式 + 54 本地）。** GPU6 上的新 CID 完成 `w19-08` 原版 FP16 causal `mask` 反向（atomic 标志 0），使用真实前向保存状态；两个阶段均有 `_Float16` CK Tile batch-mode 原生分派，原始 ROCpd 无 RCCL。786,432 个梯度元素与差值精确通过，784 个前向准备坐标确认 FP16 而非 BF16 舍入。仅新增 FP16 本地反向，至此两项本地 dense AITER 波次均已计分；CPU-only 与旧失败不补分。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-fp16/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-fp16/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-fp16/keys.json`，未随档发布）。

[133 全轮独立审计]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/CLOSEOUT.md`，未随档发布）确认：冻结的 792 基线上恰有 **17 键**在 **15 个正常收尾的 CID** 中新增通过，旧 19 差异与 VOID 不变。[113 个剩余精确键]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/RESIDUAL.tsv`，未随档发布）按实际后端、ABI 和拓扑分组；其中 76 项需 JAX，另有原安装的 3 项 MXFP4 FP16 默认 selector 缺项，以及需 ODC/DeepEP/MegaMoE 构建或超当前授权拓扑的条目。原镜像与双卡范围内的可运行待补键已扫完，不宣告 922 项全部完成。

[51 个本地 JAX 键的离线取证包]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/jax-prep-dbv3E2ys/REPORT.md`，未随档发布）已逐键核对：21 个 HIP FFI、30 个 CK FFI，无重叠或漏键；10 项 CPU 测试和 102 个 base/probe 场景通过，去除原参考侧 Torch 依赖。没有启动 JAX runtime 或实测原生分派；51 键仍全部未计分，需独立的原源码 pin gfx950 JAX/PJRT/CK 构建。

<a id="node133-local-aiter-bf16-20261130"></a>

## 2026-11-30 UTC · 133 原构建，单卡 causal BF16 AITER 反向 808 / 922

**808 / 922（87.6%）：789 仅过、19 既有仅差、114 未计分（59 分布式 + 55 本地）。** GPU6 上的新 CID 通过本地 `flash_attn_func` 的 `w19-05` 反向，原版 causal `mask` 前向产生真实保存状态，两阶段均有四个 BF16 CK Tile batch-mode 反向角色，原始 ROCpd 无 RCCL 调用。786,432 个梯度元素与配对差值精确符合；原误把 head 5 展开为 head 4 的比较器和失败日志保留，修正只来自冻结输入表达式，未改变容差。仅新增 BF16 本地反向，不从双 rank 或 CPU-only 继承。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-bf16/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-bf16/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/local-bf16/keys.json`，未随档发布）。

<a id="node133-aiter-dense-fp16-20261130"></a>

## 2026-11-30 UTC · 133 原构建，dense FP16 Ulysses 前向与反向 807 / 922

**807 / 922（87.5%）：788 仅过、19 既有仅差、115 未计分（59 分布式 + 56 本地）。** 两个 FP16 独立候选阶段分别证实 `_Float16` CK Tile batch-mode 前向、真实保存状态反向和两次实际 RCCL A2A。524,288 个输出和梯度元素经独立 FP64 参考复算；1,536 个前向坐标与 FP16 而非 BF16 舍入一致，远端响应和禁区均符合预期。仅新增两个 FP16 完整键，原 BF16 切片和旧诊断不变。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-fp16/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-fp16/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-fp16/keys.json`，未随档发布）。本地两项 causal 反向需自己的 `mask` 构建和实测收据，不从双 rank `nmask` 继承；随后已分别通过上方独立单卡裁定。

<a id="node133-aiter-dense-bf16-20261130"></a>

## 2026-11-30 UTC · 133 原构建，dense BF16 Ulysses 前向与反向 805 / 922

**805 / 922（87.3%）：786 仅过、19 既有仅差、117 未计分（61 分布式 + 56 本地）。** 新 CID 在 6/7 上完成两个独立候选阶段，分别核验命名的 CK Tile batch-mode 前向和真实保存状态的反向，均由两次实际 RCCL A2A 包围。独立回放共核对 **524,288 个** BF16 输出及梯度元素；远端响应和禁区通过。仅新增两个 BF16 完整键，反向准备的前向不重复计数，早期编译超时不补分。报告保留原始 trace 的亚微秒时间戳限制，不做性能结论。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-bf16/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-bf16/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/dense-bf16/keys.json`，未随档发布）。

<a id="node133-aiter-varlen-bwd-20261130"></a>

## 2026-11-30 UTC · 133 原构建，BF16 varlen Ulysses 反向 803 / 922

**803 / 922（87.1%）：784 仅过、19 既有仅差、119 未计分（63 分布式 + 56 本地）。** 使用真实匹配前向保存状态，独立核验两 rank、两阶段的 **786,432 个** BF16 dQ/dK/dV 元素及四个原生 CK Tile 反向分派，反向核位于两次按 autograd 引擎线程、指针和字节数匹配的真实 RCCL A2A 之间。128 个远端 dV 探针方向正确，所有预期的禁区响应为零。新 CID 正常收尾，仅新增反向精确键；前向不重复计数，旧编译超时和采集故障不补分。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-bwd/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-bwd/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-bwd/keys.json`，未随档发布）。

<a id="node133-aiter-varlen-fwd-20261130"></a>

## 2026-11-30 UTC · 133 原构建，BF16 varlen Ulysses 前向 802 / 922

**802 / 922（87.0%）：783 仅过、19 既有仅差、120 未计分（64 分布式 + 56 本地）。** 延长但保持有界的实际候选窗口后，原版 AITER 的 BF16 varlen 前向在 6/7 的两个 rank、两个阶段均执行原生 CK Tile group-mode，位于两次真实 RCCL A2A 之间。独立 FP64 参考复核 524,288 个输出坐标，确认跨 rank 响应及文档边界禁区；冻结证据和确切 CID 收尾核验通过。仅新增该前向完整键，其他 921 行保留；配对反向未在此切片计分。[独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-fwd/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-fwd/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/varlen-fwd/keys.json`，未随档发布）。

JAX 另需兼容环境，不阻塞 133 的 AITER 实测。[JAX 构建输入核验]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/JAX-BASE.md`，未随档发布）定位了原源码 pin 在上游成功 CI 使用的基础镜像及当前公开 digest；该镜像只是构建基座，不是已验证的 gfx950 Primus JAX 扩展。优先预置原 pin、匹配 PJRT/ROCm 和 gfx950 CK 的独立镜像，再以一张获授权卡验证 51 个本地键。

<a id="node133-stock-native-20261130"></a>

## 2026-11-30 UTC · 133 原构建，原生 TP 复测后 801 / 922

**801 / 922（86.9%）：782 仅过、19 既有仅差、121 未计分（65 分布式 + 56 本地）。** 在下方 799 中间切片上，独立核验两个新 CID，新增 `SymmetricMemory.barrier` 和 B8/dim-1 BF16 `fused_all_gather_matmul`。barrier 在两种到达顺序中实测原生 IPC、pad、事件 NotReady→Success 和延迟发布的完整值；gather/mm 实测原始返回 stride、两条 8,192 B peer copy、每 split 的信号与事件依赖及独立完整值。旧两条暂扣收据与 VOID 不改；此前七键的冻结冷复测均过，未重复计数。无新确认差异。[独立裁定与证据]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/REPORT.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/overlay.csv`，未随档发布） · [完整键及 CID 证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/keys.json`，未随档发布）。

<a id="node133-stock-interim-20261130"></a>

## 2026-11-30 UTC · 133 原镜像续扫，中间计分切片

**799 / 922（86.7%）：780 仅过、19 既有仅差，123 未计分（67 分布式 + 56 本地）。** 在 792 的基础上，独立复核纳入 7 个真实双 rank 契约：E4M3 B8 scaled gather 的 3 种 scale 布局，BF16/FP16 的 B8 Triton tile reduce-scatter，纯 Ulysses E4M3 block64 前向/反向。7 个完整键新增通过，915 行不变；无新增差异、无历史 VOID 回填。[中间独立裁定]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/INTERIM.md`，未随档发布） · [922 行 CSV]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/interim-overlay.csv`，未随档发布） · [完整键及证据 JSON]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/interim-keys.json`，未随档发布）。

133 的镜像缺失已解除，原构建双卡 RCCL/HIP IPC 资格验证已通过（不计分）。早期独立 barrier / BF16 gather-mm 采集有真实通信与正确数值，仍缺确切的原生 operands 证据，不在这 7 键里。[实机检查点]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/operator/REPORT.md`，未随档发布） · [暂扣原因]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/review/REPORT.md`，未随档发布）。下方 792 与缺镜像记录是历史切片，不是当前计分或阻断。

<a id="node133-no-go-20261130"></a>

## 2026-11-30 UTC · 133 补扫前置阻断（零新增）

**仍为 792 / 922：773 仅过、19 继承仅差、0 混合、0 暂定；130 未获合格分数（74 分布式 + 56 本地）。** 133 在原构建资格验证前停止：原 OCI index 和 linux/amd64 member 的本地查询均未找到，实际 Docker/containerd 暂存路径的空间门槛未证；未拉取、未启动、没有新 CID、逐 rank 输出或计分 overlay。按完整源码键连接 922 行及 94 键分布式登记册，确认余项集合完全未变（130 − 0）。`SymmetricMemory.barrier` 和 BF16 `fused_all_gather_matmul` 仍保留无分；历史 794 提案、作废及暂存结果不补分。下方 135 规范快照仍是最新计分依据。

[133 规范离线结案与逐拓扑/ABI 资源清单]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/REPORT.md`，未随档发布） · [设备阻断收据]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/device/REPORT.md`，未随档发布） · [独立 TP 后续取证]（`raw-evidence:yakk-133-20261130T024836Z-s9xQjiQg/review/REPORT.md`，未随档发布）。133 作业 `job-E` 与物理 6/7 双采样仅是归档前检，不构成当前授权、整机隔离或试验后检。最小下一步是由平台预置精确原镜像并重新授权同机双活 gfx950（两进程、真 HIP IPC、私有 RCCL），通过隔离与私有可执行 scratch/编译及跟踪容量检查后再取证；dense AITER 的原构建 CPU-only 发现须单独授权，不能用 GPU 窗口代替。

<a id="node135-peer-canonical-20261127"></a>

## 最新 · 2026-11-27 UTC · 135 原构建双卡续扫（离线结案）

**792 / 922（85.9%，未扫完）：773 仅过、19 仅差、0 混合、0 暂定、130 无合格分数。** 按冻结的 922 条源码契约及 94 键分布式登记册独立核对完整键。本机只读重放了 23 个双 rank 原始收据（先前 6 个、本轮提案 17 个）；规范合并校验 887 项双 rank 文件哈希并逐字节复现 CSV 和 JSON。以冻结的 **777** 为基线，仅 **15 个原无分数键**变为仅过；合计比 **771** 多 21 键。历史 794 执行方提案（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/next-peer-20261127T070433Z/overlay.csv`，未随档发布）未改、不作当前计分依据；原 19 个差异不变，无新差异或作废回填。早期继承结果按冻结记录承接，未全量重跑。

| 源码族 | 自 777 新增仅过 | 累计仅过 | 累计仅差 | 累计已证 / 候选 | 无合格分数 |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 271 | 4 | 275 / 278 | 3 |
| Grouped | 0 | 248 | 14 | 262 / 293 | 31 |
| Attention | 0 | 20 | 0 | 20 / 34 | 14 |
| Elementwise / 归约 | 0 | 29 | 1 | 30 / 32 | 2 |
| Quant | 0 | 150 | 0 | 150 / 168 | 18 |
| MoE | 7 | 31 | 0 | 31 / 71 | 40 |
| Extra | 8 | 24 | 0 | 24 / 46 | 22 |
| **合计** | **15** | **773** | **19** | **792 / 922** | **130** |

规范逐键 CSV（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/overlay.csv`，未随档发布） · 逐键裁决、完整 CID 和证据 JSON（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/keys.json`，未随档发布） · 规范结案（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/REPORT.md`，未随档发布） · 独立审计与逐键裁决（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/audit/REPORT.md`，未随档发布）。新增通过来自物理 GPU 6/7 两个真实 Torch/RCCL rank 的原构建私有 P2P/IPC：内置 Buffer TURBO 同机 6 键（BF16、FP8+scales 的 fresh/cached dispatch，BF16/FP32 combine）、公共 TURBO MoE 7 键（反向为真实 VJP）、BF16/FP16 `IPC+aten.mm-pipeline` matmul/reduce-scatter 2 键（实际见证为 2-D `(M,K,N)=(64,32,16)`、dim 0，不是登记的 B8 大例或 Triton tile）。不外推到其他形状、构建、外部 DeepEP、EP8、RDMA 或 Ulysses；暂存重放、超时和失败诊断不计分。

**两项保留无分，虽各有归档正常收尾：** 独立审计保留理由（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/audit/REPORT.md#material-conditional-admissions`，未随档发布）。

- `SymmetricMemory.barrier`：确有原生 IPC barrier、后读 peer 值及 workspace 重用，但缺屏障前 peer 可见性观测和受控非对称到达，不能排除写入在屏障前已可见。
- BF16 `fused_all_gather_matmul`：已有逻辑值及顺序，但采集保存的是连续化副本，缺实际 gathered 返回张量的原始 `stride()`；冻结契约要求值和 stride，离线重放无法补出。

两项的 后续 rank 适配器 `fixture.py`（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/tp-next/fixture.py`，未随档发布）已归档：barrier 准备延迟发布并互换早晚 rank 的时序见证，gather 准备 B8/dim-1 的返回值和原始 stride 见证。代码默认禁用、无启动器或集成；CPU 检查与原生证据要求（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/tp-next/REPORT.md`，未随档发布）不补分，也不构成运行授权。

**130 = 74 分布式 + 56 本地。** 分布式：24 同机双 rank 源码方案（含两项保留及 9 项另需 JAX ABI），1 个构建/拓扑未证的双 PE，4 个同机四卡，21 个严格跨机（9 个 rocSHMEM GDA/RDMA、12 个 DeepEP），9 个冷启动 JAX INPROC 八卡单进程，10 个最低规模未证的 MegaMoE EP8 参考，5 个构建/最低拓扑未证的外部 DeepEP。56 本地：51 个 JAX runtime/FFI（ROCm PJRT、`primus_turbo.jax._C` 及 typed FFI），3 个 AITER MXFP4 FP16 原构建形状选择（前向/dgrad/wgrad），2 个 AITER dense `flash_attn_func` BF16/FP16 反向波次。后一组同构建 CPU 诊断（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/dense-evidence.json`，未随档发布）只复现 core DSO 映射失败；未证 `noexec`、dense 分派或数值，不能以 varlen 替代。

**归档收尾不等于当前清理证明或授权。** 调度记账收据（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/receipt/AUTH-OBSERVATIONS.txt`，未随档发布）显示 `node-135` 作业 `job-D` 为 `CANCELLED / AdminCancel`，退出 `143:0`，实际结束 **2026-11-27 08:56:08 UTC**，不是原计划 13:36:18 UTC；随后队列为空，作业查询返回 not found。续扫确切 CID 收尾表（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/receipt/ARCHIVED-CLOSURE.tsv`，未随档发布）有 29 条历史记录：28 条正常、首次 BF16 gather 非正常；末次归档正常作用域后检为未计分的 scaled replicated 试验（07:21:34.761 UTC）。正常退出、销毁、缺席及作用域 GPU/KFD 双后检仅对各自归档 CID 和当时采样成立，不代表整机隔离；其后连接拒绝不是现场证明。取消后的自有残留 CID、Docker、GPU/KFD 状态未知，无最终实况清理见证。本次只读离线核对，不查询调度、不 SSH、不占用 GPU、不启动或清理。












## 历史 · 2026-11-27 UTC · 135 原构建双卡续扫（777 快照）

**777 / 922（84.3%，未扫完）：758 仅过、19 仅差、0 混合、0 暂定、145 无合格分数。** 将冻结的 771 键 overlay、922 条源码契约和新 overlay 按完整键独立连接：仅 Extra 的 **6 个原无分数键**变为仅过；其余 916 行的原字段不变，原 19 个差异及作废裁决不回填。新分数来自 GPU6/7 上两个真实 Torch/RCCL rank 的当次收据：5 个 `FP8AllToAll`（前向 E4M3 / 不量化，反向 E4M3 / E5M2 / 不量化）和 1 个内置公共 DeepEP `Buffer.get_dispatch_layout`。后者仅证双卡 IPC 生命周期和布局，不证 dispatch/combine 或专家数据移动。

| 源码族 | 本轮新增仅过 | 累计仅过 | 累计仅差 | 累计已证 / 候选 | 无合格分数 |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 271 | 4 | 275 / 278 | 3 |
| Grouped | 0 | 248 | 14 | 262 / 293 | 31 |
| Attention | 0 | 20 | 0 | 20 / 34 | 14 |
| Elementwise / 归约 | 0 | 29 | 1 | 30 / 32 | 2 |
| Quant | 0 | 150 | 0 | 150 / 168 | 18 |
| MoE | 0 | 24 | 0 | 24 / 71 | 47 |
| Extra | 6 | 16 | 0 | 16 / 46 | 30 |
| **合计** | **6** | **758** | **19** | **777 / 922** | **145** |

新逐键 CSV（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/overlay.csv`，未随档发布） · 收据 JSON（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/keys.json`，未随档发布） · 原始实测结案（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/REPORT.md`，未随档发布） · 独立核对、校验和与逐 rank 范围（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/REPORT.md`，未随档发布）。仅计同原构建、实际分派、全量 base/probe/差值或精确类型布局输出、确切 CID 正常收尾的记录；CPU 发现及失败诊断不计分。

**145 = 89 分布式 + 54 其他本地 + 2 dense 波次。** 分布式余项包括 39 个同机双 rank 源码方案（含 9 个仍缺 JAX ABI）、1 个未证构建的双 PE、25 个明确需要超出本机双卡的拓扑、9 个冷启动 JAX INPROC 八卡单进程、10 个最低规模未证的 MegaMoE、5 个外部 DeepEP ABI/拓扑未证键。其他本地为 51 个 JAX ABI/FFI 键和 3 个未证原形状选择的 AITER MXFP4 FP16 键。两项 AITER `flash_attn_func` BF16/FP16 反向仍无合格分数：同构建 CPU-only 发现（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/device/dense-evidence.json`，未随档发布）仅取得 core 编译/链接图，core 映射失败后无 dense 编译图、DSO/ABI、GPU 分派或梯度数值；未证明 `noexec` 根因，varlen 不能替代。此次只读核对收据，未启动试验或改变默认验收门槛。







<a id="node135-stock-coverage-20261127"></a>

## 历史 · 2026-11-27 05:56:19 UTC · 135 原构建结案（771 快照）

**771 / 922（83.6%，未扫完）：752 仅过、19 仅差、0 混合、0 暂定、151 无合格分数。** 按完整契约键连接候选目录、契约表和新旧 overlay；与 111 的 746 键快照相比，仅 **25 个原无分数的键**变为仅过。物理卡 6/7 的 23 个合格试验提供真实分派、所选输出的 base/probe/差值比较及确切 CID 正常收尾；两次资格试验、12 次作废和非所选输出不计分。分组 hipBLASLt 的 10 个新增键仅证 `dw`，不改判 `dx` 或整次调用；无新差异。

| 源码族 | 本轮新增仅过 | 累计仅过 | 累计仅差 | 累计已证 / 候选 | 无合格分数 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 4 | 271 | 4 | 275 / 278 | 3 |
| Grouped | 17 | 248 | 14 | 262 / 293 | 31 |
| Attention | 2 | 20 | 0 | 20 / 34 | 14 |
| Elementwise / 归约 | 0 | 29 | 1 | 30 / 32 | 2 |
| Quant | 2 | 150 | 0 | 150 / 168 | 18 |
| MoE | 0 | 24 | 0 | 24 / 71 | 47 |
| Extra | 0 | 10 | 0 | 10 / 46 | 36 |
| **合计** | **25** | **752** | **19** | **771 / 922** | **151** |

终局逐键 CSV（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/live-20261127T030147Z/overlay.csv`，未随档发布） · 逐键裁决、收据与未决 JSON（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/live-20261127T030147Z/keys.json`，未随档发布） · 实测存档（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/operator/live-20261127T030147Z/REPORT.md`，未随档发布） · 独立终局审计（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/canonical-live/REPORT.md`，未随档发布）。旧 135 开跑前 NO-GO（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/REPORT.md`，未随档发布） 仍是当时零启动、零新增的快照；历史裁决和 CSV 不回填。

**151 = 2 波次 + 55 其他本地 + 94 分布式：**

- **2 波次**：AITER dense `flash_attn_func` BF16/FP16 反向，分别在 420/1,400 秒上限内未完成前向准备 JIT；未取得反向分派或数值结论，不是永久不支持。需独立核验同一原构建的 dense 编译产物和 ABI；varlen 通过不能替代。dense AITER 离线报告（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/dense-aiter-next/REPORT.md`，未随档发布）。
- **55 其他本地**：51 个 JAX 键需单列 ABI 匹配环境，验证 `jax`/`jaxlib`、ROCm PJRT、gfx950 的 `primus_turbo.jax._C`、初始化及 typed FFI，并取得目标 CK/HIP 真实分派；3 个 AITER MXFP4 FP16 键在原版 gfx950 CK 选择表中无匹配原形状的 N/K 行，未证 FP16 路径，不能以覆写或 BF16 替代；1 个公共 DeepEP Buffer 布局需同机两张真实活跃 peer 卡、HIP IPC 及公共初始化/销毁，仍属本地账。
- **94 分布式全部未验**：逐键拓扑与 ABI（`raw-evidence:yakk-111-formal-20261126T083151Z-5LJlar2f/peers/peer_keys.csv`，未随档发布）。44 个有同机双卡双进程源码方案（含 9 个仍缺 ROCm PJRT/Primus FFI 的 JAX per-process），另 1 个双 PE 方案的 rocSHMEM 构建未证。25 个明确超出同机双卡：4 个需同机四卡的 A2A×ring，9 个需两主机各一卡及有效 rocSHMEM GDA/RDMA，12 个跨机 DeepEP 需两主机各八卡、连续 rank、同机 HIP IPC 与匹配的跨机传输。另 9 个冷启动 JAX INPROC 需同机八卡单进程；10 个 MegaMoE 只有 EP8 参考方案、最小规模未证，5 个外部 DeepEP 构建的 Buffer/Config/event ABI 与物理最低拓扑未证。peer 方案与约束（`raw-evidence:yakk-111-formal-20261126T083151Z-5LJlar2f/peers/PEERS.md`，未随档发布）。任何未来计分均须单独授权、确证隔离和逐 rank 实际传输、分派、独立配对数值及正常清理；单卡旁路或模拟不计分。

本次仅离线核对存档；不启动、不授予权限、不声称全库完成。










## 历史 111 结案 · 746 / 922（以下保留当时记录）

**最新 · 2026-11-26 UTC · 111 原构建：746 / 922（80.9%，未扫完）。** 与冻结的 599 键基线相比，新增 **142 个仅通过、5 个同键独立冷重放确认的差异**；累计 **727 仅过、19 仅差、0 混合、176 无合格分数**。仍按完整源码契约键去重，五个差异是同一已知 GROUPED-01 签名，不是五个新缺陷。新试验只记获准设备上的真实分派、逐分量配对数值和精确 CID 正常收尾；KFD 逐 PID 为遥测，旧作废不重判。

| 源码族 | 本轮新增仅过 / 确认差异 | 累计已证 / 候选 | 无合格分数 |
|---|---:|---:|---:|
| Dense | 32 / 0 | 271 / 278 | 7 |
| Grouped | 98 / 5 | 245 / 293 | 48 |
| Attention | 4 / 0 | 18 / 34 | 16 |
| Elementwise / 归约 | 2 / 0 | 30 / 32 | 2 |
| Quant | 5 / 0 | 148 / 168 | 20 |
| MoE | 0 / 0 | 24 / 71 | 47 |
| Extra | 1 / 0 | 10 / 46 | 36 |
| **合计** | **142 / 5** | **746 / 922** | **176** |

[完整 922 行逐键 CSV]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/canonical/overlay.csv`，未随档发布） · [带证据与续扫原因的 JSON]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/canonical/keys.json`，未随档发布） · [独立核对与逐族裁决]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/REPORT.md`，未随档发布）：以[波次逐键 CSV]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/operator/union-alternatives/overlay.csv`，未随档发布）的 **744**（选定用例 742，加 2 个同键 d64 RoPE 变体）再按 `key` 合并[两个波次外 Sparse MLA 通过键]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/leaf-run/keys.json`，未随档发布），不把重放或双卡资格试验算成额外键。余项 176 = 波次内 27（9 保留、14 未证、4 有限冷运行中断）+ 原 57 个波次外本地缺项中仍开 55（51 JAX、3 AITER FP16、1 需真实双卡生命周期的公共 DeepEP 布局）+ **94 个分布式键全部未证**。原 57 中两个 Sparse MLA 已在新试验补证；不将本地生命周期键计入 94。作业及 FXL0–5 未改；耗时是实验成本，不是性能。

## 历史 111 快照（保留原裁决）

**111 原构建实机快照：599 / 922**（2026-11-26T03:07:45Z；本轮新增 297 个完整键；累计仅过 585、仅差 14、混合 0、无合格分数 323）。[完整逐键 CSV]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/overlay.csv`，未随档发布）。生成器验收单列；未见全库完成。

**111 已安全硬停止，不是扫完。** 03:07:44.746 UTC，物理卡 6 的 KFD 仍把 176287744 B 计给 PID 3134150；此刻容器前后两次 PID 清单均无它，虽前几次可归属，也不能追认。该批 8 项全作废（7 个拟通过、1 个中断），未计任何新键；自有精确 CID/scratch 已清除，两卡复查回到空闲底值。剩余 323：165 个有真正未启动的本地完整用例，7 个仅剩作废后需新授权重跑，2 个仅分派未证，3 个能力未证，51 个本地 JAX、94 个需真实多 rank、1 个缺安全公共生命周期。[完整 111 结案、资源与校验]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/CLOSEOUT.md`，未随档发布） · [最终事件与收据]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/SERIAL3-STOP.md`，未随档发布） · [逐族及实机边界]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/SNAPSHOT.md`，未随档发布）。

**2026-11-26 UTC · 节点 111（作业 job-C）**：[当时逐键裁决与累计数]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/keys.json`，未随档发布） · [板卡与终止/复核记录]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/REPORT.md`，未随档发布）。现已在 111 恢复原 `de8fa6ca` 镜像。GPU 6 上[新生成器的真实设备验收]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/original/gpu6/trial-generated-0-e1fc8k40/case-0/dispatch.json`，未随档发布）确认两相的 HIP 量化计算与 0.5→1 的缩放响应；这不是新的普查契约。原构建起点为 302 / 922；仅计同构建、同完整契约、双相真实计算与配对数值，并须通过批次后检。另一个本地镜像 `25fb2df6` 的真实调用在 GPU 6 观测到 FP8 缩放 0.5→1，但 [Kineto 无设备核行，未获分派资格]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/serial/gpu6/trial-generated-0-66pFmr1R/case-0/result.json`，未随档发布），不增加任一构建的已证键。不把 922 当成新版本分母；[源码差异与 620 个旧未决键]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/audit/README.md`，未随档发布）。

**2026-11-25 026 双卡续扫：** 新授权窗口分别使用物理 GPU 6、7（各用例仍是单卡），两张卡的[量化 / Dense / Grouped 实测]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/REPORT.md`，未随档发布）及[归一化 / MoE 等实测]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu7/REPORT.md`，未随档发布）独立归档。本轮首次确认了一个非 GEMM 违规：[融合 RMSNorm 的列向 MXFP4 输出忽略增益]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu7/TRIAGE.md`，未随档发布）。[通用探针五族、双种子实测及故障对照]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu7/GENERATED-FINDINGS.md`，未随档发布）不额外累加源码契约。

### 累计覆盖：302 / 922（32.8%）

[当时可筛选的 922 行 CSV]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/overlay.csv`，未随档发布）；按原始完整契约键去重的[合并结果与证据]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/union.json`，未随档发布）。GPU 6 新增 86 键，GPU 7 新增 22 键；两者无重叠，均不在原有 194 键中。总计新增 **106 个仅通过、2 个仅见差异**。累计 **296 个仅通过、6 个仅见差异、0 个有过有差、620 个无合格结论**。六个差异键并非六个缺陷：一个是新确认的融合归一化问题，其余五个符合相同的空专家索引错误。本轮未回填历史安全作废批次。

| 源码归属族 | 本轮新增已验证键 | 累计已验证 / 候选 | 尚无结论 |
|---|---:|---:|---:|
| Dense | 18 | 66 / 278 | 212 |
| Grouped | 8 | 74 / 293 | 219 |
| Attention | 0 | 14 / 34 | 20 |
| Elementwise / 归约 | 13 | 28 / 32 | 4 |
| Quant | 56 | 87 / 168 | 81 |
| MoE | 9 | 24 / 71 | 47 |
| Extra | 4 | 9 / 46 | 37 |
| **合计** | **108** | **302 / 922** | **620** |

Attention 的新增键为 0，不等于没有实测 Attention：新生成的两组因果 GQA 探针取得真实 Gluon 分派，但没有据此增加新的源码契约。第二个新增差异键是 hipBLASLt tensorwise E4M3→FP16 的 grouped GEMM `dgrad`；两次独立容器均在 `dx[127,189]` 得到 0 而非 1，`dw` 未失败，按分量分开计。[逐项裁决]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/adjudications.json`，未随档发布）。GPU 7 已关闭队列；GPU 6 最后一批[节点端正常退出并完成后检]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/trial-quant-179-hrqRWRT3/post.log`，未随档发布），因此保留其 8 个新通过键。登录端随后超时（退出 124），没有重启，不把这次超时算作内核失败。未跑多卡通信或 JAX。

## 历史基线：首次普查终止时（下表及原始 CSV 冻结在该时点）

**截至 2026-11-25 11:12:35 UTC：普查已在共享板卡安全边界停止，目录没有跑完。** 在 922 个源码候选契约中，**194 个**至少有一项设备分派及配对数值均经验证：**190 个仅通过，4 个仅见差异，0 个混合**；另 **728 个没有合格数值结论**。这是本构建、所列输入及输出分量的结果，不是 190 个无缺陷内核。下文分别按源码契约、测试用例和历史问题记账。

**[下载可筛选的逐键索引（CSV，922 行）]（`kernel-evals:YAKK_GFX950_INDEX.csv`，未随档发布）**：按 `category`、`backend`、`direction`、`precision`、`outcome` 或 `blocker_category` 筛选。`primary_fixture_ids` 是主矩阵（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/matrix.json`，未随档发布）中完整契约的用例 ID（以分号分隔，含未启项），仅 `primary_pass_ids` / `primary_discrepant_ids` 表示该键已验证的主表分量；`supplemental_fixture_id` / `supplemental_status` 对照补矩阵（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/matrix-supplement.json`，未随档发布）。`blocker_evidence` 路径相对 CSV 所在目录；`outcome` 是主、补按精确键合并后的结论。

11:06 UTC，watchdog 无法证明目标 MI355X 上所有活跃 KFD PID/队列均归本次容器。末批选定 12 项，**11 项启动后全部作废**（包括 8 个拟通过、2 个拟分派未证、1 个中断），第 12 项未启动。仅移除本次确切容器及私有 scratch；**11:06:44 UTC** 板卡回到已知空闲基线，无目标映射 PID、分配或队列。这不证明曾有他人占用，也不恢复本批证据。此后**没有 GPU 启动，也没有 pooled 资格验证**。安全事件与前后检查（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/SAFETY-STOP.md`，未随档发布） · 终止快照（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/REPORT.md`，未随档发布） · 耗时与 JIT 成本（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/COSTS.md`，未随档发布）

**资源交接（2026-11-25 11:40:56 UTC，只读核对，不改变上述实验结果）：** `squeue` 对当前账户 `operator` 仅列出 job `job-B`，`scontrol` 确认它在 `node-026` 独占一节点八卡，到期 `13:44:02 UTC`。旧 job `job-A` 和当前账户在 `187` 上的作业查询均为空，**不得复用 `187/job-A` 历史启动参数**。在 `026` 经当前作业读取的两次采样中，SMI 0–5 为 100% 使用率、79% 已分配 VRAM；6、7 为 0%/0%（百分比），没有 PID 映射至这两卡。采样不等于新的安全运行窗口；续扫前仍须实时确认作业、卡的独占使用安排、原始 VRAM、KFD 分配和队列。此次未启动实验或申请新节点。

## 两个分母：源码列了什么，实机测了什么？

**源码契约**是 `族 / 框架 / 算子 / 方向 / 后端 / 精度` 的稳定 `key`。例如 dgrad、普通 wgrad 与写回 `main_grad` 分列；不是按 Python 别名、autotune 选择或物理 kernel 数计数。下表按**源码归属族**统计。「单卡」只表示拓扑允许（含仅本地布局），并非安装栈可执行；「非 JAX 单卡」再扣除缺少 JAX 的本地键，仍须满足构建、形状、分派与安全门。不能给未启动项推定实机资格。「已启」是主表或补表中至少有一个**指向完整契约**的用例启动（含启动后弃判），不要求候选已分派。

| 源码族 | 候选 | 需多 rank | 单卡 | 非 JAX 单卡 | 主表有完整用例 | 已启（主+补去重） | 已证仅过 | 已证仅差 | 无有效分数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 278 | 0 | 278 | 278 | 274 | 54 | 48 | 0 | 230 |
| grouped | 293 | 0 | 293 | 262 | 276 | 69 | 62 | 4 | 227 |
| attention | 34 | 12 | 22 | 22 | 22 | 20 | 14 | 0 | 20 |
| elementwise | 32 | 0 | 32 | 30 | 32 | 27 | 15 | 0 | 17 |
| quant | 168 | 0 | 168 | 150 | 140 | 43 | 31 | 0 | 137 |
| moe | 71 | 47 | 24 | 24 | 24 | 15 | 15 | 0 | 56 |
| extra | 46 | 35 | 11 | 11 | 10 | 5 | 5 | 0 | 41 |
| **合计** | **922** | **94** | **828** | **777** | **778** | **233** | **190** | **4** | **728** |

最初的 1,717 个主用例中，1,527 个有完整前端关联，27 个仅有关联实现，163 个不在候选契约分母内。922 键中 778 有完整主用例，144 没有（5 个仅有关联实现，139 个无关联）；后者分为 **94 个多 rank、50 个单卡规划缺项**。补表为其中 49 个单卡键编了 48 个用例（一个反向含两键）；第 50 个无安全公共生命周期。主表的 **156 个仅过 + 4 个仅差 = 160** 个已证键与补表新增的 **34** 个通过键不重叠。主表已启 184 键，补表另启 49 键；其余 689 键无完整用例启动。多选项/布局、跨族重叠、仅下层实现和重放不重复计键。完整关联与反连接说明（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/reconciliation/README.md`，未随档发布）

**测试用例**按**探针目录**计，不能与上表逐行相加（如 JAX 用例在 extra，JAX 契约归 grouped/elementwise/quant）。「非 JAX」是主表扣除已证缺依赖的整个 JAX 用例族后的单卡待测规模，**不是**获准启动数，也不是已证可运行数。「已启」是去重的用例 ID，不是进程数。「过/差」均有目标设备两相 compute 与对应数值检查；「仅数值」有通过的数值提案但缺少合格分派证据，不能记后端通过。

| 探针族（链接为静态清单） | 主用例 | 非 JAX | 已启 | 已证过/差 | 仅数值 | JIT 超时 | 启动后弃判 | 缺依赖未启 | 其余未启 | 补表已启：过/仅数值/弃 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dense（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/dense/inventory.json`，未随档发布） | 443 | 443 | 31 | 30/0 | 1 | 0 | 0 | 0 | 412 | 3：1/0/2 |
| grouped（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/grouped/inventory.json`，未随档发布） | 352 | 352 | 31 | 22/6 | 3 | 0 | 0 | 0 | 321 | 17：17/0/0 |
| attention（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/attention/inventory.json`，未随档发布） | 41 | 41 | 24 | 14/0 | 4 | 6 | 0 | 0 | 17 | 0 |
| elementwise（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/elementwise/inventory.json`，未随档发布） | 229 | 229 | 26 | 15/0 | 0 | 0 | 11 | 0 | 203 | 0 |
| quant（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/quant/inventory.json`，未随档发布） | 320 | 320 | 15 | 15/0 | 0 | 0 | 0 | 0 | 305 | 28：16/12/0 |
| moe（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/moe/inventory.json`，未随档发布） | 127 | 127 | 15 | 15/0 | 0 | 0 | 0 | 0 | 112 | 0 |
| extra（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/extra/inventory.json`，未随档发布） | 205 | 40 | 9 | 8/0 | 0 | 0 | 1 | 164 | 32 | 0 |
| **合计** | **1,717** | **1,552** | **151** | **119/6** | **8** | **6** | **12** | **164** | **1,402** | **48：34/12/2** |

- 主表：151 个 ID 启动（其中一个是 JAX 缺包见证），加 6 次独立差异重放共 **157 次启动**。125 个 ID 获有效配对分数，另 26 个启动后无分。另 164 个 JAX ID 只继承依赖门结果，未各自启动；其余 1,402 个未运行。6 次超时均为 AITER 冷 JIT 的 180 s 限额，不是错误输出。
- 补表（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/SUPPLEMENT.md`，未随档发布）单列：48/48 个用例启动；按 50 个原缺项键为 **34 过、12 分派未证、3 能力弃判、1 无安全用例**。两项 AITER MXFP4 FP16 用例涉及前向/dgrad/wgrad 三键，安装版没有足够证据证明 dtype 可用；不判永久不支持。12 项 quant 仅数值，其中 6 项 grouped FlyDSL cast/dual、6 项 gather+HIP，配对数值不能代替完整阶段的 compute 证明。
- **仅跟踪/仅原生**：只有调用名、HLO、准备核、标记或整场 trace，都不给配对分数；本次没有以「仅跟踪」计入的已证契约。单列的 3 个未修改上游原生对照（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/NATIVE.md`，未随档发布） 都属量化/聚集路径：两项 MXFP4 舍入对照通过（整场 61/151 个 dispatch，含准备及参考）；gather 对照因默认 `block_size=None` 不满足 `==32` 而在 gather 分派前停下，未比较输出。三项均非配对结果，也不是上游整套 pytest。

### 哪些算子、哪些后端拿到了分数？

下表仅列**已有完整契约分数**的算子及后端键数，非两列的任意组合。未出现的组合须回查逐键矩阵，不能解释为不支持或通过。

| 源码族 | 有已证键的算子 | 按后端拆分（下列为仅过，差异另外标出） |
|---|---|---|
| dense | `gemm`、`gemm_fp8`、`gemm_fp4`；不含 `mlp_fp4` | hipBLASLt 17、Triton 9、FlyDSL 8、CK 8、AITER 3、TURBO 3 |
| grouped | `grouped_gemm` 及其 FP8/FP4、`grouped_mlp_fp8`、`group_offs_from_lens` | Triton 31、FlyDSL 12、hipBLASLt **9 过另 4 差**、CK 8、HIP 1、`FLYDSL+grouped-dispatch` 组合 1 |
| attention | dense / varlen / FP8 flash attention、`sparse_mla_func`；不含 USP | Triton 4、FlyDSL 4、AITER 2、HipKittens 2、Gluon 2；普通 dense 的 gfx1250 Triton 路径不是这里的 FP8 Triton |
| elementwise | `geglu_with_probs`、`swiglu_with_probs`、`rmsnorm`、`rmsnorm_residual` | Triton 15；不能外推到融合 RoPE、cross entropy 或 FP4 组合 |
| quant | `quantize_fp8`、`quantize_fp8_with_trans`、`dequantize_fp8`、普通/分组 `quantize_fp4` 及其 `with_trans` | HIP 26、Triton 5；FlyDSL/gather 对照不能替代公共前端分派 |
| moe | `fused_group_topk_routing_with_aux_score`、`tokens_per_expert_to_mask`、`moe_permute`、`moe_unpermute` | Triton 11、TURBO 4；没有用本地子步骤验证完整 MegaMoE |
| extra | `weight_deosc_update`、`weight_deosc_close`、`weight_deosc_qdq` | HIP 5；没有用布局/暂存 helper 验证 DeepEP、TP 或 ODC 通信 |

## 728 个未决键分别差什么？

下表是**无有效分数的键**的互斥去向，便于安排补测。先保留任何已证数值键，再按下列原因归类；同键不同用例可能有不同处置，例如 attention 一个仅数值键另有超时，两项已过键也有超时变体。不要从键表反推超时用例数。「其他未测」为本地、非 JAX、非已知生命周期缺项且没有完整用例启动；不是硬件不支持。

| 源码族 | 多 rank 未测 | 本地 JAX 缺包 | 无安全用例 | 能力未证 | 仅数值 | 仅 JIT 超时 | 安全作废 | 其他未测 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 0 | 0 | 0 | 3 | 3 | 0 | 0 | 224 |
| grouped | 0 | 31 | 0 | 0 | 3 | 0 | 0 | 193 |
| attention | 12 | 0 | 0 | 0 | 4 | 2 | 0 | 2 |
| elementwise | 0 | 2 | 0 | 0 | 0 | 0 | 11 | 4 |
| quant | 0 | 18 | 0 | 0 | 12 | 0 | 0 | 107 |
| moe | 47 | 0 | 0 | 0 | 0 | 0 | 0 | 9 |
| extra | 35 | 0 | 1 | 0 | 0 | 0 | 0 | 5 |
| **合计** | **94** | **51** | **1** | **3** | **22** | **2** | **11** | **544** |

**惟一已知缺陷关系：[GROUPED-01 历史记录][history]。** 本轮 stock hipBLASLt 的 6 个差异用例在新进程中全部重现，落在 4 个键：`grouped_gemm` BF16/FP16 dgrad，及 `grouped_gemm_fp8` tensorwise E4M3→BF16 的 fwd/dgrad。空专家后的活跃专家输出或 `dx` 错误；例如 `group_lens=[127,0,1,128]` 时 `dx[127,189]` 为 0 而非 1。所查 `dw`/`main_grad` 分量未失败，故按分量计键而非把整个反向记错。坐标、错误数和峰值符合已知空专家权重索引错位；**不是 6 个新 bug**。部分原生风格判据也拒绝了这些输入，不能一概称为新漏检。6 组首次/重放与独立 FP64 裁决（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/TRIAGE.md`，未随档发布）

历史证据不回填上述分母：2026-11-25 的定向 GROUPED-01 在另一生产形状对 BF16 NT 静态前向测了 hipBLASLt/TRITON/FlyDSL/CK；后三者该例未见违规，本地红绿不等于 stock 已修复。当天 ATTN-01 各后端有分项证据，跨后端参考不一致，联合结论仍弃判，旧栈仍阻塞。2026-11-20 的 RMS-01 是另一栈的单例；HEIR P2/P4 不是 Turbo，P4 的违规已被原判捕获。历史「4 类、9 条非参考（Turbo 7）、含参考共 10 条主实测路径」是当时台账的单位，不能加到 194。[原版本、形状、时间及发现数][history]

## 查一行：身份、契约、版本、结论与证据

本轮统一版本：Primus-Turbo `de8fa6ca7f4986334070d5ee62beee07552f8ad8` / `0.6.1.dev4`；单张 MI355X gfx950，HIP `7.17.26416`、torch `2.16.0a0+rocm10.2.0a20261020`、amd-aiter `0.1.27`（非仓库建议的 `0.1.24.post1`）、flydsl `0.3.4.1`，镜像 `sha256:f4b1482a67c4cab4dc03ee5d4ed924e414e2eb3967a07c5c41daea415f4f1daa`。源文件内容指纹在源码版本索引（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/summary.json`，未随档发布），探针内容哈希随矩阵/包冻结；旧记录使用各自的软件锁。

| 要查的问题 | 机器可读行与查法 |
|---|---|
| 某入口是否存在，别名指向何处？ | 完整源码 catalog.csv（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/catalog.csv`，未随档发布）：按 `key` 查框架、算子、方向、后端、精度、`status/evidence/note`。1,000 行 = 922 候选 + 12 别名 + 48 内部 + 15 排除 + 3 源码映射未决；后四类不加入 922。源码审阅口径（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/README.md`，未随档发布）、全部文件（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/files.csv`，未随档发布）与注册表（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/registrations.csv`，未随档发布）分列。 |
| 是否有完整前端用例？ | contracts.csv（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/reconciliation/contracts.csv`，未随档发布） 给拓扑、构建要求、规划状态、原因和源码行；edges.csv（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/reconciliation/edges.csv`，未随档发布） 按 `probe_lane + case_id` 及冻结定义匹配 `key` 与 `checked_outputs`。全部用例（含分母外）（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/reconciliation/cases.csv`，未随档发布）、跨族重复键（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/inventory/reconciliation/cross_lane_overlap.csv`，未随档发布）保留全部关系。8 个键有跨族完整用例（如 deoscillation），不能重复计后端；封装 Linear、`grouped_dequantize_fp4`、默认选择或共享 lower kernel 也不是额外后端。 |
| 实际跑了谁、判据是什么？ | 主 matrix.json（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/matrix.json`，未随档发布） 的 `fixtures[]` 给 lane、稳定 ID、shape/dtype/layout/方向/后端、契约/判据文件及哈希、状态/原因、`frontend_keys` 和逐分量 `key_outcomes`；`contracts[]` 覆盖全部 922 键。沿 `attempts[].evidence`（相对实验根目录（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/`，未随档发布））查 `raw.json` 的 base/probe/差值、容差及见证，`dispatch.json` 的标记区间和符号，`result.json` 及批次前后检查。未启项不要求有 raw；旧包的准备/停批记录不能当候选启动。 |
| 无主表分数时去哪里？ | **还须查补 matrix-supplement.json（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/matrix-supplement.json`，未随档发布）**：`keys[].key → fixture/state/reason`、`fixtures[].case/attempts`；其 34 个新增通过不能从主表 `contracts[].outcome` 单独读出。原生结果查独立 native-summary.json（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/ops/native-summary.json`，未随档发布）；安全作废一律按终止矩阵而非作废前的临时分数。 |

## 仍不能回答什么；若将来重启，先做什么？

- **JAX ≠ PyTorch。** 165 个 JAX 主用例指向 51 个本地键；实机导入见证（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/ops/trial-extra-39-Lb9ZWUTS/case-39/raw.json`，未随档发布）在候选标记前即缺 `jax`。另有 25 个 JAX DeepEP 键属于上述 94 个多 rank 键。若另有批准且版本锁定的 JAX 栈，先证 ROCm PJRT、`primus_turbo.jax._C`、`initialize()`/FFI 与 gfx950 CK，再验目标 HLO、设备分派和数值；不可用 PyTorch 或 CPU 结果替代。
- **多卡/公共生命周期。** 94 键包括 12 USP、9 async-TP/对称内存、5 FP8AllToAll、10 MegaMoE、12 PyTorch MoE 派发/回收、11 内置 Buffer 派发/回收、25 JAX DeepEP、10 ODC；均未端到端运行。世界大小 1 的旁路、单卡 staging/本地布局或空 collective 均不验证通信。另一个本地 DeepEP 公共布局缺项（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/extra/gap-supplement/disposition.json`，未随档发布）需要安全初始化与销毁；原始 helper 有数值也不补这个键。需独立批准的真实 peer/IPC 或相应 RDMA/rocSHMEM 拓扑。
- **实现与特化。** 源码索引覆盖树中 598 个条目，含 406 个生产文件（253 个 `primus_turbo/`、153 个 `csrc/`）；43 个 BackendEntry、51 个 Python custom op、47 个 Torch schema、19 个 JAX FFI、77 个 pybind 注册不是实测。内部 helper、显式 CK 实例、模板/生成器、架构排除均可追溯，但未逐一运行；不穷举 JIT/autotune tile、厂商二进制、外部子模块、编译开关、layout/shape、舍入/SR/RHT 等组合。源码映射未决 3 行是 async-TP 厂商 dtype 范围及两种 MoE tuple 反向；不猜测支持。
- **下次验证顺序。** 当前只做离线复核。必须重新取得安全授权并能证明精确板卡归属，方可另开批次；旧作业不是授权。资源约束（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/resource.md`，未随档发布）、离线复核与重放前提（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/REPLAY.md`，未随档发布）。再冻结可区分真实 compute 的符号/阶段与足够 trace 容量，独立处理 AITER 能力/JIT 问题，按未测键优先、同输入复核；不要放宽旧阈值，也不要把新构建与本快照混算。逐文件核验：主哈希（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/ARTIFACTS.sha256`，未随档发布）、补表哈希（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/SUPPLEMENT.sha256`，未随档发布）、原生哈希（`raw-evidence:yakk-gfx950-census-20261125T093917Z-TSrJedRE/NATIVE.sha256`，未随档发布）。

[history]: YAKK_SCAN_LOG.md


































