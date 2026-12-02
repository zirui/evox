# YAKK · Primus-Turbo gfx950 正确性归档

范围：2026-12-01 UTC 冻结的 MI355X/gfx950 原版 [Primus-Turbo `de8fa6ca7f4986334070d5ee62beee07552f8ad8`](https://github.com/AMD-AGI/Primus-Turbo/commit/de8fa6ca7f4986334070d5ee62beee07552f8ad8)。**822/922 已计分：803 仅通过、19 仅差异、100 延后**（24 非 JAX、76 JAX）。[19 个完整键](keys.tsv)以冻结 overlay 的数据行号（不含表头）排序；`finding_id` 对应下文原实现文件。19 键有历史实机首测和独立重复，12 月 1 日又按留存证据离线复算，但不是 19 个唯一缺陷，也不是 19 个已修复的键。

YAKK 用可独立推算的结构化 **base/probe**：只改变一个预定因素，并分别检查两个绝对输出、`probe − base` 和不应响应的位置。对照、轨迹或 CPU 模型单独都不计分；历史实机负责执行与分派证据，CPU 只验证相应范围内的归档数值/字节与历史收尾。部分早期和固定用例只保留原始摘要而非全输出，不把后来的字节捕获、现代收尾标准或另一块卡的证据倒填给旧结果。BF16 ring 暂扣、历史非 Primus HEIR、验证器问题都不在 19 键内。

## GROUPED-01 · 空专家后错取权重（14 键）

**发现。** 强制 HIPBLASLT 的 BF16 NT 静态前向，合成生产形状（16 专家、2,048 行、N=7,168、K=2,048），令 g1 无 token，probe 只将 `W[3,7167,2047]` 从 0 改为 `1/256`。空专家不占输入/输出行，但保留权重槽；g3 三个指定输出应变化，实测变化跑到 g4。首测与独立实机重复中，完整输出对正确 W 的 base/probe/delta 错 **3,842/3,848/6**，对压紧 W 模型错 **0/0/0**；同输入 Triton 对照正确。同一对 HIPBLASLT 输出仍通过 `assert_close(.01,.01)` 与 `SNR >45 dB`，因为误差小且正确锚点占主导；不代表执行了全上游测试。14 个较小的普查键在历史 GPU 批次独立重复，CPU 从原始摘要复算 `out` 或 `dx` 错取 `W[1]` 而非 `W[2]` 的 **2/2/1** 违规；`dw` 不受该见证影响。小例没有完整观测输出，四个早期例也没有可逐位核验的外部输入。

**源码与修复。** 原版 [`csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu:216–242`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu#L216-L242) 在空组 `continue` 后跳过 B 指针步进。普通和 FP8 路线共用该包装层，不据此归咎厂商微内核。本地提交 `8b3b08001cc58ff613f1d2aacdc76a23cd39a86d` 对 rank-3 B 用逻辑专家 `i` 寻址，变 K 的 rank-2 B 仍按 token 步进；测试由仅测试提交 `eb96c39d70319c94b7b9b396b06d2daab3303a7c` 引入，在两边字节相同。

**只证实两个 BF16 NT 前向 fixture。** 配对编译单元旧→新：小例 `[2,0,1,2]`（K=128、N=64，`W[2,2,0]` 从 0 变为 `1/256`）精确错 **3/6/3→0/0/0**，相同 pytest 真的由数值失败变为通过；合成生产形状错 **3,842/3,848/6→0/0/0**。独立 CPU 核对两组旧/新全图；并非 TSV 中每个 fixture 都跑了修正版，包括 BF16 前向第 435 行的 NN fixture。FP16、FP8、NN、反向、wheel 等价和发布状态未证实。仅此组有[固定源码和同一回归测试](fixed/grouped-01/README.md)。

## DENSE-CK-HYBRID-01 · 混合 FP8 反向产生 NaN（4 键，未验证修复）

**发现。** 强制 CK 的公开 `gemm_fp8` VJP（blockwise HYBRID、NT、M=512/N=1024/K=256、无累加，BF16/FP16），固定稀疏有限 A/B，仅将 `G[199,157]` 从 `1/128` 改为 `2/128`。独立 FP64 从实际 FP8 编码/尺度重算，期望 dA/dB 全有限；两种 dtype 的历史首次和独立重复均有 dA **1024/1024/1024**、dB **2048/2048/2048** 个非有限或超预算（base/probe/delta）。第三次诊断实际字节确认每相及差值为相同数量 NaN、0 Inf，两个梯度 `(0,17)` 都是 NaN 而非 0；CK 返回和公开梯度字节一致。相同外部输入的 CK E5M2/E5M2 和 Triton HYBRID 正常，原生风格 SNR 拒绝这些 NaN。本次不把诊断字节归给首测/重复，也不宣称捕获了实际加载指令。

**源码方向与验收。** 原版 [`gemm_fp8.py:429–541`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/pytorch/ops/gemm_fp8.py#L429-L541) 生成不同 FP8 格式；[`gemm_fp8_impl.py:213–237`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/pytorch/kernels/gemm/gemm_fp8_impl.py#L213-L237) 的 `trans_c` 同时换操作数和尺度，[`ck_gemm.cpp:49–99`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/csrc/pytorch/gemm/ck_gemm.cpp#L49-L99) 分别按两输入 dtype 分派。Primus 的 [CK gitlink](https://github.com/AMD-AGI/Primus-Turbo/tree/de8fa6ca7f4986334070d5ee62beee07552f8ad8/3rdparty/composable_kernel) 精确为 [`78ae3835a66d725dcf19b4e3877203e4e1aaf4a4`](https://github.com/ROCm/composable_kernel/commit/78ae3835a66d725dcf19b4e3877203e4e1aaf4a4)。本地源码比较对象 `56c789e58f72aaf733b7715f1536be1ed33b69a1` 的公开 wrapper、实现和测试有变，gitlink 相同；这不说明任何二进制仍有错或已修。

对应 CK Tile [`ABQuantGrouped` 默认策略](https://github.com/ROCm/composable_kernel/blob/78ae3835a66d725dcf19b4e3877203e4e1aaf4a4/include/ck_tile/ops/gemm_quant/pipeline/gemm_abquant_pipeline_ag_bg_cr_policy.hpp#L42-L67) 与[暂存类型](https://github.com/ROCm/composable_kernel/blob/78ae3835a66d725dcf19b4e3877203e4e1aaf4a4/include/ck_tile/ops/gemm_quant/block/block_universal_gemm_as_aquant_bs_bquant_cr.hpp#L250-L274) 从左侧推导并共用计算类型；把实际 E4M3FN 码按 E5M2 解释可重现 NaN 掩码。入口符号有两种 dtype 不等于内部每边都正确；这里是源码和数据支持的诊断方向，不是实机指令级根因或厂商归责。候选方向是分别保留 A/B 类型贯穿暂存和 MFMA 选择，不改阈值。未来需在隔离冷执行中强制同 CK 路线、不回退，匹配 dA/dB 分派与实际加载对象；BF16/FP16 的 RRR/CRR 在同输入的 HYBRID、CK E4M3/E4M3、CK E5M2/E5M2 及 Triton HYBRID 对照下检查各相及 delta、零/非零见证和禁止区，逐元素与独立 FP64 预算比较，保留实际输入/尺度及输出字节。**无可归档的已验证补丁。**

## NORM-FP4-01 · MXFP4 列方向漏增益（1 键，未验证修复）

**发现。** BF16 `256×256` 的公开融合 `rmsnorm_residual_fp4`（`eps=0`、mode 0、`skip_y_store=True`）。契约对 `y=(x+r)·rstd·gamma` 返回行向及 Walsh RHT 列向 MXFP4。固定用例 178 的实机首测与独立冷重复均报列 packed `[32,0]` 实际 6/期望 7，列 payload 错 **32/1056/1024**、E8M0 错 **16/24/8**；残差与行向对照无违规。CPU 对另一次保留的真实列字节以独立 Walsh+E8M0+RNE 复算，两相完全匹配量化原始 `x+r`，并独立验证公开非融合量化在正确 `y` 上通过。符号探针令 `x+r=rstd=1`、只将 `gamma[32]:+1→−1`，行向正确变号，列 `[32,0]` 应 `+4→−4`、却停在 `+4`，scale 字节仍为 127。这个非零见证证明漏 gamma；只看这组的解码值与 scale 不能独立判定漏 rstd，完整 packed 比较和源码支持，但 signed zero 不计为功能错误。

**源码方向与验收。** 原版 [`normalization.py:267–311`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/pytorch/ops/normalization.py#L267-L311) 只授权跳过 BF16 `y` 写回。FlyDSL [`_rmsnorm_scales_col`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py#L559-L567) 已存在，但[列 `_finish_microblock`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py#L872) 未传，与[行路径](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py#L702-L708) 不同。候选方向是在列 RHT 前给每个元素应用匹配行/列的 `rstd*gamma`。重跑固定 base/probe/delta 和上述非零 gamma 符号对照；再固定 gamma、单独改变 rstd，要求某个非零系数或 E8M0 scale 可区分，防止量化掩盖。两相与独立模型及真实公开 unfused 对照核验列 payload/scale、行 payload/scale、残差和；确认实际融合分派、明确 `skip_y_store` 条件并用不融合/非归一化路径做负对照，不外推其他模式或训练。**无可归档的已验证补丁。**

## 历史文档与证据边界

[正确性复核](history/YAKK_CORRECTNESS_REVIEW.md) · [覆盖台账](history/YAKK_GFX950_COVERAGE.md) · [历史扫描日志](history/YAKK_SCAN_LOG.md) · [延后清单](history/YAKK_TODO.md)。历史文档保留原叙述、日期和裁定；其中 `raw-evidence:` 指原集群 `.evox-evox/` 下的可打印引用，**原始证据未随仓库发布**，不是可点击路径，也不是现行执行授权。绝对集群路径用占位符表示；完整主机名、作业号和操作者标识改用别名，包括证据引用中同样出现的标识。未脱敏的原始文档和收据留在本机。这里不包含模型张量、运行时二进制、原始日志或完整普查 CSV，原始收据和普查分数均不改动。本归档没有新 GPU 测量或上游修复。
