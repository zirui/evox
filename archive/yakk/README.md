# YAKK：Primus-Turbo 正确性归档

这是只读历史快照。新扫描、逐键复验和最新覆盖结果在 [rocm-kernel-verifier 的 YAKK 台账](https://github.com/zirui/rocm-kernel-verifier/tree/main/docs/primus-yakk) 维护；历史通过数不代表新版本已验证。

在 MI355X（gfx950）上扫描了 [Primus-Turbo `de8fa6ca`](https://github.com/AMD-AGI/Primus-Turbo/commit/de8fa6ca7f4986334070d5ee62beee07552f8ad8)。截至 2026-12-01，**922 项中有 803 项通过、19 项确认差异、100 项未计分**。19 项差异归为三组，不是 19 个独立缺陷。

| 问题 | 涉及的公开算子 | 差异项 | 修复状态 |
|---|---|---:|---|
| [空专家后取错权重](#grouped-01) | `grouped_gemm`、`grouped_gemm_fp8` | 14 | 本地补丁在两组 BF16 NT 前向用例上通过 |
| [混合 FP8 反向产生 NaN](#dense-ck-hybrid-01) | `gemm_fp8` | 4 | 无已验证补丁 |
| [融合 RMSNorm 的 MXFP4 列向漏增益](#norm-fp4-01) | `rmsnorm_residual_fp4` | 1 | 无已验证补丁 |

YAKK 在同一用例中只改一个因素，分别检查改动前后的输出、两者的差值，以及不该变化的位置。下列差异均有原版构建的独立 GPU 重复观测，后来也用留存证据做了离线回放。

## GROUPED-01

**空专家不占输出行，但仍占一个权重槽。** 在 BF16 NT 前向用例中，把专家 1 留空，只将 `W[3,7167,2047]` 从 `0` 改为 `1/256`。预期专家 3 的三个输出会变化，实测变化却出现在专家 4 的输出里。实测输出与取错权重槽的模型完全一致，同输入的 Triton 对照正确。原来的 `assert_close` 和 SNR 判据仍通过，而 YAKK 的差值检查抓到了 6 个错误坐标。

原版 [`hipblaslt_grouped_gemm.cu`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu#L216-L242) 跳过空组时也跳过了权重指针更新。[本地补丁 `8b3b0800` 与回归测试](fixed/grouped-01/README.md) 改用逻辑专家编号取权重，保留变 K 路径原有的 token 步进。两组 BF16 NT 前向实测均由失败变为通过；**没有用修复版逐项验证其余精度、布局和反向变体**，也没有验证发布版。

## DENSE-CK-HYBRID-01

**输入全有限，CK 反向却返回 NaN。** 对 `gemm_fp8` 强制使用 CK blockwise HYBRID（E4M3/E5M2），只将上游梯度 `G[199,157]` 从 `1/128` 改为 `2/128`。BF16 和 FP16 用例都复现了 `dA` 与 `dB` 的非有限值；后续留存的字节确认每相分别有 **1,024 和 2,048 个 NaN**。用实际 FP8 字节和尺度做独立 FP64 重算，结果全有限。同格式 CK 和混合格式 Triton 对照通过，原 SNR 判据也拒绝了这些 NaN。

从原版 [`gemm_fp8.py`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/pytorch/ops/gemm_fp8.py#L429-L541) 到 [`ck_gemm.cpp`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/csrc/pytorch/gemm/ck_gemm.cpp#L49-L99)，入口区分了两侧的类型；固定版本的 [CK Tile 策略](https://github.com/ROCm/composable_kernel/blob/78ae3835a66d725dcf19b4e3877203e4e1aaf4a4/include/ck_tile/ops/gemm_quant/pipeline/gemm_abquant_pipeline_ag_bg_cr_policy.hpp#L42-L67) 则共用计算类型。把 E4M3FN 字节按 E5M2 解读能重现 NaN 分布，但尚不能据此认定是哪条指令出了错。下一步是核对两侧格式是否一直保留到计算阶段，再用原输入和同格式对照验证补丁。

## NORM-FP4-01

**行向响应了增益变化，列向没有。** 在 BF16 `256×256`、`skip_y_store=True` 的融合用例里，YAKK 只把 `gamma[32]` 从 `+1` 改成 `−1`。列向一个非零系数应从 `+4` 变为 `−4`，实际仍是 `+4`；行向和非融合对照都按预期变化。这直接证实了列向漏用 `gamma`，但该探针不能单独判定是否也漏用了 `rstd`。

原版 [`rmsnorm_residual_fp4`](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/pytorch/ops/normalization.py#L267-L311) 允许跳过 `y` 的写回，不是跳过归一化。[FlyDSL 行路径](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py#L702-L708) 传入了缩放参数，[列路径](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py#L872) 没有。候选修复是在列向 Hadamard 变换前应用 `rstd * gamma`，并增加一个只改 `rstd` 就能改变非零系数或尺度的对照。目前没有实测过的修复版。

## 专项复现（不计入上述 922 项）

[AMA-354：MXFP4 dGLU 在跨流 HBM 负载下写出错值](AMA-354.md)。在另一未修复版本 `25fb2df6` 上，两次单卡冷启动分别在第 685、762 次并发调用抓到首个坏字节；同一 kernel 的无负载、同流等量负载对照均未见差异。

## 查证与复现

- [19 项逐键索引](keys.tsv) · [正确性复核和复现命令](history/YAKK_CORRECTNESS_REVIEW.md)
- [历史扫描日志](history/YAKK_SCAN_LOG.md) · [覆盖台账](history/YAKK_GFX950_COVERAGE.md) · [未计分项待办](history/YAKK_TODO.md)

部分旧试验只保留了输出摘要，不能逐位复算当时的整张张量。历史文档里的 `raw-evidence:` 是原始证据的索引，原始数据未随仓库发布；内部路径、主机和作业信息以占位符或别名表示。
