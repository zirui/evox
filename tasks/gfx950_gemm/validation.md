# gfx950 HEIR 验证索引

完整历史记录（含失败、复测、源码身份）保存在 CRS 007：`/shared_nfs/zirui/code/evox/tasks/gfx950_gemm/validation.md`。以下结果各自绑定记录的源码、评测契约和产物；不自动为当前 checkout 或其他 workload 授予资格。设计取舍见 [ROCm 编译器主设计](../../rocm-compiler-plan.md)。

<a id="copy-window-proof"></a>

## Copy：实际 HSACO 的 Lean 顺序证书

证据根：`/shared_nfs/zirui/jobs/evox-cake-audit.gPfdDeUC/`。使用下节历史 `copy-positive` 正式结果的 `kernel.hsaco`，SHA-256 `f399d9cf4c4fa2e7b24e3648abacc584e11b0c9b5eb324f4ae0b7bf6d1d47592`，与归档 `artifact.json` 一致。上游 `rocm-lean-verify` 的原样 transfer importer 以 `unsupported: kernel descriptor` 退出 20；它的单 wave dword profile 不能直接处理 Evox 的循环 x4 copy。

[check_copy_window.py](check_copy_window.py) 从 ELF 的 loadable segments 提取 `heir_gemm` 和 descriptor（检查入口指向），不读反汇编文本。[CopyWindow.lean](CopyWindow.lean) 只接受该基本块的精确指令形式；复用 `RocmLeanVerify.ready_before_consume` 和 Evox 公理审计。Lean 检查 `[0x1658, 0x1680)` 的 40 字节：`global_load_dwordx4` 写入 `v[4:7]`，中间已识别的指令不会覆盖它，`global_store_dwordx4` 使用它，且前面至少有一个 VM zero drain。证明以进入此直线窗口、模型中的 in-wave order 和 VM zero-drain 语义为前提；**不证明实际入口可达、循环、EXEC/地址、内存安全或整个 copy 的 bitwise 正确性**。ELF 提取及 ISA 指令语义解释是可信边界。

| 同一 ELF 的字节对照 | 退出 | 证书 |
|---|---:|---|
| `baseline`：原始两个 VM waits | 0 | `baseline/proof.json`；`decoded` 无公理，`ready`/`order` 仅 `propext` / `Quot.sound` |
| `single_vm`：第二个 VM wait 替为 `s_nop 0` | 0 | `single_vm/proof.json`；不要求固定两个 waits |
| `wrong_counter`：两个 VM waits 换成 LGKM waits | 21 | 无；窗口可解码，但没有匹配的 VM zero drain |
| `wait_after_store` / `wrong_store_register`：保留 VM waits，但移动 store 或改数据寄存器 | 20 | 无；超出支持窗口，不是硬件 race 反例 |

`controls.json` 保存 ELF 文件内偏移、相对 word 改动、SHA、退出和证书状态。198 当时仍有 FLUX 占用六卡；这次只在既有分配上以无 GPU 可见设备的 CPU 步骤跑 pinned Lean，未派发任何修改的 ELF。此检查是独立的 post-judge replay，不是当前 judge 的准入 gate，没有新 GPU 成绩或整 kernel 证明。

```bash
# Python 3.11+ with pyelftools (replay used 0.33); pinned Linux x86-64 Lean 4.24.0.
# VERIFIER points to rocm-lean-verify at b2bf58e62ee286857ffc81200fb06f4730c83e35.
python3 tasks/gfx950_gemm/check_copy_window.py "$HSACO" "$NEW_EVIDENCE_DIR" \
  --lean "$LEAN_BIN" --verifier "$VERIFIER" --offset 0x58
```

<a id="primus-expressibility"></a>

## Primus：表达能力审计（只读回放）

同一证据根的 `corpus-final/` 保存 `replay-audit.py`、`corpus-checks.json` 和 `SHA256SUMS`。在仓库根执行 `PYTHONPATH=tasks/gfx950_gemm python3 "$EVIDENCE/corpus-final/replay-audit.py"`。本次不改 schema、emitter、核心或 judge，不把合成输入称为训练捕获。

- **Dense 对照：**归档 Projection `0003` 的 `(8192,576,7168)` HEIR 计划可检查、可发射；当前 emitter 生成的 HIP SHA 与原 judge `source_sha256` 一致，归档 HSACO hash 和 `heir_gemm.kd` dispatch 也核对过。这是已有 HEIR 路径的重放，不是对 Turbo/hipBLASLt 内部 schedule 的复刻。
- **真实 grouped 路径：**从 `yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/operator-new/` 取冻结 registration 与历史 `FLYDSL.device.json`。实机执行 `GroupedGEMMFlyDSLBackend.execute`：26 次 tile table setup 后派发 `kernel_grouped_nt_0`（672 workgroups × 512 threads，末次 dispatch 126）。从 Turbo `de8fa6ca` 提取的 BF16 源码 SHA 与 registration 的 `8ab9f786…` 一致；`build_m_tile_table` 产生 `(expert, first_row, valid_rows)`，kernel 用 expert 选 W、用 row/count 限制 A/C。在 DeepSeek-V3 规格派生的合成 `[127,0,1,…]` 中，空组后首项是 `(2,127,1)`，BF16 权重字节偏移 **58,720,256**，不是压缩后的 **29,360,128**；区分两者有 [GROUPED-01 实机负例](https://github.com/zirui/evox/blob/321163989ad16bcc5f23778711dd3d654c679530/archive/yakk/README.md#grouped-01)。归档未保留 FlyDSL JIT HSACO，故未核对其具体指令或把 tile-table setup 算成主 kernel 的 pipeline。
- **可重放的 schema6 缺口：**同样外部 `(M,N,K)=(2048,7168,2048)` 的单 W dense 代理能通过；真实 `W[16,7168,2048]` 拒绝为 `schema: buffer binding`，rank-2 tile table 的数据依赖寻址探针拒绝为 `expression: unsupported syntax`。另一个预取下一代 A 的最小探针在 `operation_count: loadA` 被拦住，说明当前表示连额外的下一代 load 都不能准入。它们是表达缺口，不是 LLVM lowering 缺陷或性能归因。

<a id="tile-view-mi355x"></a>

## 有界 tile view：单卡实机验收

`heir.check/emit(..., tile_views=...)` 对 BF16 MFMA 接受任务侧只读表 `[(packed_row, weight_row), …]`，每个 `blockIdx.y` 一项。A/C 共用 `packed_row`，其完整行 tile 必须无重叠、无遗漏地覆盖物理分配；W 用 `weight_row`，检查连续 `N` 行和 K 方向的访问都在分配内。表项可重排，允许不同 tile 复用 W；HEIR 不知道 expert 编号。未提供表时保留原 ABI 与地址生成；本地回放核对了历史 dense projection 和 copy 的 emitted HIP SHA，均不变。表不进 schema6 候选 JSON，也不接入现有 Lean/ranking judge。

[独立正确性 probe](tile_view_judge.py) 在 task 侧按逻辑专家编号建立 W view，分别 pad 各组的最后一个行 tile；空组不生成 tile，但保留 W slab。故意按非空组顺序压紧编号的对照由 task 在 dispatch 前拒绝，首个见证为 `group_owner: packed row 128: expected owner 2`。这是逻辑 packed 分配的 row 128；原未 pad 的逻辑行是 127。

CRS 198 单卡验收根：`/shared_nfs/zirui/jobs/evox-tile-views.HixOoLUU/attempt3/`。`gpu/result.json` 及各 `binding.json`、`kernel.hsaco`、`isa.txt` 给出产物和证据；单独挂载 card6 的 `renderD176` 与 `/dev/kfd`，容器确认只见 `0003:00:03.0` 的一张 MI355X。使用 pinned 现有镜像 ID `sha256:725f5efc888c852740ad08ac6c6b1f7048b9a74b16cb40d0f5b746c5e6efe0d4`、HIP 7.15.26333。每项跑两个 CPU 精确二项 dyadic oracle，比较全部物理输出（含零填充），检查 C guard 与获准的显式表未被修改：

| 路径 | 逻辑 / 物理 `(M,N,K)` | 实测 |
|---|---|---|
| dense 固定视图 | `(128,512,512)` / 同 | 2 次，0 mismatch |
| dense 反序表视图 | `(128,512,512)` / 同 | 2 次，0 mismatch |
| DeepSeek-V3 导出 MoE FFN down，15 个非空 / 16 个逻辑专家 | `(2048,7168,2048)` / `(2240,7168,2048)` | 2 次，0 mismatch；错 owner 表未派发 |

`attempt2` 的科学 probe 同样退出 0，但退出后的第一份利用率采样为 1%，未计为完整验收；`attempt3` 不改源码，进程退出 6 秒后独立取两次 postflight，card6 恢复 0% 与同样的原始 VRAM floor，各 PID 映射仍只在 FLUX 的 0–5。FLUX 的容器和启动时间始末相同，没有停训。`attempt3/launch.sh` 保留完整的 guard 和容器运行命令。

此结果验证代表性模型形状的合成 operator，不是完整 DeepSeek-V3 训练/推理、native masked tail、性能结论或新 Lean 证明；`machine_verified=false`。代际/流水线是独立候选，有可归因的实测证据再决定优化顺序。

<a id="primus-grouped-abi"></a>

## 真实 Primus grouped forward：ABI 配对与调度对照

[Grouped ABI probe](grouped_abi_judge.py) 在真实 `PrimusTurboGroupedLinear` 上运行 TP1、BF16 NT、no-bias、forward-only。原模块不改；只在候选调用内替换 `ops.grouped_gemm` 叶子，仍输出 `(logical_output, None)`。从原 Turbo Triton 叶子记录实际输入 `group_lens/group_offs`，候选由同一逻辑 A/W/lengths 构造受检表，经 pack → 加载已归档且哈希匹配的 HEIR ELF → unpack 返回逻辑输出。同一 ELF 用于两个 `M=2048,N=7168,K=2048` 的 16 专家分布：已有空专家/singleton（物理 2240 行）和新增 skew（2208 行）。输入是合成，不是训练 capture。候选与原模块分别过独立逐专家 PyTorch BF16 oracle；候选还与原模块直接比对。`atol=rtol=1e-2`，四组候选最大绝对误差均 `0.00390625`。核对了输入、权重、splits 未改；C1/C4 每个分布的输入/权重 SHA 和 native offsets 都一致。

证据根：`/shared_nfs/zirui/jobs/evox-grouped-abi.4sU8ODZq/final/`。198 card6 / `0003:00:03.0`，沿用上节镜像；Primus `e7c31f8c610296fa2164ab296cfa723c12bcf15c`、Megatron `d3528a21301db2d12e92912b3ec025dc8a2ed4d6`、镜像内 Turbo `0.4.1.dev51`，不是历史 YAKK 的 Turbo build。`c1-abi/` 与 `c4-abi/` 各有 `environment.json`、`result.json`、逐分布 `abi.json`、`timing.json`、两侧原始 trace。实际派发为 `_grouped_bf16_persistent_gemm_kernel.kd` 与 `heir_gemm.kd`，各一条主 kernel。`c4/` 保存 `tile_view_judge.py --columns 4` 发射的 HIP/HSACO/ISA 和空专家错表负控；C1 沿用已验证产物，不重标其身份。初试未给私有 JIT 临时目录执行权限，Triton 在派发前失败；后续仅让容器私有 `/tmp` 支持 JIT，不换参考路径。最终 `gpu.exit=0`，两次 postflight 回到 card6 原始空闲基线，六卡 FLUX 容器与启动时间始末相同。

每个 plan 与原模块交替测试，丢弃前三对，报告后十对同步整调用 wall median。分段结果来自另跑的显式串行采样，不能加总替代整调用；设备主核来自各臂一份独立 trace。C1 与 C4 **不是逐次交替对**，但在同一受控容器、同输入、同参考和测量协议完成。C4 仅使用既有 `column_tiles=4`，配套增加 B LDS extent、调整 grid X；不改 wave 数、算式、oracle 或 IR 语义。

| 输入分布 | C1 / C4 整调用 μs | 原 Primus/Triton 整调用 μs（C1 / C4 各自参考） | HEIR 主核 trace μs（C1 / C4） |
|---|---:|---:|---:|
| 空专家 | 671 / 456 | 235 / 227 | 482 / 275 |
| skew | 624 / 442 | 215 / 213 | 455 / 272 |

C4 仍约慢原模块 2.0–2.1×；C4 建表/pack/unpack 的分段中位数分别为空专家 **75/78/40 μs**、skew **75/61/37 μs**。主核仍最大，且**单独的主核**超过原模块整调用。暂不因 adapter 成本先造 native tail；先用同一探针检验核内瓶颈（例如结合 ISA 和 PMCs 区分重复搬运、全 drain 等待与 occupancy），再决定是否扩 LDS 代际/pipeline。此证据不归因到任何一项，也不宣称 C4 普遍最优、训练正确、正式 campaign score 或机器证明。

<a id="primus-p0-p1"></a>

## P0/P1：Primus corpus、C4 核内诊断与一次调度改进

证据根：`/shared_nfs/zirui/jobs/evox-heir-p0p1.d5wrYSPa/`。沿用上节的 Primus/Megatron commits、Turbo 0.4.1.dev51、镜像和 MI355X card6。运行命令、源快照、退出和 GPU 前/后检留在根下；只给新增容器一张卡。六卡 FLUX 容器 ID 和启动时间始末相同，未暂停训练。

**P0 corpus。** `p0-gluon/` 从真实 `PrimusTurboGroupedLinear` 原 Triton 叶子捕获了第三个分布 YAKK A43 的实际 offsets（16 专家、2048 逻辑行、2304 packed 行），并通过与原模块和独立 PyTorch 逐专家对照。另有真实 `PrimusTurboAttention` causal GQA（BF16 `[512,1,Q/KV=32/8,D=128]`）和 `PrimusTurboRMSNorm`（BF16 `[512,1,4096]`）的调度及独立 FP32 oracle；实际核名为 `gluon_attn_fwd_short_causal_classes.kd`、`rmsnorm_fwd_kernel.kd`。保留默认 AITER 依赖失败及 FlyDSL 拒绝 Hq/Hkv=4 的记录；把 Gluon 作为**显式选择的另一路径**，不补写失败，也不把它称为默认后端。这些是合成张量进入实际模块并捕获 runtime ABI/dispatch，不是训练流量，也尚未用 HEIR 替换 GQA 或 Norm。

**P0 C4 诊断。** `p0-retry/`、`p0-extra/` 的 `counter_collection.csv` 使用相同 shape/输入，与原 Triton 叶子配对采集。首试 profiler 写只读工作目录失败，舍弃；复测在独立可写目录，不用 PMC replay 作正式时延。空专家 / skew 的 per-dispatch 中位数如下（计数在 dispatch 范围，不是某条指令的归因）：

| 计数 | HEIR W2/C4 空专家 / skew | Triton 空专家 / skew |
|---|---:|---:|
| `SQ_INSTS_VMEM_RD` | 3.01M / 2.97M | 1.02M / 0.90M |
| `SQ_INSTS_LDS` | 8.03M / 7.91M | 2.92M / 2.58M |
| `TCC_READ_SECTORS_sum` | 189.6M / 185.6M | 47.9M / 41.6M |
| `SQ_LDS_BANK_CONFLICT` | 20.07M / 19.78M | 0 / 0 |

资源记录：HEIR 100 VGPR / 4 AccVGPR / 32 SGPR / 6144 B LDS、无 scratch；Triton 原始记录为 128 / 128 / 80 / 0 B LDS、无 scratch（`SQ_INSTS_LDS` 不等于 LDS 分配字节）。`SQ_WAIT_INST_ANY`/`SQ_WAIT_INST_LDS` 有原始记录，但 `SQ_WAIT_INST_VMEM` 未暴露、`SQ_LEVEL_WAVES` 返回零，不据此给出实际 occupancy 或 VM wait 主导结论。`p0-extra/debug.isa.txt` 由加 `-gline-tables-only` 重编得到，`.text` 与原 HSACO byte-for-byte 相同：`ga/gb` 的 vector loads 在 `0x1d14/0x1d40…0x1dc0`，`wv` 在 `0x1dcc/0x1dd0`，`sa/sb` 的 LDS stores 在 `0x1dd8/0x1de8…0x1e00`，`ra/rb` 的 LDS reads 在 `0x1cac…0x1ccc`。这些对应到同一符号的 PMC；没有 per-PC stall trace，不能把计数直接归因到这些地址。

**P1 只改变现有调度。** `p1/` 的四行带旋转 LDS swizzle 通过数值 gate，但冲突计数位级相同，三组均无整调用收益，不保留此 knob。`p1-wave/` 改为 W4/C4、保持 B 的单 wave producer 与列复用不变；更多 wave 共享 B，适配行 tile 取 64，LDS 6144→8192 B。`p1-confirm/` 用仓库探针 `--columns 4 --waves 4` 重建，HSACO SHA 与首次 W4 相同，并以 W4 先于 W2 的反序确认。检查两轮、两臂各分布的逻辑输入/权重 SHA 与捕获的 offsets 相同。两臂各自交替比较真实 Primus/Triton；W2 与 W4 不是逐次交替对，所以报告两轮方向和范围。

| 输入分布 | 整调用 μs：W2 → W4（正序 / 反序） | packed M：W2 → W4 |
|---|---:|---:|
| 空专家 / singleton | 460 → 448 / 464 → 450 | 2240 → 2432 |
| skew | 440 → 422 / 453 → 416 | 2208 → 2432 |
| YAKK A43 | 473 → 466 / 479 → 465 | 2304 → 2624 |

空专家 / skew 各自的 VMEM read 指令数约降 **28% / 27%**（W4 两分布同 grid，观测均为 2.18M）。W4 增加 padded 行，而且 LDS bank-conflict counter 仍高；不宣称冲突被解决。均通过独立 oracle 和原模块，两轮 W4 的整调用改善约 **1.5–8.2%**，仍约为原 Triton 的 2×；只保留实验 probe 的 `--waves 4`，不升为全局默认、正式 campaign score 或机器证明。P0 的证据支持优先处理可量化的重复搬运；仍不足以批准双缓冲或原生 tail 的 schema 扩展。

<a id="primus-p2-p4"></a>

## P2–P4：单卡 BF16 归约、训练梯度和 heldout 路由

证据根：`/shared_nfs/zirui/jobs/evox-heir-p2p4.I7EZIp7U/`，CRS 113 card6 (`0003:00:03.0`)，沿用 P0 的 Primus/Megatron pin 和镜像。各成功目录的 `launch.sh`、`gpu.exit`、`flux-before.log` / `flux-after.log` 及两份 postflight 验证实际只开放一张卡，结束回到原 VRAM floor；六卡 FLUX 未暂停。`reconciled/` 保存最终 marker 与同进程 kernel CSV 核对结果及 SHA；这些是 standalone 探针，不进入正式 campaign、没有机器证明或模型吞吐结论。

- **P2：有共同归约的两个 BF16 schedule。** [row_ir.py](row_ir.py) 用同一 FP32 wave shuffle 树和 workgroup LDS 合并降低 `square_sum → rms_scale`、`causal_prefix → dot_sum → online_max_sum`。仅支持有界操作序列；因果 GQA 一次处理一个 key，非 tiled 快路径。真实 Primus `PrimusTurboRMSNorm` 和 `PrimusTurboAttention` 只替换 operator seam，RMS H4096、GQA heads32/8×128；S=128/65，W=1/2，共 8 组，其各自参考及候选都通过独立 CPU FP32 oracle 转 BF16 后的 `rtol=atol=1e-2` 比较。`p2trace/` 保留生成 HIP、ELF、ISA、每组 plan 和 ROCTx/dispatch CSV。此前 Gluon 拒绝 B=2、一次 Gluon 参考 NaN、两次 Torch profiler 的缺失派发都保留原记录；合格观测使用 B=1 的 GQA，冻结同形状输入种子并改用 ROCprof marker 核对。不宣称参考缺陷已修复，也未覆盖 MLA、decode 或 paged KV。
- **P3：BF16 grouped backward 首个切片。** [primus_grouped_backward_judge.py](primus_grouped_backward_judge.py) 在真实 grouped layer 的叶子接一个 task-local autograd adapter；forward 仍用原 Turbo。用已有 dense HEIR contraction 做 dgrad 和 wgrad，逐非空专家把变长 token 段打包 / pad 后派发；不是原生变 K。两个 4-expert、128×128 的小形状分布均含空专家和非齐长段。原模块及候选 dgrad/wgrad 对 dyadic CPU oracle **逐元素精确**；两次把 BF16 wgrad 转 FP32 加入预置 `main_grad`，核对了初值、空专家不变、且不重复返回 weight grad。`p3/` 为每个普通 backward 记录 6 次 `heir_gemm` 与原生 dgrad/变 K wgrad；不是 Megatron 原生 fused-wgrad、分布式训练、optimizer 或 FP8 验收。
- **P4：冻结 heldout 及原路径回退。** `p4/` 的未见 S=73/B=2 RMSNorm、S=97/B=1 causal GQA 通过独立 oracle 并实际派发 HEIR；S=96/B=1 非因果 GQA 显式回退原 Gluon，两臂 kernel 名一致，没有 `heir_*`。因此只对这个三调用探针报告 2 个 HEIR、1 个 fallback。原参考标记范围设备时长总和 15.52 µs，其中 HEIR 覆盖的两例参考时间 9.60 µs，fallback 5.92 µs；不是模型覆盖率。两个 HEIR 试次设备侧约 **10.32 vs 3.16 µs**（RMSNorm）、**66.48 vs 6.44 µs**（GQA），仅是标记观测，不晋升也不改变默认后端。没有运行冻结全模型 recipe、比较固定搜索预算或提供吞吐结论；`model_coverage` 与 `model_throughput` 为 `null`。

复现实验用根下 `p2trace/launch.sh`、`p3/launch.sh`、`p4/launch.sh` 和相应只读源目录。已有 CSV 可独立重放：`python3 tasks/gfx950_gemm/primus_probe_coverage.py RESULT_JSON TRACE_DIR NEW_REPORT_JSON`。正式 rollout 前先降低 P2 两条路径的核内开销，并分别补 MLA/paged、生产训练和目标低精度格式；不开启未验证或退化的替换。

<a id="primus-llama32-production-baseline"></a>

## Primus Llama 3.2 1B：完整 recipe 基线与 RMSNorm shadow

证据根：`/shared_nfs/zirui/jobs/evox-heir-production.d3AKxfDO/`。所有观测都用 CRS 113 card6、单张 `0003:00:03.0` 的 MI355X，沿用 P2–P4 的 Primus/Megatron pin 与镜像。前后检与 FLUX 容器身份在各 run 单列保存；没有暂停六卡 FLUX。此次不改变默认后端或正式 campaign 资格。

- **P2 降低单算子开销。** 同一 heldout ABI/oracle 下，`forward2/` 的 vec8/W2 RMSNorm 将 H4096、S512 从 11.04 降到 4.48 µs（原 Turbo 约 3.76 µs）；D128 causal GQA S512 的值依次为逐 key 1037.49、KV16 324.28、Q16/KV32 MFMA 128.24 µs（原 Gluon 约 34.96 µs），取各自 marker 的设备时长。MFMA plan 明确采用 **BF16 概率**，分母仍是 FP32；使用原 oracle/tolerance，不把结果外推到任意数值输入。`transpose/` 的 V 预转置在把拷贝计入后无收益，不保留。`d64/` 按 Llama 3.2 1B 的 32/8 heads、D64、H2048 跑过实际 Primus row probes；S512 causal HEIR 100.36 µs、Gluon 11.24 µs，仍不能晋升。Gluon 是该探针参考，不是下面训练 recipe 的默认 attention。
- **P3 减少 dispatch。** `grad/` 的 `--batched` 用已检查的 tile views，把四个逻辑专家 one-shot pack，dgrad 和 wgrad 各调一次 HEIR。两组 backward 仍逐元素过同一 CPU oracle 及空专家 `main_grad` 不变检查；每个标记范围内的 `heir_gemm` 从 **6 → 2**，范围内设备时长约 **103 → 57–59 µs**（包括搬运）。仍固定物理 K，未验收原生变 K、生产 FP8 或 fused Megatron wgrad。
- **P4 完整原生模型基线。** 从 pin 取得 Primus MI355X Llama 3.2 1B BF16 recipe，冻结 TP1、S512、micro/global batch 1、mock tokens、无 checkpoint 写入。`model3/` 完成 4 个训练 step，loss 有限、无跳步或 NaN iteration。初次容器 hostname rendezvous 失败，之后用 loopback；dataset helper 用 pin 的真实 `helpers.cpp` 在私有目录编译，没有 stub 或源码替换。原 profiler 只产生空 trace，不作覆盖依据。`model-trace/` 用 ROCprof 与真实 `train_step` marker 配对，后 3 步各 **1006** 个 GPU dispatch、每步设备时长求和 **29.54–29.55 ms**，其中 HEIR 为 0；详细分母与哈希见 `baseline-dispatches.json`。这是合成输入的完整**训练 recipe**，不是预训练权重质量/吞吐结论；设备时长之和不是 step wall time。
- **P4 模型内 shadow。** `model-shadow/` 在相同训练 recipe 上仅对实际 `decoder.final_layernorm` 附加只读 probe。四个 `[512,1,2048]` 输入均各捕获一次 `heir_rms`、和真实 TE 输出的最大绝对误差均为 **0**；独立的 `shadow-dispatches.json` 核对同进程 marker 和派发。训练仍消费原生输出和原生 backward，融合 norm、其它 layer 和原 attention 未替换。这四个 shadow 调用**不计入生产覆盖率**。

当前拿到了真实模型的覆盖分母和一个可定位的模型内正确性用例，不代表完成覆盖。尚无经过成对模型级性能/收敛验收的 HEIR 替换。先缩小 D64 attention 与 RMSNorm 的差距并补对应 backward，再对独立模型/分布做正式候选—原生配对；MLA/paged KV、生产 MoE 训练与低精度仍单独验收。

<a id="primus-llama32-final-rms-pair"></a>

## Primus Llama 3.2 1B：final RMSNorm 实际训练替换配对

证据根：`/shared_nfs/zirui/jobs/evox-heir-llama-pair.G65Moxlb/`。仍用 CRS 113 card6、同一 pinned 镜像与 Primus/Megatron。沿用 Llama 3.2 1B TP1/BF16、S512、micro/global batch 1、mock tokens、四训练步且无 checkpoint 写入的 frozen recipe；两臂冻结配置、初始 final norm 权重、TE 扩展和 Megatron dataset helper SHA 一致。只替换实际 `decoder.final_layernorm`。训练**消费** HEIR forward 的输出，不再是 shadow；`save_inv_rms` 在原 vec8 归约中每行写一个 FP32 saved inverse RMS，backward 把它交给原生 TE `rmsnorm_bwd`，**不重算原生 forward、不新增 HEIR backward**。其他层、backward 和 optimizer 皆原样。该任务侧替换仅接受当前训练 ABI；默认仍走原生。

- `preflight/check/result.json`：S512、S73 与零输入 S17 的 HEIR 输出、saved inverse 和 `dx/dw` 对原生 TE 均通过，梯度另对独立 CPU FP64 公式。saved inverse 最大绝对差 **2.38e-7**，`dx` **0.001953125**、`dw` **0**。候选加载这个已经核对的 HSACO，不从另一个未审计的编译结果替换。
- `pair/`、`reverse/` 分别正序和反序运行原生/候选，均不采样，排除首步，仅报告三个热步的同步 `train_step` wall 中位数。每轮四步均有限、无跳步；候选四次 forward、四次原生 backward、零回退。两轮相同的最大 loss 差 **0.00024319**（门槛 `atol=0.001`）；grad norm 最大绝对差 **0.02216**，通过 `math.isclose(rel_tol=0.001, abs_tol=0.01)`。
- `attest-exact/` 单独运行候选，用 ROCTx + ROCprof 核对四个 step 根区间及各自 forward/backward 子区间，每步根区间有且仅有一次 `heir_rms`，对应 backward 子区间派发原生 `rmsnorm_bwd_tuned_kernel` + `rmsnorm_bwd_finalize_tuned_kernel`。早期 `attest/` 的子区间混入前序异步 dispatch，仅保留原始记录；精确复测只改采样模式的区间前同步，不用于计时。

| 顺序 | 原生热步 ms | 候选热步 ms | 候选 / 原生 |
|---|---:|---:|---:|
| 原生先 | 47.038 | 46.557 | 0.990 |
| 候选先 | 49.400 | 47.802 | 0.968 |

两轮均在 `1.05×` 小规模步时门内；样本量仅每臂三热步，**不声称模型提速或生产非退化结论**。可独立运行 `python3 tasks/gfx950_gemm/primus_model_rms_gate.py REFERENCE_JSON CANDIDATE_JSON PROFILED_CANDIDATE_JSON TRACE_DIR NEW_REPORT_JSON`；`checked/` 保留从原始证据重建的两份 gate。scope 仅一个 module，稳态 marker 下每步 1006 个 GPU dispatch 中替换一次 forward，**不是模型覆盖率或完整机器证明**。`production_eligible=false`：仍需独立输入/seed 与更长实际 recipe 复验、默认 fallback 审计。所有 run 只用 113 card6，结束回到原 VRAM floor，六卡 FLUX 身份不变。

<a id="primus-final-rms-heldout"></a>

## Final RMSNorm：独立 seed、较长 recipe 与形状回退

证据根：`/shared_nfs/zirui/jobs/evox-heir-rms-qual.J5p1PBZ4/`。沿用相同 TE backward、已预检的 HEIR HSACO 与训练镜像，只用 CRS 113 card6。GPU 前后检、退出状态与 FLUX 容器身份分别归档；未暂停六卡 FLUX。本轮资格预先冻结 seed **8671**、S512 跑 16 步、S256 跑 4 步；`get_model` 核对的是实际 runtime 的 seed、seq length 和步数，不仅是 YAML 字段。门槛沿用 `loss atol=0.001`、`grad_norm rel_tol=0.001 / abs_tol=0.01`、热步时 `≤1.05×`，分别排除 4 / 1 个冷步。原生与候选的时间来自未采样配对，派发来自独立采样轮。

| 验证 | 正确性 / 派发 | 原生 → 候选热步中位数 | 结论 |
|---|---|---:|---|
| S512，16 步 | 实际 16 次 HEIR forward、16 次 TE backward、零回退。loss 最大差 **0.00120258**；grad norm 最大差 **2.073208**，7 步超限，最大差在第 14 步。 | 44.934 → 45.526 ms | **数值门失败**；不晋升 |
| S256，4 步 | 4 次形状回退，标记区间实际派发 TE `rmsnorm_fwd_tuned_kernel`，四个 step 全部无 HEIR kernel。loss 和 grad norm 对原生完全一致。 | 47.462 → 48.782 ms | 回退判定通过；这不是 HEIR 覆盖 |

`checked/supported-gate.json`、`checked/fallback-gate.json` 由同进程 marker、实际 GPU CSV 和模型结果独立核对。`supported-attest/native-repeat/result.json` 的原生 A/A 在 16 步上逐步相同（loss、grad norm 最大差均 **0**）；HEIR 候选采样轮与未采样轮的数值也完全一致。这次拒绝不能用已观测的原生波动或 profiler 扰动解释；不把短步 pilot 的通过外推到独立 seed。

`diagnostic/diagnostic/same-activation.json` 在**仍走原生训练**的 16 步里，对同一 `x/weight/eps/dy` 分别取原生和 HEIR 的 saved inverse RMS，再调用同一个 TE backward。诊断轮的训练 loss / grad norm 与原生逐步相同，没有把 shadow 值传给训练。在第 1 步，BF16 前向输出完全相同，但 **104/512** 个 inverse RMS 不同；只换 inverse RMS 已改变 **3/1,048,576** 个 `dx` 元素。整个诊断中 inverse RMS **16/16** 步有差、同 `dy` 的 `dx` **15/16** 步有差；BF16 前向输出也有 **5/16** 步不同。这定位了可独立复现的 forward 和 saved-state 数值差异；尚未证明两者分别对长序列 loss 差贡献多少。下一步在同激活 oracle 下对齐 native 归约/舍入，分别核对前向与 saved state，再用原门槛复跑。默认后端保持原生。

<a id="cake-view-loop"></a>

## CAKE 外循环首例：真实调用 → 共用 BF16 视图 → 编译器 A/B

**冻结语料。** [cake_view_corpus.json](cake_view_corpus.json) 使用既有 MI355X 的 dense、DeepSeek-V3 形状 grouped（空专家 / YAKK A43）、D64 GQA 和 Llama final RMSNorm/row operator 证据。4 个开发案例和 4 个保留正例分别绑定已实测 HIP SHA 与 launch；6 个反例是在这些契约上做的 compile-only 变体，不是捕获的线上坏输入。保留集是未用于这个改动设计的归档形状，不是盲测模型流量。

**可复用改动。** `heir.bf16_rows` 检查 packed BF16 相对地址范围、行窗口与向量对齐，同时用于基础 GEMM buffers、grouped W tile 和 `row_ir.bind_row` 的 Q/K/V/X/gamma/Y。`bind_row` 从受检运行时维度推导 launch；row 探针和 final-RMS 路径在 dispatch 前使用它。不改变候选 schema、数值、ISA 或 runtime fallback。相对字节范围假设 packed 布局及合法 base，绝不是绝对地址、alias、LDS 时序或机器码的证明。

**裁判复用。** `python3 tasks/gfx950_gemm/cake_view_judge.py --baseline BASELINE_SOURCE --output NEW_REPORT_JSON` 对冻结的旧编译器与当前编译器分别跑 **14 个固定案例、每例一次候选判定**。8 个合法案例两臂均发射相同的历史 HIP，新绑定 launch 全匹配；旧版拒绝 2/6 个非法案例，新版拒绝 6/6，已有负例不退化。具体新增证据：`integer_range: op=dot_sum.load buffer=Q` 拒绝超过既定相对字节域的视图，`launch_view: op=causal_prefix` 拒绝零 KV heads 或不可整除的 GQA heads；grouped 的越界现在明确指到 `tile[0].load buffer=W`。旧版这里是**编译器没有这个 shape 绑定义务**，不表示旧探针绕过了自己的固定输入 guard，更未运行过这些反例。

**实物复验。** 根 `/shared_nfs/zirui/jobs/evox-cake-view.ZkRY1hNC/` 保存旧编译器快照 `baseline/`、`source/ab.json` 与 `replay/`。新编译器同 MI355X/113 card6 重跑真实 Primus W4 grouped（空专家、偏斜、A43）、D64 两个 GQA 与 RMSNorm 形状，以及 saved-inverse/TE 梯度预检。grouped 三组独立 oracle 均通过；row 的 4 个 HEIR 与 1 个原生 fallback marker 均核对；saved-inverse 的 3 个预检用例均通过。三份新编译 row/preflight HSACO 的 `.text` 与各自历史 HSACO **逐字节相同**；grouped 重用已核对的历史 HSACO，并重验新 emitter 与归档 HIP 一致。负例不派发。六卡 FLUX 身份/启动时间始末相同，实验卡回到原 VRAM floor。

这一轮通过的是**跨算子的编译器准入改进**，不宣称 GPU 提速、自动 agent 搜索、通用 ISA 证明或生产覆盖。下一轮在实际 decode/MLA capture 上重复相同流程，先检验现有有界 view 能否承载真实页表约束；只有看到第一条缺口，才提新原语。

<a id="cake-mla-pages-loop"></a>

## CAKE 外循环第二例：MLA decode 的只读 CSR 页与尾页

证据根 `/shared_nfs/zirui/jobs/evox-cake-mla.hLnAgKxU/`。CRS 113 card6 (`0003:00:03.0`)，使用已安装的 SGLang 镜像 `sha256:5cf238f4d179aa4bb600305f4a7ca78ba0e376fdf3abaa230e4a10f876eade16` 中的 AITER `0.1.29.dev156+g581579ab5.d20261129`。有效原生锚点是实际 `aiter.mla.mla_decode_fwd` 的 BF16 stage1 + stage2 派发；H16、Dqk576、Dv512、一请求一 query，输入为冻结合成张量，**不是 SGLang 或 DeepSeek 模型流量**。

**先冻结原生证据。** `capture-token/native/result.json` 记录原生 page-size=1 的真实 CSR、Q/KV SHA、算子源码 SHA 和实际 kernel trace，文件摘要由 [cake_mla_corpus.json](cake_mla_corpus.json) 固定。开发 `[35,48,9]`、保留 `[17,63,32,1]` 包含乱序物理页、跨请求共享只读前缀，以及短尾（无效尾行以有限非零值填充）。原生 P1 CSR 是由同一份物理 KV 只做 `view` 并展开有效 token 索引，不搬运 KV；HEIR 用同一数据的 16-token 页表示，不把失败的原生多 token 页纳入正例。`capture-prebuilt/`、`capture-p64/` 保留直接把 page-size 16/64 传给该 AITER wrapper 的数值不匹配；未据此断言全版本都不支持页。首次外部 ROCprof 有 LLVM 初始化冲突；首次内部 profiler 启动遇到了只读镜像 JIT 缓存复制满 tmpfs。成功轮用该镜像已有 `.so` 的只读链接与 Torch kernel trace，不替换原生实现。

**只补页语义。** `row_ir.bind_paged_mla` 给现有 `bf16_rows` 增加 CSR 边界、只读页号、非空历史和最后一页有效行数；每段仍由同一个物理 BF16 范围检查器验证。页可复用，不要求页号单调。`paged_prefix` 只改变现有 row schedule 的访问下标和 512 列输出，仍用同一个 online max/sum 和 FP32 wave/workgroup 归约。不检查设备上的 cache allocator、append、eviction、跨 stream 同步或页表生命周期；当前 device 表由已核对的主机 metadata 创建且只读，不接受任意设备页表。

**固定预算 A/B 与实际回放。** `python3 tasks/gfx950_gemm/cake_view_judge.py --baseline BASELINE --corpus tasks/gfx950_gemm/cake_mla_corpus.json --output NEW_REPORT_JSON` 对两版各跑 8 个案例。旧版把两例都报告为 `unsupported_ir`（不会表示），不是本来能运行却错判。新版准入 2/2，6/6 非法负控在绑定阶段有定位地拒绝，如 `op=paged_prefix.load req=3 slot=8 buffer=KV`；负例均未派发。上一轮 14-case 裁判也重跑通过。`replay-bound/mla/result.json` 是 [cake_mla_judge.py](cake_mla_judge.py) 核对同份捕获数据和 A/B 表后实机回放：每个 fixture 正好一次 `heir_mla`，两例均过独立 FP64 oracle 与原生 GPU 对照，最大绝对误差 **0.00012207 / 0.00001526**。`replay/` 与 `replay-bound/` 的 HEIR HIP/HSACO/ISA SHA 相同。

单次合法调用 trace 设备时长求和约 **68 / 87 µs**（HEIR），同逻辑 token 的原生约 **16 / 15 µs**，不升级或宣称性能收益。尚未包括生产 decode 分流、多 query、FP8、分片、cache 写入或机器码证明；不改默认。实验仅用 113 card6，结束回到原 VRAM floor，六卡 FLUX 未停训，原容器身份未变。

<a id="cake-mla-kvcommit-loop"></a>

## CAKE 外循环第三例：SGLang MLA 前缀提交 → decode

证据根 `/shared_nfs/zirui/jobs/evox-cake-kvcommit.whNwA5bj/`，沿用上轮 SGLang/AITER 镜像与 CRS 113 card6。先在 `capture-frozen/` 用真实 `MLATokenToKVPool.set_mla_kv_buffer_prefix_valid` 捕获 `set_mla_kv_buffer_kernel`，然后用原生 AITER token-page MLA 读取同一 KV。开发/保留用例都含共享旧前缀、提交长度不一和未提交位置的重复 slot；保留集还含跨页提交及从空历史写入第一个 token。输入是冻结合成 BF16，不是 serving 请求。完整 cache 通过独立逐字节 oracle，捕获的 input/cache SHA、物理 slot、页表和原生函数源码 SHA 随 corpus 冻结。

[绑定改动](row_ir.py) 只增加 `prefix_commit`：在已有 CSR 读视图上，提交的 token 必须对应 `before → after` 新增的逻辑后缀，且物理 slot 有界、非零、全局唯一、不覆盖**已提供的**任何请求的旧前缀；未提交的 suffix 归零为跳过，不参与所有权。写 kernel 只按受检 slot 拼接 BF16 latent/RoPE 字节；读 kernel 复用上一轮的 `paged_prefix` 和原 online max/sum，发射 HIP SHA 不变。主机持有不可变 metadata，验证仅限同一层、单设备与同一 stream；不建 allocator 或通用 cache runtime。

[cake_kvcommit_corpus.json](cake_kvcommit_corpus.json) + 同一个 `cake_view_judge.py --baseline BASELINE --corpus ... --output NEW_REPORT_JSON` 做 **9 个固定案例/臂**：旧版 2 个合法案例皆 unsupported，新版准入 2/2，7/7 变体定位拒绝（草稿超长、保留 slot、错尾位置、写共享旧前缀、重复 writer、after 不一致、物理池越界）。例如 `op=prefix_commit.store req=3 draft_row=0 slot=16 duplicate active writer`。旧的 14-case 普通视图和 8-case 只读 MLA 裁判仍通过。负例不派发。

[实机回放](cake_mla_commit_judge.py) `replay/results/result.json` 校验两份编译源都来自 A/B 的通过项、输入来自冻结捕获、写后 cache SHA 匹配原生，并与独立缓存 oracle 逐元素比较 BF16 位。两 case 都观察到 `heir_mla_commit` 完成后**同 device / 同 stream**的 `heir_mla`，写读之间无主机同步；原生链路也满足相同事件顺序。Cache 与原生/独立 oracle **逐字节相同**，decode 对原生和 FP64 oracle 均通过，最大绝对误差 **6.10e-5 / 1.22e-4**。单次 trace 设备时长求和原生约 **29–30 µs**、HEIR **120–122 µs**，不宣称收益或替换默认路径。GPU 前后检和退出状态均正常，card6 恢复原基线，六卡 FLUX 容器身份未变。

结论仅是这个边界内的 **write → read 组合**。还未绑定 CUDA Graph 中可变设备页表、线程间/跨 stream 发布、跨 rank DCP ownership、eviction/回收或分页 decode 的性能资格；未运行完整 serving 模型，不是生产覆盖或 Lean 机器码证明。

<a id="cake-mla-handoff-loop"></a>

## CAKE 外循环第四例：SGLang 跨 stream 发布与 event 槽位重用

证据根 `/shared_nfs/zirui/jobs/evox-cake-handoff.3fxwBRpn/`，沿用上轮 SGLang/AITER 镜像和 CRS 113 card6。实际运行 SGLang `LayerDoneCounter`：producer 完成 KV 写入后调用 `LayerLoadingEvent.complete(0)`；consumer 从注册了 counter 的 `MLATokenToKVPool.get_key_buffer(0)` 获取 cache，原生函数在当前 stream 执行 wait，然后才提交 decode。用的是该 runtime 的发布 API，**不是完整 HiCache offload/回收流程**。`capture/` 冻结原生 trace、逻辑输入、cache SHA 和 counter 源码 SHA。开发集第 0 代使用槽 0；保留集在同一个 counter 上走 `0 → 1 → 2 → 0`，第 3 代重录相同的 event 对象。同一代内写后到读前没有主机同步；不同代之间同步完成以控制实验，不验证并发回收。

`row_ir.check_kv_handoff` 只验证一个明确的跨 stream 边：`write → record → wait → read`。record/wait 必须分别由写方/读方 stream 执行，而且匹配同一个 `(layer, epoch, slot)`；仅 slot 相同不够。回放在提交前核对实际 counter 的槽位、consumer、layer 和 epoch。没有把事件变成新的 GPU primitive，没有增加调度器，也没有改变 append/decode C++。

[cake_handoff_corpus.json](cake_handoff_corpus.json) 与原裁判 `cake_view_judge.py --baseline BASELINE --corpus ... --output NEW_REPORT_JSON` 对两版各跑 **9** 项。旧版能表达同流写读，但没有跨流交接语义；新版准入两个实测锚点，**7/7** 个 compile-only 负例拒绝，包括缺 wait、同槽旧代、错 layer/slot、错 stream 与先读后 wait。前三轮 14/8/9-case 裁判也继续通过。负例未派发。

`replay/` 中原生和 HEIR 两臂均捕获真实 `hipEventRecord` 与 `hipStreamWaitEvent`，分别处于标注的 publish/acquire 区间；两 kernel 位于**不同** GPU stream，写完成在读开始之前。主机关联由同一个真实 `LayerDoneCounter` 对象及槽位/epoch 核对建立，trace 不独立解析 event 句柄。两 case cache 与原生和独立 oracle 逐字节一致，HEIR decode 的最大绝对误差为 **6.10e-5 / 1.22e-4**。新 writer/reader HSACO 的 `.text` 与上一轮同流版逐字节一致，见 `isa-bytes.sha256`。退出/前后检正常，card6 恢复原基线，六卡 FLUX 未停训。

范围仍为一个真实 runtime event API、固定 BF16 synthetic fixture、单设备和在不同代之间受控的 reuse。没有生产覆盖、性能晋升或 ROCm event/内存模型证明；仍未绑定 DCP、多 writer、跨代重叠回收或任意可变设备表。

<a id="cake-direct-isa-loop"></a>

## ROCm CAKE + ISA：真实编译器外循环与原生 Pi campaign

证据根 `/shared_nfs/zirui/jobs/evox-cake-isa.MgmDNZhk/`，CRS **019** card6 (`0003:00:03.0`)，gfx950/MI355X、镜像 `sha256:725f5efc888c852740ad08ac6c6b1f7048b9a74b16cb40d0f5b746c5e6efe0d4`、pin 的 Linux Lean 4.24.0。沿用先前由实际 HEIR 产生及通过 device oracle 的 copy 和 Primus grouped W2/C4 parents。019 的 0–5 卡始终由原六卡 FLUX 容器使用；只开放一张卡的新容器逐次退出，card6 回到原 raw VRAM floor，未停止、重启或改动 FLUX。

**真实缺口 → 可编辑 ISA。** copy 与 grouped 的实际 HSACO 均有两条连续 `s_waitcnt vmcnt(0)`；这是已定位的编译后现象，不预先假设删除会提速。[isa_drain.py](isa_drain.py) 将两行源 ISA 交给目标架构 `llvm-mc`，仅替换 parent SHA、symbol 和字节范围已固定的两个槽位，核对所有窗外字节不变，含 ABI/descriptor。允许第一槽同样 drain 或 nop，第二槽必须完整 VM drain（分支可直接进入第二槽）。[DrainPair.lean](DrainPair.lean) 在给定 VM queue 语义下，为两个入口分别核验原始与替换片段的 drain，与最终候选字节和公理审计绑定；未知或未获证不得派发。不是任意汇编 parser，也不称 whole-kernel verified。

**冻结裁判 → 独立保留集。** [cake_isa_corpus.json](cake_isa_corpus.json) 固定 copy 开发、[160,512] 额外 launch 及实际 Primus grouped 保留集。`budget2/round/result.json` 在两个 site 都对照两次 HEIR 表示尝试（未变合法、去掉 IR wait 被数据流检查拒绝）与两次 ISA 尝试（源码 round-trip 逐字节相同、第一槽 nop 成功获证）。这是表示能力与准入对照，不是通用搜索效率结论。错 counter 的实际组装 ELF 在两个 site 都会通过旧助记符 presence，新的闭域与证书不准入；无有效第二槽、外部语法反例也无证书且从未派发。019 上同一 HEIR copy HIP 重新编译，`.text` 与原 parent 完全相同；development 和 holdout 的 baseline/ISA copy output、输入与 guard 对全部 BF16 bits 通过。真实 Primus grouped 的空专家、skew、YAKK A43 保留集，两臂均通过原生及独立 oracle，最大误差 `0.00390625`；装载的确是获证 ELF，trace 核对 `heir_gemm` 派发。时延差落在小样本噪声/近似 tie，未宣称提速。

**实际 ISA 对应。** `proofs2/` 在最终 ISA copy ELF 上复跑原 40-byte load→store readiness 证书。`check_grouped_lds.py` 从 grouped parent 与已编辑 ELF 读取真实 store block / LDS drain–publish–read–MFMA–retire block，Lean 核对 exact words 和两条实际 branch 都汇入同一 join。发布、operand ready、退休的定理明示参与者与执行/内存前提，不把其当作完整 CFG、`EXEC`、浮点或 GPU 内存模型证明。删 barrier、错 counter、错分支 join 三个字节反例都不给证书、均未上设备。首个具体证书因一个手抄 store word 与实际不符而失败，原记录 `proofs/` 保留；修正后重新校验，不放宽匹配。

**agent 消费实际证据。** 注册独立 [gfx950_isa_drain](../gfx950_isa_drain/task.md) 任务，只有 `drain.s` 可写，不改 Evox 编排。`native-pi/` 保存实际的一次 Pi primary、原生 in-process researcher/worker、两次正式 Evox eval 的 stdout/history/结果与 SHA；只有任务 judge 用单个临时 SSH relay 送候选到 019，角色不经 SSH。第 1 试从实际 judge 收到 `slot 1 must drain VM`，记录 `invalid`、无 device 结果；第 2 试的 worker 根据该拒绝只改第一槽，记录 `ok/eligible`、持有证书和 GPU traces。两项正式评分 1.0 打平，baseline 保持 best，没有以噪声或未验证外推晋升。原先一次 primary 把 eval 命令拼上 `cd &&` 被安全门阻止，没消耗 trial；重开冻结资格测试而非绕开门。`campaign/` 另存同一 judged task 的确定性回放，可将编译/证明问题与 agent 行为分开复现。

合入前在同一 019 card6 重跑 `review/`：copy 与 grouped 的编辑位置均由冻结语料指定；两份换偏移的证书均被拒绝。两条设备路径和三个离线局部证书均重新通过；独立任务的基线与有效候选准入，负控被拒绝且无设备结果。此前四份编译器语料也按原预算回归通过（14/8/9/9 例/臂）。

完成的是**可重复的编译器外循环**：真实派发证据 → HEIR/ISA 决策 → 编码 → 位/局部 Lean 准入 → 同裁判 GPU 评测 → 独立保留集 → agent 依据诊断重提。它不代表所有 ISA、完整 Primus 生产覆盖、全模型收益或生产默认切换；这些仍以各自资格核对。

## 正式结果

历史产物根为 `/shared_nfs/zirui/code/.evox-evox/`。下表均引用 `gfx950-campaign-562aec7/` 下各 run 的 `trials/{0000,0003}/result.json`，时延为各自 graph-v1 调用中位数（μs）；完整试次见对应 `history.jsonl`。三轮均使用未合入当前 checkout 的 shared-node campaign clone，模块门关闭；它们不是独立盲测，不跨契约/环境比较分数。

| Run | Seed → best | Best 当次 Turbo HIPBLASLt 参考 |
|---|---:|---:|
| `run-1`（128×512×512） | 4.836 → 4.327 | 3.922 |
| `projection/run`（8192×576×7168） | 430.925 → 271.109 | 63.341 |
| `holdout/run`（4096×6144×4096，已见契约） | 1244.961 → 529.565 | 126.722 |

Projection 的 `trials/0010/result.json` 对 best 计划复测为 271.872 μs；`trials/0007/result.json` 的 trace 不完整，未获 score。`trials/0003/result.tmp-artifacts-1795502410657102891/phase-times.json` 记录同轮 best 的 IR layout proof 阶段约 176 s、IR sync proof 约 9 s、编译/检查约 4.5 s；这是单次 judge 成本，不是 kernel 耗时。完整记录也区分后续 trace/cache/shared-node 修订与上述历史试次。

## Copy：ISA smoke 的只读负控

取 `gfx950-heir-geomcopy-5d2e9b14/p5c-gpu1/runs/copy-positive/result.json`（13/13，`machine_verified=false`），按其中索引取 `result-artifacts-1795067135726472406/` 下的 `plan.json`、`isa.txt`、`kernel.hsaco` 和两份证明记录；后四者 SHA-256 与 `artifact.json` 一致。`heir_gemm` 是这个 copy 路径沿用的符号名。该反汇编包含 `0x1658` 的 `global_load_dwordx4`、`0x1664/0x1668` 的 `s_waitcnt vmcnt(0)` 及 `0x1678` 的 `global_store_dwordx4`；更前面的 `0x162c` 是 `s_waitcnt lgkmcnt(0)`。

复现：取 `isa.txt` 中 `<heir_gemm>:` 之后的反汇编文本，分别把原文、过滤掉含 `s_waitcnt vmcnt(0)` 的行、过滤掉所有 `s_waitcnt` 的行传给当前 `judge.py::missing_isa_features(plan, text)`。结果依次为 `[]`、`[]`、`['s_waitcnt']`。这是对 smoke 检查粒度的测试，不是对 HSACO 的修改或执行，也不是硬件 race 反例。当前 checkout 的 `run.sh` 仍要求节点空闲；此次读取历史产物未重跑 GPU judge。
