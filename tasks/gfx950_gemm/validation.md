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
