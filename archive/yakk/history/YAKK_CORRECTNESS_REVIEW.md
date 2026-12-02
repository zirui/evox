# Primus gfx950 正确性复核 · 2026-12-01 UTC

**19/19 个既有差异键均有原版实机的独立重复观测，本次也从归档原始证据重现了各键的数值差异；证据粒度并不相同。** 三组签名为分组权重索引错位（14）、CK 混合 FP8 梯度 NaN（4）、融合 RMSNorm 的 MXFP4 列方向漏增益（1）。不是 19 个缺陷，也不能据此归责三个厂商缺陷。范围限于 MI355X/gfx950 原版 Primus `de8fa6ca7f4986334070d5ee62beee07552f8ad8`、镜像 `sha256:f4b1482a67c4cab4dc03ee5d4ed924e414e2eb3967a07c5c41daea415f4f1daa` 与登记的路线、形状、类型和方向。**本次没有启动 GPU、构建或重新计分；当前 HEAD/发布制品未做实机验证，未向上游发布。**

[822 冻结报告]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/REPORT.md`，未随档发布） · [922 键 overlay]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/overlay.csv`，未随档发布） · [证据 JSON]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/keys.json`，未随档发布） · [封存校验]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/SHA256SUMS`，未随档发布） · [19 个完整键与首次计分归属]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/residual/OWNERSHIP.tsv`，未随档发布）（复核索引，不是新裁定） · [100 个余项与后续门槛](YAKK_TODO.md)。累计 **822/922 已计分、803 仅过、19 仅差、100 未计分（24 非 JAX、76 JAX）**。

## 按首次计分归属追溯

行号为 922 条目录数据行（从 1 开始，不含表头）。归属不等于最早实验日期；同一键不因实机重复、诊断或离线复核而重计。

| 原权威顺序（UTC） | 本阶段首次计入的差异行 | 累计仅差 |
|---|---|---:|
| 2026-11-25 · [194 原普查快照]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/v1-index.csv`，未随档发布） | grouped 427、428、493、539 | 4 |
| 2026-11-25 · [302 Refgen 合并]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/overlay.csv`，未随档发布） / [封存]（`raw-evidence:yakk-refgen-gfx950-20261125T115540Z-RnSyPGfP/gpu6/CLOSEOUT.sha256`，未随档发布） | grouped 494；norm 340 | 6 |
| 2026-11-26 · [599 原 111/FIFO]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/overlay.csv`，未随档发布） / [结案]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/CLOSEOUT.md`，未随档发布） | grouped 495–498；dense 91、92、249、250 | 14 |
| 2026-11-26 · [746 规范 111]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/REPORT.md`，未随档发布） / [overlay]（`raw-evidence:yakk-correctness-111-20261126T102008Z-JQQvXvPm/canonical/overlay.csv`，未随档发布） | grouped 435、436、540–542 | 19 |
| 2026-11-27 至 12-01 · [771]（`raw-evidence:yakk-135-20261127T022807Z-nCINCHas/canonical-live/REPORT.md`，未随档发布） → [777]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/REPORT.md`，未随档发布） → [792]（`raw-evidence:yakk-135-peer-dense-20261127T064128Z-52P8xkbU/peer-final-20261127T130357Z-9XxCpInd/canonical/REPORT.md`，未随档发布） → [809]（`raw-evidence:yakk-133-stock-20261130T032826Z-lIKGopnl/canonical/CLOSEOUT.md`，未随档发布） → [819]（`raw-evidence:yakk-086-stock-20261201T032033Z-4D3so5bK/canonical-mx-vjp/REPORT.md`，未随档发布） → [822]（`raw-evidence:yakk-ring-086-20261201T075943Z-vzQvgAR7/REPORT.md`，未随档发布） | 续扫承接 19 键；819→822 仅 16、19、20 由未计分转为通过 | 19 |

**证据口径。** 首测和历史独立重复是实际 GPU 执行；此次是 CPU 重算、解码或重新裁定留存证据。分派证明所选候选确实在指定设备上计算，数值见证证明差异，收尾证明该次运行在历史作用域内正常退出，三者不能互相替代。只有注明的后期五对按前瞻 111 的逐候选精确 CID 冷收尾重放；较早档案按自己的 PID/agent/phase、退出、CID 清理及板卡后检门槛核验，不追认为现代载入对象/双后检证据，也不以事后空闲挽救旧 STOP、VOID 或不合格超时。

## GROUPED-01 · 空专家之后取错权重（14 键）

**实机首测及全量重复：** 2026-11-25，节点 026/物理 GPU6，原安装公开 `grouped_gemm` 强制 HIPBLASLT，BF16 NT、static、256 CU、16 专家、2,048 行、N=7,168、K=2,048。[首测 `hKG6jEBM`]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/operator-v2/trial-grouped-hKG6jEBM/HIPBLASLT.score.json`，未随档发布） 与 [独立 `SW3uaEWg`]（`raw-evidence:yakk-grouped-gemm-20261125T042644Z-EJyA4DEK/operator-v2/trial-grouped-SW3uaEWg/HIPBLASLT.score.json`，未随档发布） 后检为 04:36:16 / 04:37:14 UTC；[证书与完整 CID/日志索引]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/REPORT.md`，未随档发布）保存实际记录。两个正常收尾的 CID 分别无跟踪评分；各自另有同步 B-base 轨迹：14 个 gfx950 矩阵乘加一个单行 split-K，不是每次评分调用都带跟踪。早期解析器拒收的尝试未评分。

**实际与预期：** 空 g1 不消耗 A/输出行，但 W 仍占一槽。应取 `W[g]`，实测空专家后的 1,921 行符合 `W[g−1]`。令 `q=1/256`：首个后续行 127 的两列 `(2,3)` 应为 `(0,−q)`、实为 `(−q,0)`；第 7167 列在 g3 的行 128/192/256 应有 `(+q,−q,+q)` 差值，BF16 实为零，在 g4 的 257/384/511 反而出现这三项。两次全图各查 14,680,064 个位置，base/probe/差值对正确索引错 **3,842/3,848/6**，对压紧索引错 **0/0/0**。同输入 Triton 和两份原生参考全图符合逻辑索引；[同形状补测的 CK/FlyDSL]（`raw-evidence:yakk-grouped-flydsl-ck-20261125T091515Z-V3OJgdTT/REPORT.md`，未随档发布）只作本例对照。B 的同一对实际输出已执行原 `assert_close(rtol=.01,atol=.01)` 与严格 SNR `>45 dB`，两项均过（约 65.92/65.92 dB），C 按哈希复用这对候选输出、没有额外调用。无空组的 A42/A43 对照也通过；固定源码对小 M 的 gfx942 跳过条件并不跳过 gfx950 本例。小幅错值在 `.01` 内且正确锚点主导 SNR；这是两条原判据在此 B 对的实证漏检，不是整个上游套件的结果。

**14 个普查键的独立归档执行及本次 CPU 重现：** [逐键首测/重复的试验 ID、完整 CID、raw 路径]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/EXACT-KEYS.tsv`，未随档发布） · [含哈希、分派、首见证、谓词及收尾路径的 JSON]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/exact-keys.json`，未随档发布）。小型签名的每对真实测量均以 CPU FP64 两种索引模型复核：`out[127,184]` 或 `dx[127,189]` 的 base/probe 应为 `1/2`、实测摘要与 `0/0` 及错取 W[1] 而非 W[2] 一致；违规 **2/2/1**、最大差 **1/2/1**。选定 `dx` 失败；实测 `dw` **0/0/0**，不是额外发现。后期前向和常规反向的分方向 SNR 约 4.77/2.55 dB，低于相应的 BF16/FP16 45/50、E4M3 25、E5M2/HYBRID 20 dB 阈值，不套用上述生产形状的漏检结论。

| 历史批次（UTC） | 目录行 → 用例 | 独立执行和复核边界 |
|---|---|---|
| 11-25 · Census/Refgen | 427→10、428→74、493→17、539→16、494→98 | 归档常规批次退出/清理；98 的两次输入哈希可重算匹配。10/16/17/74 的两相均**没有外部操作数快照/哈希**，冻结 fixture 只支持推导输入，不支持原张量逐位认证。 |
| 11-26 · 原 111 | 495→101、496→104、497→106、498→108 | 四个单例和独立的 GPU7 `trial-grouped-35-SuncheOb` 批次，各有实际进程和原轨迹。按后检时间，共享批先于单例（01:51:09 对 01:51:25–01:52:19）；索引里的 first/replay 是历史裁定角色而非先后冷启动证明。104/108 同板不同 CID。八份原始摘要和 FP64 输入 oracle 可重现。 |
| 11-26 · 前瞻 111 | 435→188、436→73、540→97、541→100、542→103 | `w03-07/08`、`w06-04/05/06` 及各自 `-r`；10:32–10:46 UTC。每对第一次正常收尾后才在另一物理卡新 CID/nonce/进程冷启；重放候选、EMPTY、WRONG 标记、三次实际计算、worker FINISH/raw 哈希、profiler、`die(0)`/移除/缺席及双后检。100/103 也逐原始证据复核，并非只沿用早期三个配对的审计。 |

以上 28 份配对用例记录、24 个不同 CID；可比对的外部 A/W/长度或 dO 指纹 120 个匹配。**14 键均无留存的全量观测输出**，重现的是原始摘要中的首见证、次数、最大差和适用谓词，不是输出张量逐位重现；FP8 内部量化字节也未留存，反向标记不是每次写入的角色证明。另有 [融合反向旁证]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/aux-fused.log`，未随档发布），同后端 fused/unfused 比较器也受影响，不能增列键。

**本地修复仅证实两组 BF16 前向。** 原 TU 在 `hipblaslt_grouped_gemm.cu:216–217` 跳空后未走第 242 行 W 步进；本地 `8b3b08001cc58ff613f1d2aacdc76a23cd39a86d` 对 rank-3 W 用逻辑索引，保留变 K 的 token 步进。[2026-11-25 配对 TU `narrow-new-liVMwe8J` 与开发 DSO `dev-new-bSXCyrgs`]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/REPORT.md`，未随档发布）：同一公开 pytest `test_empty_expert_preserves_weight_index`，stock/原 TU 均以实际数值 `(2,2)` 错 `1/256` 退出 1，修正版退出 0；实际 `_C` 绑定及相同编译参数/密集依赖有收据。小例 `[2,0,1,2]`（K=128,N=64）全图 **3/6/3→0/0/0**，生产形状合成 B **3,842/3,848/6→0/0/0**；两组 old/new 都通过原近似谓词。另行跟踪的 old/new B-base 各有 15 次真分派。开发 DSO 只过小回归、严格导出指纹未匹配；不证明 wheel 等价、FP16/FP8/NN 或 `dx` 已修、训练影响、或任何当前发布状态。证据定位在 Primus wrapper，不指控厂商微内核算术。

## DENSE-CK-HYBRID-01 · 混合 FP8 dA/dB 非有限（4 键）

[报告、完整 CID 和哈希]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/dense/REPORT.md`，未随档发布） · [四完整键与原路径]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/dense/COVERAGE.tsv`，未随档发布） · [原 111 冻结判决]（`raw-evidence:yakk-gfx950-111-20261126T012731Z-C7smFP63/device/triage/dense-decisions.json`，未随档发布）。2026-11-26 公开 `gemm_fp8` VJP，强制 CK、blockwise HYBRID、NT `(512,1024,256)`、不累加：原版未加字节探针的首测 `gpu7/trial-dense-263-J8vCuiGM`（02:38:46 UTC 后检，BF16 283 和 FP16 289）；独立重复 `gpu6/trial-dense-283-uErGFWPT`（02:39:09）及 `gpu7/trial-dense-289-TzSuHyM2`（02:39:31）。另有 `gpu7/trial-dense-281-48QmYhPH`（02:43:25）分角色留存字节，是第三 CID 诊断，不冒充无探针重复。两个实测 `QuantGemmKernel` 角色与 PID/agent、已标记 VJP 区间及诊断中 dA/dB 内层符号相连；目标试验按原 111 的板卡后检、宿主/分析器退出 0、精确标签/CID 清理通过。**不是现代 loaded-HSACO 地址绑定或双样本冷收尾。**

两种类型的独立首/重复都报告 dA **1024/1024/1024**、dB **2048/2048/2048**（base/probe/差值；计数定义为非有限或超预算），最大差 `inf`，首见证 dA `(0,17)` 为 NaN、应为 0；没有首/重复的完整梯度字节。后续真实留存字节中两种 dtype 的 dA、dB 各相及差值分别有 1,024/2,048 个 NaN、Inf 为 0，dB 首错亦是 `(0,17)`。本次重算 A/B/G、解码 FP8（dA E5M2×E4M3FN、dB 反序）及尺度和转置，完整 FP64 乘积有限，与另算的稀疏期望最大差 `8.94e−08`；CK 返回与对应公开梯度八组逐字节相同。把 E4M3FN 码解释为 E5M2 可重建 NaN 掩码，**只作格式混淆诊断，不是根因/指令/厂商归属的证明**。

同外部输入 CK E5M2/E5M2 与 Triton HYBRID 的 dA/dB 各相和差值全过；Triton BF16 仅是旧门槛允许的批次正常清理超时内的 case 对照，不是目标重复。应用原 `compute_snr` 的适配谓词得 NaN/false（HYBRID `>20 dB`），不是已证上游谓词漏检；未跑完整测试套件。[本地源码只读比较]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/dense/source.log`，未随档发布）：HEAD `56c789e58f72aaf733b7715f1536be1ed33b69a1` 的 public/impl/tests blob 有改动，CK gitlink 相同；这不是安装二进制或修复状态的证据。

## NORM-FP4-01 · 融合路径的 MXFP4 列方向漏增益（1 键）

[报告与完整 CID]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/norm/REPORT.md`，未随档发布） · [行 340 的完整键]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/norm/COVERAGE.tsv`，未随档发布）。2026-11-25（UTC）原版 BF16 `256×256`，公开 `rmsnorm_residual_fp4` 前向，`eps=0`、mode 0、`skip_y_store=True`。GPU7 固定 case 178 首测 `trial-elementwise-80-Yojeet4n`（12:06:44 后检，PID 756），同板独立单例冷重复 `trial-elementwise-178-bBVNnj4M`（12:09:31，PID 12），不同 CID/scratch。CPU 从原 profiler CSV 重建两相残差核/双向量化核，核验历史 Refgen 正常退出、各 CID 作用域清理及后检。两张固定归档只有数值摘要，**不可能逐位复原这两次输出**；摘要均记录 `[32,0]` 列 packed 字节 `6`、期望 `7`，列 payload `32/1056/1024`、scale `16/24/8` 处不符，残差和/行 payload/行 scale 均零差异。历史局部原生谓词只检查有限残差，没运行完整 MLP 或上游套件。

**独立解码，不从摘要倒推设备输出。** 另档 `trial-generated-0-YaUd4zdF` 有实际列 packed/scale 字节；CPU 从独立 `y=(x+r)·rstd·gamma`、16 行 Walsh 和 mode-0 E8M0/RNE 重算。固定 fused 例两相全列字节与量化原始 `x+r` 完全匹配，并重现固定摘要计数；同 `y` 的真实公开 unfused `quantize_fp4_with_trans` 对照全部正确。符号例只改 `gamma[32]: +1→−1`，`x+r=rstd=1`；行见证 `+1→−1` 正确，列 `[32,0]` 应 `+4→−4`、实为 `+4→+4`（scale byte 127），probe 有 16 个非零 DC 错误。种子 7/23 的归档反事实重复支持该签名，不增键。漏 gamma 的数值证据明确；漏 rstd 则由完整 packed 对比和固定版本源码的列路径未传 `rstd*gamma` 支持，**在本 fixture 上只看数值解码/scale 不能区分这两个遗漏**。零符号仅能区分打包模型，绝不是功能性差异。未外推其他模式、形状、未跳过 y、反向或 MLP。

## 核验命令（只读 CPU）

```bash
set -euo pipefail
b=/path/to/cluster-evidence
r="$b/yakk-repro-review-20261201T103315Z-ZwJKXs6j"
p=/path/to/replay-env/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$b/yakk-ring-086-20261201T075943Z-vzQvgAR7" && sha256sum --strict --quiet -c SHA256SUMS)
(cd "$r/residual" && python3 -B verify.py | cmp - verification.log)
(cd "$r/grouped" && "$p" -IB review_keys.py | cmp - exact-keys.json)
(cd "$r/norm" && python3 -B replay.py | cmp - <(awk '/^\$ python3 -B replay.py$/{p=1;next} /^exit 0; all replay assertions passed\.$/{p=0} p' CHECKS.log))
(cd "$r/dense" && python3 -B - "$p" <<'PY'
import subprocess, sys
from pathlib import Path
r = subprocess.run([sys.argv[1], '-IBu', 'verify_dense.py', '--coverage'], check=True, capture_output=True)
assert r.stdout == Path('verification.log').read_bytes()
assert r.stderr == Path('COVERAGE.tsv').read_bytes()
PY
)
```

上述复核比较均通过；[全图 CPU 证书的准确命令]（`raw-evidence:yakk-grouped-redgreen-20261125T070457Z-RcrOk6ef/certificate/README.md#reproduce-on-cpu`，未随档发布）与[配对 TU 只读 triage/assembly]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/redgreen.log`，未随档发布）也逐字节重现，另重跑 111 的两项 CPU 用例通过（在 `yakk-correctness-111-20261126T102008Z-JQQvXvPm/review` 执行 `python3 -B -m unittest -q test_discrepancies`）。[grouped 命令/收据目录]（`raw-evidence:yakk-repro-review-20261201T103315Z-ZwJKXs6j/grouped/COMMANDS.md`，未随档发布）另记录在 lane 私有 scratch 重建写入型 trace/oracle 的做法；不重用原输出目录。dense 审计只运行已校哈希原 oracle 的无写入部分；norm 只调用只读 `verify()`，不运行原有写裁定 CLI。所有 proof 路径及哈希保持原样。

**不计为新发现：** [BF16 ring 行 15](YAKK_TODO.md#bf16-ring-精度暂扣)两次归档冷跑和离线算术都复现敏感性越界，保持 HOLD；[ATTN-01]（`raw-evidence:yakk-attention-abc-026-20261125T034010Z-BVrzmHKV/REPORT.md`，未随档发布） 同输入重放参考漂移（516,656 个值，首争议位两候选相等），保持弃判，不归因候选。历史 [HEIR P4/P2]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/fixed/run.out`，未随档发布） 非 Primus，P4 的 `7/256` 对 `7/512` 已被原门拒绝，P2 无该差异；较早 [RMS-01]（`raw-evidence:yakk-enospc-20261120T104804Z-eVZVcFI0/rms/run.out`，未随档发布） 只是单例反向对照。带符号零、允许的近似、替代镜像、只看源码或人工注入不能作真实新缺陷；[YAKK stride/offset]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/library.md`，未随档发布）、[alias]（`raw-evidence:yakk-next-20261130T030540Z-OY0WNTt8/alias-guard.md`，未随档发布） 和 causal BF16 头展开参考修订是检查器问题，并非候选故障。不追改旧结论。
