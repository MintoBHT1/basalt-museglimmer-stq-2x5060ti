# 作者同款标准矩阵、上游 parity/CPU 测试与 `--kv` 对比（2026-12-28）

本机：2×RTX 5060 Ti 16 GB，180 W，BIOS 手设双卡 Gen5 x8，无 P2P；驱动 610.88 / CUDA 13.3，构建 CUDA 12.8.93。
模型：`Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt`（STQ_PAIR1，3.00bpw / Attn3.50）。
引擎：P1 = `E:/AI/basalt/work/rebased/p1src/bin/basalt.exe`（b9128949 + STQ tensor + P1）；port = `E:/AI/basalt/work/rebased/port/bin/basalt.exe`（b9128949 + STQ tensor + P1 + `ac0dfbb0` 候选词 head split）。

> 2026-12-28 更新：分支已按作者评审意见重基到作者 head `47926217c`（main `8d5b9b61a`），提交变为 `1d5ec0265` / `8b7222076` / `63e6b93ef`（保留 `tree_window` 修复）；本报告中的标准矩阵与吞吐数据是在重基前的 `b9128949` 构建（`ac0dfbb0`）上测的，重基后的验证见 §4.7。

## 1. `--kv nvfp4` 与 `--kv int8` 哪个更好

**结论：日常服务用 `--kv int8`。** 依据有官方质量数据与本机实测两部分。

机制（`include/basalt/models/museglimmer/kernels.hpp:58,72-76`）：
- `--kv nvfp4` 只对 **13 层全局注意力** 用 Meta 的 NVFP4 KV（E2M1 4bit + 每 16 通道 E4M3 scale），**39 层滑动窗口仍保持 fp16**；合计约 42.7 KiB/token（13×288 B + 39×1024 B）。
- `--kv int8` 对 **全部 52 层** 用 int8 + 每 64 通道 fp16 scale；合计约 27.6 KiB/token（52×544 B）。
- 所以在本模型上，4bit 的 `--kv nvfp4` 反而比 `--kv int8` **多占约 55% KV 显存**。

官方质量（`docs/precision/museglimmer.md:108-112` / `docs/changelog/0.10.0.md:21`，417 会话 / 322,164 行，对 BF16 参考）：

| | mean KLD | top-1 | PPL ratio |
|---|---:|---:|---:|
| `--kv int8` | 0.0493 ± 0.0012 | 93.09 ± 0.16% | 1.071 ± 0.002 |
| `--kv nvfp4` | 0.0538 ± 0.0013 | 92.74 ± 0.16% | 1.077 ± 0.002 |

官方文档还注明在 NVFP4 权重包上，`--kv nvfp4` 的对话/散文 decode 约慢 5%、prompt 约慢 2%，并明确「`--kv int8` is recommended for serving」。

本机 STQ 双卡实测（port，作者同款参数，见下节）：`--kv nvfp4` 的每窗口耗时比 `--kv int8` 略低 **1.2–1.7%**（33.41→32.92 / 34.49→33.90 / 33.25→32.87 ms），但这是用质量下降与 55% 更多 KV 显存换来的，而且采样输出 token 数已改变（conv 1200→1091、prose 1093→1007）。**不值得为约 1.5% 速度牺牲质量与长上下文容量；生产保持 `--kv int8`。**

## 2. 作者同款 `basalt-bench` 标准矩阵（ABBA）

命令模板（照抄 PR #4358 作者命令，仅换 STQ 模型与 `--kv int8`）：

```
basalt-bench --engine ENGINE --model <STQ-3.00bpw-Attn3.50.basalt> --seed 7 \
  -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor \
  --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json
```

顺序 A1(P1) → B1(port) → B2(port) → A2(P1)，另加 C1(port, `--kv nvfp4`)。原始 JSON 与引擎日志在本目录 `A1_P1_int8.json` … `C1_port_nvfp4.json`、`logs_*`。

| 运行 | conv tok/s (ms/win) | struct tok/s (ms/win) | prose tok/s (ms/win) | pp16k tok/s | pp65k tok/s |
|---|---:|---:|---:|---:|---:|
| A1 P1 int8 | 115.8 (34.09) | 440.2 (35.17) | 82.6 (34.03) | 2015 | 1771 |
| B1 port int8 | 117.5 (33.61) | 446.8 (34.65) | 84.2 (33.37) | 2008 | 1813 |
| B2 port int8 | 118.8 (33.21) | 451.0 (34.33) | 84.8 (33.13) | 2018 | 1819 |
| A2 P1 int8 | 116.7 (33.82) | 446.0 (34.72) | 83.5 (33.65) | 2069 | 1817 |
| C1 port nvfp4 | 119.6 (32.92) | 449.4 (33.90) | 88.8 (32.87) | 2084 | 1830 |

ABBA 均值（A1/A2 vs B1/B2，均 `--kv int8`）：

| 项目 | P1 | port (`ac0dfbb0`) | 变化 |
|---|---:|---:|---:|
| conv | 116.25 tok/s | 118.15 tok/s | **+1.64%** |
| struct | 443.12 tok/s | 448.89 tok/s | **+1.30%** |
| prose | 83.03 tok/s | 84.50 tok/s | **+1.77%** |
| pp16384 | 2042.06 tok/s | 2012.78 tok/s | -1.43% |
| pp65536 | 1793.90 tok/s | 1815.72 tok/s | +1.22% |

作者 NVFP4 包在 `--gpu 0,1`、`--kv nvfp4` 下的对照数字：chat 137.8 / struct 513.8 / prose 102.6 tok/s，pp16k 4835、pp65k 3817 tok/s；我们的 STQ 3.00bpw 包 decode 略低而 prefill 显著更高（2008 / 1813），两者模型量化包、KV 格式与链路均不同，仅作量级参照。

## 3. 上游 parity / CPU 测试

构建目录 `E:/AI/basalt/work/rebased/build-port`，`ctest -L cpu`：**169/169 全部通过**（67 s），日志 `E:/AI/basalt/work/rebased/ctest_cpu_final.log`。其中含 `museglimmer_split_test`、`museglimmer_adapter`、`museglimmer_places`、`museglimmer_stq_pack`、`museglimmer_mx8_pack`、`museglimmer_draft_ring`、`stq_pair1_parity` 等。为跑齐该套件补建了缺失的 CPU 测试目标，并给 `port/.venv` 建了指向发行版 `.venv` 的 junction（仅本地环境，不进补丁）。

GPU parity（`BASALT_MUSEGLIMMER_PACK` 指向 STQ 包）：

| 测试 | 结果 | 说明 |
|---|---|---|
| `museglimmer_tensor_parity`（含 `--bench`） | 通过 | 38 checks ok；H=6656、rows 1/16/64/512，10-bit 行交换与 104 节点 CUDA Graph 微基准 |
| `museglimmer_attn_parity` | 通过 | 37.0 s |
| `museglimmer_glue_parity` | 通过 | 2.8 s |
| `museglimmer_stq_dense_parity` | 通过 | 7.1 s |
| `museglimmer_stq_prompt_parity` | 通过 | 23.5 s |
| `museglimmer_draft` | 通过（STQ 包） | 46.6 s |
| `museglimmer_batch_draft_tensor` | 通过（STQ 包） | 16.3 s |
| `museglimmer_kv_state` | 通过（STQ 包） | 262.9 s |
| `museglimmer_batch_draft`（单卡 STQ 包） | 启动检查拒绝 | 桌面程序占用 GPU0 1275 MiB，剩余 2706 MiB < 所需 2789 MiB（差 83 MiB）；非代码问题 |
| `museglimmer_draft_tensor` | 跳过 | 上游设定仅接受 NVFP4 包（`--tensor needs two CUDA devices and an NVFP4 pack`） |

日志：`ctest_gpu_pack.log`、`ctest_18.log`、`E:/AI/basalt/work/rebased/ctest_cpu_final.log`。

## 4. 与作者 PR #4358 详细对比

可比性：命令参数完全一致（seed 7、conv/struct/prose、16K/65K、max-running 8、spec 16、vram-reserve 1024、vision、180 W、2×16 GB、无 P2P）。差异在**模型量化包与 KV 格式**：作者用 `Muse-Glimmer-1.5-30B-NVFP4.basalt` + `--kv nvfp4`（`dd14b657e`/`bfe949eee`），我们用 `STQ-3.00bpw-Attn3.50.basalt` + `--kv int8`（`b9128949` + STQ tensor + P1 + `ac0dfbb0`）。链路方面我们反而更好（双 Gen5 x8、AR 41 µs；作者 1×Gen5 x8 + 1×Gen4 x4 behind chipset）。

### 4.1 绝对速度（作者 `--gpu 0,1` tensor ABBA 均值 vs 我们 port ABBA 均值）

| 项目 | 作者 tensor | 我们 port (int8) | 我们 / 作者 | 每窗口耗时 作者→我们 |
|---|---:|---:|---:|---|
| conv | 137.85 tok/s | 118.15 tok/s | 85.7% | 29.21→33.41 ms（+14.4%） |
| struct | 513.75 tok/s | 448.89 tok/s | 87.4% | 30.12→34.49 ms（+14.5%） |
| prose | 102.55 tok/s | 84.50 tok/s | 82.4% | 29.02→33.25 ms（+14.6%） |
| pp16384 | 4815.5 tok/s | 2012.8 tok/s | 41.8%（慢 2.39×） | — |
| pp65536 | 3812.0 tok/s | 1815.7 tok/s | 47.6%（慢 2.10×） | — |

每窗口耗时三项都稳定慢 14.4–14.6%，而我们的 PCIe 链路更好，因此差距来自 **STQ 权重包的计算内核比 NVFP4 重**，不是双卡通信。prose 的 tok/s 差距更大是因为每窗口采样 token 数 2.81 vs 作者 2.97（量化包/KV 不同导致生成轨迹不同）。prefill 慢 2.1–2.4× 同理，属 STQ prompt 路径而非 TP 通信；换 `--kv nvfp4` 每窗口只快 1.2–1.7%，补不上这个差距。

### 4.2 各自相对自己 baseline 的收益（同口径）

| 优化 | 作者 PR #4358 | 我们 |
|---|---|---|
| 真双卡 tensor vs 官方 split | 当前 PR 正文（`898063148` vs main split `4e57c772e`）：conv 1.46×、struct 1.54×、prose 1.61×、单窗口 ms 1.56×、8 并发 1.28–1.37×、prompt 慢 2–11%。作者注明早先 1.6–2.0× / 1.76× / 1.99× 是旧数据：main 的 split 后来因 #4304 变快（多请求同时用两卡、chat 窗口保留更多 draft） | 全量质量套件墙钟 split 1316.5 s → tensor 914.8 s（1.44×）；本次 PR1 ABBA（`8b7222076` 同 exe，A=split、B=tensor）：conv 1.28×、struct 1.30×、prose 1.29×、单窗口 1.28×、pp16k 1.14×、pp65k 1.21×；单流 prompt prose 1.45×、code 1.27× |
| 候选词 head split / 相对前代 tensor | 相对 #3814 tensor：conv 1.19×、struct 1.24×、prose 1.28×、8 并发 1.34×、prompt 1.6–1.8× | 移植作者 `841d19ab75` 到 STQ 后，P1 → `ac0dfbb0` ABBA：conv +1.64%、struct +1.30%、prose +1.77%、pp16k −1.43%、pp65k +1.22% |

### 4.3 质量（417 会话 / 322,164 行，`--kv int8 --spec 0`，对 BF16 参考）

| | mean KLD | top-1 | PPL ratio |
|---|---:|---:|---:|
| 作者 NVFP4 包 tensor | 0.049240 ± 0.001202 | 93.0852% | 1.070621 |
| 我们 STQ 3.00bpw 包 tensor | 0.113232 ± 0.003244 | 89.698% | 1.13425 |

绝对 KLD 差距来自量化包本身（3.00bpw STQ vs NVFP4），不是引擎。同包内 tensor vs split 的 ΔKLD：作者 +0.000016 ± 0.000090，我们 −0.000162，均为双卡切分不改变分布级别。

### 4.4 测试覆盖

`ctest -L cpu`：作者 184/184（更新 head），我们 169/169（b912 分支测试集少 15 项），均全通过；`museglimmer_tensor_parity` 均 38 checks ok。作者额外跑了 Python 4431 passed、`kv_nvfp4_parity` 232 ok、`attn_decode_parity` 52 ok、`skip_resume` 15 ok；我们跑齐 attn/glue/stq_dense/stq_prompt、draft、batch_draft_tensor、kv_state，仅单卡 `batch_draft` 因桌面占 GPU0 差 83 MiB 被启动检查拒绝、`draft_tensor` 按上游限制只认 NVFP4 包而跳过。

### 4.5 配对 KLD 标准误（回应作者统计问题）

作者指出 `0.113232 ± 0.003244` 是单侧在 417 个会话间重采样的离散度，两侧共享；配对差应逐会话重采样。用仓库 `tools/quality_suite/score.py` 的 paired 模式（把两份 `quality_rows.txt` 按会话拆成 417 份，`--role assistant --boot 2000`）复算：

| 指标 | split | tensor | tensor − split（配对） | 配对 SE | 未配对 SE |
|---|---:|---:|---:|---:|---:|
| mean KLD | 0.113232 | 0.113070 | −0.000162 | **0.000064** | 0.004556 |
| top-1 | 89.6981% | 89.7043% | +0.000062 | 0.000154 | 0.003757 |

配对 SE 比未配对小约 71 倍；tensor 的 mean KLD 比 split 低 `0.000162 ± 0.000064`（约 −2.5σ），方向是 tensor 略好、不是回退。对照作者 NVFP4 包上 tensor vs split 的 `+0.000016 ± 0.000090`（配对 SE 0.00009），两者都是配对后误差棒极小的量级，STQ 的差值甚至略偏向 tensor。

### 4.6 作者代码审查后的 `tree_window` 修复（commit `ac0dfbb0`）

作者阅读 `99c4e97b` 指出：`tree_window` 对移动行同时做了 `row1_[k] = tc.path[k]` 和把卡 1 的 `logits1_` 从 `tc.path[k]` 复制到 `k`，两者只能留一个；否则之后的 `whole_rows(k)` 按 `row1_[k]` 读 `logits1_[path[k]]`，而该位置可能已被后面的行复制覆盖（如 path=0,2,3：k=1 读 place 2，k=2 又把 node 3 写进 place 2）。作者 `841d19ab75` 只设 `row1_`、不移动卡 1 的行。

已按此修复：`session_decode.cpp` 的 `tree_window` 删除 `logits1_` 复制段（只保留 `row1_[k] = tc.path[k]`），修复并入第三个提交，GitHub 分支新提交 `ac0dfbb0`；本地 `port/bin/basalt.exe` 重新编译。修复后重跑常规/JSON schema/工具调用/GBNF（含 grammar 拒绝重采样）请求，输出与 P1 逐字段一致。

说明：修复前的调试日志确认该路径可达——例如 tree `path=0,1,3,8,9,10,11,12,13,15`（L=10）后 `whole_rows(row0=2, row1=3)`，旧版会读到被 k=3 覆盖后的 node 8 卡 1 词；但该次 redraw 选中的是小写英文 token（卡 0 词表段 `[0,110592)`），所以最终 token 未变。只有重选 token 落在卡 1 词表段（`[110592,202048)`，如 `巴黎` 130876、`Москва` 123852）时才会改变输出；这也是作者所说“普通 greedy 不一定触发、grammar 下整行重采样才触发”的机制。

### 4.7 Rebase 到作者 head `47926217c`（2026-12-28）

作者 19:25 回复后按建议 rebase：

- 作者新 head `47926217c` 内含 main `8d5b9b61a`：`PromptPath::stage` 统一负责 token/position 暂存（`tensor_embed` 已改用、不再自行拷贝）；prompt 异常后由 `Session::drain_split_prompt_error` 在 tensor 模式下等两卡、失败则结束引擎，`tensor_read` 不再自行清理。
- 我们的三个提交从 `b9128949` rebase 到 `47926217c`，无冲突；重基后提交为 `1d5ec0265`（STQ tensor）/ `8b7222076`（P1）/ `63e6b93ef`（候选词 head split + `tree_window` 修复），GitHub 分支已更新，三个补丁按新基线重生成。
- STQ 路径核对：`tensor_prompt_stq` 的 token/position 通过 `PromptPath::tensor_embed` / `positions` 提交，新 head 下这两者都走 `PromptPath::stage`；STQ 代码没有自己的 token 拷贝，也没有自行 catch/清理（唯一的显存拷贝是两卡间激活 `x_rows` 交换，不属于 prompt 输入），异常从 `tensor_prompt_stq` 抛到 `tensor_read`，再由 `prefill_chunk` / `prefill_embeddings` 的 catch 调 `drain_split_prompt_error`。
- 重新 clean build（3 分 23 秒，exit 0）并在 2×RTX 5060 Ti + STQ pack 上验证：

| 检查项 | 结果 |
|---|---|
| 3 项固定贪心 prompt | `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`，与 P1 一致 |
| seeded `top_k=20` / `top_k=100` | 与 P1 逐字段一致 |
| `logprobs` + `top_logprobs=3` | 正文与逐 token logprobs 与 P1 一致 |
| GBNF（含 grammar 重采样） | 与 P1 一致 |

日志与对比 JSON：`E:/AI/basalt/work/rebased/rebase_test/`（`rebase_compare.json`、`rebase_compare_gbnf.json`、`serve_*.log`）。测试期间临时停 8000 生产，结束后已恢复 `basalt-headsplit.exe` 并确认 `loaded: true`。

### 4.8 Rebase 后提交上的 ABBA（作者要求重测，2026-12-28 晚）

作者审阅 `63e6b93ef` 后要求按 `CONTRIBUTING.md` 在 rebase 后提交上重做 ABBA，并给出候选/基线精确提交、功耗墙和原始输出。已按同款 `basalt-bench` 命令做两轮 ABBA（A1 P1 → B1 候选 → B2 候选 → A2 P1，4 次按顺序）：基线 `8b7222076`（P1），候选 `63e6b93ef`（候选词 head split + `tree_window` 修复），两者都在 `47926217c` 上构建；功耗墙双卡均 180 W；`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision --seed 7 -t conv,struct,prose -p 16384,65536`；稠密模型无专家分层。

第 2 轮（同版本重复误差 ≤0.3%，作为主证据）：

| 指标 | A1 P1 | B1 候选 | B2 候选 | A2 P1 | P1 均值 | 候选均值 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 117.22 | 120.89 | 120.58 | 116.99 | 117.11 | 120.73 | **+3.09%** |
| struct tok/s | 446.17 | 456.28 | 457.64 | 444.86 | 445.51 | 456.96 | **+2.57%** |
| prose tok/s | 83.43 | 85.84 | 85.80 | 83.81 | 83.62 | 85.82 | **+2.63%** |
| pp16384 tok/s | 2069.80 | 2068.51 | 2071.88 | 2069.28 | 2069.54 | 2070.20 | +0.03% |
| pp65536 tok/s | 1817.93 | 1820.80 | 1820.34 | 1820.34 | 1819.13 | 1820.57 | +0.08% |
| conv ms/window | 33.673 | 32.653 | 32.736 | 33.740 | 33.707 | 32.695 | −3.00% |
| struct ms/window | 34.704 | 33.934 | 33.834 | 34.806 | 34.755 | 33.884 | −2.51% |
| prose ms/window | 33.677 | 32.733 | 32.748 | 33.526 | 33.602 | 32.741 | −2.56% |

第 2 轮 prose/code prompt ABBA（temperature 0、max_tokens 1024、每 prompt 每 pass 1 warmup+6 rounds、`--max-running 2`，按 pass 中位）：prose P1 142.97/143.13 → 候选 146.79/146.29（**+2.44%**）；code P1 128.86/128.50 → 候选 132.26/131.83（**+2.62%**）。

第 1 轮在同一晚更早，机器在会话内出现约 6–7% 的向下漂移（P1 A1→A2：conv 123.91→115.42、struct 467.28→438.08、prose 87.20→82.31），因此矩阵均值偏高（+4.54/+5.20/+3.31%），prompt ABBA 噪声大（prose +0.83%、code −0.95%）。两轮原始 JSON、引擎/draft 日志、每 2 秒功耗采样都在 `bench/rebase_abba/`，主证据采用第 2 轮。

备注：引擎自报提交带 `-dirty`，因本地 CUDA 12.8 构建有 3 个不在提交内的兼容改动（`vmm.cpp`、`window_gemm.cuh`、`release.yml`），提交本身即上述精确哈希。

### 4.9 PR1 的 split vs tensor ABBA（作者要求，2026-12-28 深夜）

作者 15:16Z 回复指出：上面的 ABBA 数字属于 `63e6b93ef`（第二/第三个提交），而第一个 PR（`1d5ec0265` + `8b7222076`）的主张是 **STQ tensor 模式 vs STQ split 模式**，需要同样四次顺序、以 `--gpu-mode split` 为基线的 ABBA；同时要求在第一个 PR 的说明里点名三处 CUDA 12.8 本地改动。

同一 exe `basalt-p1-8b7222076.exe`（`8b7222076`）只改 `--gpu-mode`（A = `split`，B = `tensor`），`basalt-bench` 命令与 §4.8 相同（`--seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`），双卡 180 W，跑前停掉 8000 生产服务，A1 → B1 → B2 → A2：

| 指标 | A1 split | B1 tensor | B2 tensor | A2 split | split 均值 | tensor 均值 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 91.55 | 115.97 | 116.82 | 90.98 | 91.27 | 116.39 | **+27.53%** |
| struct tok/s | 340.04 | 440.69 | 444.11 | 338.22 | 339.13 | 442.40 | **+30.45%** |
| prose tok/s | 64.58 | 82.72 | 83.17 | 63.82 | 64.20 | 82.95 | **+29.20%** |
| pp16384 tok/s | 1800.44 | 2024.97 | 2067.99 | 1792.44 | 1796.44 | 2046.48 | **+13.92%** |
| pp65536 tok/s | 1490.76 | 1777.01 | 1816.82 | 1486.04 | 1488.40 | 1796.91 | **+20.73%** |
| conv ms/window | 43.401 | 34.039 | 33.791 | 43.675 | 43.538 | 33.915 | −22.10% |
| struct ms/window | 45.035 | 35.135 | 34.865 | 45.276 | 45.156 | 35.000 | −22.49% |
| prose ms/window | 43.260 | 33.967 | 33.783 | 43.777 | 43.519 | 33.875 | −22.16% |

同版本重复误差：split ≤1.2%，tensor ≤2.2%。draft 接受率 seq：conv 20.0% vs 19.8%、struct 96.0% vs 97.2%、prose 12.0% vs 12.1%；两种模式并非逐位一致（求和顺序不同），生成 token 数略有差异（conv 1049 vs 1200、struct 6202 vs 6178、prose 1084 vs 1093）。

Prompt ABBA（temperature 0、max_tokens 1024、1 warmup + 6 rounds、`--max-running 2`、`--max-context 1048576`，按 pass 中位）：prose split 98.32/98.34 → tensor 142.51/142.61（**+44.98%**）；code split 100.34/100.37 → tensor 127.88/127.99（**+27.48%**）。

原始 JSON、`.err`、引擎/draft 日志、功耗采样与脚本在 `bench/pr1_split_tensor_abba/`。

第一个 PR 说明需点名的三处 CUDA 12.8 本地改动（不在提交内）：`src/core/vmm.cpp`（CUDA 13 属性常量）、`src/kernels/cuda/window_gemm.cuh`（256-bit load 降级为两次 16B load）、`.github/workflows/release.yml`（CUDA 版本）；上游官方构建用 CUDA 13 工具链，不需要这三处。

### 4.10 STQ prompt 双 lane 在飞 + 分片「边算边传」与 #3687 对齐（2026-12-29）

作者最新评论中的「别人发现 bug」是 NVFP4 tensor prompt 的性能回归（#3687 未应用到 tensor 路径，作者已合入 `15044f509`），**不是数值错误**。它对我们 STQ prompt 的同类影响是：同步单 chunk、每层两次全屏障、无 `draft_reaches` 跳过、最后一层非 `kv_only` 截断，因此按作者思路把 STQ prompt 改成两条 `PromptLane` 并行。

基线 `63e6b93ef` vs 候选 `7b4b17ad8`（`museglimmer: run two STQ prompt lanes and produce sliced partial sums in flight`，补丁 `patches/04-stq-prompt-lanes.patch`），均在 `47926217c` 之上，同机 2×RTX 5060 Ti Gen5 x8：

- 每条 lane 独立 `TpSync stq_prompt_sync[2][2]`、独立 STQ scratch `stq_prompt_pool[2][2]`、独立 page-locked staging `stq_stage[2]` 与事件；decode 的 `stq_sync` 退回纯 FP32 all-reduce。两 chunk 同时在飞，靠 `PromptLane::read[r][l]` 逐层保证后一个 chunk 的 K/V 写入在前一个 chunk 的该层 attention 读取之后。
- `PromptPath::forward_stq_tp` 接收 `kv_only` / `before_read` / `read`：按 #3687 在最后一个中间 chunk 的最后一层只写 K/V 就返回（跳过 attention 输出、O/down 部分和与 MLP）；`tensor_read` 用 `draft_reaches` / `note_skip` 跳过不会被 drafter 读到的 chunk。NVFP4 路径 `tensor_attn` 同步补上 `kv_only`。
- O 与 down 的部分和改成 `tp_packed_begin(..., produce)`：`produce(r0, nr)` 在该切片打包/过 PCIe 之前才计算该切片的 `stq_o` / `stq_swiglu + stq_down` GEMM，计算与分片传输重叠，且不引入额外量化或改变任何求和顺序。

**正确性**（`bench/stq_lanes/verify.json`）：8/8 逐字段与基线完全一致——短/中/长贪心、2232-token 多 chunk 贪心（触发双 lane + `kv_only`）、seeded `top_k=20`、`logprobs` + `top_logprobs=3`、GBNF、strict JSON schema/tool。

**长 prompt ABBA**（`bench/stq_lanes/long_abba/abba.json`，每段不重复前缀，3 轮 × 2 长度，A1 → B1 → B2 → A2，`max_tokens=1` 以墙钟近似 TTFT，提示词约 8715 / 17158 tokens）：

| 输入长度 | base A1 中位 | cand B1 中位 | cand B2 中位 | base A2 中位 | base 中位 | cand 中位 | 加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ~8715 tok | 4.270 s | 3.987 s | 3.938 s | 4.280 s | 4.275 s | 3.963 s | **+7.89%** |
| ~17158 tok | 8.472 s | 7.807 s | 7.718 s | 8.532 s | 8.489 s | 7.802 s | **+8.80%** |

短 prompt（373 / 210 tok，单 chunk）的标准矩阵 decode 吞吐持平（prompt 已缓存，无双 lane 可用）：`bench/stq_lanes/abba_*.json`。

**Basalt 0.12.0 评估**：v0.12.0（`09a63c28`，2026-12-28）相对 rebase 基线 `8d5b9b61a` 领先 75 个 main 提交，Qwen4-35B-A3B 单卡 decode ~+7%，Muse Glimmer 单卡 prompt 提升但 decode 约 −2%；主分支没有 Muse tensor 支持，整体升级不会给 STQ 双卡 tensor 带来直接收益，还要把 4 个补丁重新 rebase 并全量重测，故**暂不整体升级**，只选择性吸收 #3687 思路（已在本次提交完成）。

**生产切换（2026-12-29 18:44）**：桌面 `启动-STQ-3.00bpw（双卡Tensor 1M）.bat` 的 `ENGINE` 已切到 `E:\AI\basalt\work\run-4358\bin\basalt-stq-lanes.exe`（`7b4b17ad8`，旧 `basalt-headsplit.exe` 与 bat 备份 `.bat.bak-20261229` 均保留作回退）。切换前后在同一 8000 端口生产实例上跑 7 项请求（短/中/长贪心、2232-token 多 chunk、seeded `top_k=20`、`logprobs`、strict JSON schema/tool），`finish_reason` / `message` / `logprobs` / 用法逐字段 **7/7 一致**（`bench/stq_lanes/prod_old.json` vs `prod_new.json`）。

原始 JSON、serve 日志与脚本见 `bench/stq_lanes/`。本次未再向 PR #4358 评论区追加内容。
