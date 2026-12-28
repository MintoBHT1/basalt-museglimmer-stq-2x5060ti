# Follow-up for PR #4358 (after rebase onto b9128949 + full quality suite + head-split comparison/port)

Post as a new comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste, or a classic `public_repo` PAT; the fine-grained token has no write access on `jesdga95/basalt`).

## English comment (copy this)

```markdown
@Anonym0usWork1221 Thanks for the detailed reply and for pushing the rebased head. We rebased our commits onto `b9128949`, rebuilt clean (Windows/CUDA 12.8), finished the full quality-suite gate, and also **ported your head split (`841d19ab75`) onto `b9128949` for STQ** instead of proposing our whole-row prototype.

**Updated branch (3 commits on `b9128949`):** https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor
- `648626e` STQ_PAIR1 packs in two-card tensor mode
- `2ac1b9c` fuse the decode all-reduce with `add_norm_pack` / `ffn_end` (STQ decode path)
- `ac0dfbb0` score the main head on both cards — your candidate-word design ported to STQ (`Co-authored-by: Anonym0usWork1221`)

**1. Full quality-suite / KLD gate: STQ tensor vs split** (`--gpu 0,1 --kv int8 --spec 0`, 417 conversations / 322,164 assistant rows, `ref_glimmer15_bf16_assistant.safetensors`, same model pack both sides):

| | split | tensor (2 cards) |
|---|---|---|
| mean KLD | `0.113232 ± 0.003244` | `0.113070 ± 0.003244` |
| top-1 agreement | `89.698%` | `89.704%` |
| PPL ratio | `1.13425` | `1.13450` |
| median KLD | `0.004636` | `0.004649` |
| p99 KLD | `1.3024` | `1.2963` |
| wall time, same 417 convs | 1316.5 s | 914.8 s |

Paired difference in mean KLD is `-0.000162`, far inside the `±0.0032` error bar; the smoke slice (21 conv / 20,894 rows) agreed too (`0.119382` vs `0.119009`, Δ `-0.000373`). Greedy outputs are bit-identical to the P1 reference on the three fixed prompts (`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`) and both `--max-running 2` concurrent responses also hash to `5dd272b4f316`. Engine log: `weights: 10.47 GiB of STQ_PAIR1 tensor-sharded across 2 cards`, `layers 0-51 (tensor shard 0/2)` and `(tensor shard 1/2)`, `STQ all-reduce over host memory, 425984 FP32 decode / 13631488 packed prompt values`. Raw JSON + engine logs are under `bench/newhead/` and `bench/newhead/full/`.

**2. Main head split: your `841d19ab75` is the design; we ported it to STQ as `ac0dfbb0` (our old whole-row `52bfd8d` is dropped as a PR candidate)**

Your version only runs on NVFP4 (`cut_rows()` requires `Format::Nvfp4`, `n == 1`, `Store`); the STQ head uses `wgemm` + `softcap_rows` and card 1 already holds `[draft_head_rows0, V)` rows for the drafts. Our port keeps your candidate-word scheme (`first_words` / `place_words` / `RowWord`, narrow draws greedy 1 / top-k ≤ 64, whole rows on logprobs, bias, penalties, grammar masks, wide top-k) and adapts `cut_rows` to `b9128949`'s non-rounds plans (both parts keep the same K slices as the whole). `first1 = 110592` (816 × 128 tile round), `n1 = 91456`; card 0 words `[0, 110592)`, card 1 `[110592, 202048)`.

Verified on `b9128949`:
- 3 greedy bit-exact prompts `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631` equal to P1; both `--max-running 2` responses hash `5dd272b4f316`.
- 5 paths compared field-for-field against P1 and identical: greedy, seeded `top_k=20`, `top_k=64`, wide `top_k=100` (whole-row fallback), `logprobs` (whole-row fallback + recovery).
- ABBA (same prompts/procedure as our earlier tables, 1 warmup + 6 rounds per prompt per pass, A1-B1-B2-A2); per-pass medians from 6 samples, because the box drifted ~5–8% between passes:

| Prompt | Pass 1 P1 → port | Pass 2 P1 → port |
|---|---|---|
| Prose | 149.34 → 154.28 (+3.31%) | 141.08 → 143.64 (+1.81%) |
| Code | 134.69 → 138.20 (+2.61%) | 126.87 → 129.05 (+1.72%) |

So the candidate-word port gives ≈+1.7–3.3% vs P1 (our old whole-row `52bfd8d` was +0.8–0.9% on `b9128949`, +1.2–1.3% on `ec81fa82`). Our `52bfd8d` stays only as a local A/B baseline; we are not proposing it. If you would rather land your `841d19ab75` first and have us update the STQ port on top, that works for us too. The STQ tensor commit (`648626e`) + P1 (`2ac1b9c`) stand alone as their own PR as you suggested.

**3. Your standard `basalt-bench` matrix and upstream tests on our STQ port**

Using your exact benchmark command (`--seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`) with our STQ pack and `--kv int8`, ABBA (P1 → `ac0dfbb0` port):

| | conv | struct | prose | pp16384 | pp65536 |
|---|---:|---:|---:|---:|---:|
| P1 (A1/A2 mean) | 116.25 tok/s | 443.12 tok/s | 83.03 tok/s | 2042 tok/s | 1794 tok/s |
| port (B1/B2 mean) | 118.15 tok/s | 448.89 tok/s | 84.50 tok/s | 2013 tok/s | 1816 tok/s |
| change | +1.64% | +1.30% | +1.77% | -1.43% | +1.22% |

We also ran your `--kv nvfp4` on the STQ pack: it is ~1.2–1.7% faster per window than `--kv int8`, but on Muse Glimmer NVFP4 KV only compresses the 13 global layers while the 39 window rings stay fp16 (42.7 KiB/token vs int8's 27.6 KiB/token), and your own precision doc scores it worse against BF16 (KLD 0.0538 / 92.74% top-1 vs int8's 0.0493 / 93.09%), so we keep `--kv int8` for serving.

Upstream tests on our port build: `ctest -L cpu` **169/169 pass**; `museglimmer_tensor_parity` (38 checks, incl. `--bench`), `museglimmer_attn_parity`, `museglimmer_glue_parity`, `museglimmer_stq_dense_parity`, `museglimmer_stq_prompt_parity`, `museglimmer_draft`, `museglimmer_batch_draft_tensor` and `museglimmer_kv_state` all pass with the STQ pack.

Side-by-side against your `--gpu 0,1` NVFP4 + `--kv nvfp4` tensor numbers (conv 137.85 / struct 513.75 / prose 102.55 tok/s, pp16k 4815 / pp65k 3812 tok/s): our STQ + `--kv int8` port reaches 85.7% / 87.4% / 82.4% of those decode rates (per-window 33.41 / 34.49 / 33.25 ms vs your 29.21 / 30.12 / 29.02 ms, a consistent +14.4–14.6%) and 41.8% / 47.6% on prefill. Our PCIe link is faster (2× Gen5 x8, AR 41 µs vs your Gen5 x8 + Gen4 x4 behind chipset), so the gap is the STQ pack's kernels rather than tensor parallelism. Full table, raw JSON, engine logs and test logs: https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/blob/main/bench/STANDARD_MATRIX_REPORT.md

Config, patches against `b9128949`, bilingual README (EN/ZH) and raw data: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti and https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti (no weights).
```

## 中文对照（仅供参考）

```markdown
@Anonym0usWork1221 感谢详细回复和推送重基后的 head。我们把提交重基到 `b9128949`、clean rebuild（Windows/CUDA 12.8），跑完了完整 quality-suite，并且**把你的 head split（`841d19ab75`）移植到了 `b9128949` 的 STQ 上**，而不是提我们那个整行回传的原型。

**更新后的分支（基于 `b9128949` 的 3 个提交）**：https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor
- `648626e` STQ_PAIR1 packs in two-card tensor mode
- `2ac1b9c` fuse the decode all-reduce with `add_norm_pack` / `ffn_end`（仅 STQ decode 路径）
- `ac0dfbb0` score the main head on both cards —— 你的候选词方案移植到 STQ（`Co-authored-by: Anonym0usWork1221`）

**1. 完整 quality suite / KLD gate：STQ tensor vs split**（`--gpu 0,1 --kv int8 --spec 0`，417 会话 / 322,164 assistant 行，`ref_glimmer15_bf16_assistant.safetensors`，两侧同一模型 pack）：

| | split | tensor（双卡） |
|---|---|---|
| mean KLD | `0.113232 ± 0.003244` | `0.113070 ± 0.003244` |
| top-1 一致率 | `89.698%` | `89.704%` |
| PPL ratio | `1.13425` | `1.13450` |
| median KLD | `0.004636` | `0.004649` |
| p99 KLD | `1.3024` | `1.2963` |
| 同样 417 会话墙钟 | 1316.5 s | 914.8 s |

mean KLD 配对差 `-0.000162`，远小于 `±0.0032` 误差棒；smoke（21 会话 / 20,894 行）也一致（`0.119382` vs `0.119009`，Δ `-0.000373`）。三项固定 prompt 贪心输出与 P1 参考逐位一致（`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`），`--max-running 2` 双并发两路也都是 `5dd272b4f316`。引擎日志：`weights: 10.47 GiB of STQ_PAIR1 tensor-sharded across 2 cards`，`layers 0-51 (tensor shard 0/2)` 与 `(tensor shard 1/2)`，`STQ all-reduce over host memory, 425984 FP32 decode / 13631488 packed prompt values`。原始 JSON 与引擎日志在 `bench/newhead/` 与 `bench/newhead/full/`。

**2. 主 head 双卡切分：以你的 `841d19ab75` 为方案，我们把它移植到 STQ 成 `ac0dfbb0`（旧的整行 `52bfd8d` 不再作为 PR 候选）**

你的版本只能跑 NVFP4（`cut_rows()` 要求 `Format::Nvfp4`、`n == 1`、`Store`）；STQ head 走 `wgemm` + `softcap_rows`，卡 1 本来就持有 `[draft_head_rows0, V)` 的行供 draft 使用。我们的移植保留你的候选词方案（`first_words` / `place_words` / `RowWord`，窄采样 greedy 1 / top-k ≤ 64，logprobs、bias、penalties、grammar mask、宽 top-k 时整行回退），并把 `cut_rows` 适配到 `b9128949` 的 non-rounds 规划（前后两段与整矩阵取相同 K 切片）。`first1 = 110592`（816 × 128 tile 取整），`n1 = 91456`；卡 0 词表 `[0, 110592)`，卡 1 `[110592, 202048)`。

在 `b9128949` 上验证：
- 三项贪心 bit-exact `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631` 与 P1 相等；`--max-running 2` 双并发两路都是 `5dd272b4f316`。
- 五条路径与 P1 逐字段对比完全一致：greedy、固定 seed `top_k=20`、`top_k=64`、宽采样 `top_k=100`（整行回退）、`logprobs`（整行回退再恢复）。
- ABBA（prompt/流程同前表，每 prompt 每轮 1 warmup + 6 rounds，A1-B1-B2-A2）；因机器在两个 pass 间漂移约 5–8%，按 pass 取 6 样本中位数：

| Prompt | Pass 1 P1 → port | Pass 2 P1 → port |
|---|---|---|
| 文字 | 149.34 → 154.28（+3.31%） | 141.08 → 143.64（+1.81%） |
| 代码 | 134.69 → 138.20（+2.61%） | 126.87 → 129.05（+1.72%） |

即候选词移植约 +1.7–3.3%（对比 P1；旧整行 `52bfd8d` 在 `b9128949` 上 +0.8–0.9%，在 `ec81fa82` 上 +1.2–1.3%）。`52bfd8d` 只留作本地 A/B 对照，我们不打算提它。如果你更愿意先合入你的 `841d19ab75`、我们再在上面更新 STQ 移植，也完全可以。STQ tensor（`648626e`）+ P1（`2ac1b9c`）按你说的单独成 PR。

**3. 用你的标准 `basalt-bench` 矩阵与上游测试验证我们的 STQ 移植**

照抄你 PR 的命令（`--seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`），仅换 STQ 包与 `--kv int8`，ABBA（P1 → `ac0dfbb0` port）：

| | conv | struct | prose | pp16384 | pp65536 |
|---|---:|---:|---:|---:|---:|
| P1（A1/A2 均值） | 116.25 tok/s | 443.12 tok/s | 83.03 tok/s | 2042 tok/s | 1794 tok/s |
| port（B1/B2 均值） | 118.15 tok/s | 448.89 tok/s | 84.50 tok/s | 2013 tok/s | 1816 tok/s |
| 变化 | +1.64% | +1.30% | +1.77% | -1.43% | +1.22% |

另外用 STQ 包跑了你的 `--kv nvfp4`：每窗口比 `--kv int8` 快约 1.2–1.7%，但 Muse Glimmer 的 NVFP4 KV 只压 13 层全局、39 层窗口仍 fp16（42.7 KiB/token，int8 为 27.6），而你自己的精度文档对 BF16 的评分也更差（KLD 0.0538 / top-1 92.74% vs int8 的 0.0493 / 93.09%），所以服务侧仍保留 `--kv int8`。

上游测试：port 构建上 `ctest -L cpu` **169/169 全通过**；`museglimmer_tensor_parity`（38 checks，含 `--bench`）、`museglimmer_attn_parity`、`museglimmer_glue_parity`、`museglimmer_stq_dense_parity`、`museglimmer_stq_prompt_parity`、`museglimmer_draft`、`museglimmer_batch_draft_tensor`、`museglimmer_kv_state` 在 STQ 包下全部通过。

与你 `--gpu 0,1` 的 NVFP4 + `--kv nvfp4` tensor 数字（conv 137.85 / struct 513.75 / prose 102.55 tok/s，pp16k 4815 / pp65k 3812 tok/s）并排比较：我们的 STQ + `--kv int8` port 达到 decode 速度的 85.7% / 87.4% / 82.4%（每窗口 33.41 / 34.49 / 33.25 ms vs 你的 29.21 / 30.12 / 29.02 ms，稳定慢 14.4–14.6%），prefill 为 41.8% / 47.6%。我们的 PCIe 链路更强（双 Gen5 x8、AR 41 µs；你是一条 Gen5 x8 + 一条芯片组后 Gen4 x4），因此差距来自 STQ 包的计算内核，而不是双卡张量并行。完整对比表、原始 JSON、引擎日志与测试日志：https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/blob/main/bench/STANDARD_MATRIX_REPORT.md

配置、针对 `b9128949` 的补丁、双语 README（EN/ZH）与原始数据：https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti 与 https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti （不含权重）。
```
