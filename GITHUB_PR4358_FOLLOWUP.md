# Follow-up for PR #4358 (after rebase onto b9128949 + full quality suite + head-split comparison)

Post as a new comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste, or a classic `public_repo` PAT; the fine-grained token has no write access on `jesdga95/basalt`).

## English comment (copy this)

```markdown
@Anonym0usWork1221 Thanks for the detailed reply and for pushing the rebased head. We rebased our three commits onto `b9128949` (context-only differences: `prompt.hpp`'s new `forward` signature and `tensor.cpp`'s `shared_bytes` -> `main_shared_bytes` rename), rebuilt clean on Windows/CUDA 12.8, and finished both items you asked for.

**Updated branch (3 commits on `b9128949`):** https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor
- `648626e` STQ_PAIR1 packs in two-card tensor mode
- `2ac1b9c` fuse the decode all-reduce with `add_norm_pack` / `ffn_end` (STQ decode path)
- `52bfd8d` score the main head on both cards

**1. Full quality-suite / KLD gate: STQ tensor vs split** (`--gpu 0,1 --kv int8 --spec 0`, 417 conversations / 322,164 assistant rows, `ref_glimmer15_bf16_assistant.safetensors`, same model pack both sides):

| | split | tensor (2 cards) |
|---|---|---|
| mean KLD | `0.113232 ± 0.003244` | `0.113070 ± 0.003244` |
| top-1 agreement | `89.698%` | `89.704%` |
| PPL ratio | `1.13425` | `1.13450` |
| median KLD | `0.004636` | `0.004649` |
| p99 KLD | `1.3024` | `1.2963` |
| wall time, same 417 convs | 1316.5 s | 914.8 s |

Paired difference in mean KLD is `-0.000162`, far inside the `±0.0032` error bar; the smoke slice (21 conv / 20,894 rows) agreed too (`0.119382` vs `0.119009`, Δ `-0.000373`). Greedy outputs are bit-identical to the P1 reference on the three fixed prompts (`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`) and both `--max-running 2` concurrent responses also hash to `5dd272b4f316`. Engine log: `weights: 10.47 GiB of STQ_PAIR1 tensor-sharded across 2 cards`, `layers 0-51 (tensor shard 0/2)` and `(tensor shard 1/2)`, `STQ all-reduce over host memory, 425984 FP32 decode / 13631488 packed prompt values`. Raw JSON + engine logs are under `bench/newhead/` and `bench/newhead/full/` on the HF page below.

**2. Main-head split: our `52bfd8d` vs your `ours` branch `841d19ab75`** (code-level comparison; happy to run both on the same rows if you want numbers):

| | ours `52bfd8d` | yours `841d19ab75` |
|---|---|---|
| pack formats | STQ_PAIR1 head path (`wgemm` + `softcap_rows(ld_out)`) | NVFP4 only: `window_gemm::cut_rows()` returns 0 unless `Format::Nvfp4`, `n == 1`, `Store` |
| bytes over PCIe per window | whole rows `[r0, V)` card 1 -> card 0: 97,664 × f32 = 381.5 KiB/row (pinned D2H, then 2D H2D); ~28 µs/row at our measured 27.5/25.5 GB/s, ~0.44 ms for a 17-row window | only each row's first k words (greedy 1; sampling top-k ≤ 64), a few hundred bytes; sampler merges both cards' candidate lists; whole rows only on fallback (requested logits, history/penalties, grammar mask, wide top-k) |
| size | 8 files, +147/−32 | 13 files, +414/−30 (adds sampler kernels + a draft test) |
| base | `b9128949` (current #4358 head) | `a246a92750` (90 ahead / 1100 behind `b9128949` as of 2026-12-27) |
| measured gain (ABBA, `ec81fa82`) | prose 121.94 -> 123.53 tok/s (+1.31%), code 141.06 -> 142.74 (+1.18%) | not built here |

Our reading: your candidate-word scheme is the better design — it moves only a few hundred bytes per row on narrow draws (greedy / top-k ≤ 64) instead of our 381.5 KiB/row, and `--max-running 2` here uses top-k 64 so it hits the narrow path. Ours only exists because STQ does not use NVFP4 `window_gemm`. **So we would rather build on yours than open a competing head-split PR:** for NVFP4, yours (`841d19ab75`) is the head split; for STQ we would rebase your commit onto `b9128949` (keeping your authorship), keep our already-bit-exact STQ row cut at `r0 = draft_head_rows0`, and replace the whole-row copy with your `first_words` + merge path (same fallbacks: requested logits, history/penalties, grammar mask, wide top-k). Our `52bfd8d` would stay as a local A/B baseline only, not a separate PR. If you would rather open the head split yourself first, we will just wait for it and add the STQ piece on top — your call. The STQ tensor commit (`648626e`) + P1 (`2ac1b9c`) stand alone as their own PR as you suggested.

Config, patches against `b9128949`, bilingual README (EN/ZH) and raw data: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti (no weights).
```

## 中文对照（仅供参考）

```markdown
@Anonym0usWork1221 感谢详细回复和推送重基后的 head。我们已把三个提交重基到 `b9128949`（差异只是上下文：`prompt.hpp` 新的 `forward` 签名、`tensor.cpp` 的 `shared_bytes` 改名 `main_shared_bytes`），在 Windows/CUDA 12.8 上 clean rebuild，并完成了你提的两点。

**更新后的分支（基于 `b9128949` 的 3 个提交）**：https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor
- `648626e` STQ_PAIR1 packs in two-card tensor mode
- `2ac1b9c` fuse the decode all-reduce with `add_norm_pack` / `ffn_end`（仅 STQ decode 路径）
- `52bfd8d` score the main head on both cards

**1. 完整 quality suite / KLD gate：STQ tensor vs split**（`--gpu 0,1 --kv int8 --spec 0`，417 会话 / 322,164 assistant 行，`ref_glimmer15_bf16_assistant.safetensors`，两侧同一模型 pack）：

| | split | tensor（双卡） |
|---|---|---|
| mean KLD | `0.113232 ± 0.003244` | `0.113070 ± 0.003244` |
| top-1 一致率 | `89.698%` | `89.704%` |
| PPL ratio | `1.13425` | `1.13450` |
| median KLD | `0.004636` | `0.004649` |
| p99 KLD | `1.3024` | `1.2963` |
| 同样 417 会话墙钟 | 1316.5 s | 914.8 s |

mean KLD 配对差 `-0.000162`，远小于 `±0.0032` 误差棒；smoke（21 会话 / 20,894 行）也一致（`0.119382` vs `0.119009`，Δ `-0.000373`）。三项固定 prompt 贪心输出与 P1 参考逐位一致（`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`），`--max-running 2` 双并发两路也都是 `5dd272b4f316`。引擎日志：`weights: 10.47 GiB of STQ_PAIR1 tensor-sharded across 2 cards`，`layers 0-51 (tensor shard 0/2)` 与 `(tensor shard 1/2)`，`STQ all-reduce over host memory, 425984 FP32 decode / 13631488 packed prompt values`。原始 JSON 与引擎日志在下方 HF 页面的 `bench/newhead/` 与 `bench/newhead/full/`。

**2. 主 head 双卡切分：我们的 `52bfd8d` vs 你 `ours` 分支的 `841d19ab75`**（代码层面；需要实测数字的话我们可以在同一批 rows 上把两个都跑）：

| | 我们 `52bfd8d` | 你 `841d19ab75` |
|---|---|---|
| 适用 pack | STQ_PAIR1 head 路径（`wgemm` + `softcap_rows(ld_out)`） | 仅 NVFP4：`window_gemm::cut_rows()` 只在 `Format::Nvfp4`、`n == 1`、`Store` 时返回非 0 |
| 每个窗口过 PCIe 字节 | 卡 1 整行 `[r0, V)` 回传卡 0：97,664 × f32 = 381.5 KiB/行（pinned D2H 再 2D H2D）；实测 27.5/25.5 GB/s 下 ~28 µs/行，17 行窗口 ~0.44 ms | 只回传每行前 k 个候选词（greedy 1；采样 top-k ≤ 64），几百字节；采样器合并两卡候选表；只有回退场景（请求 logits、history/penalties、grammar mask、宽 top-k）才整行回传 |
| 规模 | 8 文件，+147/−32 | 13 文件，+414/−30（含采样 kernel 与一个 draft 测试） |
| 基线 | `b9128949`（#4358 当前 head） | `a246a92750`（2026-12-27 相对 `b9128949` 领先 90 / 落后 1100） |
| 实测收益（ABBA，`ec81fa82`） | prose 121.94 -> 123.53 tok/s（+1.31%），code 141.06 -> 142.74（+1.18%） | 本机未编译 |

我们的判断：你的“只传候选词”方案更好——窄采样（greedy / top-k ≤ 64）下每行只过几百字节，而我们是整行 381.5 KiB；本机 `--max-running 2` 正好用 top-k 64，走的就是窄路径。我们的实现只是因为 STQ 不走 NVFP4 `window_gemm` 才存在。**所以我们更愿意基于你的来做，而不是另提一个竞争性的 head split PR**：NVFP4 上以你 `841d19ab75` 为准；STQ 上我们把你的提交重基到 `b9128949`（保留你的作者信息），沿用我们已 bit-exact 的 STQ 行切分（`r0 = draft_head_rows0`），把整行回传换成你的 `first_words` + 合并路径（回退条件相同：请求 logits、history/penalties、grammar mask、宽 top-k）。我们的 `52bfd8d` 只留作本地 A/B 对照，不单独提 PR。如果你更愿意自己先提 head split，我们就等你的 PR 落地再在上面加 STQ——由你决定。STQ tensor（`648626e`）+ P1（`2ac1b9c`）按你说的单独成 PR。

配置、针对 `b9128949` 的补丁、双语 README（EN/ZH）与原始数据：https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti （不含权重）。
```
