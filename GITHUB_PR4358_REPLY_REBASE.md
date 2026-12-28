# Reply to Anonym0usWork1221 (2026-12-28 11:25Z comment): rebase onto 47926217c

Post as a new comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste; the token has no write access there).

## English (copy this)

```markdown
@Anonym0usWork1221 Done — rebased onto `47926217c` and rebuilt/verified.

**1. Branch is now on `47926217c` (main `8d5b9b61a` inside)**

New commits on https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor:
- `1d5ec0265` — STQ_PAIR1 packs in two-card tensor mode
- `8b7222076` — fuse the decode all-reduce with add_norm_pack / ffn_end
- `63e6b93ef` — score the main head on both cards (candidate words, STQ port) + the `tree_window` `row1_` fix

The rebase applied without conflicts; patches are regenerated against `47926217c`.

**2. STQ path check against the two new prompt rules**

- `tensor_prompt_stq` already gets tokens/positions through `PromptPath::tensor_embed` (card 0) and `PromptPath::positions` (card 1), so on the new head both go through `PromptPath::stage`. The STQ path has no token/position copies of its own (`forward_stq_tp` receives `pos`; its only own copy is the activation `x_rows` exchange between cards, not prompt input).
- The STQ path has no catch/cleanup of its own: exceptions from `tensor_prompt_stq` propagate through `tensor_read` to the `try/catch` in `prefill_chunk` (and `prefill_embeddings` for picture rows), which calls `Session::drain_split_prompt_error`. So a prompt error in STQ tensor mode now drains both cards and retires the engine if it cannot.

**3. Rebuild and checks (STQ pack, 2×RTX 5060 Ti, `--gpu 0,1 --gpu-mode tensor --kv int8 --spec 16 --max-context 1048576`)**

- Clean build Windows / CUDA 12.8 (3m23s, exit 0).
- The three fixed greedy prompts: `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`, equal to our P1 build.
- Seeded `top_k=20` and `top_k=100`: identical to P1 field for field.
- `logprobs` + `top_logprobs=3`: content and per-token logprobs identical to P1.
- GBNF (including grammar redraws): content identical to P1.

The earlier ABBA throughput numbers were measured on the pre-rebase `b9128949` build; the code is the same modulo these upstream prompt changes. Updated report: `bench/STANDARD_MATRIX_REPORT.md` §4.7.
```

## 中文对照（仅供参考）

```markdown
@Anonym0usWork1221 已完成——重基到 `47926217c` 并重新编译验证。

**1. 分支已到 `47926217c`（内含 main `8d5b9b61a`）**

https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor 新提交：
- `1d5ec0265` — STQ_PAIR1 packs in two-card tensor mode
- `8b7222076` — fuse the decode all-reduce with add_norm_pack / ffn_end
- `63e6b93ef` — score the main head on both cards (candidate words, STQ port) + `tree_window` 的 `row1_` 修复

rebase 无冲突；补丁已按 `47926217c` 重新生成。

**2. 对照两条新 prompt 规则核对 STQ 路径**

- `tensor_prompt_stq` 的 token/position 本来就走 `PromptPath::tensor_embed`（卡 0）和 `PromptPath::positions`（卡 1），新 head 下两者都经过 `PromptPath::stage`。STQ 路径没有自己的 token/position 拷贝（`forward_stq_tp` 直接接收 `pos`；唯一的自有拷贝是两卡间激活 `x_rows` 交换，不是 prompt 输入）。
- STQ 路径没有自己 catch/清理：异常从 `tensor_prompt_stq` 经 `tensor_read` 抛到 `prefill_chunk`（图片行是 `prefill_embeddings`）的 try/catch，由它调用 `Session::drain_split_prompt_error`。所以 STQ tensor 模式下的 prompt 报错现在也会等两卡，等不到就结束引擎。

**3. 重新编译与校验（STQ 包，2×RTX 5060 Ti，`--gpu 0,1 --gpu-mode tensor --kv int8 --spec 16 --max-context 1048576`）**

- Windows / CUDA 12.8 clean build（3 分 23 秒，exit 0）。
- 三项固定贪心 prompt：`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`，与我们的 P1 构建一致。
- seeded `top_k=20` / `top_k=100`：与 P1 逐字段一致。
- `logprobs` + `top_logprobs=3`：正文与逐 token logprobs 与 P1 一致。
- GBNF（含 grammar 重采样）：正文与 P1 一致。

之前的 ABBA 吞吐是在重基前的 `b9128949` 构建上测的；除这次上游 prompt 改动外代码相同。更新后的报告：`bench/STANDARD_MATRIX_REPORT.md` §4.7。
```
