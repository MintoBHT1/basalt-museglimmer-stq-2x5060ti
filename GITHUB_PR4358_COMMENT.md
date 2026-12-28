# 发到上游 PR #4358 的评论

**为什么没自动发出去**：此前用的 fine-grained PAT 对 `jesdga95/basalt` 只有只读权限（`push:false`，且 fine-grained token 不能把别人的仓库加入授权列表），POST `/issues/4358/comments` 返回 `403 Resource not accessible by personal access token`。不是评论内容或网络问题。

## 两种发法

**方式 A（推荐，零权限，30 秒）**：用浏览器打开 <https://github.com/jesdga95/basalt/pull/4358>（登录 `MintoBHT1`），拉到最下面评论框，把下面「英文评论」整段粘贴进去，点 Comment。

**方式 B（让我自动发）**：创建一个 classic PAT：<https://github.com/settings/tokens/new?scopes=public_repo&description=pr4358-comment>，只需勾选 `public_repo` 一项，把生成的 `ghp_...` 发我，我发完你立刻撤销。
（注意：fine-grained PAT 做不了这件事，必须是 classic PAT；也不建议复用之前的 fine-grained token，它没有上游写权限。）

---

## 英文评论（粘贴这一段，PR 是英文仓库，建议只发英文）

```markdown
Thanks for #4358 — we built on `glimmer-tensor-exchange` (`ec81fa82`) to run **STQ_PAIR1** packs in two-card tensor mode on 2x RTX 5060 Ti (16 GB, no P2P). Sharing the working branch in case it is useful to fold into #4358 or follow it.

**Fork branch (3 commits on top of `ec81fa82`):** https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor

1. `a01dfa1c` — **STQ_PAIR1 tensor mode**: shard STQ dense layers across both cards (qgkv bands, gate/up row halves, K halves of attn_output/ffn_down), two-card STQ prompt chunks using the existing packed prompt collective, decode partial sums over FP32 `tp_allreduce_f32`. Removes the `STQ-Trellis packs run on one card or split mode` refusal.
2. `49f023dc` — **fuse decode all-reduce with `add_norm_pack` / `ffn_end`**: one fixed-grid kernel runs the existing PUSH protocol plus glue.cu's epilogue per row in glue's layouts/rounding, keeping sums in registers. Greedy outputs token-identical; ABBA (12 samples/prompt): **+0.36% prose / +0.32% code** at PCIe Gen5 x8.
3. `6746790b` — **split the main LM head across the two cards**: with a drafter, card 1 already holds `[draft_head_rows0, vocab_rows)` of `output.weight`, so both cards score the main head over the same split; card 0 writes its rows straight to logits, card 1 writes+softcaps to its own buffer, D2H to pinned staging, then 2D-H2D into columns `[r0, V)` ordered by an event. Greedy sha256 identical (`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`), including `--max-running 2` batch windows. ABBA: **+1.31% prose / +1.18% code**.

Config, patches, bilingual README (EN/ZH) and raw A/B JSON: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti (no weights).

Notes: decode exchange is FP32 and bit-identical; prompt uses the engine's existing 12-bit packed prompt collective like other tensor models. Per CONTRIBUTING the branch has no env switches — the local A/B gates and a bit-exact-but-slower MLP-down beside experiment (`-0.2~-0.7%`) were left out. Patched/tested on `ec81fa82` (CUDA 12.8/Windows); later heads up to `b2fd0f38` touch adjacent regions in `model.cpp`/`tensor.cpp`/`prompt.cpp`, so a small rebase may be needed. Happy to rebase/submit as a separate PR once #4358 lands.
```

## 中文对照（仅供参考，不建议一起发到 PR 里）

```markdown
感谢 #4358 —— 我们在 `glimmer-tensor-exchange`（`ec81fa82`）基础上，让 **STQ_PAIR1** pack 能在 2×RTX 5060 Ti（16 GB、无 P2P）上真正双卡 tensor 模式运行。把工作分支分享出来，供合入 #4358 或后续参考：

**分支（在 `ec81fa82` 之上 3 个提交）**：https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor

1. `a01dfa1c` — **STQ_PAIR1 tensor 模式**：STQ dense 层双卡切分（qgkv 行带、gate/up 行半、attn_output/ffn_down 的 K 半），prompt 分块复用现有 packed prompt 集合通信，decode 部分和经 FP32 `tp_allreduce_f32` 交换；移除 `STQ-Trellis packs run on one card or split mode` 拒绝。
2. `49f023dc` — **decode all-reduce 与 `add_norm_pack` / `ffn_end` 融合**：一个固定小 grid 内核执行原 PUSH 协议并逐行复刻 glue.cu 的 epilogue（布局/求和树/舍入），部分和留在寄存器。贪心输出逐 token 一致；ABBA（每题 12 样本）：PCIe Gen5 x8 下 **文字 +0.36% / 代码 +0.32%**。
3. `6746790b` — **主 LM Head 双卡切分**：有 drafter 时卡 1 已持有 `output.weight` 的 `[draft_head_rows0, vocab_rows)` 行，两卡按同一切分各算主 head 一半；卡 0 直接写 logits，卡 1 就地 softcap → D2H 到 pinned → 按 event 序 2D H2D 写入 logits `[r0, V)` 列；末层 final norm 两卡各载一份 `output_norm`。贪心 sha256 全等（`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`），含 `--max-running 2` 双并发窗口。ABBA：**文字 +1.31% / 代码 +1.18%**。

配置、补丁、中英双语 README 与原始 A/B JSON：https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti （不含权重）。

说明：decode 交换为 FP32 且逐位一致；prompt 与其他 tensor 模型一样走引擎现有 12-bit packed prompt 集合通信。按 CONTRIBUTING 分支不含环境变量开关——本地 A/B 开关与 bit-exact 但更慢的 MLP-down beside 实验（−0.2~−0.7%）未包含。基于 `ec81fa82` 在 CUDA 12.8/Windows 上打补丁并测试；后续到 `b2fd0f38` 的提交触及 `model.cpp`/`tensor.cpp`/`prompt.cpp` 邻近区域，可能需要小幅 rebase。等 #4358 落地后乐意 rebase 并单独提 PR。
```
