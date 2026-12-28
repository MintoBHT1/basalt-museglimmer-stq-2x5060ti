# Reply to Anonym0usWork1221 (2026-12-28 08:36 comment): tree_window fix + paired KLD SE

Post as a new comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste; the token has no write access there).

## English (copy this)

```markdown
@Anonym0usWork1221 You were right about `tree_window`, and thanks for the paired-error suggestion.

**1. `tree_window` fix — branch head updated to `ac0dfbb0`**

Confirmed and fixed: in `99c4e97b` the move loop set `row1_[k] = tc.path[k]` *and* copied card 1's `logits1_` row from `tc.path[k]` to `k`. Removed the copy; now only `row1_` is set and card 1's rows stay where they are, matching `841d19ab75`. The branch's third commit is amended to `ac0dfbb0`: https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor

Rebuilt and re-ran greedy, JSON-schema, tool-call and GBNF cases (including grammar redraws): outputs equal our P1 build field for field. Instrumented logs confirm the path you described is reachable: a tree window with `path=0,1,3,8,9,10,11,12,13,15` (L=10) was followed by `whole_rows(row0=2, row1=3)`; before the fix that read place 3 after the k=3 copy had overwritten it with node 8's words. In our runs the redraw's picked token was in card 0's half (`< 110592`), so the token itself did not change; it only shows when the redrawn token lies in card 1's half (`[110592, 202048)`), as you said for a grammar redraw with drafts on.

**2. Paired KLD error bar for STQ**

Split the two `--ppl-out` files into per-conversation files (417 each) and ran `tools/quality_suite/score.py` in paired mode (`--role assistant --boot 2000`):

| | split | tensor | tensor − split | paired SE | unpaired SE |
|---|---:|---:|---:|---:|---:|
| mean KLD | 0.113232 | 0.113070 | −0.000162 | **0.000064** | 0.004556 |
| top-1 | 89.6981% | 89.7043% | +0.000062 | 0.000154 | 0.003757 |

So the paired SE is 0.000064, about 71× smaller than the unpaired one. The tensor−split difference is −0.000162 ± 0.000064, i.e. about −2.5 paired SE, on the side of tensor slightly *lower* KLD (no regression). For reference, the NVFP4 pack's paired SE you quoted is 0.00009.

**3. Order and rebase**

`648626ee` + `2ac1b9cf` as our own PR once #4358 lands is fine; I will leave the split head out so it can be reviewed separately. I have not opened anything for `841d19ab75` yet and will ping here before I do. When we rebase onto `898063148` (main `4e57c772e`, #4969 header rules, `kTypeBF16`/`kTypeNvfp4Planes` in `pack.hpp`) we will handle the new header/batch checks.
```

## 中文对照（仅供参考）

```markdown
@Anonym0usWork1221 你说的 `tree_window` 问题确实存在，感谢指出；也感谢关于配对误差棒的建议。

**1. `tree_window` 修复 —— 分支第三个提交更新为 `ac0dfbb0`**

已确认并修复：`99c4e97b` 的搬移循环既设了 `row1_[k] = tc.path[k]`，又把卡 1 的 `logits1_` 从 `tc.path[k]` 复制到 `k`。现在删掉了复制，只保留 `row1_`，卡 1 的行留在原位，与 `841d19ab75` 一致。第三个提交已 amend 为 `ac0dfbb0`：https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor

重新编译后重跑 greedy、JSON schema、工具调用和 GBNF（含 grammar 重采样）请求，输出与我们的 P1 构建逐字段一致。带日志的运行确认你描述的路径可达：tree `path=0,1,3,8,9,10,11,12,13,15`（L=10）之后出现了 `whole_rows(row0=2, row1=3)`，修复前它会读到被 k=3 复制覆盖后的 place 3（node 8 的词）。我们这几次重采样选中的 token 都落在卡 0 词表段（`<110592`），所以 token 本身没变；只有重选 token 在卡 1 词表段（`[110592,202048)`）才会显现，正如你说的 drafts 开启 + grammar 重采样场景。

**2. STQ 的配对 KLD 误差棒**

把两份 `--ppl-out` 文件按会话拆成 417 份，用 `tools/quality_suite/score.py` 的 paired 模式（`--role assistant --boot 2000`）重算：

| | split | tensor | tensor − split | 配对 SE | 未配对 SE |
|---|---:|---:|---:|---:|---:|
| mean KLD | 0.113232 | 0.113070 | −0.000162 | **0.000064** | 0.004556 |
| top-1 | 89.6981% | 89.7043% | +0.000062 | 0.000154 | 0.003757 |

配对 SE 为 0.000064，约是未配对的 1/71。tensor − split = −0.000162 ± 0.000064（约 −2.5 个配对 SE），方向是 tensor 的 KLD 略低（没有回退）。你给的 NVFP4 包配对 SE 0.00009 可作参照。

**3. 合入顺序与 rebase**

#4358 落地后我们再提 `648626ee` + `2ac1b9cf` 的独立 PR 没问题；split head 先不放进这个 PR，方便单独 review。`841d19ab75` 我还没开 PR，开之前会在这里先说。等 rebase 到 `898063148`（main `4e57c772e`、#4969 的 header 规则、`kTypeBF16`/`kTypeNvfp4Planes` 移到 `pack.hpp`）时我们会处理新的 header/batch 检查。
```
