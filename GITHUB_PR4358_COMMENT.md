Post this as a comment on https://github.com/jesdga95/basalt/pull/4358 (the fine-grained token used for automation could not write issues on jesdga95/basalt):

---

Thanks for #4358 — we built on `glimmer-tensor-exchange` (`ec81fa82`) to run **STQ_PAIR1** packs in two-card tensor mode on 2x RTX 5060 Ti (16 GB, no P2P). Sharing the working branch in case it is useful to fold into #4358 or follow it:

**Fork branch (3 commits on top of `ec81fa82`):** https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor

1. `a01dfa1c` — **STQ_PAIR1 tensor mode**: shard STQ dense layers across both cards (qgkv bands, gate/up row halves, K halves of attn_output/ffn_down), two-card STQ prompt chunks using the existing packed prompt collective, decode partial sums over FP32 `tp_allreduce_f32`. Removes the `STQ-Trellis packs run on one card or split mode` refusal.
2. `49f023dc` — **fuse decode all-reduce with `add_norm_pack` / `ffn_end`**: one fixed-grid kernel runs the existing PUSH protocol plus glue.cu's epilogue per row in glue's layouts/rounding, keeping sums in registers. Greedy outputs token-identical; ABBA (12 samples/prompt): **+0.36% prose / +0.32% code** at Gen5 x8 (and +0.51% / +0.72% in an earlier Gen4 session).
3. `6746790b` — **split the main LM head across the two cards**: with a drafter, card 1 already holds `[draft_head_rows0, vocab_rows)` of `output.weight`, so both cards score the main head over the same split; card 0 writes its rows straight to logits, card 1 writes+softcaps to its own buffer, D2H to pinned staging, then 2D-H2D into columns `[r0, V)` ordered by an event. Greedy sha256 identical (`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`), including `--max-running 2` batch windows. ABBA: **+1.31% prose / +1.18% code**.

Config, patches and raw A/B JSON: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti (no weights).

Notes: decode exchange is FP32 and bit-identical; prompt uses the engine's existing 12-bit packed prompt collective like other tensor models. Per CONTRIBUTING the branch has no env switches — the local A/B gates and a bit-exact-but-slower MLP-down beside experiment (`-0.2~-0.7%`) were left out. Patched/tested on `ec81fa82` (CUDA 12.8/Windows); later heads up to `b2fd0f38` touch adjacent regions in `model.cpp`/`tensor.cpp`/`prompt.cpp`, so a small rebase may be needed. Happy to rebase/submit as a separate PR once #4358 lands.
