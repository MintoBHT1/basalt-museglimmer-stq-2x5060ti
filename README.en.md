---
license: mit
library_name: basalt
tags:
  - basalt
  - museglimmer
  - muse-glimmer
  - stq
  - trellis
  - pair1
  - tensor-parallel
  - speculative-decoding
  - kv-cache
  - windows
  - rtx-5060-ti
---

# Basalt × Muse-Glimmer 1.5 30B STQ 3.00bpw — True Two-Card Tensor on 2×RTX 5060 Ti

**English** · [简体中文](README.zh-CN.md) · [Bilingual README](README.md)

This repository contains **no model weights**. It shares a tested configuration, launch flags, optimization patches and raw A/B data for running
`Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt`
on two 16 GB GPUs.

- **Engine**: Basalt v0.11.0 (source based on `jesdga95/basalt` PR #4358's `glimmer-tensor-exchange`; **2026-12-31:** merged main `c3500f696` into PR head `6fd8293b9` and replayed the STQ commits through `173a6d375`; earlier rebase `47926217c` on 2026-12-28; the A/B tables in section 3 were measured on `ec81fa8223917b2872ca833ee140957e45f5faee` / `b9128949`, the 2026-12-31 A/B is in section 3.11)
- **Hardware**: 2 × NVIDIA GeForce RTX 5060 Ti 16 GB, **both slots running PCIe 5.0 x8**; Ryzen 7 9700X; MAXSUN MS-iCraft B850 AIGA (BIOS E2.4D); Windows 11 Pro; driver 610.88
- **Model**: `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt` (STQ_PAIR1, h128 / 32Q / 2KV → GQA 16 / SWA 2048)
- **GitHub branch (code)**: <https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor> (5 commits on top of PR #4358 head `6fd8293b9` + main `c3500f696`, merge `bb5c816a2`, tip `173a6d375`; see 3.11)
- **GitHub share repo (config / patches / data)**: <https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti>
- **Verification status**: the branch was rebased onto author head `47926217c` (main `8d5b9b61a` merged) and rebuilt clean on this machine (Windows / CUDA 12.8). It passes the three greedy bit-exact checks, `--max-running 2` concurrent requests, seeded top-k (20/100), logprobs and GBNF; the fourth commit `7b4b17ad8` additionally passes 8/8 field-for-field checks including a 2232-token multi-chunk prompt (details in 3.8 and 3.10). The production bat now points at `basalt-stq-lanes.exe` (`7b4b17ad8`, 4 commits on `47926217c`), verified 7/7 field-for-field against the previous production exe `ec81fa82` before switching (report §4.10). **2026-12-31:** merged main `c3500f696` and adapted to `geo.chunk`; rebuilt and re-verified bit-exact on three greedy fixtures, production bat now points at `port-adapt\bin\basalt.exe` (`173a6d375`).

## 0. Latest results (2026-12-28)

Author-matched `basalt-bench` matrix, upstream parity/CPU tests, `--kv int8` vs `--kv nvfp4`, and a full side-by-side against PR #4358's author numbers: **[`bench/STANDARD_MATRIX_REPORT.md`](bench/STANDARD_MATRIX_REPORT.md)**. Summary: `ac0dfbb0` candidate-word head split adds +1.64% / +1.30% / +1.77% on conv/struct/prose over P1; `ctest -L cpu` 169/169 pass; our STQ + `--kv int8` reaches 85.7% / 87.4% / 82.4% of the author's NVFP4 decode rates (per-window +14.4–14.6%, attributable to the STQ pack's kernels, not tensor parallelism). PR follow-up draft: `GITHUB_PR4358_FOLLOWUP.md`.
- **Post-review fix (2026-12-28):** commit 3 is `ac0dfbb0`, with the `tree_window` card-1 row copy removed (`row1_` only); see `bench/STANDARD_MATRIX_REPORT.md` §4.6.
- **Rebased (2026-12-28):** branch rebased onto author head `47926217c` per PR #4358 review — commits are now `1d5ec0265` / `8b7222076` / `63e6b93ef`; the `tree_window` fix is kept; STQ prompt path routes token/position staging through `PromptPath::stage` and prompt errors through `Session::drain_split_prompt_error`. Rebuilt; 3 greedy hashes, seeded top-k (20/100), logprobs and GBNF outputs equal P1. Details: `bench/STANDARD_MATRIX_REPORT.md` §4.7.
- **Rebased ABBA (2026-12-28):** on author head `47926217c`, baseline `8b7222076` vs candidate `63e6b93ef` (clean session 2): `basalt-bench` conv **+3.09%**, struct **+2.57%**, prose **+2.63%** (ms/window −3.00 / −2.51 / −2.56%), prefill flat; prose/code prompt ABBA **+2.44% / +2.62%**; power limit 180 W on both GPUs; raw JSON and logs in `bench/rebase_abba/` (report §4.8).
- **PR1 split vs tensor ABBA (2026-12-28):** same exe `8b7222076` (`1d5ec0265` + P1), A = `--gpu-mode split`, B = `--gpu-mode tensor`: conv **+27.53%**, struct **+30.45%**, prose **+29.20%** (ms/window −22.1 / −22.5 / −22.2%), pp16384 **+13.92%**, pp65536 **+20.73%**; prose/code prompt ABBA **+44.98% / +27.48%**; power limit 180 W; raw JSON, logs and scripts in `bench/pr1_split_tensor_abba/` (report §4.9). First-PR text also names the three CUDA 12.8 local build hacks.
- **STQ prompt lanes + #3687 (2026-12-29):** `7b4b17ad8` on top of `63e6b93ef` — two prompt chunks in flight, sliced O/down partial produce overlapping PCIe, and #3687's `draft_reaches` / `kv_only` skips. 8/8 outputs bit-exact vs `63e6b93ef`; long-prompt ABBA **+7.89% (~8.7k tok) / +8.80% (~17.2k tok)**; short cached prompt decode unchanged. Basalt v0.12.0 was evaluated and **not** adopted wholesale (no Muse tensor support on main); only #3687's idea was absorbed. Raw data in `bench/stq_lanes/` (report §4.10).
- **Main adaptation (2026-12-31):** merged main `c3500f696` into PR #4358 head `6fd8293b9` (`bb5c816a2`), replayed the four STQ commits (`eb609e758` / `73d342946` / `559ad38a8` / `5fa1e05c0`) and added `173a6d375` for main's `geo.chunk` (main removed `chunk_rows()`/`cap()`). On 2xRTX 5060 Ti vs the pre-merge build: short decode **118.2 -> 118.8 t/s (+0.5%)**, 16K prefill **2,143 -> 2,166 t/s (+1.1%)**, decode after 16K **95.2 -> 96.0 t/s (+0.8%)**, 64K prefill **1,907 -> 1,916 t/s (+0.5%)**, decode after 64K **69.6 -> 69.6 (0%)**, greedy hashes identical. Upstream fixes this round: `early_rows` (84-SM only, 0 here), `15044f509` prompt skips (already covered by our `kv_only` skips, ~+1% total), `d9b270ed2` >212,992-token reuse (not hit here); long-prompt concurrent-session blocking is still un-fixed upstream. See 3.11 and `MAIN_ADAPT_2026-12-31.md`.


## 1. What we ship

Upstream PR #4358 implements two-card tensor mode for regular NVFP4, but **STQ_PAIR1 packs are explicitly rejected** (`gpu-mode tensor: STQ-Trellis packs run on one card or split mode`). The four commits below make STQ packs actually work across both cards and add decode and prompt optimizations:

| Commit | What it does | Correctness | Measured gain |
|---|---|---|---|
| `1d5ec0265` `museglimmer: STQ_PAIR1 packs in two-card tensor mode` | Shards STQ_PAIR1 dense layers across both cards (qgkv bands, gate/up row halves, K halves of attn_output/ffn_down); prompt chunks run on both cards in parallel (O/down partial sums go through the engine's existing packed prompt collective + `tp_allreduce`); decode windows exchange FP32 partial sums via `tp_allreduce_f32` | greedy output matches the old tensor path | makes STQ packs runnable under `--gpu-mode tensor` (previously single-card / split only) |
| `8b7222076` `museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end` (P1) | Fuses each layer's two "all-reduce → tiny epilogue kernel" pairs into one fixed small-grid kernel: protocol unchanged, epilogue replicates `glue.cu` per-row thread layout / sum tree / rounding, partial sums stay in registers instead of being written back to an FP32 buffer | **bit-exact** (greedy sha256 identical) | +0.3%–0.7% depending on link/load; at Gen5 **+0.36% prose / +0.32% code** |
| `63e6b93ef` `museglimmer: score the main head on both cards (candidate words, STQ port)` (Head Split) | Port of the author's candidate-word design (`841d19ab75`, co-authored) onto STQ at `b9128949`: card 0 scores words `[0, 110592)` and card 1 `[110592, 202048)`; card 1 sends only each row's first k words (greedy 1, top-k ≤ 64), the main card draws from both lists; whole rows still cross on logprobs, bias, penalties, grammar masks or wide top-k; `cut_rows` adapted to `b9128949`'s non-rounds plans | **bit-exact** (3 greedy prompts + 5-path field comparison identical to P1) | **+1.81–3.31% prose / +1.72–2.61% code** (ABBA per pass, `b9128949`, vs P1; see 3.7) |
| `7b4b17ad8` `museglimmer: run two STQ prompt lanes and produce sliced partial sums in flight` | Two `PromptLane` chunk pipelines with per-lane `TpSync`/scratch/staging, `PromptLane::read` per-layer KV ordering, #3687 `draft_reaches` / `note_skip` / last-layer `kv_only`, and `tp_packed_begin(..., produce)` so O/down GEMMs are produced slice by slice while the partials cross | **bit-exact** (8/8 field comparison incl. 2232-token multi-chunk, seeded top-k, logprobs, GBNF, JSON schema) | **+7.89% (~8.7k tok) / +8.80% (~17.2k tok)** long-prompt ABBA; short cached prompts unchanged (see 3.10 / report §4.10) |

> A fourth experiment S3 ("two-stage beside overlap of MLP down-proj") was functional and bit-exact but regressed: −0.7% on Gen4, −0.2~−0.3% on Gen5, so it is **not included in the patches/branch** (`out_kernel` is only ~8–12 µs vs ~20 µs of transfer, so there is no gain and it is net negative). It only exists in local switch-gated test builds and was dropped from the upstream patches.

### Precision notes (read carefully)

- **Decode path**: every cross-card partial sum is **FP32**; P1 and Head Split are **token-by-token bit-exact** against the P1 reference (three fixed-prompt greedy sha256: `5dd272b4f316b776` / `19581e27de7ced00` / `0daadf7a5631057b`).
- **Prompt path**: uses Basalt's existing 12-bit packed prompt collective (`tp_packed_*`, the same as the engine's other tensor models), **not** a new quantization introduced by these patches; the A/B and bit-exact comparisons here are all within the tensor path and do not claim prompt-logits bit-equality between tensor and single-card modes.
- Weights are only **sharded and concatenated** along 128-row/col boundaries — no format conversion and no re-quantization; `wgemm` K-slice count (`ks=1`) and the per-column accumulation order are unchanged.

## 2. Launch configuration

This project launches via a Windows batch file; the core flags are (full template in `config/start-stq-3.00bpw-tensor.bat`):

```bat
basalt-headsplit.exe serve "%MODEL%" --python "%PY%" --alias muse393 ^
  --host 0.0.0.0 --port 8000 --gpu 0,1 --gpu-mode tensor --kv int8 ^
  --max-context 1048576 --spec 16 --vision dynamic --max-running 2 --reasoning-effort medium
```

Key points:

- `--gpu-mode tensor`: the core of these patches; `--gpu 0,1` places half the layer weights and half the KV on each card.
- `--kv int8`, `--max-context 1048576`, `--spec 16` (dflash2 draft verification), `--vision dynamic`, `--max-running 2` (two concurrent slots, `slots 2 × up to 1048576 ctx`).
- VRAM use (Head Split on): startup log `placed cuda0 2.1GiB, cuda1 0.7GiB; loaded 2.8GiB`; at runtime GPU0 ≈ 10.5–11.8 GiB, GPU1 ≈ 7.5–7.9 GiB (1M KV pool allocated on demand); card 0 has 365.65 MB less weights than P1, card 1 adds 12.5 MB `head1_logits` (R=32) and 12.5 MB pinned staging.
- **Fallback**: `basalt.exe` is kept as the P1-only build (SHA256 `98cb3e4b1fd02af964206f5d9c3c13f420f3212c232fb4f7829d46dc4100591d`); a local switch-gated test build is saved as `basalt-headsplit-switch.exe` (`BASALT_NO_HEAD_SPLIT=1` falls back to the P1 path).

### ⚠️ The easiest trap on this card: make sure GPU0 did not drop to PCIe Gen4

Our GPU0 (the one driving the display) once silently fell from Gen5 to Gen4 (`Device Max=5 / Host Max=5` but `gen.max=4`). Setting both x16 slots to **Gen5** manually in BIOS (instead of Auto) restored it. Measured:

| Item | GPU0 Gen4 x8 | Both cards Gen5 x8 |
|---|---|---|
| GPU0 write/read 416 KiB | 39.3 / 35.0 µs | 19.4 / 19.5 µs |
| Baseline 416 KiB FP32 All-Reduce | 69.7 µs | 41.2 µs |
| Overall throughput, same config | ~99–101 tok/s | **113–114 tok/s (prose) / 131+ (code)** |

`nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.current,pcie.link.width.current --format=csv` may show reduced gen 1/2 at idle, **check under load**; both cards should report `gen=5, width=8`.

## 3. Measurements (same-session ABBA, temperature/order cancelled out)

All runs: `temperature=0`, `max_tokens=1024`, single requests sent sequentially (alternating the two slots, matching production `--max-running 2`), two prompts (a 373-token open-ended prose prompt; a regular code prompt implementing an LRU cache), two passes per version, each pass 1 warmup + 6 rounds, ABBA in forward and reverse order.

### 3.1 Gen5 x8: baseline / P1 / S3 (median of 12 samples, tok/s)

| Version | Prose | Code |
|---|---|---|
| baseline (`pre-p1`, unoptimized) | 113.26 | 131.16 |
| **P1 fused all-reduce** | **113.63 (+0.36%)** | **131.53 (+0.32%)** |
| S3 beside (not adopted) | 113.44 (−0.22%) | 131.20 (−0.29%) |

Steady state (first round dropped): baseline 113.29 / 131.18; P1 113.70 / 131.59; S3 113.44 / 131.20. The log's self-reported `tg=` moves in the same direction.

### 3.2 P1 vs P1 + Head Split (median of 12 samples, tok/s)

| Version | Prose | Code |
|---|---|---|
| P1 | 121.94 | 141.06 |
| **P1 + Head Split** | **123.53 (+1.31%)** | **142.74 (+1.18%)** |

Per-pass direction agrees:

| Prompt | pass 1: P1 → split | pass 2: split vs P1 |
|---|---|---|
| Prose | 121.31 → 122.51 (+0.99%) | 123.70 vs 122.19 (+1.24%) |
| Code | 140.06 → 142.31 (+1.60%) | 142.80 vs 141.48 (+0.93%) |

> Absolute tok/s drifts between sessions (the two P1 values 113.6 and 121.9 above are from different sessions / accept rates) — **only compare relative differences inside the same ABBA**. P1's gain over baseline is small because it saves a fixed ~0.1–0.3 ms per reduce; Head Split saves ~0.45 ms per window (main head single-card ~1.8–2.0 ms → two-card ~1.3–1.5 ms).

### 3.3 End-to-end speedup sources (prose prompt, 373 tokens: Gen4 → fixed Gen5 → P1 → Head Split)

- BIOS locked to Gen5 on both slots: ~98–101 → ~113.6 tok/s (+11–15%, all-reduce 70 → 41 µs, comm share ~19–21% → ~10–12%)
- P1 fused all-reduce: +0.3–0.7% (bit-exact)
- Head Split main head: +1.2–1.3% (bit-exact)
- **On 2×RTX 5060 Ti (no P2P, so traffic must bounce through host memory), the hard floor for 104 × 416 KiB-per-card all-reduces is ~30–31 µs each; we are close to the practical ceiling of this link generation.**

### 3.4 Rebase validation on PR #4358 head `b9128949`

| Check | Result |
|---|---|
| Base | PR #4358 head `b91289499a38` (2026-12-27), current main `8f809276` merged (304 upstream commits since `ec81fa82`) |
| Rebase changes | context-only in `prompt.hpp` (new `forward` signature) and `tensor.cpp` (renamed `shared_bytes` -> `main_shared_bytes`); no semantic changes |
| Build | clean rebuild, Windows / CUDA 12.8 (local compatibility hacks not in patches) |
| Greedy bit-exact | `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631` all equal |
| `--max-running 2` concurrent | both responses `5dd272b4f316` |
| Quality-suite smoke (21 conv / 20,894 rows) | split mean KLD `0.119382 ± 0.012957`; tensor `0.119009 ± 0.012992`; Δ `-0.000373` (well inside the error bar) |
| **Quality-suite full** (417 conv / 322,164 rows, `--kv int8 --spec 0`, `ref_glimmer15_bf16_assistant.safetensors`) | split mean KLD `0.113232 ± 0.003244`, top-1 `89.698%`, PPL ratio `1.13425`; tensor mean KLD `0.113070 ± 0.003244`, top-1 `89.704%`, PPL ratio `1.13450`; ΔKLD `-0.000162` (well inside the `±0.0032` error bar), Δtop-1 `+0.006 pt` |
| Quality-suite wall time, same 417 conversations | split 1316.5 s vs tensor 914.8 s (tensor also finishes the gate faster because both cards split each layer) |
| Engine log | `STQ_PAIR1 tensor-sharded across 2 cards`, `layers 0-51 (tensor shard 0/2)` and `shard 1/2`, `STQ all-reduce over host memory` |

Raw JSON and logs: `bench/newhead/` (smoke) and `bench/newhead/full/` (full quality-suite run). The A/B throughput tables in 3.1–3.2 were measured on `ec81fa82`; 3.6 re-runs the P1 vs P1+Head Split ABBA on `b9128949`.

### 3.5 Main-head split: our patch vs the author's `ours` branch — and the STQ port

The author noted he also has a main-head split on his fork's `ours` branch (`841d19ab75`, 2026-12-23, 13 files, +414/−30, based on `a246a92750`) and asked to compare before opening a duplicate PR. Code-level comparison:

| | our earlier `52bfd8d` (superseded) | author's `ours` `841d19ab75` | **our port `ac0dfbb0`** |
|---|---|---|---|
| Pack formats | STQ_PAIR1 head path (`wgemm` + `softcap_rows(ld_out)`) | NVFP4 only: `window_gemm::cut_rows()` returns 0 unless `Format::Nvfp4`, `n == 1`, `Store` | STQ_PAIR1, based on the author's commit |
| What crosses PCIe per window | whole rows `[r0, V)` from card 1 to card 0: 97,664 × f32 = 381.5 KiB per row (pinned D2H, then 2D H2D); ≈28 µs/row at the measured 27.5/25.5 GB/s, ≈0.44 ms for a 17-row window | only each row's first k words (greedy k=1; sampling top-k ≤ 64), a few hundred bytes; the sampler merges both cards' candidate lists (`sampler_rows_share` / `first_words`); whole rows only on fallback (requested logits, history/penalties, grammar mask, wide top-k) | same candidate-word path; STQ head (`wgemm` + `softcap_rows`), cut at `r0 = draft_head_rows0`, `cut_rows` adapted to `b9128949`'s non-rounds plans |
| Size | 8 files, +147/−32 | 13 files, +414/−30 (adds sampler kernels + a draft test) | 13 files, +338/−35 (port of `841d19ab75` onto `b9128949`, co-authored by the author) |
| Base | `b9128949` | `a246a92750` (90 ahead / 1100 behind `b9128949` on 2026-12-27) | `b9128949` + STQ tensor + P1 |

The port replaces the whole-row copy with the author's candidate-word scheme on STQ; the prototype `52bfd8d` is kept as a local A/B baseline only (numbers in 3.6). Verification of the port on `b9128949`:

- Engine log: `main head shared, card 0 words [0, 110592), card 1 words [110592, 202048), 64 words a row` (`first1 = 110592`, `n1 = 91456`).
- Three greedy bit-exact prompts `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631` equal to P1; both `--max-running 2` concurrent responses hash `5dd272b4f316`.
- Five paths compared field-for-field against P1 and identical: greedy, seeded sampling `top_k=20`, `top_k=64`, wide `top_k=100` (whole-row fallback), and `logprobs` (whole-row fallback + recovery), raw results in `bench/port_ab/p1_paths.json` / `port_paths.json`.

### 3.6 Throughput ABBA on `b9128949`: P1 vs P1 + Head Split (median of 12 samples, tok/s)

Same two prompts and procedure as 3.1–3.2 (`temperature=0`, `max_tokens=1024`, 1 warmup + 6 rounds per pass, order A1-B1-B2-A2); P1-only built from `2ac1b9c`, Head Split from `52bfd8d`.

| Version | Prose | Code |
|---|---|---|
| P1 | 115.20 | 133.21 |
| **P1 + Head Split** | **116.13 (+0.81%)** | **134.37 (+0.87%)** |

Per-pass direction agrees: prose pass 1 114.92 → 116.09 (+1.01%), pass 2 116.38 vs 115.44 (+0.81%); code pass 1 132.89 → 134.31 (+1.07%), pass 2 134.37 vs 133.40 (+0.73%). Greedy responses are identical across all four passes (`951888b63adf` prose / `ab5984bdd55b` code). Absolute tok/s differs from 3.2 because sessions differ; the Head Split gain on this head (+0.8–0.9%) is slightly smaller than on `ec81fa82` (+1.2–1.3%) but consistent in sign and across both prompts. Raw JSON: `bench/newhead/abba/`.

### 3.7 Throughput ABBA on `b9128949`: P1 vs P1 + candidate-word head split (the port, `ac0dfbb0`)

Same procedure and prompts as 3.1–3.2, 1 warmup + 6 rounds per prompt per pass, order A1-B1-B2-A2. Pass-wise medians (6 samples) are reported because the machine drifted ~5–8% between pass 1 and pass 2; comparing across passes would conflate that drift. Raw JSON: `bench/port_ab/`.

| Prompt | Pass 1 P1 → port | Pass 2 P1 → port |
|---|---|---|
| Prose | 149.34 → 154.28 (+3.31%) | 141.08 → 143.64 (+1.81%) |
| Code | 134.69 → 138.20 (+2.61%) | 126.87 → 129.05 (+1.72%) |

Both passes and both prompts agree in sign: candidate-word head split on STQ gains ≈+1.8–3.3% prose and +1.7–2.6% code (vs +0.8–0.9% for the whole-row prototype in 3.6). Within each ABBA session all four passes produced identical greedy text (`f5eba6d1f71e` prose / `becc258de006` code); output text differs from 3.6's session because spec-decode draft acceptance differs across server sessions, while port and P1 matched each other in both this session's passes and the 5-path field comparison in 3.5.

### 3.8 Rebase to author head `47926217c` (2026-12-28)

Per the PR #4358 review, the three commits were rebased from `b9128949` onto author head `47926217c` (which contains main `8d5b9b61a`, the #4969 header rules, and the new prompt staging/cleanup rules). The rebase applied without conflicts; the only semantic checks were that the STQ prompt path goes through the new `PromptPath::stage` (via `tensor_embed` / `positions`) and does not clean up on its own — prompt errors propagate to `prefill_chunk`'s `Session::drain_split_prompt_error`. Rebuilt (3m23s, clean) and verified on 2×RTX 5060 Ti with the STQ pack:

| Check | Result |
|---|---|
| 3 greedy fixed prompts | `5dd272b4f316` / `19581e27de7c` / `0daadf7a5631` equal to P1 |
| seeded `top_k=20` / `top_k=100` | identical to P1 |
| `logprobs` + `top_logprobs=3` | identical content and per-token logprobs to P1 |
| GBNF (incl. grammar redraws) | identical to P1 |

Branch commits after rebase: `1d5ec0265` (STQ tensor), `8b7222076` (P1), `63e6b93ef` (candidate-word head split + `tree_window` fix). The ABBA throughput tables in 3.6–3.7 were measured on the pre-rebase `b9128949` build (`ac0dfbb0`); the code is the same modulo the upstream prompt changes verified above.

### 3.9 PR1 claim: STQ tensor vs STQ split on `8b7222076` (2026-12-28)

The first PR (`1d5ec0265` + `8b7222076`) claims STQ tensor mode over STQ split mode. Same binary `basalt-p1-8b7222076.exe` for both arms, only `--gpu-mode` differs (A = `split`, B = `tensor`); `basalt-bench` command as in §3.8, 180 W, A1 → B1 → B2 → A2:

| Metric | A1 split | B1 tensor | B2 tensor | A2 split | split mean | tensor mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 91.55 | 115.97 | 116.82 | 90.98 | 91.27 | 116.39 | **+27.53%** |
| struct tok/s | 340.04 | 440.69 | 444.11 | 338.22 | 339.13 | 442.40 | **+30.45%** |
| prose tok/s | 64.58 | 82.72 | 83.17 | 63.82 | 64.20 | 82.95 | **+29.20%** |
| pp16384 tok/s | 1800.44 | 2024.97 | 2067.99 | 1792.44 | 1796.44 | 2046.48 | **+13.92%** |
| pp65536 tok/s | 1490.76 | 1777.01 | 1816.82 | 1486.04 | 1488.40 | 1796.91 | **+20.73%** |
| conv ms/window | 43.401 | 34.039 | 33.791 | 43.675 | 43.538 | 33.915 | −22.10% |
| struct ms/window | 45.035 | 35.135 | 34.865 | 45.276 | 45.156 | 35.000 | −22.49% |
| prose ms/window | 43.260 | 33.967 | 33.783 | 43.777 | 43.519 | 33.875 | −22.16% |

Prompt ABBA (temperature 0, 1024 tokens, 1 warmup + 6 rounds, `--max-running 2`, per-pass median): prose 98.32/98.34 → 142.51/142.61 (**+44.98%**); code 100.34/100.37 → 127.88/127.99 (**+27.48%**). Raw data and scripts: `bench/pr1_split_tensor_abba/`; report §4.9.

### 3.10 STQ prompt two-lane + sliced produce ABBA (`63e6b93ef` → `7b4b17ad8`, 2026-12-29)

Uncached long prompts, 3 rounds per length, A1 → B1 → B2 → A2, `max_tokens=1` (wall time ≈ prompt time), `--max-running 2`, `--max-context 1048576`:

| Prompt tokens | A1 base | B1 cand | B2 cand | A2 base | base median | cand median | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| ~8715 | 4.270 s | 3.987 s | 3.938 s | 4.280 s | 4.275 s | 3.963 s | **+7.89%** |
| ~17158 | 8.472 s | 7.807 s | 7.718 s | 8.532 s | 8.489 s | 7.802 s | **+8.80%** |

8/8 bit-exact field comparison vs `63e6b93ef` (short/mid/long greedy, 2232-token multi-chunk, seeded top-k, logprobs, GBNF, JSON schema). Short cached prompts show no decode change. Raw JSON, serve logs and scripts: `bench/stq_lanes/`; report §4.10.

### 3.11 Main adaptation and latest PR #4358 fixes (2026-12-31)

Merged main `c3500f696` into PR #4358 head `6fd8293b9` (merge `bb5c816a2`), replayed the four STQ commits on top (`eb609e758` / `73d342946` / `559ad38a8` / `5fa1e05c0`), and added `173a6d375` for main's `geo.chunk` (main deleted `chunk_rows()` / `PromptPath::cap()`). Patches `01`-`05` apply on `bb5c816a2` and reproduce `173a6d375` tree-exactly.

A/B on the same STQ pack, 2xRTX 5060 Ti, `--gpu-mode tensor --kv int8 --spec 16`, greedy; old = pre-merge build (`7b4b17ad8` tree), new = `173a6d375`:

| Case | Old | New | Change |
|---|---:|---:|---:|
| Short prompt decode, 128 tok | 118.1 / 118.3 t/s | 118.8 / 118.8 t/s | **+0.5%** |
| 16K prefill (16,542 tok) | 2,150 / 2,136 t/s | 2,171 / 2,162 t/s | **+1.1%** |
| Decode after 16K, 64 tok | 95.4 / 95.1 t/s | 95.8 / 96.1 t/s | **+0.8%** |
| 64K prefill (66,168 tok) | 1,907 t/s | 1,916 t/s | **+0.5%** |
| Decode after 64K, 32 tok | 69.6 t/s | 69.6 t/s | 0% |
| Greedy hashes (3 cases) | `745782411869` / `495986361470` / `858008662377` | identical | bit-exact |

Upstream fixes in this round and their effect here: `tree_window` row fix (already in our commit 3), `early_rows` tile fix (`6ef4b3b94`, 84-SM only -> 0 here), prompt skip work (`15044f509`, author NVFP4 +3.3-7.4%, but our STQ path already had `draft_reaches`/`kv_only` skips -> only ~+1% total), >212,992-token prompt reuse (`d9b270ed2`, not hit at 16K/64K); long-prompt blocking of concurrent sessions (ParachutePeople) is still un-fixed upstream. Details and raw logs: `MAIN_ADAPT_2026-12-31.md`, `bench/adapt_main/`.

### 3.12 Opt-in P0 optimizations from the Ember single-card report (2026-12-31)

Commit `1640c7bc2` on top of `173a6d375` (patch `06-ember-p0-opt-in.patch`) adds three opt-in optimizations unrelated to tensor parallelism itself: draft-tree proposal shaping (`BASALT_MUSE_TREE_TEMP=1.5`, short decode +2.88% / 64K decode +9.67%), mapped pinned-host `token_embd` on tensor rank 0 (`BASALT_MUSE_TENSOR_EMBD_HOST=1`, 0.70 GiB VRAM -> +113,150 KV positions at 1M), and a stage profiler (`BASALT_MUSE_PROFILE=1`). Interleaved ABBA; exact logits max_abs_diff 0.0 at 10K/40K/70K/90K and identical token hashes under greedy and seeded temp=1.0. Full report and data: `optimizations/ember-p0/README.md`.

## 4. How to apply the patches

```bash
# Base tree: PR #4358 head 6fd8293b9 + main c3500f696 (merge commit bb5c816a2 on this branch)
git clone https://github.com/MintoBHT1/basalt.git
cd basalt
git checkout bb5c816a23a5ff906fd3c0f5fdb853f1b896004b

git apply /path/to/patches/01-stq-pair1-tensor-mode.patch
git apply /path/to/patches/02-fused-decode-allreduce.patch
git apply /path/to/patches/03-headsplit-main-head.patch
git apply /path/to/patches/04-stq-prompt-lanes.patch
git apply /path/to/patches/05-adapt-main-geo-chunk.patch
```

Or use the GitHub branch directly:

```bash
git remote add MintoBHT1 https://github.com/MintoBHT1/basalt.git
git fetch MintoBHT1 museglimmer-stq-tensor
git checkout FETCH_HEAD
```

- Upstream `CONTRIBUTING.md` requires a single fast path and **forbids environment-variable switches**, so the patches here contain **no** `BASALT_NO_HEAD_SPLIT` / `BASALT_NO_FUSED_*` / `BASALT_NO_BESIDE` env switches; those are bisect-debug switches in local Windows A/B test builds, not part of the submitted code.
- Local Windows builds use **CUDA 12.8** (upstream defaults to CUDA 13.0.2); to compile under CUDA 12.8 our local source tree carries 3 unrelated compatibility hacks (`vmm.cpp` CUDA 13 attribute constant, `window_gemm.cuh` 256-bit load downgraded to two 16B loads, `release.yml` CUDA version). These are **not in the patches/branch**; on upstream, use its official CUDA 13 toolchain. On Windows, after changing public headers (`model.hpp`/`kernels.hpp`) you must rebuild with `--clean-first`, otherwise ninja's incomplete header deps produce a stale ABI (startup hangs in planning).
- The patches apply on PR #4358 head `6fd8293b9` merged with main `c3500f696` (merge `bb5c816a2`, 2026-12-31; earlier bases `47926217c`, `b9128949`, `ec81fa82`); if #4358 moves again, a small context rebase in `prompt.hpp` / `tensor.cpp` / `tensor_forward.cpp` may be needed. Applying 01-05 on `bb5c816a2` reproduces `173a6d375` tree-exactly.

## 5. Files

```
README.md              # English
README.en.md           # English only
README.zh-CN.md        # 简体中文
config/start-stq-3.00bpw-tensor.bat      # full launch flag template (replace placeholders)
patches/01-stq-pair1-tensor-mode.patch   # STQ tensor two-card support (+0.4k lines)
patches/02-fused-decode-allreduce.patch  # P1 fused decode all-reduce (bit-exact)
patches/03-headsplit-main-head.patch     # main LM head split across both cards (bit-exact)
patches/04-stq-prompt-lanes.patch        # two STQ prompt lanes + sliced produce + #3687 skips (bit-exact)
patches/05-adapt-main-geo-chunk.patch    # STQ prompt follows main's geo.chunk (chunk_rows()/cap() removed)
MAIN_ADAPT_2026-12-31.md                 # main adaptation report + 2026-12-31 A/B table
GITHUB_PR4358_REPLY_2026-12-31.md        # PR #4358 reply draft for this round
bench/adapt_main/                        # 2026-12-31 A/B raw JSON and logs (old vs new)
bench/stq_lanes/                         # 8-path bit-exact verification + long-prompt ABBA (report §4.10)
bench/                                   # raw A/B JSON and probe logs (tables above reproducible)
bench/newhead/                           # b9128949 rebase: greedy JSON, quality-suite smoke JSON and engine logs
bench/newhead/full/                      # full 417-conversation quality-suite JSON + engine logs (split & tensor)
bench/newhead/abba/                      # b9128949 throughput ABBA JSON + serve logs (P1 vs P1+Head Split)
bench/port_ab/                           # P1 vs port (author's candidate-word head split on STQ) ABBA JSON + 5-path outputs
```

## 6. Credits

- Basalt: `jesdga95/basalt` (MIT). Tensor mode and drafter reuse come from PR **#3814** (nhlam04, heitortp) and **#4358** (Anonym0usWork1221); all patches here stack on top.
- STQ_PAIR1 model/format: `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`, `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`.
- This repo ships only config, patches and test data and does not redistribute model weights; distributed under Basalt's MIT license.
