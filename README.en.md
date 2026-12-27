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

- **Engine**: Basalt v0.11.0 (source based on `jesdga95/basalt` PR #4358's `glimmer-tensor-exchange`, rebased onto head `b91289499a384f0ea87d7157f01f1d6e4141151e`; the A/B tables in section 3 were measured on the earlier snapshot `ec81fa8223917b2872ca833ee140957e45f5faee`)
- **Hardware**: 2 × NVIDIA GeForce RTX 5060 Ti 16 GB, **both slots running PCIe 5.0 x8**; Ryzen 7 9700X; MAXSUN MS-iCraft B850 AIGA (BIOS E2.4D); Windows 11 Pro; driver 610.88
- **Model**: `Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt` (STQ_PAIR1, h128 / 32Q / 2KV → GQA 16 / SWA 2048)
- **GitHub branch (code)**: <https://github.com/MintoBHT1/basalt/tree/museglimmer-stq-tensor> (3 commits on top of PR #4358 head `b9128949`, see below)
- **GitHub share repo (config / patches / data)**: <https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti>
- **Verification status**: the branch was rebased onto PR #4358 head `b9128949` (current main merged) and rebuilt clean on this machine (Windows / CUDA 12.8). It passes the three greedy bit-exact checks, `--max-running 2` concurrent requests and a quality-suite smoke run (details in 3.4). The production bat still points at the earlier clean build based on `ec81fa82`.

## 1. What we ship

Upstream PR #4358 implements two-card tensor mode for regular NVFP4, but **STQ_PAIR1 packs are explicitly rejected** (`gpu-mode tensor: STQ-Trellis packs run on one card or split mode`). The three commits below make STQ packs actually work across both cards and add two decode optimizations:

| Commit | What it does | Correctness | Measured gain |
|---|---|---|---|
| `648626e` `museglimmer: STQ_PAIR1 packs in two-card tensor mode` | Shards STQ_PAIR1 dense layers across both cards (qgkv bands, gate/up row halves, K halves of attn_output/ffn_down); prompt chunks run on both cards in parallel (O/down partial sums go through the engine's existing packed prompt collective + `tp_allreduce`); decode windows exchange FP32 partial sums via `tp_allreduce_f32` | greedy output matches the old tensor path | makes STQ packs runnable under `--gpu-mode tensor` (previously single-card / split only) |
| `2ac1b9c` `museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end` (P1) | Fuses each layer's two "all-reduce → tiny epilogue kernel" pairs into one fixed small-grid kernel: protocol unchanged, epilogue replicates `glue.cu` per-row thread layout / sum tree / rounding, partial sums stay in registers instead of being written back to an FP32 buffer | **bit-exact** (greedy sha256 identical) | +0.3%–0.7% depending on link/load; at Gen5 **+0.36% prose / +0.32% code** |
| `52bfd8d` `museglimmer: score the main head on both cards` (Head Split) | Splits the main LM head contiguously: card 0 scores rows `[0, 104448)` (816×128); card 1 reuses the `[104448, 202112)` rows it already holds for the drafter (zero extra weights); card 1's output is softcapped in place → D2H to pinned staging → card 0 2D-H2D into the second half of logits columns; final norm runs on both cards with each loading `output_norm` | **bit-exact** (logits identical to P1, greedy sha256 identical) | **+1.18% code / +1.31% prose** (ABBA, 12 samples) |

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
| Quality-suite smoke (21 conv / 20,894 rows, `--kv int8 --spec 0`) | split mean KLD `0.119382 ± 0.012957`; tensor `0.119009 ± 0.012992`; Δ `-0.000373` (well inside the error bar) |
| Engine log | `STQ_PAIR1 tensor-sharded across 2 cards`, `layers 0-51 (tensor shard 0/2)` and `shard 1/2`, `STQ all-reduce over host memory` |

Raw JSON and logs: `bench/newhead/`. The A/B throughput tables in 3.1–3.2 were measured on `ec81fa82`; throughput on `b9128949` has not been re-benchmarked yet. Upstream also asked for a full quality-suite or KLD run of the STQ tensor path against split/one-card; the smoke run above is the first step (a full run takes about 35–40 minutes on this box).

## 4. How to apply the patches

```bash
# Fetch PR #4358's glimmer-tensor-exchange (the snapshot this work is based on)
git clone https://github.com/Anonym0usWork1221/basalt.git
cd basalt
git checkout b91289499a384f0ea87d7157f01f1d6e4141151e

git apply /path/to/patches/01-stq-pair1-tensor-mode.patch
git apply /path/to/patches/02-fused-decode-allreduce.patch
git apply /path/to/patches/03-headsplit-main-head.patch
```

Or use the GitHub branch directly:

```bash
git remote add MintoBHT1 https://github.com/MintoBHT1/basalt.git
git fetch MintoBHT1 museglimmer-stq-tensor
git checkout FETCH_HEAD
```

- Upstream `CONTRIBUTING.md` requires a single fast path and **forbids environment-variable switches**, so the patches here contain **no** `BASALT_NO_HEAD_SPLIT` / `BASALT_NO_FUSED_*` / `BASALT_NO_BESIDE` env switches; those are bisect-debug switches in local Windows A/B test builds, not part of the submitted code.
- Local Windows builds use **CUDA 12.8** (upstream defaults to CUDA 13.0.2); to compile under CUDA 12.8 our local source tree carries 3 unrelated compatibility hacks (`vmm.cpp` CUDA 13 attribute constant, `window_gemm.cuh` 256-bit load downgraded to two 16B loads, `release.yml` CUDA version). These are **not in the patches/branch**; on upstream, use its official CUDA 13 toolchain. On Windows, after changing public headers (`model.hpp`/`kernels.hpp`) you must rebuild with `--clean-first`, otherwise ninja's incomplete header deps produce a stale ABI (startup hangs in planning).
- The patches are rebased onto PR #4358 head `b9128949` (2026-12-27, with `ec81fa82` as the earlier base); if #4358 moves again, a small context rebase in `prompt.hpp` / `tensor.cpp` / `tensor_forward.cpp` may be needed.

## 5. Files

```
README.md              # English
README.en.md           # English only
README.zh-CN.md        # 简体中文
config/start-stq-3.00bpw-tensor.bat      # full launch flag template (replace placeholders)
patches/01-stq-pair1-tensor-mode.patch   # STQ tensor two-card support (+0.4k lines)
patches/02-fused-decode-allreduce.patch  # P1 fused decode all-reduce (bit-exact)
patches/03-headsplit-main-head.patch     # main LM head split across both cards (bit-exact)
bench/                                   # raw A/B JSON and probe logs (tables above reproducible)
bench/newhead/                           # b9128949 rebase: greedy JSON, quality-suite smoke JSON and engine logs
```

## 6. Credits

- Basalt: `jesdga95/basalt` (MIT). Tensor mode and drafter reuse come from PR **#3814** (nhlam04, heitortp) and **#4358** (Anonym0usWork1221); all patches here stack on top.
- STQ_PAIR1 model/format: `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink`, `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`.
- This repo ships only config, patches and test data and does not redistribute model weights; distributed under Basalt's MIT license.
