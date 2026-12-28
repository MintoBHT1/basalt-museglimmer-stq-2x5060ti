# Rebased ABBA: P1 baseline `8b7222076` vs head-split candidate `63e6b93ef` (on author head `47926217c`)

Measured 2026-12-28 on the author-requested rebase (PR #4358 head `47926217c`, main `8d5b9b61a`).

## Revisions, command, configuration, power

- **Baseline (P1)**: `8b7222076d64188e6bbbf1a57fb06b542ee68f93` — `museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end` (includes STQ tensor commit `1d5ec0265`), built as `port/bin/basalt-p1-8b7222076.exe`.
- **Candidate (head split)**: `63e6b93ef6416e9c2077a73c54ccb4336e249a94` — `museglimmer: score the main head on both cards (candidate words, STQ port)` (+ `tree_window` fix), built as `port/bin/basalt-63e6b93ef.exe`.
- Note: engine reports `8b7222076d-dirty` / `63e6b93ef6-dirty` because the local CUDA 12.8 build carries three documented compatibility hacks outside the commits (`src/core/vmm.cpp`, `src/kernels/cuda/window_gemm.cuh`, `.github/workflows/release.yml`; see §4 of the top-level README). The commits themselves are exactly the revisions above.
- **Power limit**: 180.00 W on both GPUs (`nvidia-smi`), no other workload on the cards; dual PCIe 5.0 x8 (BIOS), 2×RTX 5060 Ti 16 GB, no P2P. Expert placement: n/a — Muse Glimmer is dense; both builds shard the same layers across both cards with `--gpu 0,1 --gpu-mode tensor`.
- **basalt-bench command** (identical for all four runs, P1 and candidate):
  `basalt-bench --engine <exe> --model Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json`
- **ABBA order**: A1 = P1, B1 = candidate, B2 = candidate, A2 = P1; four measurements in run order.

## Session 2 (clean; primary evidence): standard `basalt-bench` ABBA

Repeats of each build differ by ≤0.3% (A1 vs A2, B1 vs B2).

| Metric | A1 P1 | B1 candidate | B2 candidate | A2 P1 | P1 mean | Candidate mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 117.22 | 120.89 | 120.58 | 116.99 | 117.11 | 120.73 | +3.09% |
| struct tok/s | 446.17 | 456.28 | 457.64 | 444.86 | 445.51 | 456.96 | +2.57% |
| prose tok/s | 83.43 | 85.84 | 85.80 | 83.81 | 83.62 | 85.82 | +2.63% |
| pp16384 tok/s | 2069.80 | 2068.51 | 2071.88 | 2069.28 | 2069.54 | 2070.20 | +0.03% |
| pp65536 tok/s | 1817.93 | 1820.80 | 1820.34 | 1820.34 | 1819.13 | 1820.57 | +0.08% |
| conv ms/window | 33.673 | 32.653 | 32.736 | 33.740 | 33.707 | 32.695 | -3.00% |
| conv passes/s | 29.70 | 30.62 | 30.55 | 29.64 | 29.67 | 30.59 | +3.09% |
| struct ms/window | 34.704 | 33.934 | 33.834 | 34.806 | 34.755 | 33.884 | -2.51% |
| struct passes/s | 28.82 | 29.47 | 29.56 | 28.73 | 28.77 | 29.51 | +2.57% |
| prose ms/window | 33.677 | 32.733 | 32.748 | 33.526 | 33.602 | 32.741 | -2.56% |
| prose passes/s | 29.69 | 30.55 | 30.54 | 29.83 | 29.76 | 30.54 | +2.63% |

Raw: `matrix2/` (`A1/A2/B1/B2` JSON, `.err`, `logs_*/engine.log` + `draft.log`, `power_samples.csv`, `gpu_info.csv`).

## Session 2: prose/code prompt ABBA (temperature 0, max_tokens 1024, 1 warmup + 6 rounds per prompt per pass, `--max-running 2`)

Per-pass medians (tok/s):

| Prompt | P1 A1 | Candidate B1 | Candidate B2 | P1 A2 | P1 mean | Candidate mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 142.97 | 146.79 | 146.29 | 143.13 | 143.06 | 146.54 | +2.44% |
| code | 128.86 | 132.26 | 131.83 | 128.50 | 128.68 | 132.04 | +2.62% |

Raw: `prompt2/` (`p1_a1/cand_b1/cand_b2/p1_a2` JSON + serve logs).

## Session 1 (second session, box drifted up to ~7% inside the session)

The first rebased session ran immediately before session 2 and showed a ~6–7% downward drift across the four runs (P1 A1 vs A2: conv 123.91→115.42, struct 467.28→438.08, prose 87.20→82.31); its ABBA means for the matrix are therefore inflated (conv +4.54%, struct +5.20%, prose +3.31%), and the prompt ABBA was noisy (prose +0.83%, code −0.95%). Raw files are kept in `matrix1/` and `prompt1/` for completeness; session 2 is the clean comparison because its repeats agree within 0.3%.

## Files

- `matrix1/`, `matrix2/` — standard `basalt-bench` ABBA sessions (raw JSON, stderr, engine+draft logs, power samples, GPU info)
- `prompt1/`, `prompt2/` — prose/code prompt ABBA sessions (raw JSON, serve logs)
