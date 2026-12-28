# PR1 split vs tensor ABBA: STQ pack on `8b7222076` (author head `47926217c`)

Measured 2026-12-28 23:20–23:37 GMT+8, in response to the PR #4358 review (comment 2305... / 8154842453) asking for the same four-run ABBA with `--gpu-mode split` as the baseline for the first PR (`1d5ec0265` + `8b7222076`, STQ in tensor mode against STQ in split mode).

## Revisions, command, configuration, power

- **Both arms**: the same binary `port/bin/basalt-p1-8b7222076.exe` = `8b7222076d64188e6bbbf1a57fb06b542ee68f93` (`museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end`, includes STQ tensor commit `1d5ec0265`). Only `--gpu-mode` differs: **A = `split`, B = `tensor`**.
- The local CUDA 12.8 build keeps three compatibility hacks outside the commits (`src/core/vmm.cpp`, `src/kernels/cuda/window_gemm.cuh`, `.github/workflows/release.yml`); the engine reports `8b7222076d-dirty`. The commits themselves are exactly the revision above.
- **Power limit**: 180.00 W on both GPUs (`nvidia-smi`), no other workload on the cards (production server stopped for the run); dual PCIe 5.0 x8 (BIOS), 2×RTX 5060 Ti 16 GB, no P2P; Muse Glimmer is dense (no expert tiers).
- **basalt-bench command** (identical for all four runs apart from `--gpu-mode`):
  `basalt-bench --engine <exe> --model Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode <split|tensor> --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json`
- **ABBA order**: A1 = split, B1 = tensor, B2 = tensor, A2 = split.

## Standard `basalt-bench` ABBA

Repeats of each mode differ by ≤1.2% (split A1 vs A2) and ≤2.2% (tensor B1 vs B2).

| Metric | A1 split | B1 tensor | B2 tensor | A2 split | split mean | tensor mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 91.55 | 115.97 | 116.82 | 90.98 | 91.27 | 116.39 | **+27.53%** |
| struct tok/s | 340.04 | 440.69 | 444.11 | 338.22 | 339.13 | 442.40 | **+30.45%** |
| prose tok/s | 64.58 | 82.72 | 83.17 | 63.82 | 64.20 | 82.95 | **+29.20%** |
| pp16384 tok/s | 1800.44 | 2024.97 | 2067.99 | 1792.44 | 1796.44 | 2046.48 | **+13.92%** |
| pp65536 tok/s | 1490.76 | 1777.01 | 1816.82 | 1486.04 | 1488.40 | 1796.91 | **+20.73%** |
| conv ms/window | 43.401 | 34.039 | 33.791 | 43.675 | 43.538 | 33.915 | **−22.10%** |
| struct ms/window | 45.035 | 35.135 | 34.865 | 45.276 | 45.156 | 35.000 | **−22.49%** |
| prose ms/window | 43.260 | 33.967 | 33.783 | 43.777 | 43.519 | 33.875 | **−22.16%** |
| conv passes/s | 23.04 | 29.38 | 29.59 | 22.90 | 22.97 | 29.49 | +28.37% |
| struct passes/s | 22.20 | 28.46 | 28.68 | 22.09 | 22.15 | 28.57 | +29.02% |
| prose passes/s | 23.12 | 29.44 | 29.60 | 22.84 | 22.98 | 29.52 | +28.46% |

Draft acceptance (split vs tensor): conv 20.0% vs 19.8%, struct 96.0% vs 97.2%, prose 12.0% vs 12.1%; tokens/window 3.97/3.95, 15.32/15.49, 2.79/2.81. Generated token counts differ slightly because split and tensor sum in different orders (the two modes are not bit-identical to each other): conv 1049 vs 1200, struct 6202 vs 6178, prose 1084 vs 1093.

Raw: `matrix/` (`A1_split` / `B1_tensor` / `B2_tensor` / `A2_split` JSON, `.err`, `logs_*/engine.log` + `draft.log`, `power_samples.csv`, `gpu_info.csv`, `matrix_run.log`).

## Prompt ABBA (temperature 0, max_tokens 1024, 1 warmup + 6 rounds per prompt per pass, `--max-running 2`, `--max-context 1048576`)

Per-pass medians (tok/s, wall):

| Prompt | split A1 | tensor B1 | tensor B2 | split A2 | split mean | tensor mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 98.32 | 142.51 | 142.61 | 98.34 | 98.33 | 142.56 | **+44.98%** |
| code | 100.34 | 127.88 | 127.99 | 100.37 | 100.36 | 127.94 | **+27.48%** |

Within a mode all six rounds of each prompt are identical (same output hash); between split and tensor the output text differs (different summation order → different logits; expected, these two modes are not bit-exact against each other). Raw: `prompt/` (`split_a1`, `tensor_b1`, `tensor_b2`, `split_a2` JSON, `serve_*.log`, `summary.json`, `prompt_run.log`).

## Scripts

- `run_matrix_split_vs_tensor.sh` — matrix ABBA (with 2 s power sampling).
- `prompt_ab.py` — prompt ABBA, starts the server with the matching `--gpu-mode` for each pass on port 8022.
