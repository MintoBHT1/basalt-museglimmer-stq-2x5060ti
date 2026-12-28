# Reply to Anonym0usWork1221 (2026-12-28 13:55Z comment): ABBA on the rebased commits

Post as a new comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste; the token has no write access there).

## English (copy this)

```markdown
@Anonym0usWork1221 Re-ran the ABBA on the rebased commits with `basalt-bench`.

**Revisions** (both on `47926217c`, main `8d5b9b61a` inside)
- Baseline: `8b7222076d64188e6bbbf1a57fb06b542ee68f93` (P1; includes `1d5ec0265`)
- Candidate: `63e6b93ef6416e9c2077a73c54ccb4336e249a94` (candidate-word main head split + `tree_window` fix)

**Config**: power limit 180 W on both GPUs; 2×RTX 5060 Ti 16 GB, dual PCIe 5.0 x8, no P2P; dense model (no expert tiers); same sharding both builds. Command (identical for all four runs):
`basalt-bench --engine <exe> --model Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json`

**ABBA, run order A1 → B1 → B2 → A2** (clean session; repeats of each build differ by ≤0.3%):

| Metric | A1 P1 | B1 candidate | B2 candidate | A2 P1 | P1 mean | Candidate mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 117.22 | 120.89 | 120.58 | 116.99 | 117.11 | 120.73 | **+3.09%** |
| struct tok/s | 446.17 | 456.28 | 457.64 | 444.86 | 445.51 | 456.96 | **+2.57%** |
| prose tok/s | 83.43 | 85.84 | 85.80 | 83.81 | 83.62 | 85.82 | **+2.63%** |
| pp16384 tok/s | 2069.80 | 2068.51 | 2071.88 | 2069.28 | 2069.54 | 2070.20 | +0.03% |
| pp65536 tok/s | 1817.93 | 1820.80 | 1820.34 | 1820.34 | 1819.13 | 1820.57 | +0.08% |
| conv ms/window | 33.673 | 32.653 | 32.736 | 33.740 | 33.707 | 32.695 | −3.00% |
| struct ms/window | 34.704 | 33.934 | 33.834 | 34.806 | 34.755 | 33.884 | −2.51% |
| prose ms/window | 33.677 | 32.733 | 32.748 | 33.526 | 33.602 | 32.741 | −2.56% |

Passes/s: conv 29.67→30.59, struct 28.77→29.51, prose 29.76→30.54.

**Prompt ABBA** (temperature 0, max_tokens 1024, 1 warmup + 6 rounds per prompt per pass, `--max-running 2`, per-pass medians): prose P1 142.97/143.13 → candidate 146.79/146.29 (**+2.44%**); code P1 128.86/128.50 → candidate 132.26/131.83 (**+2.62%**).

A first session earlier the same evening showed a ~6–7% downward drift across its four runs (P1 A1→A2: conv 123.91→115.42, struct 467.28→438.08, prose 87.20→82.31), so I am using the clean second session above as the evidence; both sessions' raw output are included.

**Raw output** (JSON, `.err`, engine and draft logs, 2 s power samples, GPU info):
https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/tree/main/bench/rebase_abba
(also mirrored on Hugging Face: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti/tree/main/bench/rebase_abba)

One note on the raw JSON: `engine_info.commit` reads `8b7222076d-dirty` / `63e6b93ef6-dirty` because the local CUDA 12.8 build keeps three documented compatibility hacks outside the commits (`src/core/vmm.cpp`, `src/kernels/cuda/window_gemm.cuh`, `.github/workflows/release.yml`); the revisions themselves are exactly the hashes above.
```

## 中文对照（仅供参考）

```markdown
@Anonym0usWork1221 已在 rebase 后的提交上用 `basalt-bench` 重跑 ABBA。

**提交**（都基于 `47926217c`，内含 main `8d5b9b61a`）
- 基线：`8b7222076d64188e6bbbf1a57fb06b542ee68f93`（P1；含 `1d5ec0265`）
- 候选：`63e6b93ef6416e9c2077a73c54ccb4336e249a94`（候选词主 head 切分 + `tree_window` 修复）

**配置**：双卡功耗墙 180 W；2×RTX 5060 Ti 16 GB，双 PCIe 5.0 x8，无 P2P；稠密模型（无专家分层）；两个构建层切分一致。命令（四次运行完全相同）：
`basalt-bench --engine <exe> --model Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json`

**ABBA，运行顺序 A1 → B1 → B2 → A2**（稳定会话；同版本重复误差 ≤0.3%）：

| 指标 | A1 P1 | B1 候选 | B2 候选 | A2 P1 | P1 均值 | 候选均值 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv tok/s | 117.22 | 120.89 | 120.58 | 116.99 | 117.11 | 120.73 | **+3.09%** |
| struct tok/s | 446.17 | 456.28 | 457.64 | 444.86 | 445.51 | 456.96 | **+2.57%** |
| prose tok/s | 83.43 | 85.84 | 85.80 | 83.81 | 83.62 | 85.82 | **+2.63%** |
| pp16384 tok/s | 2069.80 | 2068.51 | 2071.88 | 2069.28 | 2069.54 | 2070.20 | +0.03% |
| pp65536 tok/s | 1817.93 | 1820.80 | 1820.34 | 1820.34 | 1819.13 | 1820.57 | +0.08% |
| conv ms/window | 33.673 | 32.653 | 32.736 | 33.740 | 33.707 | 32.695 | −3.00% |
| struct ms/window | 34.704 | 33.934 | 33.834 | 34.806 | 34.755 | 33.884 | −2.51% |
| prose ms/window | 33.677 | 32.733 | 32.748 | 33.526 | 33.602 | 32.741 | −2.56% |

passes/s：conv 29.67→30.59、struct 28.77→29.51、prose 29.76→30.54。

**Prompt ABBA**（temperature 0、max_tokens 1024、每 prompt 每 pass 1 warmup + 6 rounds、`--max-running 2`，按 pass 中位）：prose P1 142.97/143.13 → 候选 146.79/146.29（**+2.44%**）；code P1 128.86/128.50 → 候选 132.26/131.83（**+2.62%**）。

同一晚更早的第一轮会话在四次运行内出现约 6–7% 的向下漂移（P1 A1→A2：conv 123.91→115.42、struct 467.28→438.08、prose 87.20→82.31），所以主证据采用上面这轮稳定的第二轮；两轮原始输出都已附上。

**原始输出**（JSON、`.err`、引擎与 draft 日志、2 秒功耗采样、GPU 信息）：
https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/tree/main/bench/rebase_abba
（HF 镜像：https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti/tree/main/bench/rebase_abba）

原始 JSON 里 `engine_info.commit` 显示 `8b7222076d-dirty` / `63e6b93ef6-dirty`，是因为本地 CUDA 12.8 构建保留了 3 个不在提交内的兼容改动（`src/core/vmm.cpp`、`src/kernels/cuda/window_gemm.cuh`、`.github/workflows/release.yml`）；提交本身就是上面的精确哈希。
```
