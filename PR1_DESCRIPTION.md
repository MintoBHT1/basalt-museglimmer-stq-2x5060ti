# First PR description: STQ_PAIR1 tensor mode + fused decode all-reduce

Base: PR #4358 head `47926217ce227e336016a66546c712e989493561` (depends on #4358).
Commits: `1d5ec0265` (STQ_PAIR1 packs in two-card tensor mode) + `8b7222076` (fuse the decode all-reduce with add_norm_pack and ffn_end).
The head-split commit `63e6b93ef` is **not** part of this PR; it goes in a separate PR.

## English body (copy this)

```markdown
## Summary

Two commits on top of this branch (`47926217c`), making STQ_PAIR1 packs work in two-card tensor mode and fusing the per-layer decode all-reduce with its epilogue:

1. `1d5ec0265` — `museglimmer: STQ_PAIR1 packs in two-card tensor mode`
   Upstream tensor mode rejects STQ-Trellis packs (`gpu-mode tensor: STQ-Trellis packs run on one card or split mode`). This commit shards STQ_PAIR1 dense layers across both cards — qgkv row bands, half of gate/up rows, K-halves of attn_output/ffn_down; prompt chunks run on both cards (O/down partial sums use the engine's existing packed prompt collective via `tp_allreduce`), decode windows exchange FP32 partial sums via `tp_allreduce_f32`.
2. `8b7222076` — `museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end`
   Each layer's two "all-reduce → small epilogue kernel" pairs become one small fixed-grid kernel; the protocol is unchanged, and the epilogue reproduces `glue.cu`'s thread layout, summation tree and rounding row by row. Partial sums stay in registers instead of being written to an FP32 buffer.

## Correctness

- Within tensor mode, bit-exact against the P1 reference: 3 greedy fixed prompts (`5dd272b4f316` / `19581e27de7c` / `0daadf7a5631`), seeded top-k 20/100, logprobs + top_logprobs, GBNF (incl. grammar redraws), JSON-schema/tool paths.
- Not claimed: tensor mode and split mode are not bit-identical (different summation order); full quality suite on the STQ pack, split vs tensor (417 conversations, 322,164 rows, `--kv int8 --spec 0`): KLD 0.113232 vs 0.113070, paired difference −0.000162 ± 0.000064 (paired SE over sessions), top-1 89.698% vs 89.704%, PPL ratio 1.13425 vs 1.13450.
- Upstream tests: `ctest -L cpu` 169/169 pass; `museglimmer_tensor_parity` (38 checks incl. `--bench`), `attn_parity`, `glue_parity`, `stq_dense_parity`, `stq_prompt_parity`, `draft`, `batch_draft_tensor`, `kv_state` pass with the STQ pack.

## Performance (2×RTX 5060 Ti 16 GB, 180 W each, dual PCIe 5.0 x8, no P2P, STQ pack, `--kv int8`)

Same binary at `8b7222076`, A = `--gpu-mode split`, B = `--gpu-mode tensor`, four runs A1 → B1 → B2 → A2, command `basalt-bench --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode <split|tensor> --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`:

| Metric | split mean | tensor mean | Change |
|---|---:|---:|---:|
| conv tok/s | 91.27 | 116.39 | **+27.53%** |
| struct tok/s | 339.13 | 442.40 | **+30.45%** |
| prose tok/s | 64.20 | 82.95 | **+29.20%** |
| pp16384 tok/s | 1796.44 | 2046.48 | **+13.92%** |
| pp65536 tok/s | 1488.40 | 1796.91 | **+20.73%** |
| conv ms/window | 43.538 | 33.915 | −22.10% |
| struct ms/window | 45.156 | 35.000 | −22.49% |
| prose ms/window | 43.519 | 33.875 | −22.16% |

Prompt ABBA (temperature 0, 1024 tokens, 1 warmup + 6 rounds, `--max-running 2`, per-pass medians): prose **+44.98%**, code **+27.48%**.

## Local build note

The local Windows builds use CUDA 12.8 (upstream defaults to CUDA 13.0.2) and carry three compatibility changes **outside these commits**:

- `src/core/vmm.cpp` — CUDA 13 attribute constant;
- `src/kernels/cuda/window_gemm.cuh` — 256-bit load downgraded to two 16 B loads;
- `.github/workflows/release.yml` — CUDA version.

They are not part of the patches or the branch; upstream's official CUDA 13 toolchain does not need them. Raw JSON/logs/scripts: https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/tree/main/bench/pr1_split_tensor_abba
```
