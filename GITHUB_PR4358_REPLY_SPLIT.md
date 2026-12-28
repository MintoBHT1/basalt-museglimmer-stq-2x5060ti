# Reply to Anonym0usWork1221 (2026-12-28 15:16Z comment): split baseline for the first PR

Post as a **final** comment on https://github.com/jesdga95/basalt/pull/4358 (browser paste). One message, no questions.

## English (copy this)

```markdown
@Anonym0usWork1221 Here are the `--gpu-mode split` numbers for the first PR's claim (`1d5ec0265` + `8b7222076`).

**Both arms**: same binary at `8b7222076d64188e6bbbf1a57fb06b542ee68f93`, only `--gpu-mode` differs: A = `split`, B = `tensor`. Same `basalt-bench` command as before (`--seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`), power limit 180 W on both GPUs, order A1 → B1 → B2 → A2.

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

Prompt ABBA (temperature 0, 1024 tokens, 1 warmup + 6 rounds per prompt per pass, `--max-running 2`, per-pass medians): prose 98.32/98.34 → 142.51/142.61 (**+44.98%**); code 100.34/100.37 → 127.88/127.99 (**+27.48%**).

Split and tensor are not bit-identical (different summation order), so generated lengths and draft acceptance differ slightly; repeats within a mode differ by ≤1.2% (split) and ≤2.2% (tensor).

Raw JSON, `.err`, engine/draft logs, 2 s power samples and the two scripts:
https://github.com/MintoBHT1/basalt-museglimmer-stq-2x5060ti/tree/main/bench/pr1_split_tensor_abba
(HF mirror: https://huggingface.co/MintoBHT/basalt-museglimmer-stq-tensor-2x5060ti/tree/main/bench/pr1_split_tensor_abba)

The first PR's text will name the three CUDA 12.8 local build changes kept outside the commits: `src/core/vmm.cpp`, `src/kernels/cuda/window_gemm.cuh`, `.github/workflows/release.yml`.

That closes the measurements from my side. Further STQ-specific detail will live in the PRs and in the repo above, so this thread stays on #4358.
```

## 中文对照（仅供参考，不要贴）

```markdown
@Anonym0usWork1221 这是第一个 PR 主张（`1d5ec0265` + `8b7222076`）的 `--gpu-mode split` 数据。

**两臂**：同一个二进制 `8b7222076d64188e6bbbf1a57fb06b542ee68f93`，只改 `--gpu-mode`：A = `split`，B = `tensor`。`basalt-bench` 命令与之前相同（`--seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision`），双卡功耗墙 180 W，顺序 A1 → B1 → B2 → A2。

表格同英文（略）。

Prompt ABBA（temperature 0、1024 tokens、每 prompt 每 pass 1 warmup + 6 rounds、`--max-running 2`，按 pass 中位）：prose 98.32/98.34 → 142.51/142.61（**+44.98%**）；code 100.34/100.37 → 127.88/127.99（**+27.48%**）。

split 与 tensor 不是逐位一致（求和顺序不同），生成长度和 draft 接受率略有差异；同模式重复误差 split ≤1.2%、tensor ≤2.2%。

原始 JSON、`.err`、引擎/draft 日志、2 s 功耗采样与脚本：见上链接。

第一个 PR 的说明会点名三处不在提交内的 CUDA 12.8 本地构建改动：`src/core/vmm.cpp`、`src/kernels/cuda/window_gemm.cuh`、`.github/workflows/release.yml`。

我这边测量到此结束；后续 STQ 细节放在 PR 和上面的仓库里，这条线程只留在 #4358。
```
