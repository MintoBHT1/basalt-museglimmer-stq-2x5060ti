# 作者同款标准矩阵、上游 parity/CPU 测试与 `--kv` 对比（2026-12-28）

本机：2×RTX 5060 Ti 16 GB，180 W，BIOS 手设双卡 Gen5 x8，无 P2P；驱动 610.88 / CUDA 13.3，构建 CUDA 12.8.93。
模型：`Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt`（STQ_PAIR1，3.00bpw / Attn3.50）。
引擎：P1 = `E:/AI/basalt/work/rebased/p1src/bin/basalt.exe`（b9128949 + STQ tensor + P1）；port = `E:/AI/basalt/work/rebased/port/bin/basalt.exe`（b9128949 + STQ tensor + P1 + `99c4e97b` 候选词 head split）。

## 1. `--kv nvfp4` 与 `--kv int8` 哪个更好

**结论：日常服务用 `--kv int8`。** 依据有官方质量数据与本机实测两部分。

机制（`include/basalt/models/museglimmer/kernels.hpp:58,72-76`）：
- `--kv nvfp4` 只对 **13 层全局注意力** 用 Meta 的 NVFP4 KV（E2M1 4bit + 每 16 通道 E4M3 scale），**39 层滑动窗口仍保持 fp16**；合计约 42.7 KiB/token（13×288 B + 39×1024 B）。
- `--kv int8` 对 **全部 52 层** 用 int8 + 每 64 通道 fp16 scale；合计约 27.6 KiB/token（52×544 B）。
- 所以在本模型上，4bit 的 `--kv nvfp4` 反而比 `--kv int8` **多占约 55% KV 显存**。

官方质量（`docs/precision/museglimmer.md:108-112` / `docs/changelog/0.10.0.md:21`，417 会话 / 322,164 行，对 BF16 参考）：

| | mean KLD | top-1 | PPL ratio |
|---|---:|---:|---:|
| `--kv int8` | 0.0493 ± 0.0012 | 93.09 ± 0.16% | 1.071 ± 0.002 |
| `--kv nvfp4` | 0.0538 ± 0.0013 | 92.74 ± 0.16% | 1.077 ± 0.002 |

官方文档还注明在 NVFP4 权重包上，`--kv nvfp4` 的对话/散文 decode 约慢 5%、prompt 约慢 2%，并明确「`--kv int8` is recommended for serving」。

本机 STQ 双卡实测（port，作者同款参数，见下节）：`--kv nvfp4` 的每窗口耗时比 `--kv int8` 略低 **1.2–1.7%**（33.41→32.92 / 34.49→33.90 / 33.25→32.87 ms），但这是用质量下降与 55% 更多 KV 显存换来的，而且采样输出 token 数已改变（conv 1200→1091、prose 1093→1007）。**不值得为约 1.5% 速度牺牲质量与长上下文容量；生产保持 `--kv int8`。**

## 2. 作者同款 `basalt-bench` 标准矩阵（ABBA）

命令模板（照抄 PR #4358 作者命令，仅换 STQ 模型与 `--kv int8`）：

```
basalt-bench --engine ENGINE --model <STQ-3.00bpw-Attn3.50.basalt> --seed 7 \
  -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode tensor \
  --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json
```

顺序 A1(P1) → B1(port) → B2(port) → A2(P1)，另加 C1(port, `--kv nvfp4`)。原始 JSON 与引擎日志在本目录 `A1_P1_int8.json` … `C1_port_nvfp4.json`、`logs_*`。

| 运行 | conv tok/s (ms/win) | struct tok/s (ms/win) | prose tok/s (ms/win) | pp16k tok/s | pp65k tok/s |
|---|---:|---:|---:|---:|---:|
| A1 P1 int8 | 115.8 (34.09) | 440.2 (35.17) | 82.6 (34.03) | 2015 | 1771 |
| B1 port int8 | 117.5 (33.61) | 446.8 (34.65) | 84.2 (33.37) | 2008 | 1813 |
| B2 port int8 | 118.8 (33.21) | 451.0 (34.33) | 84.8 (33.13) | 2018 | 1819 |
| A2 P1 int8 | 116.7 (33.82) | 446.0 (34.72) | 83.5 (33.65) | 2069 | 1817 |
| C1 port nvfp4 | 119.6 (32.92) | 449.4 (33.90) | 88.8 (32.87) | 2084 | 1830 |

ABBA 均值（A1/A2 vs B1/B2，均 `--kv int8`）：

| 项目 | P1 | port (`99c4e97b`) | 变化 |
|---|---:|---:|---:|
| conv | 116.25 tok/s | 118.15 tok/s | **+1.64%** |
| struct | 443.12 tok/s | 448.89 tok/s | **+1.30%** |
| prose | 83.03 tok/s | 84.50 tok/s | **+1.77%** |
| pp16384 | 2042.06 tok/s | 2012.78 tok/s | -1.43% |
| pp65536 | 1793.90 tok/s | 1815.72 tok/s | +1.22% |

作者 NVFP4 包在 `--gpu 0,1`、`--kv nvfp4` 下的对照数字：chat 137.8 / struct 513.8 / prose 102.6 tok/s，pp16k 4835、pp65k 3817 tok/s；我们的 STQ 3.00bpw 包 decode 略低而 prefill 显著更高（2008 / 1813），两者模型量化包、KV 格式与链路均不同，仅作量级参照。

## 3. 上游 parity / CPU 测试

构建目录 `E:/AI/basalt/work/rebased/build-port`，`ctest -L cpu`：**169/169 全部通过**（67 s），日志 `E:/AI/basalt/work/rebased/ctest_cpu_final.log`。其中含 `museglimmer_split_test`、`museglimmer_adapter`、`museglimmer_places`、`museglimmer_stq_pack`、`museglimmer_mx8_pack`、`museglimmer_draft_ring`、`stq_pair1_parity` 等。为跑齐该套件补建了缺失的 CPU 测试目标，并给 `port/.venv` 建了指向发行版 `.venv` 的 junction（仅本地环境，不进补丁）。

GPU parity（`BASALT_MUSEGLIMMER_PACK` 指向 STQ 包）：

| 测试 | 结果 | 说明 |
|---|---|---|
| `museglimmer_tensor_parity`（含 `--bench`） | 通过 | 38 checks ok；H=6656、rows 1/16/64/512，10-bit 行交换与 104 节点 CUDA Graph 微基准 |
| `museglimmer_attn_parity` | 通过 | 37.0 s |
| `museglimmer_glue_parity` | 通过 | 2.8 s |
| `museglimmer_stq_dense_parity` | 通过 | 7.1 s |
| `museglimmer_stq_prompt_parity` | 通过 | 23.5 s |
| `museglimmer_draft` | 通过（STQ 包） | 46.6 s |
| `museglimmer_batch_draft_tensor` | 通过（STQ 包） | 16.3 s |
| `museglimmer_kv_state` | 通过（STQ 包） | 262.9 s |
| `museglimmer_batch_draft`（单卡 STQ 包） | 启动检查拒绝 | 桌面程序占用 GPU0 1275 MiB，剩余 2706 MiB < 所需 2789 MiB（差 83 MiB）；非代码问题 |
| `museglimmer_draft_tensor` | 跳过 | 上游设定仅接受 NVFP4 包（`--tensor needs two CUDA devices and an NVFP4 pack`） |

日志：`ctest_gpu_pack.log`、`ctest_18.log`、`E:/AI/basalt/work/rebased/ctest_cpu_final.log`。
