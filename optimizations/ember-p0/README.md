# Ember 单卡优化报告 → Muse STQ 双卡张量方案：P0 吸收与实测

日期：2026-12-31
适用分支：`museglimmer-stq-tensor` @ `1640c7bc2`（基于主线适配 tip `173a6d375`）
补丁：`patches/06-ember-p0-opt-in.patch`（在 `173a6d375` 之上 apply）
测试平台：2× RTX 5060 Ti 16GB（各 36 SM）、Windows 11 / VS2022 / CUDA 12.8、Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt、`--gpu 0,1 --gpu-mode tensor --kv int8 --spec 16 --max-running 1`

> 说明：本目录内容与"双卡张量并行"本身无关，是通用推理优化，但因确实给本项目带来可测量收益，独立成目录记录。所有改动均为 opt-in，**不修改 STQ 量化、target 数学、50/50 真张量分片，也不改变任何输出 token**。

## 1. 为什么单卡报告仍值得看

参考报告（Ember：单卡 16GB + DFlash 草稿器 + WDDM 换页风险）列出的 14 条方向里，6 条我们已吃到甚至做得更彻底：

- `--vision dynamic` 懒加载 ViT（1.61 GiB 驻 pinned RAM，静止 0 VRAM）
- Split-K：STQ 投机窗口 `stq_dense_ws16/ws32` 内建 4 路 K-slice 共享内存归约；NVFP4 head/草稿走 `wg::gemm` split-K workspace
- `stq_dense_mlp` 融合 gate+up+SwiGLU+down 的 Hadamard
- MXFP8 Prefill 双 lane + FP32 累加
- 跳过全词表 logits D2D：`words_needed()` 让 card 1 只算 top-k 候选词，比报告更彻底
- Residual 融合（`73d342946` 把 all-reduce 融进 `add_norm_pack`/`ffn_end`）

关键差异：我们是双卡真张量并行 + STQ_PAIR1 + int8 KV，1M 上下文加载后仍余 ~5.5 GiB 显存、不换页，所以"省显存"类收益大打折扣；真正值钱的是**草稿接受长度、跨卡 launch 开销与精度验收门禁**。据此只吸收 3 项 P0，另 2 项（双卡草稿 CUDA Graph、静态预留收紧）先测量再决定，其余明确不抄。

## 2. 三项 P0 改动（共 4 文件，+120/-9 行，1 个提交）

| 项 | 提交内文件 | 环境变量（默认关闭，行为与历史完全一致） | 作用 | 实测收益 |
|---|---|---|---|---|
| P0-1 草稿树提议缩放 | `session.cpp` | `BASALT_MUSE_TREE_TEMP` / `DEPTH_DECAY` / `COUPLE` | 调整 DFlash2 草稿树 `u_scale[p]`/`c_scale[p]`；内核零改动，target 验证保证分布不变 | `TREE_TEMP=1.5`：短 decode **+2.88%**，64K 后 decode **+9.67%** |
| P0-2 主卡词表下沉 | `model.cpp`、`tensor.cpp` | `BASALT_MUSE_TENSOR_EMBD_HOST=1` | 把 card 0 的 `token_embd.weight`（0.70 GiB）放进 mapped pinned host RAM；数据 bit-exact，dry-run planner 同步记账 | 速度无影响；1M 下 KV 池 **+0.74 GiB / +113,150 positions（+15.5%）**，余显存 +741 MiB |
| P0-3 分阶段 Profiler | `tensor_forward.cpp` | `BASALT_MUSE_PROFILE=1` | 每窗口 CUDA event 计时 `layers+allreduce` 与 `head+words`，进程退出打印 | 仅测量工具，默认零开销 |

实施顺序说明：推荐顺序为 P0-1 → P0-3 → P0-2；实际落地是 **P0-1 先独立完成并扫参定参，随后 P0-2 与 P0-3 同轮编码构建，再分别隔离 A/B 验证**（两改动在不同文件、无依赖）。

`BASALT_MUSE_TREE_TEMP=1.5` 是扫参 20+ 组后在 greedy 与固定 seed `temp=1.0` 两种采样下都提速且输出 token 完全一致的最佳值。不设任何环境变量时，新二进制与 `173a6d375` 逐 token 一致。

## 3. 性能 A/B（交错 ABBA，消除冷启动升频干扰）

方法：A/B/B/A 交错执行同 STQ 包、同提示、同 seed，每窗口统计 `drafts accepted / offered` 与 `verify ms`，速度按 `输出 token / decode-ms`。原始 JSON 见 `bench/`。

| 场景 | 优化前 `173a6d375` | 优化后 `1640c7bc2`（TREE_TEMP=1.5 + EMBD_HOST=1） | 变化 |
|---|---|---|---|
| 短 decode（128 tok） | 128.22 t/s | 131.91 t/s | **+2.88%** |
| 16K prefill（16,542 tok） | 2334.47 t/s | 2330.27 t/s | -0.18%（噪声内） |
| 16K 后 decode（64 tok） | 104.18 t/s | 103.96 t/s | -0.21%（噪声内） |
| 64K prefill（66,168 tok） | 2052.50 t/s | 2048.87 t/s | -0.18%（噪声内） |
| 64K 后 decode（32 tok） | 75.65 t/s | 82.97 t/s | **+9.67%** |
| 平均接受长度（短/16K/64K） | 3.88 / 3.56 / 3.36 | 4.00 / 3.56 / 3.80 | 短与 64K 变长，16K 不变 |

单独隔离 P0-2 的 ABBA（`bench/abba_p01_final.json`）：短 decode 132.18 → 131.60 t/s（-0.44%，噪声内），64K decode 80.69 → 80.60 t/s（噪声内）。**+9.7% 的 64K decode 收益全部来自 P0-1**，P0-2 换的是显存/上下文容量。

为什么只对长上下文 decode 有效：64K 时每窗口 verify 最重（32.95 ms），每窗口多接受 0.44 个 token 省下的重复计算被放大；16K 接受长度没变，prefill 是纯并行大矩阵运算、草稿树帮不上忙。此前顺序测出的 +7% prefill 是 GPU 冷启动升频假象，已用交错 ABBA 纠正。

## 4. 精度红线（全部通过，bit-exact）

`--diag-logits` 导出完整 logits 逐浮点比对 + 固定种子输出 token 哈希比对，原始数据 `bench/gate.json`：

| 梯度 | 行数 | max_abs_diff | top-5 集合 | top-5 max_abs_diff |
|---|---|---|---|---|
| 10K | 1 | **0.0** | 一致 | **0.0** |
| 40K | 1 | **0.0** | 一致 | **0.0** |
| 70K | 1 | **0.0** | 一致 | **0.0** |
| 90K | 1 | **0.0** | 一致 | **0.0** |

| 用例 | 优化前哈希 | 优化后哈希 | 一致 |
|---|---|---|---|
| 16K greedy（32 tok） | `dccb6f80451a` | `dccb6f80451a` | 是 |
| 64K greedy（32 tok） | `948faa7b6f48` | `948faa7b6f48` | 是 |
| 16K temp=1.0 seed=20261231（32 tok） | `f979213c10cb` | `f979213c10cb` | 是 |

结论：**代码正确性、中文文笔与所有模型能力零变化，不是"质量提升"，而是纯吞吐/显存提升**。

## 5. 1M 上下文 serve 冒烟与显存收益

同 `--max-context 1048576 --vram-reserve-mib 864 --max-running 2 --vision dynamic --reasoning-effort medium`，引擎日志：

| 项 | 优化前 `173a6d375` | 优化后 `1640c7bc2` + 两环境变量 | 变化 |
|---|---|---|---|
| 卡上权重 | 12.55 GiB | 11.85 GiB（另 0.70 GiB `token_embd` 在 pinned RAM） | -0.70 GiB 显存 |
| KV pool | 11.74 GiB / 727,943 positions | 12.48 GiB / 841,093 positions | **+0.74 GiB / +113,150 positions（+15.5%）** |
| 加载后余显存 | 5,582 MiB | 6,323 MiB | **+741 MiB** |

最终配置额外做了一次 OpenAI 端点请求验证：`POST /v1/chat/completions` 返回 `prompt_tokens=153 / completion_tokens=8 / reasoning_tokens=5`，`finish_reason=length`，服务正常（见 `bench/smoke1m_final_req.json` 与 `smoke1m_final_req.log`）。两次最终启动的 KV positions 在 839,434–841,093 间波动（显存碎片差异）。

## 6. Profiler 阶段数据（P0-3）

`BASALT_MUSE_PROFILE=1` 短提示 64 token / 14 窗口：

```
[muse-profile] windows=14 layers+allreduce=25.100 ms head+words=1.273 ms total=26.373 ms per window
```

每窗口 95.2% 在 layers+allreduce，head+words 仅 4.8%；说明双卡瓶颈在逐层计算与跨卡同步，head 侧还有优化空间但收益上限约 5%。草稿 5.82 ms、verify 27.60 ms/窗口（投机解码统计）。这个数据也说明双卡逐层 CUDA Graph 需要谨慎评估，当前未启用。

## 7. 局限性与未采纳方向

1. 收益依赖投机解码（`--spec 16`）与草稿器接受率；关掉 spec 或换提示类型/采样参数，收益可能缩小。
2. 16K 与 prefill 无提速；改变的是"打字速度"不是首字延迟。
3. `TREE_TEMP=1.5` 是本机本模型扫出的 opt-in 参数，换模型/换卡需重扫，不自动适配。
4. P0-2 依赖系统可 pin 内存与 PCIe 读取，低内存机器收益受限；理论短 prompt 下可能有微小 PCIe 代价（实测噪声内）。
5. 测试覆盖固定基准提示、`--max-running 1`；酒馆真实长对话、多会话并发、grammar/JSON schema、logprobs 开启路径未测。
6. Profiler 只覆盖两段，不是全栈计时。

明确**不抄**的 Ember 方向：轻量草稿权重（需重打包改精度）、草稿 Q8 融合（格式不同且已融合）、外挂 Split-K（增同步）、1-bit 草稿头粗筛、砍通用路径+混合 KV、关 `--vision dynamic`。

## 8. 复现

1. 从 `museglimmer-stq-tensor` @ `173a6d375` 起，apply `patches/06-ember-p0-opt-in.patch`。
2. 启动 bat 加两行：
   ```bat
   set "BASALT_MUSE_TREE_TEMP=1.5"
   set "BASALT_MUSE_TENSOR_EMBD_HOST=1"
   ```
   见 `config/start-stq-3.00bpw-tensor.bat`（已更新）。
3. 可选诊断：`set "BASALT_MUSE_PROFILE=1"`。
4. 基准脚本与原始数据：`bench/`。
