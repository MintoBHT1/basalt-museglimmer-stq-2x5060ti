# Main adaptation + latest PR #4358 fixes (2026-12-31)

Branch: `museglimmer-stq-tensor` @ `173a6d375a116eb5fc3ec81211a5cea1da9c157c`
Base: PR #4358 head `6fd8293b9d5a102dda4b8a0eee32fca4002d6839` merged with main `c3500f696084c8be19189a17c2cd0c7ef59e65a9` (merge commit `bb5c816a23a5ff906fd3c0f5fdb853f1b896004b`)
Build: Windows 11 / VS2022 / CUDA 12.8 / Ninja (`-DBASALT_MODELS=museglimmer`), binary `bin/basalt.exe`

## 1. Commits on the new base

| New commit | Old (47926217c base) | Subject |
|---|---|---|
| `bb5c816a2` | — | Merge `c3500f696` (main) into `6fd8293b9` (PR #4358 head) |
| `eb609e758` | `1d5ec0265` | museglimmer: STQ_PAIR1 packs in two-card tensor mode |
| `73d342946` | `8b7222076` | museglimmer: fuse the decode all-reduce with add_norm_pack and ffn_end |
| `559ad38a8` | `63e6b93ef` | museglimmer: score the main head on both cards (candidate words, STQ port) |
| `5fa1e05c0` | `7b4b17ad8` | museglimmer: run two STQ prompt lanes and produce sliced partial sums in flight |
| `173a6d375` | — | museglimmer: follow main's geo.chunk in the STQ tensor prompt (drop removed chunk_rows()/cap()) |

`patches/01..05` are the diffs of the five commits on top of `bb5c816a2`; applying them in order on a clean `bb5c816a2` tree reproduces `173a6d375` **tree-exactly** (verified: tree `0aa212a2a4ad52e4c8d12d6169e42867c3404184` both ways).

Conflict resolution during replay:
- `model.cpp`: keep main's `pack_.stq_trunk()` / `cut_.cards()` names.
- `tensor.cpp`: keep main's `tensor_refusal()` / `tensor_fits()` wrappers (they only reject `mx8` and `kv_host_vmm`, not STQ), and keep our `window_head_bytes1()` term in both `later_card` memory calculations.
- `tensor_forward.cpp`: keep main's `tensor_prompt(tokens, pic, n, pos0, lane, drafted, kv_only)` signature; STQ path enters via `if (m_.pack().has_stq) { tensor_prompt_stq(...); return; }` and uses `drafted`/`kv_only`.
- `prompt.cpp`: take main's `PromptPath` staging/cleanup rules.
- Follow-up `173a6d375`: main removed `chunk_rows()` and `PromptPath::cap()`; replace with `g.chunk` / `m.geo().chunk`.

## 2. PR #4358 feedback in this round and our measured effect (2×RTX 5060 Ti, 36 SM)

| Item | Upstream | What it does | Effect on 2×5060 Ti |
|---|---|---|---|
| `tree_window` row mix-up | found by Anonym0usWork1221, fixed by us in `559ad38a8` | moved rows only set `row1_`; no longer copies card-1 rows | already in branch; greedy output exact |
| `early_rows` returns 0 for sliced tiles | boysie123; upstream `6ef4b3b94` / `6fd8293b9` | restores early-tile data for cross-card reduction; author measured decode +2.6–4.1% on an 84-SM card | **0** on 36-SM cards (included in base anyway) |
| tensor prompt doing useless work | ParachutePeople reported ~10% slower; author `15044f509` | skips drafter read / last-layer work per chunk; author NVFP4 measured 16K +3.3% / 64K +6.9% / 128K +7.4% | **only ~+0.5–1%** for our STQ path, because commit `5fa1e05c0` already had `draft_reaches` / `kv_only` skips |
| >212,992-token prompt reuse | jemo19; upstream `d9b270ed2` | reuses tensor-lane down input for global attention; author measured 524K +7.96% / 262K +2.65% / 131K flat | not exercised by our 16K/64K tests |
| long prompt blocks concurrent sessions | ParachutePeople; un-fixed | tensor `prefill_window_rows` returns 0, so a 35K/73K prompt stalls a running session for 7.5 s / 18.9 s | author explicitly left it out of #4358 (planned as a separate PR); minor for single-session tavern use |

All upstream fixes from this round are ancestors of the new base (`15044f509`, `d9b270ed2`, `6ef4b3b94`, `6fd8293b9`, `c3500f696` are all in `bb5c816a2`).

## 3. A/B: before vs after the main merge

Same STQ pack, 2×RTX 5060 Ti, `--gpu-mode tensor`, `--kv int8`, `--spec 16`, `--max-running 1`, greedy. Old = `E:\AI\basalt\work\run-4358\bin\basalt-stq-lanes-lora-tp.exe` (old tree, `7b4b17ad8`; same code as `basalt-stq-lanes.exe` plus LoRA hooks, no adapter loaded). New = `port-adapt\bin\basalt.exe` (`173a6d375`). Slow runs are wall-clock milliseconds; speed is tokens / decode-ms (or prompt tokens / prompt-ms).

| Case | Old run 1 / 2 | New run 1 / 2 | Change |
|---|---|---|---|
| Short prompt decode, 128 tok | 118.1 / 118.3 t/s | 118.8 / 118.8 t/s | **+0.5%** |
| 16K prefill (16,542 tok) | 2,150 / 2,136 t/s | 2,171 / 2,162 t/s | **+1.1%** |
| Decode after 16K, 64 tok | 95.4 / 95.1 t/s | 95.8 / 96.1 t/s | **+0.8%** |
| 64K prefill (66,168 tok) | 1,907 t/s | 1,916 t/s | **+0.5%** |
| Decode after 64K, 32 tok | 69.6 t/s | 69.6 t/s | 0% |
| Greedy hashes (3 cases) | `745782411869` / `495986361470` / `858008662377` | identical | **bit-exact** |

Raw data: `bench/adapt_main/adapt_ab.json`, `adapt_ab.log`, `adapt_smoke.log`, `old_smoke.log`, `adapt_prefill.log`, `old_prefill.log`.

Conclusion: merging main and adding the `geo.chunk` adaptation did **not** slow the STQ tensor path; within noise it is +0.5–1.1% faster, and output is token-for-token identical. The large author numbers (+3–7%) were measured on NVFP4 tensor prompt work that our STQ path had already skipped.

## 4. Notes

- The 3 local CUDA 12.8 compatibility hacks (`release.yml`, `vmm.cpp`, `window_gemm.cuh`) are still local-only and **not** in the branch/patches. Upstream builds with CUDA 13 need none of them.
- Production bat `config/start-stq-3.00bpw-tensor.bat` / local desktop bat now point at the new engine (`port-adapt\bin\basalt.exe`, `173a6d375`) with the same flags (`--kv int8 --max-context 1048576 --spec 16 --vision dynamic --max-running 2 --reasoning-effort medium --vram-reserve-mib 864`).
- STQ prompt path after the adaptation uses `geo.chunk` (same chunk size semantics as before; main deleted the old `chunk_rows()` helper).
