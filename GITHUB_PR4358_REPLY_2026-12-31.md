# Reply draft for PR #4358 (2026-12-31)

> Rebased the STQ tensor branch on the current PR head `6fd8293b9` with main `c3500f696` merged in (`bb5c816a2`), replayed the four STQ commits and added one adaptation commit for main's `geo.chunk` change. Branch: `MintoBHT1/basalt` `museglimmer-stq-tensor` @ `173a6d375`; patches `01`–`05` in the share repo. Tree-exact verified: applying 01–05 on `bb5c816a2` reproduces `173a6d375`.

## What I measured on 2×RTX 5060 Ti (36 SM, STQ pack, int8 KV, spec 16, tensor)

Old = pre-merge build (`7b4b17ad8` tree), new = `173a6d375` (PR head + main + STQ). Same seed/fixtures, greedy.

| Case | Old | New | Change |
|---|---|---|---|
| Short prompt decode 128 tok | 118.1 / 118.3 t/s | 118.8 / 118.8 t/s | +0.5% |
| 16K prefill (16,542 tok) | 2,150 / 2,136 t/s | 2,171 / 2,162 t/s | +1.1% |
| Decode after 16K, 64 tok | 95.4 / 95.1 t/s | 95.8 / 96.1 t/s | +0.8% |
| 64K prefill (66,168 tok) | 1,907 t/s | 1,916 t/s | +0.5% |
| Decode after 64K, 32 tok | 69.6 t/s | 69.6 t/s | 0% |
| Greedy output hashes | `745782411869` / `495986361470` / `858008662377` | identical | bit-exact |

## Notes on this round's fixes

- `tree_window` row mix-up (found by Anonym0usWork1221): our branch already had the `row1_`-only fix; kept, greedy/grammar/logprobs paths unchanged.
- `early_rows` (boysie123 / `6ef4b3b94` / `6fd8293b9`): included in the base; on our 36-SM cards it makes no measurable difference (as expected — the author measured it on 84-SM).
- `15044f509` prompt skip work: in the base, but our STQ path already had the `draft_reaches` / `kv_only` / last-layer skips from the prompt-lanes commit, so the measured total change here is only +0.5–1.1%, not the +3–7% measured on NVFP4.
- `d9b270ed2` (>212,992-token prompt reuse): in the base; our 16K/64K A/B does not touch that range.
- Long-prompt blocking of concurrent sessions (`prefill_window_rows` returns 0): still open as noted; not in #4358. Single-session use is unaffected.

Full report and raw logs: `MAIN_ADAPT_2026-12-31.md`, `bench/adapt_main/` in the share repo.
