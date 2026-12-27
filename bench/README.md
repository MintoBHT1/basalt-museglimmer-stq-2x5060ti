# Raw benchmark data

These are the original JSON outputs of `gen5_ab_bench.py` used for the tables in `../README.md`.

- `baseline_gen5.json`, `baseline_gen5_pass2.json`: baseline (`basalt.exe.pre-p1`)
- `p1_gen5.json`, `p1_gen5_pass2.json`: P1 fused all-reduce (`basalt.exe`, sha256 `98cb3e4b...`)
- `s3_gen5.json`, `s3_gen5_pass2.json`: S3 MLP down-proj beside (rejected; not shipped)
- `p1_hs_pass1.json`, `p1_hs_pass2.json`: P1 reference for the head-split ABBA
- `split_hs_pass1.json`, `split_hs_pass2.json`: P1 + head split (`basalt-headsplit.exe`)
- `nosplit_hs_pass.json`: same exe with `BASALT_NO_HEAD_SPLIT=1` (local switch build only)
- `probe_gen5_link_and_allreduce.log`: `p2_audit_probe` on the two cards after BIOS Gen5 fix (link bandwidth, all-reduce timings)

All runs: `temperature=0`, `max_tokens=1024`, two prompts (prose = tensor-parallelism explanation, 373 tokens; code = thread-safe LRU cache with TTL + unittest), one request at a time with `--max-running 2`, warm-up request before six measured rounds per pass, and the two passes in opposite version order (ABBA). Absolute tok/s differ between sessions (draft acceptance depends on prompt/session state); only compare versions inside the same ABBA session.
