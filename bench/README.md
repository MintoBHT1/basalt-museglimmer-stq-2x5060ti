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

## 2026-12-28: author-matched standard matrix + upstream tests + side-by-side vs PR #4358

- **`STANDARD_MATRIX_REPORT.md`** — full report: `--kv` comparison, author-matched ABBA matrix, upstream parity/CPU test results, and detailed side-by-side against PR #4358 (absolute speed, relative gains, quality KLD, test coverage).
- `A1_P1_int8.json`, `B1_port_int8.json`, `B2_port_int8.json`, `A2_P1_int8.json` — ABBA runs of the exact PR #4358 command on the STQ pack with `--kv int8` (P1 vs `ac0dfbb0` candidate-word head split).
- `C1_port_nvfp4.json` — same port with `--kv nvfp4` for the KV format comparison.
- `logs_A1_P1_int8/`, `logs_B1_port_int8/`, `logs_B2_port_int8/`, `logs_A2_P1_int8/`, `logs_C1_port_nvfp4/` — engine and draft logs for each run.
- `../GITHUB_PR4358_FOLLOWUP.md` — bilingual follow-up comment draft for PR #4358, including these numbers.

- Rebased 2026-12-28: the branch now sits on author head `47926217c` with commits `1d5ec0265` / `8b7222076` / `63e6b93ef`; the JSON/log runs in this folder were measured on the pre-rebase `b9128949` build (`ac0dfbb0`), verification of the rebased build is in `STANDARD_MATRIX_REPORT.md` §4.7.
- Rebased ABBA (2026-12-28): `bench/rebase_abba/` — baseline `8b7222076` vs candidate `63e6b93ef` on `47926217c`; clean session 2: conv +3.09%, struct +2.57%, prose +2.63%, prefill flat; raw JSON/logs included.
- PR1 split vs tensor ABBA (2026-12-28): `bench/pr1_split_tensor_abba/` — same exe `8b7222076`, A = `--gpu-mode split`, B = `--gpu-mode tensor`: conv +27.53%, struct +30.45%, prose +29.20%, pp16384 +13.92%, pp65536 +20.73%; prompt ABBA prose +44.98%, code +27.48%; raw JSON/logs/scripts included.
