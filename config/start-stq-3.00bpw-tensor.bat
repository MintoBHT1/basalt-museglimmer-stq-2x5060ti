@echo off
rem Basalt STQ 3.00bpw on 2x RTX 5060 Ti: two-card tensor mode + P1 fused all-reduce + split main head + STQ prompt lanes.
rem Source base: PR #4358 head 6fd8293b9 + main c3500f696, STQ commits through 1640c7bc2 (see MAIN_ADAPT_2026-12-31.md and optimizations/ember-p0/README.md).
rem Replace the placeholders below with your own paths.
title STQ-3.00bpw - Basalt tensor 1M
set "ENGINE=<BASALT_BUILD>\bin\basalt.exe"
set "MODEL=<MODEL_DIR>\Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt"
set "PY=<BASALT_DIST>\.venv\Scripts\python.exe"
set "LOG=<BASALT_BUILD>\stq-tensor-serve.log"
rem Opt-in P0 optimizations (bit-exact, see optimizations/ember-p0/README.md)
set "BASALT_MUSE_TREE_TEMP=1.5"
set "BASALT_MUSE_TENSOR_EMBD_HOST=1"
echo ============================================================
echo  STQ-3.00bpw (dual GPU true tensor parallel, 1M ctx, spec 16)
echo  OpenAI : http://localhost:8000/v1    model: muse393
echo ============================================================
taskkill /F /IM basalt.exe >nul 2>&1
ping -n 3 127.0.0.1 >nul
cd /d "<BASALT_BUILD>"
"%ENGINE%" serve "%MODEL%" --python "%PY%" --alias muse393 --host 0.0.0.0 --port 8000 ^
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 1048576 --spec 16 ^
  --vision dynamic --max-running 2 --reasoning-effort medium --vram-reserve-mib 864 > "%LOG%" 2>&1
echo engine exited
pause
