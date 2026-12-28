#!/bin/bash
# PR1 ABBA on 8b7222076 (1d5ec0265 + P1): A = --gpu-mode split, B = --gpu-mode tensor
# Same exe for both arms; same command otherwise. Run order A1 -> B1 -> B2 -> A2.
set -u
MODEL="C:/Users/29727/Downloads/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-STQ-3.00bpw-Attn3.50.basalt"
P1="E:/AI/basalt/work/rebased/port/bin/basalt-p1-8b7222076.exe"
BENCH="E:/AI/basalt/work/rebased/port/bin/basalt-bench.exe"
OUT="E:/AI/basalt/work/rebased/pr1_split_abba/matrix"
mkdir -p "$OUT"
nvidia-smi --query-gpu=index,power.limit,pcie.link.gen.max,pcie.link.width.max --format=csv > "$OUT/gpu_info.csv"
( while true; do nvidia-smi --query-gpu=timestamp,index,power.draw,utilization.gpu,memory.used --format=csv,noheader >> "$OUT/power_samples.csv"; sleep 2; done ) &
MON=$!
run() {
  name="$1"; mode="$2"
  echo "=== START $name (gpu-mode $mode) $(date +%H:%M:%S) ==="
  "$BENCH" --engine "$P1" --model "$MODEL" --seed 7 -t conv,struct,prose -p 16384,65536 --gpu 0,1 --gpu-mode "$mode" --kv int8 --max-context 524288 --max-running 8 --spec 16 --vram-reserve-mib 1024 --vision -o json --logs "$OUT/logs_$name" > "$OUT/$name.json" 2> "$OUT/$name.err"
  echo "=== DONE $name exit=$? $(date +%H:%M:%S) ==="
  tail -4 "$OUT/$name.err"
}
run A1_split  split
run B1_tensor tensor
run B2_tensor tensor
run A2_split  split
kill $MON 2>/dev/null
echo MATRIX_SPLIT_TENSOR_DONE
