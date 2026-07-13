#!/usr/bin/env bash
set -uo pipefail
mkdir -p bench/results/nsys
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py --tokens-per-rank 2048 --warmup 5 --iters 20"
which nsys || { echo "nsys not found"; exit 1; }

echo "=== nsys: plain mxfp8 gh160 ==="
nsys profile -t cuda,nvtx -s none --cpuctxsw=none -o bench/results/nsys/plain_gh160 --force-overwrite true \
  $TR --group-hint 160 --tag nsys-plain || echo "PROFILE FAILED plain"

echo "=== nsys: tq mxfp8 gh128 ==="
nsys profile -t cuda,nvtx -s none --cpuctxsw=none -o bench/results/nsys/tq_gh128 --force-overwrite true \
  $TR --group-hint 128 --turboquant --tag nsys-tq || echo "PROFILE FAILED tq"

for R in plain_gh160 tq_gh128; do
  echo "===== kernel summary: $R ====="
  nsys stats -r cuda_gpu_kern_sum bench/results/nsys/$R.nsys-rep 2>/dev/null | head -30
  echo "===== memcpy/memset summary: $R ====="
  nsys stats -r cuda_gpu_mem_time_sum bench/results/nsys/$R.nsys-rep 2>/dev/null | head -15
done
