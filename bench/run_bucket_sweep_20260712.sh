#!/usr/bin/env bash
set -uo pipefail
CSV=bench/results/fwd_20260712_bucket_sweep.csv
rm -f $CSV
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py"
run() { echo "== $* =="; $TR --out-csv $CSV "$@" || echo "CONFIG FAILED: $*"; }

echo "=== per-token-bucket knob sweep (balanced routing) ==="
for T in 8 64 512; do
  run --tokens-per-rank $T --tag base
  run --tokens-per-rank $T --group-hint 160 --tag gh160
  run --tokens-per-rank $T --load-balance atomic_counter --tag lb-ac
  run --tokens-per-rank $T --in-kernel-reduce --token-back epi_warps --tag ikr
done
run --tokens-per-rank 2048 --in-kernel-reduce --token-back epi_warps --tag ikr
run --tokens-per-rank 2048 --group-hint 160 --in-kernel-reduce --token-back epi_warps --tag gh160-ikr

echo "=== power-law (skewed) routing: atomic_counter's home turf ==="
for T in 512 2048; do
  run --tokens-per-rank $T --routing power_law --tag pl-base
  run --tokens-per-rank $T --routing power_law --load-balance atomic_counter --tag pl-lb-ac
  run --tokens-per-rank $T --routing power_law --group-hint 160 --tag pl-gh160
  run --tokens-per-rank $T --routing power_law --group-hint 160 --load-balance atomic_counter --tag pl-gh160-ac
done

echo "== csv =="; cat $CSV
