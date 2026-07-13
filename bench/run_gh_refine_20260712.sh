#!/usr/bin/env bash
set -uo pipefail
CSV=bench/results/fwd_20260712_gh_refine.csv
rm -f $CSV
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py"
run() { echo "== $* =="; $TR --out-csv $CSV "$@" || echo "CONFIG FAILED: $*"; }
for GH in 96 128 160 192 256; do
  run --tokens-per-rank 2048 --group-hint $GH --tag gh$GH
done
run --tokens-per-rank 2048 --group-hint 128 --epi-flag-batch 4,8 --tag gh128-efb48
run --tokens-per-rank 2048 --group-hint 128 --token-back reuse_dispatch_warps --tag gh128-rdw
run --tokens-per-rank 2048 --group-hint 128 --turboquant --tag gh128-tq
run --tokens-per-rank 512 --group-hint 128 --tag gh128-T512
run --tokens-per-rank 8 --group-hint 128 --tag gh128-T8
echo "== csv =="; cat $CSV
