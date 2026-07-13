#!/usr/bin/env bash
# Rank-dedup dispatch A/B (in-container): identical kernel knobs both rows,
# only --dedup-dispatch differs.  256E / top8 / H7168 / I2048 defaults.
set -uo pipefail
CSV=bench/results/fwd_20260713_dedup_ab_v2.csv
rm -f $CSV
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py"
run() {
  echo "== $* =="
  $TR --out-csv $CSV --group-hint 160 "$@" || echo "CONFIG FAILED: $*"
}

for t in 512 2048; do
  for r in balanced power_law; do
    run --tokens-per-rank $t --routing $r --tag base-$r
    run --tokens-per-rank $t --routing $r --dedup-dispatch --tag dedup-$r
  done
done

echo "== csv =="
cat $CSV
