#!/usr/bin/env bash
# Combine-path A/B (in-container): baseline vs in-flight REDG reduce vs
# same-rank pre-reduce.  Identical kernel knobs otherwise (group_hint 160).
set -uo pipefail
CSV=bench/results/fwd_20260713_combine_ab.csv
rm -f $CSV
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py"
run() {
  echo "== $* =="
  $TR --out-csv $CSV --group-hint 160 "$@" || echo "CONFIG FAILED: $*"
}

for t in 512 2048; do
  for r in balanced power_law; do
    run --tokens-per-rank $t --routing $r --tag base-$r
    run --tokens-per-rank $t --routing $r --combine-in-flight-reduce --tag ifr-$r
    run --tokens-per-rank $t --routing $r --combine-pre-reduce --tag pre-$r
  done
done

echo "== csv =="
cat $CSV
