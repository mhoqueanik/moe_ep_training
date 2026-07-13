#!/usr/bin/env bash
# Knob sweep at 2048 tokens/rank (in-container; see sbatch wrapper).
# Each config isolated: a failed combo logs and continues.
set -uo pipefail
CSV=bench/results/fwd_20260712_knob_sweep.csv
rm -f $CSV
TR="torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py"
run() {
  echo "== $* =="
  $TR --tokens-per-rank 2048 --out-csv $CSV "$@" || echo "CONFIG FAILED: $*"
}

echo "=== sanity: fused-rotation numerics (single-rank) ==="
MEGA_NO_DIST=1 python -m megamoe.tests.test_turboquant_numerics || exit 1

echo "=== mxfp8 knob sweep (tile locked to validated 256x256x128) ==="
run --tag base
run --load-balance atomic_counter --tag lb-ac
run --token-back epi_warps --tag tb-epi
run --token-back reuse_dispatch_warps --tag tb-rdw
run --in-kernel-reduce --tag ikr
run --epi-flag-batch 4,8 --tag efb48
run --group-hint 128 --tag gh128
run --turboquant --tag fusedrot

echo "=== nvfp4 tile/cluster sweep ==="
run --kind nvfp4 --tag base
run --kind nvfp4 --cluster 2,1,1 --tag c2
run --kind nvfp4 --cluster 4,1,1 --tag c4
run --kind nvfp4 --mma-tiler 256,256,256 --cluster 2,1,1 --tag t256c2
run --kind nvfp4 --mma-tiler 256,256,256 --cluster 4,1,1 --tag t256c4
run --kind nvfp4 --mma-tiler 256,128,256 --cluster 2,1,1 --tag t256x128c2

echo "=== fused-rotation overhead at 512 ==="
$TR --tokens-per-rank 512 --out-csv $CSV --tag base512 || true
$TR --tokens-per-rank 512 --out-csv $CSV --turboquant --tag fusedrot512 || true

echo "== csv =="
cat $CSV
