#!/usr/bin/env bash
# Forward-only timing: MoEEpTrainingLayer vs FlashInfer moe_ep fused mega.
#
#   ./run.sh                                   # default sweep, all backends
#   TOKENS_LIST="8 512" MEGA_LIST=deep_gemm_mega ./run.sh
#   GPUS=4 NUM_EXPERTS=256 TOPK=8 HIDDEN=7168 INTER=2048 ./run.sh
#
# FlashInfer rows come from the existing moe_ep_benchmark repo
# (BENCHMARK_DIR); everything appends to one CSV so rows compare directly.
set -uo pipefail
cd "$(dirname "$0")"

GPUS="${GPUS:-4}"
TOKENS_LIST="${TOKENS_LIST:-8 64 512 2048}"
NUM_EXPERTS="${NUM_EXPERTS:-256}"
TOPK="${TOPK:-8}"
HIDDEN="${HIDDEN:-7168}"
INTER="${INTER:-2048}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-50}"
MEGA_LIST="${MEGA_LIST:-deep_gemm_mega nvfp4_cutedsl mxfp8_cutedsl}"
BENCHMARK_DIR="${BENCHMARK_DIR:-/lustre/fsw/coreai_libraries_cudnn/mhoqueanik/moe_ep_benchmark}"
PYTHON="${PYTHON:-python}"

OUT_DIR="${OUT_DIR:-$(pwd)/results}"
mkdir -p "$OUT_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
CSV="$OUT_DIR/fwd_${STAMP}.csv"
LOG="$OUT_DIR/fwd_${STAMP}.log"

GEOM=(--world-size "$GPUS" --num-experts "$NUM_EXPERTS" --top-k "$TOPK"
      --hidden "$HIDDEN" --intermediate "$INTER"
      --warmup "$WARMUP" --iters "$ITERS" --out-csv "$CSV")

fail=0
for t in $TOKENS_LIST; do
  echo "==== tokens/rank=$t : training layer (autograd fwd) ====" |& tee -a "$LOG"
  "$PYTHON" bench_training_forward.py --tokens-per-rank "$t" "${GEOM[@]}" \
    |& tee -a "$LOG" || fail=1

  echo "==== tokens/rank=$t : training layer (no-grad fwd) ====" |& tee -a "$LOG"
  "$PYTHON" bench_training_forward.py --tokens-per-rank "$t" --no-autograd "${GEOM[@]}" \
    |& tee -a "$LOG" || fail=1

  for mb in $MEGA_LIST; do
    echo "==== tokens/rank=$t : flashinfer $mb ====" |& tee -a "$LOG"
    (cd "$BENCHMARK_DIR" && "$PYTHON" bench_moe_ep_mega.py \
        --mega-backend "$mb" --tokens-per-rank "$t" "${GEOM[@]}") \
      |& tee -a "$LOG" || fail=1
  done
done

echo
echo "results: $CSV"
"$PYTHON" summarize.py "$CSV" |& tee -a "$LOG"
exit "$fail"
