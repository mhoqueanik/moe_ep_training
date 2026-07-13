# Forward-only benchmark: training layer vs FlashInfer moe_ep

Compares `MoEEpTrainingLayer.forward` (bf16, torch all-to-all, autograd)
against FlashInfer's fused mega MoE-EP kernels (fprop-only inference path).
Problem generation (seeds, scales) and the timing protocol are taken from
`moe_ep_benchmark` so rows are directly comparable with that repo's results.

```bash
./run.sh                                        # full sweep, all backends
TOKENS_LIST="8 512" ./run.sh                    # fewer sweep points
MEGA_LIST=deep_gemm_mega ./run.sh               # one flashinfer backend
GPUS=4 NUM_EXPERTS=256 TOPK=8 HIDDEN=7168 INTER=2048 WARMUP=20 ITERS=50 ./run.sh
```

- `bench_training_forward.py` — spawns one process per GPU, times forward
  (routing + dispatch + grouped FFN + combine). Runs twice per sweep point:
  autograd-enabled (real training fprop) and `--no-autograd`.
- FlashInfer rows are produced by `$BENCHMARK_DIR/bench_moe_ep_mega.py`
  (default `/lustre/fsw/coreai_libraries_cudnn/mhoqueanik/moe_ep_benchmark`);
  staging/quantization is excluded there — timed region is `compute()` only.
- Everything appends to `results/fwd_<stamp>.csv` (shared schema);
  `summarize.py <csv>` prints the p50 table + slowdown vs the fastest
  flashinfer backend.

Caveats when reading the numbers: the training layer runs unquantized bf16
GEMMs with a per-local-expert Python loop and NCCL all-to-alls, and its p50
includes routing-plan construction (host syncs); the mega kernels are fused
fp8/fp4 single-kernel dispatch+GEMM+combine over NVLINK symmetric memory
with routing metadata staged outside the timed region. This is a
training-baseline vs inference-kernel gap measurement, not a like-for-like
kernel comparison.
