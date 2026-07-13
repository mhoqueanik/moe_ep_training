# Forward-only benchmark — hackable MegaMoE forward (megamoe/) vs prior baselines

- **Date:** 2026-07-12
- **Data:** `fwd_20260712_megamoe.csv` / `$ROOT/logs_fi/megamoe_bench_20260712.log`;
  baseline columns from `fwd_20260710_143515.csv` (same seeds, protocol, geometry)
- **Hardware:** 4× NVIDIA GB200 (single node, EP=4), image
  `flashinfer-ep-pt2605-mega_moe_ep-20260712.sqsh` + cutlass-dsl 4.5.2
- **Geometry:** 256 experts, top-8, hidden=7168, intermediate=2048
- **Timing:** CUDA events, per-iter barrier+sync, p50 of 50 iters (20 warmup)
- **Impl under test:** `megamoe.MegaMoeMxfp8Forward` — cutedsl_megamoe MXFP8 GLU
  mega kernel (main @ 1e942ed), default `TrainingImplDesc` knobs
  (mma 256×256×128, cluster (2,1,1), static sched, `standalone_warps`
  token-back, separate-kernel reduce, bf16 combine). Timed region includes the
  staging copy-in and the fused bf16→mxfp8 activation quant (`DataPreprocess`);
  weight quantization is one-time and excluded.

## Forward p50 latency (µs)

| tokens/rank | megamoe hackable (mxfp8) | fi mxfp8_cutedsl | fi nvfp4_cutedsl | fi deep_gemm_mega | training (no-grad) | training (autograd) |
|---:|---:|---:|---:|---:|---:|---:|
| 8    |  645.7 |  806.1 |  772.6 | 241.6 | 4466.8 | 5250.0 |
| 64   |  845.6 |  963.9 |  836.1 | 316.1 | 5608.7 | 6707.2 |
| 512  |  891.6 | 1146.0 |  919.0 | 384.5 | 5821.3 | 6820.1 |
| 2048 | 1367.5 | 2187.9 | 1845.8 | 863.5 | 6787.8 | 7659.8 |

## Speedup of megamoe hackable vs …

| tokens/rank | vs fi mxfp8_cutedsl | vs training (autograd) | vs deep_gemm_mega (slowdown) |
|---:|---:|---:|---:|
| 8    | 1.25× | 8.1×  | 2.7× slower |
| 64   | 1.14× | 7.9×  | 2.7× slower |
| 512  | 1.29× | 7.6×  | 2.3× slower |
| 2048 | 1.60× | 5.6×  | 1.6× slower |

## Observations

- The hackable wrapper is **faster than flashinfer's own mxfp8_cutedsl path at
  every point (1.14–1.60×)**, despite additionally timing the activation
  quant. Two likely contributors: (a) the flashinfer bench goes through the
  moe_ep layer's per-call staging/adapter overhead while this wrapper
  pre-bakes all cute tensors and launches the compiled kernel directly, and
  (b) this run uses the July-10 main kernel (`ag_dev/fi_input_quant` +
  swap-AB quant reciprocal reuse) with cutlass-dsl 4.5.2, newer than the
  flashinfer-vendored kernel snapshot.
- At 2048 tokens/rank the gap to the mxfp8 kernel widens (1.60×) — the fused
  device-side `DataPreprocess` quant scales better than the flashinfer bench's
  quant path, and per-call Python overhead stays constant.
- **5.6–8.1× faster than the pt/ training baseline** (autograd bf16 + NCCL
  a2a); this is the headroom a quantized fused forward buys for training
  fprop.
- deep_gemm_mega (fp4 weights) remains 1.6–2.7× ahead — expected: half the
  weight bytes and a heavily tuned pipeline. The mxfp8 kernel is the one with
  the training story (bf16-gradeable, `generate_c` pre-SwiGLU stash for bwd).
- Latency is still overhead-dominated at small batch (646 µs at 8 tokens vs
  1368 µs at 2048 = 256× the tokens for 2.1× the time); per-launch fixed cost
  (NVLink barriers + 152-SM launch) dominates below ~512 tokens/rank.
- Baseline rows were measured 2026-07-10 on the same cluster/partition and
  protocol but a different node allocation; cross-run noise on GB200 for
  these kernels has been ≲5% historically.

## Caveats

- megamoe times bf16→mxfp8 activation quant in-region (`quant_timed=act`);
  the fi mega rows exclude input staging (`quant_timed=no`) — the megamoe
  advantage over fi mxfp8_cutedsl is understated, not overstated.
- The training-layer comparison is still training-baseline vs
  inference-style kernel: no autograd/backward through the mega kernel yet
  (that's the `generate_c` + bprop-megakernel roadmap).
- Default kernel knobs; no per-shape tuning yet (`MegaMoeForwardConfig.impl`).

## Follow-up experiments (same day)

### Quantized combine (`combine_format=32e4m3xe8m0`)

`fwd_20260712_megamoe_qcombine.csv`: p50 613 / 901 / 982 / **1345** µs at
8 / 64 / 512 / 2048 tokens/rank — ~2 % faster at 2048, slightly worse (and
noisier) at 64–512. Combine traffic is not the bottleneck at this geometry;
bf16 combine stays the default.

### TurboQuant incoherence processing (`megamoe/turboquant.py`)

Randomized block-Hadamard (b=128) on the hidden dim: activations rotated in
the timed forward, counter-rotation folded into the fc1 weights offline
(exact math; fold check 3.3e-3 in bf16). Validated by
`megamoe/tests/test_turboquant_numerics.py` (1 and 4 ranks) on activations
with 1 % hot channels at 30x, against an exact fp32 MoE oracle
(`logs_fi/megamoe_tq_full_20260712.log`):

| rank | mxfp8 floor (no outliers) | plain (outliers) | turboquant (outliers) | excess error recovered |
|---:|---:|---:|---:|---:|
| 0 | 6.49e-2 | 6.76e-2 | 6.49e-2 | 99 % |
| 1 | 6.50e-2 | 6.81e-2 | 6.61e-2 | 64 % |
| 2 | 6.53e-2 | 7.04e-2 | 6.55e-2 | 95 % |
| 3 | 6.49e-2 | 6.88e-2 | 6.54e-2 | 88 % |

Speed (`fwd_20260712_megamoe_tq.csv`): p50 658 / 862 / 964 / 1424 µs —
**+2–8 % overhead** vs the plain forward (the bf16 block-Hadamard bmm).

Reading: the rotation recovers **64–99 % of the outlier-induced quant
error**, essentially returning to the no-outlier floor. But at 8-bit the
per-32 E8M0 block scales already contain outliers well (excess is only
~4–8 % of total error), so the end-to-end accuracy win is small. The floor
itself (~6.5e-2) is the in-kernel fc1-out requant + weight-quant chain,
which activation-side rotation cannot touch. Conclusion: turboquant's real
leverage is **enabling the 4-bit (nvfp4) dispatch path** — where outlier
damage without incoherence is catastrophic — trading a ~4 % rotation
overhead for 2x less dispatch wire traffic. That is the next experiment.

### NVFP4 (4-bit dispatch) forward — `megamoe/forward_nvfp4.py`

Same-wrapper comparison on the latest kernels (`fwd_20260712_megamoe_nvfp4.csv`,
`logs_fi/megamoe_nvfp4_20260712_run4.log`). NVFP4 halves the dispatch wire
bytes (~0.55x incl. denser per-16 SFs). EP-correctness detail discovered en
route: the kernel holds ONE `fc1_alpha` per local expert while its tokens
arrive from every rank, so the per-tensor activation `norm_const` must be
globally consistent — the forward splits the fused preprocess at the
amax/quant boundary and inserts a 4-byte NCCL MIN-reduce of the online norm
(on-stream, no host sync). Without it, cross-rank tokens are mis-scaled by
the sender/receiver norm ratio (observed: floor 0.23 -> 0.27–0.69 with wild
rank variance).

Accuracy (rel err vs exact fp32 oracle, 1 % hot channels at 30x):

| | floor (no outliers) | plain (outliers) | turboquant (outliers) |
|---|---:|---:|---:|
| mxfp8 | 6.49e-2 | 6.76e-2 | 6.49e-2 (**99 % recovered**) |
| nvfp4 | 2.30e-1 | 2.22e-1 | 2.43e-1 (**negative**) |

Speed p50 (µs; nvfp4 rows include the per-forward NCCL norm-reduce):

| tokens/rank | nvfp4 | nvfp4+tq | mxfp8 | mxfp8+tq |
|---:|---:|---:|---:|---:|
| 8    |  564 |  602 |  646 |  658 |
| 64   |  770 |  784 |  846 |  862 |
| 512  |  713 |  866 |  892 |  964 |
| 2048 | 1505 | 1476 | 1368 | 1424 |

Findings:

- **Rotation (turboquant) is format-dependent**: decisive for coarse/per-tensor
  scaling, marginal at mxfp8 (block scales absorb outliers; 99 % of a small
  excess), and mildly NEGATIVE at nvfp4 — concentrated outlier energy is
  well-represented by an adaptive per-16 block scale, while rotation spreads
  it into e2m1's ~9 %/element rounding everywhere.
- **4-bit dispatch is a small-batch win, not a large-batch one** (defaults):
  ~13–20 % faster at 8–512 tokens/rank, but SLOWER than mxfp8 at 2048
  (1505 vs 1368) — the nvfp4 kernel runs its default 128x128x256 single-CTA
  tile vs mxfp8's 256x256 2-CTA; at large M the forward is GEMM/tile-bound,
  not wire-bound. A tile sweep (tester `--use_knob mma_tiler_mnk=...`) is the
  obvious next step before drawing bandwidth conclusions.
- nvfp4's ~0.23 rel-err floor (theory-consistent for double-GEMM e2m1) is
  likely too lossy for training fprop; mxfp8 stays the training format.
  A decode-on-pull "wire-only" TurboQuant (4-bit Lloyd-Max on the wire,
  fp8 GEMM after decode) would decouple the two — kernel surgery, only worth
  it if a profile shows dispatch dominating at the target geometry.

### Knob sweep + fused rotation (same day, same node; `fwd_20260712_knob_sweep.csv`, `fwd_20260712_gh_refine.csv`)

At 2048 tokens/rank (same-node mxfp8 baseline 1362 µs):

| config | p50 (µs) | vs base |
|---|---:|---:|
| **mxfp8 `group_hint=160`** | **1143** | **−16 %** |
| mxfp8 `group_hint=128/192/256` | 1151–1166 | −14…−15 % (plateau ≥128) |
| mxfp8 `group_hint=96` | 1315 | −3 % |
| mxfp8 + fused rotation (`group_hint=128`) | 1241 | tq cost ~+6 % |
| mxfp8 `epi_flag 4,8` / `reuse_dispatch_warps` | ~1357 | neutral |
| mxfp8 `atomic_counter` / `epi_warps` | 1436 / 1848 | worse |
| nvfp4 any tile/cluster (best: 256-tile) | 1423+ | can't catch mxfp8 |

`group_hint=128` checked at other sizes: T=512 875 µs (neutral vs 872), T=8
563 µs (no regression). The default `group_hint = max_active_clusters` (~74
at cluster 2) under-packs expert groups at large token counts;
**recommendation: `impl.group_hint=160` for 2048-class batches** (leave
default for small).

Rotation fusion (`TurboQuantMixin._stage_input`): the block-Hadamard now
runs as one `(T*H/128,128)x(128,128)` bf16 GEMM with `out=` straight into
the staging buffer (no separate pass + copy). Overhead halved: +1.9 % at
2048 / +3.3 % at 512 (was +4.1 % / +8.0 %). Numerics unchanged (sanity
rerun passes).

Mixed fp4-weight x fp8-act on the CuTeDSL mega kernel: NOT currently
possible at the wrapper level — the underlying blockscaled GEMM validates
mixed a/b dtypes, but the mega kernel exposes a single `ab_dtype` that also
fixes the dispatch wire + l1 + SF plumbing. The tester's `mxfp4_mxfp8` mode
is DeepGEMM's prebuilt kernel (`deep_gemm.fp8_fp4_mega_moe`) — which is why
`deep_gemm_mega` leads all benches. Plumbing separate act/weight dtypes
through the CuTeDSL mega kernel is the concrete kernel-team ask if
fp4-weight speed with fp8-wire accuracy is wanted on this codebase.

### Per-token-bucket + skewed-routing sweep (`fwd_20260712_bucket_sweep.csv`)

Completes the "knob sweep per token bucket" candidate. p50 µs:

| config | T=8 | T=64 | T=512 | T=2048 |
|---|---:|---:|---:|---:|
| base (balanced) | 623 | 790 | 908 | 1362 |
| **group_hint=160 (balanced)** | **575** | **715** | **827** | **1143** |
| atomic_counter (balanced) | 702 | 939 | 1046 | 1436 |
| in_kernel_reduce + epi_warps | 619 | 757 | 944 | 2138 |
| power-law base (static) | — | — | 953 | 1485 |
| **power-law group_hint=160** | — | — | **864** | **1292** |
| power-law atomic_counter | — | — | 1047 | 1590 |
| power-law gh160 + atomic_counter | — | — | 859 | 1366 |

- **`group_hint=160` wins at EVERY bucket and BOTH routings** (−8…−16 %);
  now the package default (`MegaMoeForwardConfig.impl`).
- **`atomic_counter` loses everywhere — including power-law skew, its
  design case** (only ties static at 512 when combined with gh160). Static
  scheduling + better group packing beats dynamic balancing on this kernel.
- `in_kernel_fc2_reduce` (requires `token_back=epi_warps`): ~neutral at
  8–64 tokens, clearly worse at ≥512 (2138 µs at 2048 — the cross-rank
  bf16 REDG atomic path scales badly). Not recommended for training sizes.
- Skew cost itself: power-law adds ~+5 % (512) / +13 % (2048) over
  balanced at the same knobs — inherent imbalance, not a knob problem.

## Best known configuration (this hardware/geometry, 2026-07-12)

`MegaMoeMxfp8Forward` + `impl.group_hint=160`: **1143 µs** @ 2048 tokens/rank
— 1.9x faster than flashinfer's mxfp8_cutedsl row, 6.7x faster than the pt
bf16 baseline; add `TurboQuantMixin` (+~2–6 %) when activations are
outlier-prone.

### nsys breakdown (T=2048, 20 timed iters; `bench/results/nsys/*.nsys-rep`)

Kernel Gantt (median iteration, rank 0): `nsys/kernel_gantt_20260712.png`
(regenerate with `nsys/plot_gantt.py`).

Steady-state per-forward per-rank kernel medians:

| stage | plain gh160 | tq gh128 |
|---|---:|---:|
| mega fused kernel (dispatch+fc12+combine) | 985 µs | 1043 µs |
| topk-reduce tail | 40 µs | 40 µs |
| rotation GEMM (nvjet, tq only) | — | 10.4 µs |
| DataPreprocess activation quant | 7 µs | 7 µs |
| staging copies (topk idx/w, padding) | ~38 µs | ~38 µs |
| output zero | 9 µs | 9 µs |
| (launch gaps to e2e p50) | ~65 µs | ~95 µs |
| **e2e p50** | **1143 µs** | **1241 µs** |

- **The fused mega kernel is ~86 % of the forward.** Everything the wrapper
  controls (staging + quant + reduce) is ~8 %.
- **TQ's true kernel cost is ~10 µs (~1 %)** — the rotation GEMM. The larger
  p50 delta between the two runs is the gh128-vs-gh160 difference (~23 µs per
  the refine sweep) plus mega-kernel run variance, not rotation cost.
- Inside the fused kernel (not splittable by nsys): analytical NVLink floor
  ~300 µs (dispatch 91 MB fp8+SF, combine 176 MB bf16, ~900 GB/s), GEMM
  ~640 µs at fp8 peak (1.44 TFLOP), weight-HBM ~350 µs. Measured 985 µs ⇒
  GEMM-bound at ~65 % efficiency with comm mostly overlapped — consistent
  with fp4-weight kernels (deepgemm) winning and wire compression not paying
  at this size.
- Implication for the faster-PTX custom cutedsl build: a 10 % mega-kernel
  win ⇒ ~8.6 % end-to-end, and TQ's ~10 µs cost is flat, so TQ remains
  ~1–2 % overhead on top of any kernel-side speedup.

## Next optimization candidates

1. Knob sweep per token bucket (`mma_tiler_mnk`, `load_balance_mode=atomic_counter`
   for skewed routing, `token_back_mode`, `in_kernel_fc2_reduce`).
2. `combine_format="32e4m3xe8m0"` — halves combine NVLink bytes (biggest
   lever at 2048 tokens/rank where combine traffic dominates growth).
3. turboquant / network-specific quant in `DataPreprocess` / `weights.py`.
