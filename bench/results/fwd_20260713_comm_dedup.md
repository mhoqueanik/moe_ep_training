# Comm-volume optimizations for the MXFP8 mega kernel — 2026-07-13

Branch: `cutedsl_megamoe` @ `dedup-dispatch` (main untouched; all knobs default-off).
Geometry: 4×GB200 (1 node), 256 experts, top-8, H=7168, I=2048, group_hint=160,
`standalone_warps` token-back, bf16 combine. p50 µs over 50 iters, 20 warmup.
CSVs: `fwd_20260713_dedup_ab.csv` (v1), `fwd_20260713_dedup_ab_v2.csv`,
`fwd_20260713_dedup_xover.csv`, `fwd_20260713_combine_ab.csv`.

## Opt 1 — rank-dedup dispatch (`dedup_dispatch`)

A token routed to k>1 experts on one rank crosses NVLink once; the receiving
warp fans the row out to duplicate pool rows locally (flat `dup_link` lists,
min-expert primary so fan-out respects the walk's fc1-readiness order,
batched drains, K-wide weight prefetch).

| config            | base | dedup v2 | Δ      |
|-------------------|------|----------|--------|
| T=512  balanced   |  831 |  853     | +2.6%  |
| T=512  power-law  |  877 |  909     | +3.6%  |
| T=2048 balanced   | 1186 | 1216     | +2.6%  |
| T=2048 power-law  | 1362 | 1386     | +1.8%  |
| T=2048 I=256      |  760 |  830     | +9.2%  |
| T=2048 I=512      |  752 |  803     | +6.8%  |

**Negative result, root cause understood.** Dispatch pulls ~121 MB/rank in a
~1.19 ms kernel ≈ 100 GB/s average — an order of magnitude under NVLink; the
pull is per-warp latency/issue-bound and fully overlapped with FC1/FC2. Byte
reduction can't help (the crossover rows prove it: even with GEMMs stripped
to I=256 dedup loses), while the primary warp's fan-out adds serial work.
Keep default-off; the idea pays only where the wire itself binds
(multi-node RDMA / push-style dispatch à la DeepEP).

## Opt 2a — in-flight combine reduce (`combine_in_flight_reduce`)

Token-back REDG-adds each row straight into the source rank's zeroed (T,H)
output: no (T,K,H) staging plane, no separate TopkReduce kernel. (Wires up
the kernel's dormant `token_back_reduce_topk` path; bf16-add numerics equal
to the existing Form B in-kernel-reduce mode.)

| config            | base | ifr  | Δ      |
|-------------------|------|------|--------|
| T=512  balanced   |  817 |  800 | −2.1%  |
| T=512  power-law  |  833 |  842 | +1.1%  |
| T=2048 balanced   | 1182 | 1126 | −4.7%  |
| T=2048 power-law  | 1292 | 1266 | −2.0%  |

**Consistent win at production token counts** (−2.0…−4.7% e2e, ~55 µs at
T=2048 balanced); noise-level at T=512. The saving is the removed TopkReduce
launch + its 235 MB HBM re-read, plus one less staging write per row.

## Opt 2b — same-rank combine pre-reduce (`combine_pre_reduce`)

Anchor row (max expert of each dedup group) locally bulk-adds its partners'
fc2 outputs, then pushes one row per (token, source rank). Parity-correct
(after adding per-partner-expert fc2_done spins), but slower than ifr alone
everywhere (+4…+12.5% vs base; worst at power-law where hot ranks get long
groups): carries dedup_dispatch's overhead plus anchor serialization, and —
same as opt 1 — combine wire bytes aren't the constraint on one NVL domain.

## Bottom line

- Ship `combine_in_flight_reduce=True` (pure win at T≥2048, ~free).
- `dedup_dispatch` / `combine_pre_reduce` are correct and flag-gated but
  net-negative on single-node NVL72 — revisit for multi-node RDMA where the
  ~2.2× (dispatch) / ~2.2× (combine) wire reductions actually bind.
- Parity: `MEGA_DEDUP_DISPATCH` / `MEGA_COMBINE_IFR` / `MEGA_COMBINE_PRE`
  env-gated in `megamoe/tests/test_forward_parity.py`, all green (single-rank
  and 4-GPU).
