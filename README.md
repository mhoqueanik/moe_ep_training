# moe_ep_training

Transparent, pure-PyTorch re-implementation of the `flashinfer.moe_ep`
expert-parallel MoE forward, extended with a working backward (autograd),
for training. This is the correctness oracle and design spec for a future
optimized bprop megakernel (CuTe DSL / CUTLASS / NVSHMEM).

Layout:

```
cutedsl_megamoe/        # clone of gitlab bangyus/cutedsl_megamoe (latest main; unmodified)
megamoe/                # hackable single-call CuTe DSL MXFP8 mega-kernel forward
                        # for the torch pipeline (see megamoe/README.md)
pt/                     # the pure-PyTorch package ("pt" = PyTorch transparent impl)
  config.py             # EpConfig — EP sizing + expert->rank sharding
  reference.py          # single-process full-expert MoE oracle (autograd-native)
  routing.py            # routing metadata: sort-by-expert, send/recv counts
  experts.py            # grouped SiLU-GLU expert FFN (shared by EP layer + reference)
  dispatch_combine.py   # dispatch()/combine() around a differentiable all-to-all
  layer.py              # MoEEpTrainingLayer: dispatch -> expert FFN -> combine
  comm/
    base.py             # TokenComm interface (pluggable comm backend)
    torch_dist.py       # c10d all_to_all_single backend (custom autograd.Function)
    # nvshmem backend lands here next (symmetric-heap puts; megakernel-friendly)
  tests/
    test_reference.py           # single-process: reference vs naive loop + fp64 gradcheck
    parity_ep_vs_reference.py   # torchrun N-GPU: EP fwd+bwd parity vs reference
    run_tests.sh
```

Conventions (mirroring `flashinfer/moe_ep`):

- `w13` `[num_local_experts, 2*intermediate, hidden]`: rows `[:intermediate]`
  are the linear/up projection, rows `[intermediate:]` the gate;
  activation is `silu(gate) * linear` (matches
  `flashinfer-moe_ep/tests/moe_ep/test_moe_ep_compute_correctness.py`).
- `w2` `[num_local_experts, hidden, intermediate]`.
- Contiguous expert->rank sharding: expert `e` lives on rank
  `e // num_local_experts`.
- Dropless, token-major dispatch (no capacity truncation) — for training we
  never silently drop tokens.
- Combine does the top-k weighted reduction in fp32, output cast back to the
  activation dtype.

Backward structure (the spec for the future megakernel bprop):

- The only custom `autograd.Function` is the all-to-all
  (`comm/torch_dist.py`): its backward is the adjoint all-to-all with input
  and output split sizes swapped.
- Everything else (top-k replication, permutations, grouped GEMMs, weighted
  combine) uses autograd-native ops, so dispatch's backward is a
  combine-shaped flow and combine's backward is a dispatch-shaped flow by
  construction.

Run tests (needs GPUs; not on a login node):

```bash
cd moe_ep_training/pt/tests
./run_tests.sh            # pytest reference tests + torchrun -n4 parity
NPROC=2 ./run_tests.sh    # smaller world
```
