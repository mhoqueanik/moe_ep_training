"""Forward-only benchmark for the hackable MegaMoE forward (megamoe/).

Same problem generation (bench_common.make_problem, identical seeds), timing
protocol (CUDA events, per-iter barrier+sync, median of ITERS), and CSV schema
as bench_training_forward.py / moe_ep_benchmark/bench_moe_ep_mega.py, so rows
are directly comparable.

Timed region = MegaMoeMxfp8Forward.forward(): staging copy-in + fused bf16 ->
mxfp8 activation quant (DataPreprocess) + ONE mega-kernel launch (dispatch +
grouped FC1 GLU + FC2 + combine).  Weight quantization (load_weights) is
one-time and excluded, like the flashinfer mega benches.

Launch under torchrun (NVSHMEM bootstrap needs the torchrun env):

    torchrun --nproc_per_node=4 --standalone bench/bench_megamoe_forward.py \
        --tokens-per-rank 128 --out-csv results/fwd_<stamp>.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from statistics import median

import torch
import torch.distributed as dist

BENCHMARK_DIR = os.environ.get(
    "BENCHMARK_DIR",
    "/lustre/fsw/coreai_libraries_cudnn/mhoqueanik/moe_ep_benchmark",
)
sys.path.insert(0, BENCHMARK_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bench_common import make_problem  # noqa: E402  (from BENCHMARK_DIR)

from megamoe import MegaMoeForwardConfig, MegaMoeMxfp8Forward  # noqa: E402
from megamoe.forward_nvfp4 import MegaMoeNvfp4Forward  # noqa: E402
from megamoe.turboquant import (  # noqa: E402
    MegaMoeTurboQuantForward,
    MegaMoeTurboQuantNvfp4Forward,
)
from src.bootstrap import init_dist_and_nvshmem, finalize_dist_and_nvshmem  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens-per-rank", type=int, default=8)
    p.add_argument("--num-experts", type=int, default=256)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--kind", default="mxfp8_e4m3")
    p.add_argument("--combine-format", default="bf16")
    p.add_argument("--routing", default="balanced", choices=["balanced", "power_law"],
                   help="power_law: Zipf expert popularity (same hot experts on "
                        "every rank -> real cross-rank skew)")
    p.add_argument("--power-law-exponent", type=float, default=1.0)
    p.add_argument("--turboquant", action="store_true",
                   help="randomized-Hadamard incoherence (rotation timed in fwd)")
    # kernel knob overrides (defaults = each format's validated geometry)
    p.add_argument("--mma-tiler", default=None, help="e.g. 256,256,256")
    p.add_argument("--cluster", default=None, help="e.g. 2,1,1")
    p.add_argument("--load-balance", default=None,
                   choices=[None, "static", "atomic_counter"])
    p.add_argument("--token-back", default=None,
                   choices=[None, "epi_warps", "standalone_warps",
                            "reuse_dispatch_warps"])
    p.add_argument("--in-kernel-reduce", action="store_true")
    p.add_argument("--dedup-dispatch", action="store_true",
                   help="rank-level dispatch dedup (one NVLink pull per "
                        "(token, dest rank); receiver fans out locally)")
    p.add_argument("--combine-in-flight-reduce", action="store_true",
                   help="token-back REDG-adds rows into the source 2D output "
                        "(no (T,K,H) staging, no TopkReduce launch)")
    p.add_argument("--combine-pre-reduce", action="store_true",
                   help="same-rank partial top-k sums fold into one anchor "
                        "row before the push (implies --dedup-dispatch and "
                        "--combine-in-flight-reduce)")
    p.add_argument("--epi-flag-batch", default=None, help="e.g. 2,4")
    p.add_argument("--group-hint", type=int, default=None)
    p.add_argument("--tag", default="", help="suffix for the csv kernel name")
    p.add_argument("--out-csv", default=None)
    a = p.parse_args()

    _, rank, world, _ = init_dist_and_nvshmem()
    device = torch.device("cuda", torch.cuda.current_device())
    num_local = a.num_experts // world
    m = a.tokens_per_rank

    problem = make_problem(
        rank,
        num_tokens=m,
        num_local_experts=num_local,
        num_experts=a.num_experts,
        top_k=a.top_k,
        hidden=a.hidden,
        intermediate=a.intermediate,
        device=device,
    )

    impl_overrides = {}
    if a.mma_tiler:
        tile = tuple(int(v) for v in a.mma_tiler.split(","))
        impl_overrides["mma_tiler_mnk"] = tile
        impl_overrides["use_2cta_instrs"] = tile[0] == 256
    if a.cluster:
        impl_overrides["cluster_shape_mnk"] = tuple(int(v) for v in a.cluster.split(","))
    if a.load_balance:
        impl_overrides["load_balance_mode"] = a.load_balance
    if a.token_back:
        impl_overrides["token_back_mode"] = a.token_back
    if a.in_kernel_reduce:
        impl_overrides["in_kernel_fc2_reduce"] = True
    if a.dedup_dispatch:
        impl_overrides["dedup_dispatch"] = True
    if a.combine_in_flight_reduce:
        impl_overrides["combine_in_flight_reduce"] = True
    if a.combine_pre_reduce:
        impl_overrides["dedup_dispatch"] = True
        impl_overrides["combine_in_flight_reduce"] = True
        impl_overrides["combine_pre_reduce"] = True
    if a.epi_flag_batch:
        impl_overrides["epi_flag_batch"] = tuple(int(v) for v in a.epi_flag_batch.split(","))
    if a.group_hint is not None:
        impl_overrides["group_hint"] = a.group_hint

    cfg_kwargs = dict(
        max_tokens_per_rank=m,
        hidden=a.hidden,
        intermediate=a.intermediate,
        num_total_experts=a.num_experts,
        num_topk=a.top_k,
        kind=a.kind,
        combine_format=a.combine_format,
    )
    if impl_overrides:
        if a.kind == "nvfp4":
            from moe_nvfp4_swapab.runner_fc12_common import ImplDesc
            cfg_kwargs["impl"] = ImplDesc(**impl_overrides)
        else:
            from moe_mxfp8_glu.runner_common import TrainingImplDesc
            base = dict(generate_c=False, token_back_mode="standalone_warps",
                        epi_flag_batch=(2, 4), flag_batch=1)
            base.update(impl_overrides)
            cfg_kwargs["impl"] = TrainingImplDesc(**base)
    cfg = MegaMoeForwardConfig(**cfg_kwargs)
    fwd_cls = {
        ("nvfp4", False): MegaMoeNvfp4Forward,
        ("nvfp4", True): MegaMoeTurboQuantNvfp4Forward,
    }.get(
        (a.kind, a.turboquant),
        MegaMoeTurboQuantForward if a.turboquant else MegaMoeMxfp8Forward,
    )
    fwd = fwd_cls(cfg, rank=rank, world_size=world)
    fwd.load_weights(problem.w13_bf16, problem.w2_bf16)  # one-time, untimed

    x = problem.hidden_states
    topk_ids = problem.topk_ids
    topk_w = problem.topk_weights

    if a.routing == "power_law":
        # Gumbel-top-k sampling without replacement, proportional to a Zipf
        # popularity over experts.  The popularity permutation is seeded
        # identically on every rank (same hot experts globally); the Gumbel
        # noise is per-rank/per-token.
        pop = (torch.arange(a.num_experts, device=device).float() + 1.0).pow(
            -a.power_law_exponent
        )
        perm = torch.randperm(
            a.num_experts, device=device,
            generator=torch.Generator(device=device).manual_seed(17),
        )
        g = torch.Generator(device=device).manual_seed(1000 + rank)
        u = torch.rand((m, a.num_experts), device=device, generator=g)
        gumbel = -torch.log(-torch.log(u.clamp_min(1e-20)))
        _, topk_ids = (torch.log(pop[perm])[None, :] + gumbel).topk(a.top_k, dim=-1)
        w = torch.rand((m, a.top_k), device=device, generator=g) + 0.1
        topk_w = (w / w.sum(-1, keepdim=True)).float()

    for _ in range(a.warmup):
        fwd(x, topk_ids, topk_w)
    torch.cuda.synchronize()
    dist.barrier()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(a.iters):
        dist.barrier()
        torch.cuda.synchronize()
        ev0.record()
        fwd(x, topk_ids, topk_w)
        ev1.record()
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1) * 1e3)  # ms -> us

    us = median(samples)
    us_min, us_max = min(samples), max(samples)
    dist.barrier()

    if rank == 0:
        tokens_total = m * world
        tok_s = tokens_total / (us * 1e-6) if us > 0 else float("nan")
        kernel = f"{a.kind}_megamoe_hackable"
        if a.turboquant:
            kernel += "_tq"
        if a.tag:
            kernel += f"@{a.tag}"
        blk = 16 if a.kind == "nvfp4" else 32
        header = (
            "path,algo,comm_backend,compute_kernel,quant_timed,weight_dtype,"
            "input_dtype,act_compute_dtype,tokens_per_rank,gpus,num_experts,"
            "top_k,hidden,inter,e2e_us_p50,e2e_us_min,e2e_us_max,tok_s"
        )
        row = (
            f"megamoe,mega,fused_symm_mega,{kernel},act,"
            f"{a.kind}_block{blk},bfloat16,{a.kind}_block{blk},"
            f"{m},{world},{a.num_experts},{a.top_k},"
            f"{a.hidden},{a.intermediate},"
            f"{us:.1f},{us_min:.1f},{us_max:.1f},{tok_s:.1f}"
        )
        print(
            "\n=== MegaMoeMxfp8Forward result ===\n"
            f"  impl             : {kernel} (copy-in + act quant + mega kernel timed; "
            f"weight quant excluded)\n"
            f"  geometry         : {world} GPUs, {a.num_experts} experts, "
            f"top-{a.top_k}, hidden={a.hidden}, inter={a.intermediate}, "
            f"{m} tokens/rank\n"
            f"  E2E latency (us) : p50={us:.1f}  min={us_min:.1f}  max={us_max:.1f}  "
            f"({a.iters} iters, {a.warmup} warmup, CUDA-event timed)\n"
            f"  throughput       : {tok_s:.1f} tok/s\n"
            f"BENCH_CSV,{row}",
            flush=True,
        )
        if a.out_csv:
            write_header = (
                not os.path.exists(a.out_csv) or os.path.getsize(a.out_csv) == 0
            )
            with open(a.out_csv, "a") as f:
                if write_header:
                    f.write(header + "\n")
                f.write(row + "\n")

    fwd.finalize()
    finalize_dist_and_nvshmem()
    return 0


if __name__ == "__main__":
    sys.exit(main())
