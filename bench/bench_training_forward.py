"""Forward-only benchmark for MoEEpTrainingLayer (multi-GPU EP).

Mirrors moe_ep_benchmark/bench_moe_ep_mega.py: same problem generation
(bench_common.make_problem, identical seeds), same launch scheme
(torch.multiprocessing spawn, one process per GPU), same timing protocol
(CUDA events, per-iter barrier+sync, median of ITERS), and the same CSV
schema — so rows are directly comparable with the FlashInfer mega rows.

    python bench_training_forward.py --world-size 4 --tokens-per-rank 8 \
        --num-experts 256 --top-k 8 --hidden 7168 --intermediate 2048

By default forward runs with autograd enabled (realistic training fprop,
graph construction included). --no-autograd times the same math under
torch.no_grad() for a pure-inference-style comparison.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import socket
import sys
import traceback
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

from pt import EpConfig, MoEEpTrainingLayer  # noqa: E402


@dataclasses.dataclass
class Cfg:
    world_size: int
    tokens_per_rank: int
    num_experts: int
    top_k: int
    hidden: int
    intermediate: int
    warmup: int
    iters: int
    autograd: bool
    out_csv: str | None = None


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _worker_entry(local_rank, world_size, init_method, cfg):
    os.environ["LOCAL_RANK"] = str(local_rank)
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        init_method=init_method,
        rank=local_rank,
        world_size=world_size,
        device_id=device,
    )
    dist.all_reduce(torch.tensor([local_rank], device=device))
    try:
        _worker(local_rank, world_size, device, cfg)
    except Exception as ex:
        print(f"[rank {local_rank}] {ex}")
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _worker(rank: int, world: int, device: torch.device, cfg: Cfg):
    assert cfg.num_experts % world == 0
    num_local = cfg.num_experts // world
    m = cfg.tokens_per_rank

    problem = make_problem(
        rank,
        num_tokens=m,
        num_local_experts=num_local,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        hidden=cfg.hidden,
        intermediate=cfg.intermediate,
        device=device,
    )

    ep_cfg = EpConfig(
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        hidden_size=cfg.hidden,
        intermediate_size=cfg.intermediate,
        ep_size=world,
        ep_rank=rank,
    )
    layer = MoEEpTrainingLayer(ep_cfg, problem.w13_bf16, problem.w2_bf16)

    x = problem.hidden_states
    topk_ids = problem.topk_ids
    topk_w = problem.topk_weights

    def run():
        if cfg.autograd:
            return layer(x, topk_ids, topk_w)
        with torch.no_grad():
            return layer(x, topk_ids, topk_w)

    for _ in range(cfg.warmup):
        run()
    torch.cuda.synchronize()
    dist.barrier()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(cfg.iters):
        dist.barrier()
        torch.cuda.synchronize()
        ev0.record()
        run()
        ev1.record()
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1) * 1e3)  # ms -> us

    us = median(samples)
    us_min, us_max = min(samples), max(samples)
    dist.barrier()

    if rank == 0:
        tokens_total = m * world
        tok_s = tokens_total / (us * 1e-6) if us > 0 else float("nan")
        compute_kernel = (
            "torch_bf16_autograd" if cfg.autograd else "torch_bf16_nograd"
        )
        header = (
            "path,algo,comm_backend,compute_kernel,quant_timed,weight_dtype,"
            "input_dtype,act_compute_dtype,tokens_per_rank,gpus,num_experts,"
            "top_k,hidden,inter,e2e_us_p50,e2e_us_min,e2e_us_max,tok_s"
        )
        row = (
            f"training,split,torch_dist_a2a,{compute_kernel},no,"
            f"bfloat16,bfloat16,bfloat16,"
            f"{cfg.tokens_per_rank},{world},{cfg.num_experts},{cfg.top_k},"
            f"{cfg.hidden},{cfg.intermediate},"
            f"{us:.1f},{us_min:.1f},{us_max:.1f},{tok_s:.1f}"
        )
        print(
            "\n=== MoEEpTrainingLayer forward result ===\n"
            f"  impl             : {compute_kernel} (routing+dispatch+FFN+combine timed)\n"
            f"  geometry         : {world} GPUs (DP={world}, EP={world}, TP=1), "
            f"{cfg.num_experts} experts, top-{cfg.top_k}, hidden={cfg.hidden}, "
            f"inter={cfg.intermediate}, {cfg.tokens_per_rank} tokens/rank\n"
            f"  E2E latency (us) : p50={us:.1f}  min={us_min:.1f}  max={us_max:.1f}  "
            f"({cfg.iters} iters, {cfg.warmup} warmup, CUDA-event timed)\n"
            f"  throughput       : {tok_s:.1f} tok/s\n"
            f"BENCH_CSV,{row}",
            flush=True,
        )
        if cfg.out_csv:
            write_header = (
                not os.path.exists(cfg.out_csv) or os.path.getsize(cfg.out_csv) == 0
            )
            with open(cfg.out_csv, "a") as f:
                if write_header:
                    f.write(header + "\n")
                f.write(row + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--tokens-per-rank", type=int, default=8)
    p.add_argument("--num-experts", type=int, default=256)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--autograd", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-csv", default=None)
    a = p.parse_args()
    cfg = Cfg(
        world_size=a.world_size,
        tokens_per_rank=a.tokens_per_rank,
        num_experts=a.num_experts,
        top_k=a.top_k,
        hidden=a.hidden,
        intermediate=a.intermediate,
        warmup=a.warmup,
        iters=a.iters,
        autograd=a.autograd,
        out_csv=a.out_csv,
    )

    from torch.multiprocessing import spawn

    init_method = f"tcp://{os.getenv('LOCALHOST', 'localhost')}:{_get_open_port()}"
    spawn(
        _worker_entry,
        args=(cfg.world_size, init_method, cfg),
        nprocs=cfg.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
