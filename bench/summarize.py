"""Print a per-tokens comparison table from a bench CSV (shared mega schema).

    python summarize.py results/fwd_<stamp>.csv
"""

import csv
import sys
from collections import defaultdict


def main(path: str):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print(f"no rows in {path}")
        return
    kernels = sorted({r["compute_kernel"] for r in rows})
    by_tokens: dict[int, dict[str, float]] = defaultdict(dict)
    for r in rows:
        by_tokens[int(r["tokens_per_rank"])][r["compute_kernel"]] = float(
            r["e2e_us_p50"]
        )

    g = rows[0]
    print(
        f"\nforward p50 latency (us) — {g['gpus']} GPUs, {g['num_experts']} experts, "
        f"top-{g['top_k']}, hidden={g['hidden']}, inter={g['inter']}\n"
    )
    width = max(len(k) for k in kernels) + 2
    print(f"{'tokens/rank':>12} | " + " | ".join(f"{k:>{width}}" for k in kernels))
    print("-" * (15 + (width + 3) * len(kernels)))
    for t in sorted(by_tokens):
        vals = by_tokens[t]
        cells = [
            f"{vals[k]:>{width}.1f}" if k in vals else " " * (width - 1) + "-"
            for k in kernels
        ]
        print(f"{t:>12} | " + " | ".join(cells))

    # slowdown of the training layer vs the fastest flashinfer backend
    fi = [k for k in kernels if not k.startswith("torch_")]
    tr = [k for k in kernels if k.startswith("torch_")]
    if fi and tr:
        print("\nslowdown vs fastest flashinfer backend:")
        for t in sorted(by_tokens):
            vals = by_tokens[t]
            fi_best = min((vals[k] for k in fi if k in vals), default=None)
            if fi_best is None:
                continue
            parts = [
                f"{k}: {vals[k] / fi_best:.1f}x" for k in tr if k in vals
            ]
            if parts:
                print(f"  {t:>6} tokens/rank: " + ", ".join(parts))
    print()


if __name__ == "__main__":
    main(sys.argv[1])
