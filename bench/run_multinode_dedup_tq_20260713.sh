#!/usr/bin/env bash
# Multi-node forward sweep: TQ + comm-dedup opts across EP=4,8,16,32
# (N=1,2,4,8 nodes × 4 GB200 GPUs/node) via InfiniBand.
#
# Hypothesis: dedup_dispatch / combine_pre_reduce are wire-bound wins only when
# the interconnect is the bottleneck.  At single-node NVLink (~900 GB/s) they
# lose; at multi-node IB (~25 GB/s HDR per port) the ~2x byte reductions and
# TurboQuant's 2x dispatch savings should flip sign.  combine_in_flight_reduce
# (already a win on NVLink) should widen further.
#
# Usage (from a login node, against an active allocation with >=8 nodes):
#   bash bench/run_multinode_dedup_tq_20260713.sh <JID> <N0> <N1> ... <N7>
#
# Args:
#   JID     SLURM job id of the running allocation (needs >= max(NODE_COUNTS) nodes)
#   N0..    node hostnames in allocation order; at least 8 for the 8-node run
#
# Key env overrides:
#   MEGA_SQSH                sqsh container image (default: see IMG below)
#   MEGA_NIC                 NIC for NCCL/GLOO (autodetected if unset)
#   MEGA_PORT                torchrun rendezvous port (default 29780)
#   NVSHMEM_REMOTE_TRANSPORT set to ibgda or ibrc for multi-node IB RDMA;
#                            leave unset to let NVSHMEM autodetect
#   NODE_COUNTS              space-sep node counts to sweep (default "1 2 4 8")
#   TOKEN_COUNTS             space-sep tokens/rank (default "512 2048")
#   ROUTING_LIST             space-sep routing modes (default "balanced power_law")
#   WARMUP / ITERS           timing iters (default 20 / 50)
#
# Output: bench/results/fwd_20260713_multinode_<stamp>.{csv,log,md}

set -uo pipefail

JID="${1:?Usage: $0 <JID> <N0> [<N1> ...]}"
shift
NODES=("$@")

ROOT="/lustre/fsw/coreai_libraries_cudnn/mhoqueanik"
WORKDIR="$ROOT/moe_ep_training"
IMG="${MEGA_SQSH:-$ROOT/flashinfer-ep-pt2605-mega_moe_ep-20260712.sqsh}"
PORT="${MEGA_PORT:-29780}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-50}"
NODE_COUNTS="${NODE_COUNTS:-1 2 4 8}"
TOKEN_COUNTS="${TOKEN_COUNTS:-512 2048}"
ROUTING_LIST="${ROUTING_LIST:-balanced power_law}"

MOUNTS="${ROOT}:${ROOT}"
SLURM_MOUNTS="$("${ROOT}/slurm_bind_mounts.sh" 2>/dev/null || true)"
[[ -n "$SLURM_MOUNTS" ]] && MOUNTS="${MOUNTS},${SLURM_MOUNTS}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RESULTS="$WORKDIR/bench/results"
mkdir -p "$RESULTS"
CSV="$RESULTS/fwd_20260713_multinode_${STAMP}.csv"
LOG="$RESULTS/fwd_20260713_multinode_${STAMP}.log"
rm -f "$CSV"

# ---- NIC autodetect (same heuristic as cutedsl_megamoe/scripts/_mega_cell.sh) ----
NIC="${MEGA_NIC:-}"
if [[ -z "$NIC" ]] && command -v ip >/dev/null 2>&1; then
  NIC=$(ip -o -4 addr show \
    | awk '$2!~/^(lo|docker|br-|virbr|veth|cni|flannel)/{
             split($4,a,"/"); ip=a[1];
             if (ip !~ /^(127\.|169\.254\.|192\.168\.)/) { print $2; exit }
           }')
fi
[[ -z "$NIC" ]] && NIC=bond0

log() { echo "$*" | tee -a "$LOG"; }

log "=== Multi-node comm-dedup+TQ sweep  JID=$JID  stamp=$STAMP ==="
log "  nodes available : ${NODES[*]}"
log "  node counts     : $NODE_COUNTS"
log "  token counts    : $TOKEN_COUNTS"
log "  routing         : $ROUTING_LIST"
log "  warmup/iters    : $WARMUP / $ITERS"
log "  image           : $IMG"
log "  csv             : $CSV"
log "  NCCL/GLOO NIC  : $NIC"
log ""

# Variants: (tag, extra bench flags)
# base          — no comm opts (reference)
# ifr           — combine_in_flight_reduce (NVLink win; expect wider win on IB)
# dedup         — dedup_dispatch only       (NVLink loss; hypothesis: IB win)
# pre           — combine_pre_reduce        (implies dedup; NVLink loss)
# tq            — TurboQuant only (~4% overhead but halves dispatch bytes for nvfp4;
#                  here tests pure rotation cost vs potential IB savings on mxfp8 wire)
# tq-ifr        — TurboQuant + in-flight reduce (best-case combo for mxfp8)
VTAGS=(base ifr dedup pre tq tq-ifr)
declare -A VFLAGS=(
  [base]=""
  [ifr]="--combine-in-flight-reduce"
  [dedup]="--dedup-dispatch"
  [pre]="--combine-pre-reduce"
  [tq]="--turboquant"
  [tq-ifr]="--turboquant --combine-in-flight-reduce"
)

# ---- in-container per-run launcher ----
# run_cell <nn> <master> <comma-nodelist> <bench-arg-string>
# bench-arg-string must be a single quoted word (no spaces in individual flags)
run_cell() {
  local nn="$1" master="$2" nodelist="$3" bench_args="$4"

  # Build env prefix (passed via bash -c "export ...; cmd")
  local env_str="NCCL_SOCKET_IFNAME=${NIC} GLOO_SOCKET_IFNAME=${NIC}"
  if [[ -n "${NVSHMEM_REMOTE_TRANSPORT:-}" ]]; then
    env_str="${env_str} NVSHMEM_REMOTE_TRANSPORT=${NVSHMEM_REMOTE_TRANSPORT}"
  fi

  # torchrun command differs for 1-node vs multi-node
  local tr_pfx
  if (( nn == 1 )); then
    tr_pfx="torchrun --standalone --nproc_per_node=4"
  else
    # Each srun task (1 per node) runs torchrun; SLURM_NODEID gives node_rank.
    tr_pfx="torchrun --nnodes=${nn} --node_rank=\${SLURM_NODEID} --nproc_per_node=4 --master_addr=${master} --master_port=${PORT}"
  fi

  local cell_cmd="export ${env_str}; cd ${WORKDIR}; ${tr_pfx} bench/bench_megamoe_forward.py ${bench_args}"

  if (( nn == 1 )); then
    srun --jobid="$JID" --overlap \
      -N1 --ntasks=1 -w "$master" \
      --container-image="$IMG" \
      --container-mounts="$MOUNTS" \
      --container-workdir="$WORKDIR" \
      bash -c "$cell_cmd"
  else
    # ntasks-per-node=1: one srun task per node, each spawns 4 torchrun workers
    srun --jobid="$JID" --overlap \
      -N"$nn" --ntasks="$nn" --ntasks-per-node=1 -w "$nodelist" \
      --container-image="$IMG" \
      --container-mounts="$MOUNTS" \
      --container-workdir="$WORKDIR" \
      bash -c "$cell_cmd"
  fi
}

fail=0
for nn in $NODE_COUNTS; do
  if (( nn > ${#NODES[@]} )); then
    log "[skip] N=$nn requested but only ${#NODES[@]} nodes available in allocation"
    continue
  fi

  master="${NODES[0]}"
  # Build comma-separated nodelist for srun -w
  nodelist=""
  for (( i=0; i<nn; i++ )); do
    nodelist="${nodelist:+${nodelist},}${NODES[$i]}"
  done
  ep=$(( nn * 4 ))

  for t in $TOKEN_COUNTS; do
    for routing in $ROUTING_LIST; do

      log ""
      log "=== N=${nn} nodes (EP=${ep})  T=${t}/rank  routing=${routing} ==="

      for vtag in "${VTAGS[@]}"; do
        vflags="${VFLAGS[$vtag]}"
        tag="n${nn}-${vtag}-${routing}"

        # Assemble bench flags as a single string (no per-flag spaces issues)
        bench_args="--tokens-per-rank ${t} --routing ${routing} --group-hint 160 --warmup ${WARMUP} --iters ${ITERS} --tag ${tag} --out-csv ${CSV}"
        [[ -n "$vflags" ]] && bench_args="${bench_args} ${vflags}"

        log "  -- ${vtag} [${vflags:-<no flags>}] --"
        run_cell "$nn" "$master" "$nodelist" "$bench_args" 2>&1 | tee -a "$LOG" \
          || { log "  FAILED: N=${nn} vtag=${vtag} T=${t} routing=${routing}"; fail=1; }
      done

    done
  done
done

log ""
log "=== all runs done  csv=${CSV} ==="

# ---- inline summary (only if python3 is available on the login node) ----
command -v python3 >/dev/null 2>&1 && [[ -f "$CSV" ]] && python3 - <<PYEOF 2>&1 | tee -a "$LOG"
import sys, csv, re

csvfile = "${CSV}"
node_counts = [int(x) for x in "${NODE_COUNTS}".split()]
tok_counts  = [int(x) for x in "${TOKEN_COUNTS}".split()]
routing_list = "${ROUTING_LIST}".split()
vtags = ["base","ifr","dedup","pre","tq","tq-ifr"]

rows = []
with open(csvfile) as f:
    rows = list(csv.DictReader(f))

def lookup(rows, n, vtag, routing, t):
    tag = f"n{n}-{vtag}-{routing}"
    matches = [r for r in rows
               if r["compute_kernel"].endswith(f"@{tag}")
               and int(r["tokens_per_rank"]) == t]
    return float(matches[0]["e2e_us_p50"]) if matches else None

print()
print("=" * 72)
print(f"Multi-node comm-dedup+TQ sweep — p50 µs  (group_hint=160, 256E top8 H7168 I2048)")
print("=" * 72)

for routing in routing_list:
    for t in tok_counts:
        hdr = f"T={t}/rank  {routing}"
        cols = [f"N={n}(EP={n*4})" for n in node_counts]
        print(f"\n{hdr}")
        print(f"  {'variant':<12} " + "  ".join(f"{c:>12}" for c in cols))
        for vtag in vtags:
            vals = [lookup(rows, n, vtag, routing, t) for n in node_counts]
            line = f"  {vtag:<12} " + "  ".join(
                f"{v:>12.0f}" if v is not None else f"{'—':>12}" for v in vals)
            print(line)
        # delta vs base
        base_vals = [lookup(rows, n, "base", routing, t) for n in node_counts]
        print(f"  --- Δ vs base ---")
        for vtag in vtags[1:]:
            vals = [lookup(rows, n, vtag, routing, t) for n in node_counts]
            line = f"  {vtag:<12} " + "  ".join(
                f"{100*(v-b)/b:>+11.1f}%" if (v is not None and b is not None) else f"{'—':>12}"
                for v, b in zip(vals, base_vals))
            print(line)

PYEOF

# ---- write markdown report skeleton ----
MD="$RESULTS/fwd_20260713_multinode_${STAMP}.md"
cat > "$MD" <<MDEOF
# Multi-node comm-dedup + TurboQuant sweep — $(date +%Y-%m-%d)

Branch: \`cutedsl_megamoe @ dedup-dispatch\`
Geometry: 256 experts, top-8, H=7168, I=2048, group_hint=160
Nodes: $NODE_COUNTS (EP=4..32, 4× GB200/node)
Token counts: $TOKEN_COUNTS / rank
Routing: $ROUTING_LIST
Warmup/iters: $WARMUP / $ITERS
CSV: \`$(basename "$CSV")\`

## Single-node baseline (cross-ref)

From \`fwd_20260713_comm_dedup.md\` (2026-07-13):
- IFR: −2.0…−4.7% e2e at T=2048 (consistent NVLink win)
- dedup_dispatch: +1.8…+9.2% (NVLink loss; wire not binding)
- combine_pre_reduce: +4…+12.5% (worst; anchor serialization + dedup overhead)
- TQ: +2–6% overhead (single-node); rotation GEMM ~10 µs at T=2048

## Hypothesis

On InfiniBand (~25 GB/s/port HDR vs NVLink ~900 GB/s/symm-buffer):
- Dispatch: ~91 MB/rank fp8+SF (256 experts, top-8, T=2048, H=7168).
  At 25 GB/s → ~3.6 ms; dedup can halve this → ~1.8 ms savings.
- Combine: ~176 MB/rank bf16 → ~7 ms at 25 GB/s; IFR removes TopkReduce HBM
  re-read (HBM savings are IB-independent) but doesn't change wire bytes.
  Pre-reduce cuts combine wire ~2× → ~3.5 ms savings.
- TQ (mxfp8 wire): no wire-byte reduction for mxfp8.
  TQ's real value is enabling nvfp4 dispatch (2× wire) — follow-up sweep.

## Results

(populated by the inline summary above; copy from ${STAMP}.log)

## Conclusions

(fill after results)
MDEOF

log "  md skeleton: $MD"
exit "$fail"
