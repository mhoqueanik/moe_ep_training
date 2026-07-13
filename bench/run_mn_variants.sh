#!/usr/bin/env bash
# Inner container payload: sweep all comm-dedup + TQ variants for one node count.
# Called via srun with --ntasks-per-node=1; SLURM env vars are live.
#
# Usage: bash bench/run_mn_variants.sh <nn> <csv_path>
#   nn        number of nodes (== SLURM_NNODES)
#   csv_path  absolute path to the output CSV (shared across all srun tasks)
#
# For N>1 all nodes run this script in lock-step; the torchrun rendezvous at
# the top of each variant call acts as a barrier across nodes.

set -uo pipefail

NN="${1:?arg1: num nodes}"
CSV="${2:?arg2: csv path}"
PORT="${MEGA_PORT:-29780}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-50}"

# NIC: only set socket interface if explicitly provided or reliably detected.
# Do NOT fall back to a hardcoded name (e.g. bond0) -- gloo aborts if the
# interface doesn't exist in the container.
NIC="${MEGA_NIC:-}"
if [[ -z "$NIC" ]] && command -v ip >/dev/null 2>&1; then
  NIC=$(ip -o -4 addr show \
    | awk '$2!~/^(lo|docker|br-|virbr|veth|cni|flannel)/{
             split($4,a,"/"); ip=a[1];
             if (ip !~ /^(127\.|169\.254\.|192\.168\.)/) { print $2; exit }
           }')
fi
if [[ -n "$NIC" ]]; then
  export NCCL_SOCKET_IFNAME="$NIC"
  export GLOO_SOCKET_IFNAME="$NIC"
fi

# NVSHMEM_MAX_TEAMS: default 128 exhausted at EP>=8 (8 GPUs / 2 nodes).
# Scale: EP*32 gives headroom for sub-teams; floor at 512.
EP_FOR_TEAMS=$(( NN * 4 ))
_mt=$(( EP_FOR_TEAMS * 32 ))
export NVSHMEM_MAX_TEAMS=$(( _mt < 512 ? 512 : _mt ))
unset EP_FOR_TEAMS _mt

# NVSHMEM transport: set NVSHMEM_REMOTE_TRANSPORT=ibgda (or ibrc) for
# multi-node IB before invoking this script if auto-detect doesn't pick it up.
# Single-node NVLink is handled automatically; no override needed.

# Rendezvous master: node 0 of the SLURM allocation.
# Parse SLURM_NODELIST in Python (no scontrol needed inside container).
# Handles both "nodeA" and "prefix[0001-0008,0010]" formats.
MASTER_ADDR=$(python3 - <<'PYEOF'
import os, re
nl = os.environ.get('SLURM_NODELIST', '')
m = re.match(r'^([^\[,]+)\[(\d+)', nl)
if m:
    print(m.group(1) + m.group(2))
else:
    print(nl.split(',')[0])
PYEOF
)
NODE_RANK="${SLURM_NODEID:-0}"

# Build the torchrun prefix
if (( NN == 1 )); then
  TR="torchrun --standalone --nproc_per_node=4"
else
  TR="torchrun --nnodes=${NN} --node_rank=${NODE_RANK} --nproc_per_node=4 --master_addr=${MASTER_ADDR} --master_port=${PORT}"
fi

EP=$(( NN * 4 ))
log() {
  # Only node 0 logs to avoid interleaved output on multi-node
  [[ "${NODE_RANK}" == "0" ]] && echo "[N=${NN}/EP=${EP} node0] $*"
}

log "NIC=${NIC}  master=${MASTER_ADDR}  node_rank=${NODE_RANK}"
log "csv=${CSV}"

run() {
  local tag="$1"; shift
  log "-- ${tag} --"
  $TR bench/bench_megamoe_forward.py \
    --group-hint 160 --warmup "${WARMUP}" --iters "${ITERS}" \
    --tag "${tag}" --out-csv "${CSV}" \
    "$@" \
    || { log "FAILED: ${tag}"; return 1; }
}

for T in 512 2048; do
  for ROUTING in balanced power_law; do
    COMMON=(--tokens-per-rank "$T" --routing "$ROUTING")

    log ""
    log "=== T=${T}/rank  routing=${ROUTING} ==="

    run "n${NN}-base-${ROUTING}"                 "${COMMON[@]}"
    run "n${NN}-ifr-${ROUTING}"                  "${COMMON[@]}" --combine-in-flight-reduce
    run "n${NN}-dedup-${ROUTING}"                "${COMMON[@]}" --dedup-dispatch
    run "n${NN}-pre-${ROUTING}"                  "${COMMON[@]}" --combine-pre-reduce
    run "n${NN}-tq-${ROUTING}"                   "${COMMON[@]}" --turboquant
    run "n${NN}-tq-ifr-${ROUTING}"               "${COMMON[@]}" --turboquant --combine-in-flight-reduce
  done
done

log "done"
