#!/usr/bin/env bash
# Build the cutedsl_megamoe (+ optionally FlashInfer NCCL-EP) environment
# INSIDE the NVIDIA PyTorch base image (nvcr.io/nvidia/pytorch:26.05-py3),
# as a script so it can run under `srun --container-save=<out>.sqsh` on
# SLURM/pyxis — same pattern as flashinfer/docker/install/build_flashinfer_ep_pytorch.sh.
#
# Layers, in order:
#   1. (WITH_FI_EP=1, default) the full FlashInfer NCCL-EP build — keeps the
#      image a superset of flashinfer-ep-pt2605-mega_moe_ep.sqsh so the
#      moe_ep_training torch pipeline and the CuTe DSL kernels share one image.
#   2. cutedsl_megamoe deps: pip install -r ci/requirements.txt
#      (nvidia-cutlass-dsl[cu13]==4.5.2 — intentionally installed AFTER the
#      flashinfer build so the megamoe pin wins over flashinfer's 4.5.0).
#   3. Re-assert the wheel pins the requirements resolver may disturb
#      (nvidia-nccl, cuda-core/cuda-bindings), then smoke-import everything.
#
# Env:
#   MEGAMOE_SRC   cutedsl_megamoe checkout (default /host/moe_ep_training/cutedsl_megamoe)
#   WITH_FI_EP    1 (default) chains build_flashinfer_ep_pytorch.sh first; 0 skips
#   FI_BUILD      path to the flashinfer build script
#                 (default /host/flashinfer/docker/install/build_flashinfer_ep_pytorch.sh)
#   FI_EP_PREWARM forwarded to the flashinfer build (default 1 here: sqsh images
#                 are meant for torchrun jobs, where lazy JIT trips the NCCL watchdog)
#   CUDA_MAJOR / FI_NCCL_VERSION / ... forwarded to the flashinfer build.
set -euo pipefail

MEGAMOE_SRC="${MEGAMOE_SRC:-/host/moe_ep_training/cutedsl_megamoe}"
WITH_FI_EP="${WITH_FI_EP:-1}"
FI_BUILD="${FI_BUILD:-/host/flashinfer/docker/install/build_flashinfer_ep_pytorch.sh}"
export FI_EP_PREWARM="${FI_EP_PREWARM:-1}"

CUDA_MAJOR="${CUDA_MAJOR:-$(python -c 'import torch; v = torch.version.cuda or ""; print(v.split(".")[0])' 2>/dev/null || true)}"
: "${CUDA_MAJOR:?could not detect CUDA major from torch.version.cuda; set CUDA_MAJOR explicitly}"
CU="cu${CUDA_MAJOR}"
NCCL_VERSION="${FI_NCCL_VERSION:-2.30.7}"
CUDA_CORE_VERSION="${CUDA_CORE_VERSION:-1.0.1}"
CUDA_BINDINGS_VERSION="${CUDA_BINDINGS_VERSION:-13.2.0}"

echo "== base python / torch / cuda =="
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

if [ "${WITH_FI_EP}" = "1" ]; then
    echo "== layer 1: FlashInfer NCCL-EP build (${FI_BUILD}) =="
    bash "${FI_BUILD}"
else
    echo "== WITH_FI_EP=0: skipping FlashInfer build =="
fi

echo "== layer 2: cutedsl_megamoe requirements (${MEGAMOE_SRC}/ci/requirements.txt) =="
test -f "${MEGAMOE_SRC}/ci/requirements.txt" || {
    echo "ERROR: ${MEGAMOE_SRC}/ci/requirements.txt not found (set MEGAMOE_SRC)"; exit 1;
}
# PIP_CONSTRAINT= overrides the NVIDIA base image's constraint file so the
# requirements' own pins (cutlass-dsl 4.5.2, nvshmem4py, ...) resolve freely.
PIP_CONSTRAINT="" pip install --no-cache-dir -r "${MEGAMOE_SRC}/ci/requirements.txt"

if [ "${WITH_FI_EP}" = "1" ]; then
    echo "== layer 3: re-assert NCCL-EP wheel pins the resolver may have moved =="
    # requirements.txt's `cuda-python` metapackage can bump cuda-bindings, and
    # any transitive torch touch can drag nvidia-nccl back to the base pin;
    # both were version-locked by the flashinfer build. Pin them back, --no-deps.
    PIP_CONSTRAINT="" pip install --no-cache-dir --no-deps \
        "nvidia-nccl-${CU}==${NCCL_VERSION}" \
        "cuda-core==${CUDA_CORE_VERSION}" \
        "cuda-bindings==${CUDA_BINDINGS_VERSION}"
fi

echo "== smoke probe =="
python - <<PYEOF
import cutlass
print("nvidia-cutlass-dsl:", cutlass.__version__)
assert cutlass.__version__.startswith("4.5.2"), cutlass.__version__
import cutlass.cute            # noqa: F401
import nvshmem.core            # noqa: F401
import cuda.bindings.driver    # noqa: F401
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
PYEOF
if [ "${WITH_FI_EP}" = "1" ]; then
    python -c "from flashinfer.moe_ep import available_backends; \
b = available_backends(); print('moe_ep backends:', b); \
assert 'nccl_ep' in b, 'nccl_ep backend missing'"
    python -c "from importlib.metadata import version; \
nccl = version('nvidia-nccl-${CU}'); print('nvidia-nccl-${CU}:', nccl); \
assert nccl == '${NCCL_VERSION}', f'NCCL pin lost: {nccl} != ${NCCL_VERSION}'"
fi
echo "BUILD OK"
