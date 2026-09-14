#!/usr/bin/env bash
set -euo pipefail

IMAGE="${EVOX_DOCKER_IMAGE:-zirui3/nemo-mlperf-rocm:v0.2-flydsl-v0.2.3}"
CODE_ROOT="${EVOX_CODE_ROOT:-/shared_nfs/zirui/code}"
EVOX_ROOT="${EVOX_SOURCE_ROOT:-${CODE_ROOT}/evox}"
RUN_ROOT="${EVOX_RUN_ROOT:-${CODE_ROOT}/.evox-evox}"

[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
[[ -d "${EVOX_ROOT}" ]] || { echo "missing Evox root: ${EVOX_ROOT}" >&2; exit 3; }
mkdir -p "${RUN_ROOT}"

mounts=(
  -v "${EVOX_ROOT}:${EVOX_ROOT}:ro"
  -v "${RUN_ROOT}:${RUN_ROOT}:rw"
)
for repo in auto-kernel kernel-evals rocprof-skill; do
  path="${CODE_ROOT}/${repo}"
  [[ -e "${path}" ]] && mounts+=(-v "${path}:${path}:ro")
done

# Mount AITER only when a compatible checkout is explicitly requested.
aiter_env=()
if [[ -n "${EVOX_AITER_ROOT:-}" ]]; then
  mounts+=(-v "${EVOX_AITER_ROOT}:${EVOX_AITER_ROOT}:ro")
  aiter_env=(-e "KERNEL_EVALS_AITER_ROOT=${EVOX_AITER_ROOT}")
fi

groups=()
for gid in $(id -G); do groups+=(--group-add "${gid}"); done
pythonpath="${CODE_ROOT}/auto-kernel:${CODE_ROOT}/kernel-evals"
[[ -n "${PYTHONPATH:-}" ]] && pythonpath="${pythonpath}:${PYTHONPATH}"

exec docker run --rm -i --network=host --ipc=host \
  --user "$(id -u):$(id -g)" "${groups[@]}" \
  --device=/dev/kfd --device=/dev/dri \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HOME=/tmp/evox-home -e HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
  -e KERNEL_EVALS_ROOT="${CODE_ROOT}/kernel-evals" \
  -e AUTO_KERNEL_ROOT="${CODE_ROOT}/auto-kernel" \
  -e ROCPROF_SKILL_ROOT="${CODE_ROOT}/rocprof-skill" \
  -e KERNEL_EVALS_FLYDSL_ROOT=/opt/FlyDSL \
  -e PYTHONPATH="${pythonpath}" "${aiter_env[@]}" \
  "${mounts[@]}" -w "${EVOX_ROOT}" --entrypoint /bin/bash "${IMAGE}" \
  -lc 'mkdir -p "$HOME" && exec "$@"' _ "$@"
