#!/usr/bin/env bash
set -euo pipefail

IMAGE="${EVOX_DOCKER_IMAGE:-zirui3/evox:v0.1}"
CODE_ROOT="${EVOX_CODE_ROOT:-/shared_nfs/zirui/code}"
EVOX_ROOT="${EVOX_SOURCE_ROOT:-${CODE_ROOT}/evox}"
RUN_ROOT="${EVOX_RUN_ROOT:-${CODE_ROOT}/.evox-evox}"

[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
[[ -d "${EVOX_ROOT}" ]] || { echo "missing Evox root: ${EVOX_ROOT}" >&2; exit 3; }
mkdir -p "${RUN_ROOT}"

identity_dir="$(mktemp -d "${RUN_ROOT}/.docker-identity.XXXXXX")"
trap 'rm -rf -- "${identity_dir}"' EXIT
uid="$(id -u)"
gid="$(id -g)"
getent passwd "${uid}" > "${identity_dir}/passwd" || \
  printf 'evox-host:x:%s:%s:Evox host user:/tmp/evox-home:/bin/sh\n' "${uid}" "${gid}" > "${identity_dir}/passwd"
getent group "${gid}" > "${identity_dir}/group" || \
  printf 'evox-host:x:%s:\n' "${gid}" > "${identity_dir}/group"

mounts=(
  -v "${EVOX_ROOT}:${EVOX_ROOT}:ro"
  -v "${RUN_ROOT}:${RUN_ROOT}:rw"
  -v "${identity_dir}/passwd:/etc/passwd:ro"
  -v "${identity_dir}/group:/etc/group:ro"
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
for group_id in $(id -G); do groups+=(--group-add "${group_id}"); done
pythonpath="${CODE_ROOT}/auto-kernel:${CODE_ROOT}/kernel-evals"
[[ -n "${EVOX_AITER_ROOT:-}" ]] && pythonpath="${EVOX_AITER_ROOT}:${pythonpath}"
[[ -n "${PYTHONPATH:-}" ]] && pythonpath="${pythonpath}:${PYTHONPATH}"

docker run --rm -i --network=host --ipc=host \
  --user "${uid}:${gid}" "${groups[@]}" \
  --device=/dev/kfd --device=/dev/dri \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HOME=/tmp/evox-home -e HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}" \
  -e PRIMUS_TURBO_MXFP4_K128="${PRIMUS_TURBO_MXFP4_K128:-0}" \
  -e KERNEL_EVALS_ROOT="${CODE_ROOT}/kernel-evals" \
  -e AUTO_KERNEL_ROOT="${CODE_ROOT}/auto-kernel" \
  -e ROCPROF_SKILL_ROOT="${CODE_ROOT}/rocprof-skill" \
  -e KERNEL_EVALS_FLYDSL_ROOT=/opt/FlyDSL \
  -e PYTHONPATH="${pythonpath}" "${aiter_env[@]}" \
  "${mounts[@]}" -w "${EVOX_ROOT}" --entrypoint /bin/bash "${IMAGE}" \
  -lc 'mkdir -p "$HOME" && exec "$@"' _ "$@"
