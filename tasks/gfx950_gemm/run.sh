#!/usr/bin/env bash
set -euo pipefail
set -o noclobber

: "${HEIR_NODE:?Set the allocated GPU node hostname}"
: "${HEIR_JOB_ID:?Set the existing allocation ID}"
: "${HEIR_GPU:?Set one authorized idle physical GPU index}"
[[ "$HEIR_NODE" =~ ^[a-zA-Z0-9-]+$ && "$HEIR_JOB_ID" =~ ^[0-9]+$ && "$HEIR_GPU" =~ ^[0-7]$ ]]
[[ "$(hostname -s)" == "$HEIR_NODE" ]] || { echo 'Run this launcher on the allocated node, not a login node.' >&2; exit 2; }
[[ $# == 4 && "$1" == --candidate && "$3" == --output ]] || { echo 'usage: run.sh --candidate PATH --output PATH' >&2; exit 2; }
candidate="$(realpath "$2")"
output="$(realpath -m "$4")"
lean_root="$(realpath "${HEIR_LEAN_ROOT:?Set the verified Lean 4.24.0 toolchain root}")"
[[ -x "$lean_root/bin/lean" ]] || { echo 'Missing Lean toolchain.' >&2; exit 2; }
module_gates="${HEIR_MODULE_GATES-0}"
[[ "$module_gates" == 0 || "$module_gates" == 1 ]] || { echo 'HEIR_MODULE_GATES must be 0 or 1.' >&2; exit 2; }
integration_pythonpath=""
megatron_rev=""
if [[ "$module_gates" == 1 ]]; then
  primus_root="$(realpath "${HEIR_PRIMUS_ROOT:?Set the Primus source root}")"
  megatron_root="$(realpath "${HEIR_MEGATRON_ROOT:?Set the pinned Megatron source root}")"
  [[ -f "$primus_root/primus/__init__.py" && -f "$megatron_root/megatron/core/__init__.py" ]]
  megatron_rev="$(git -C "$megatron_root" rev-parse HEAD)"
  [[ "$megatron_rev" == d3528a21301db2d12e92912b3ec025dc8a2ed4d6 ]]
  git -C "$megatron_root" diff --quiet HEAD -- megatron
  integration_pythonpath="$primus_root:$megatron_root"
fi
for evidence in "$output" "$output.allocation.log" "$output.nodes.log" "$output.image.json" "$output.gpu-preflight.log" "$output.gpu-use.csv"; do
  [[ ! -e "$evidence" ]] || { echo "Refusing to overwrite $evidence" >&2; exit 2; }
done
root="$(cd "$(dirname "$0")/../.." && pwd)"
outdir="$(dirname "$output")"
case "$outdir/" in "$root/"*|"$candidate/"*) echo 'Output must be outside the source/candidate tree.' >&2; exit 2;; esac
case "$root/" in "$outdir/"*) echo 'Output directory must not contain the source tree.' >&2; exit 2;; esac
case "$candidate/" in "$outdir/"*) echo 'Output directory must not contain the candidate tree.' >&2; exit 2;; esac
mkdir -p "$outdir"

# Allocation inspection is read-only; never submit, cancel, split, or clean jobs.
if command -v scontrol >/dev/null 2>&1; then
  allocation="$(scontrol show job "$HEIR_JOB_ID")"
else
  control_host="${HEIR_CONTROL_HOST:-crs-login-005}"
  [[ "$control_host" =~ ^[a-zA-Z0-9-]+$ ]]
  allocation="$(ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes "$control_host" "scontrol show job $HEIR_JOB_ID")"
fi
printf '%s\n' "$allocation" > "$output.allocation.log"
grep -Eq '(^|[[:space:]])JobState=RUNNING([[:space:]]|$)' <<< "$allocation"
grep -Eq "(^|[[:space:]])UserId=$(id -un)([[:space:](]|$)" <<< "$allocation"
# Select an allocated node without releasing or splitting its enclosing job.
for field in Exclusive=1 TresPerNode=gpu:8/node; do
  grep -Eq "(^|[[:space:]])${field}([[:space:]]|$)" <<< "$allocation"
done
nodelist="$(awk '{for(i=1;i<=NF;i++) if($i ~ /^NodeList=/) {sub(/^NodeList=/,"",$i); print $i; exit}}' <<< "$allocation")"
[[ -n "$nodelist" ]]
if command -v scontrol >/dev/null 2>&1; then
  nodes="$(scontrol show hostnames "$nodelist")"
else
  nodes="$(printf '%s\n' "$nodelist" | ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes "$control_host" 'read -r hosts; scontrol show hostnames "$hosts"')"
fi
printf '%s\n' "$nodes" > "$output.nodes.log"
grep -Fxq -- "$HEIR_NODE" <<< "$nodes"

# Pin the compiler/reference/runtime across task evaluations, not just within each run.
image='sha256:082afc328d867f79ab5c4a46bc29c909bd891e068a32506a10768e6a6cc7e7c8'
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
docker image inspect "$image_id" > "$output.image.json"
: > "$output.gpu-preflight.log"
: > "$output.gpu-use.csv"
for snapshot in 1 2; do
  containers="$(docker ps --quiet)"
  printf 'running_containers: %s\n' "$containers" >> "$output.gpu-preflight.log"
  [[ -z "$containers" ]] || { echo 'Node has running containers; refusing launch.' >&2; exit 2; }
  pids="$(rocm-smi --showpids 2>&1)"
  printf '%s\n' "$pids" >> "$output.gpu-preflight.log"
  grep -Fq 'No KFD PIDs currently running' <<< "$pids" || { echo 'GPU node has active or unknown KFD processes; refusing launch.' >&2; exit 2; }
  usage="$(rocm-smi --showuse --showmemuse --csv)"
  printf '%s\n' "$usage" >> "$output.gpu-use.csv"
  awk -F, '
    NR==1 {if($1!="device" || $2!="GPU use (%)" || $3!="GPU Memory Allocated (VRAM%)") bad=1; next}
    NF {if($1!~/^card[0-7]$/ || seen[$1]++ || $2!="0" || $3!="0") bad=1; n++}
    END {exit (bad || n!=8)}' <<< "$usage"
  rocm-smi --showmeminfo vram >> "$output.gpu-preflight.log"
  [[ "$snapshot" == 2 ]] || sleep 2
done
runtime_dir="$(mktemp -d "$outdir/.heir-XXXXXX")"
name="heir-${HEIR_JOB_ID}-${runtime_dir##*-}"
cidfile="$runtime_dir/container.cid"
trap 'if [[ -s "$cidfile" ]]; then read -r cid < "$cidfile" || true; [[ "$cid" =~ ^[a-f0-9]{64}$ ]] && docker rm -f "$cid" >/dev/null 2>&1 || true; fi' EXIT
mounts=(-v "$root:$root:ro" -v "$outdir:$outdir:rw" -v "$lean_root:$lean_root:ro")
if [[ "$module_gates" == 1 ]]; then
  mounts+=(-v "$primus_root:$primus_root:ro" -v "$megatron_root:$megatron_root:ro")
fi
[[ "$candidate" == "$root" ]] || mounts+=(-v "$candidate:$candidate:ro")
run_root=""
if [[ -n "${EVOX_RUN_ROOT:-}" ]]; then
  run_root="$(realpath "$EVOX_RUN_ROOT")"
  baseline="$run_root/trials/0000"
  [[ -d "$baseline" && "$(dirname "$outdir")" == "$run_root/trials" ]] || { echo 'Invalid campaign baseline/trial location.' >&2; exit 2; }
  [[ "$outdir" == "$baseline" ]] || mounts+=(-v "$baseline:$baseline:ro")
fi
groups=()
for gid in $(id -G); do groups+=(--group-add "$gid"); done
mkdir -p "$runtime_dir/home"

end_time="$(awk '{for (i=1;i<=NF;i++) if ($i ~ /^EndTime=/) {sub(/^EndTime=/,"",$i); print $i}}' <<< "$allocation")"
end_epoch="$(date -d "$end_time" +%s)"
(( end_epoch - $(date +%s) >= 960 )) || { echo 'Insufficient allocation lifetime for bounded run and cleanup.' >&2; exit 2; }

timeout --signal=TERM --kill-after=20s 900 docker run --rm --name "$name" --cidfile "$cidfile" \
  --network=none --shm-size=1g --user "$(id -u):$(id -g)" "${groups[@]}" \
  --device=/dev/kfd --device=/dev/dri \
  -e "HOME=$runtime_dir/home" -e "USER=$(id -un)" -e "LOGNAME=$(id -un)" -e PYTHONDONTWRITEBYTECODE=1 \
  -e "HIP_VISIBLE_DEVICES=$HEIR_GPU" -e "HEIR_NODE=$HEIR_NODE" \
  -e "HEIR_CONTRACT=${HEIR_CONTRACT:-bf16_nt_128_512_512_v0}" -e "HEIR_LEAN_ROOT=$lean_root" \
  -e "HEIR_MODULE_GATES=$module_gates" -e "PYTHONPATH=$integration_pythonpath" -e "HEIR_MEGATRON_REV=$megatron_rev" -e MAX_JOBS=2 \
  -e "HEIR_ALLOCATION_ID=$HEIR_JOB_ID" -e "HEIR_IMAGE_ID=$image_id" -e "EVOX_RUN_ROOT=$run_root" \
  "${mounts[@]}" -w "$root/tasks/gfx950_gemm" --entrypoint python3 "$image_id" \
  "$root/tasks/gfx950_gemm/judge.py" --candidate "$candidate" --output "$output"
