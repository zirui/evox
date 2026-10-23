#!/usr/bin/env bash
set -euo pipefail

BASE=84e0457157bd077561cb34e3cb526aeaa28635f2
REPO=/shared_nfs/zirui/code/Primus-Turbo-main
RUN_ROOT=${EVOX_RUN_ROOT:-/shared_nfs/zirui/code/.evox-evox}
TASK_DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN_ROOT"
archive=$(mktemp "$RUN_ROOT/mxfp4-joint-baseline.XXXXXX.tar")
trap 'rm -f "$archive"' EXIT

baseline_error=
if ! git -C "$REPO" archive --format=tar "$BASE" >"$archive"; then
  baseline_error="immutable baseline $BASE is unavailable"
fi
sha=$(sha256sum "$archive" | cut -d' ' -f1)
extra=()
[[ -z "$baseline_error" ]] || extra=(--baseline-error "$baseline_error")
bash "$TASK_DIR/../../run_docker.sh" python3 "$TASK_DIR/judge.py" \
  --baseline-archive "$archive" --baseline-sha256 "$sha" "${extra[@]}" "$@"
