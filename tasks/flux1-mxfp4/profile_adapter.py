from __future__ import annotations

import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_COMM = re.compile(
    r"(?:rccl|nccl|all[_ -]?(?:reduce|gather|toall)|reduce[_ -]?scatter|broadcast)",
    re.I,
)
_RUNTIME = re.compile(
    r"(?:^|::)(?:hip|hsa)(?:Launch|Module|Memcpy|Memset|Graph|Stream|Event)"
    r"|(?:hip|rocm)[ _-]?runtime",
    re.I,
)
_MEMCPY = re.compile(
    r"(?:memcpy|copykernel|copy_kernel|htod|dtoh|dtod|h2d|d2h|d2d)", re.I
)
_MEMSET = re.compile(r"memset|fillkernel|fill_kernel", re.I)
_GEMM = re.compile(r"gemm|hipblas|rocblas|mfma|xdlops|(?:^|::)ck::", re.I)
_MXFP4 = re.compile(r"mxfp4|kernel_gemm_4w", re.I)
_QUANT = re.compile(r"quant|pack|shuffle|p2c", re.I)
_SOURCE_KEYS = ("Call stack", "call_stack", "Source", "source", "Python stack")


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _duration(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in _union(intervals))


def _intersection(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    left, right = _union(a), _union(b)
    i = j = total = 0
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        total += max(0, end - start)
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def _read_trace(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not isinstance(raw.get("traceEvents"), list):
        raise ValueError("Chrome trace must contain a traceEvents list")
    return raw


def _number(value: Any, field: str) -> float:
    try:
        finite = (
            math.isfinite(value)
            if not isinstance(value, bool) and isinstance(value, (int, float))
            else False
        )
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"invalid {field}: {value!r}")
    return float(value)


def _identity(event: dict[str, Any]) -> tuple[int | str, int | str]:
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    values = (
        args.get("rank", args.get("Rank")),
        args.get("device", args.get("Device Id", args.get("device_id"))),
    )
    identity: list[int | str] = []
    for value in values:
        if value is None:
            identity.append("unknown")
        else:
            number = _number(value, "rank/device")
            if not number.is_integer():
                raise ValueError("rank and device must be integers when present")
            identity.append(int(number))
    return identity[0], identity[1]


def _kind(name: str, cat: str, args: dict[str, Any]) -> str:
    text = f"{cat} {name} {args.get('domain', '')} {args.get('kind', '')}"
    if _COMM.search(text):
        return "comm"
    if _MEMCPY.search(text):
        return "memcpy"
    if _MEMSET.search(text):
        return "memset"
    if _RUNTIME.search(text) or any(
        word in cat.lower() for word in ("runtime", "driver", "hip_api", "hsa_api")
    ):
        return "runtime"
    if (
        any(word in cat.lower() for word in ("kernel", "gpu"))
        or "stream" in args
        or "Stream" in args
    ):
        return "kernel"
    return "cpu"


def adapt_trace(path: str | Path) -> dict[str, Any]:
    """Convert a PyTorch trace into five compact evidence-only views."""
    trace_path = Path(path)
    raw = _read_trace(trace_path)
    gpu: dict[tuple[int | str, int | str], list[dict[str, Any]]] = defaultdict(list)
    runtimes: list[dict[str, Any]] = []
    memory: dict[tuple[int | str, int | str], dict[str, int]] = defaultdict(
        lambda: {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    )
    correlation_sources: dict[tuple[int | str, int | str, str], str] = {}

    for event in raw["traceEvents"]:
        if not isinstance(event, dict):
            raise ValueError("trace event must be an object")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        name, cat = str(event.get("name", "")), str(event.get("cat", ""))
        if (
            name == "[memory]"
            or "memory" in cat.lower()
            and event.get("ph") in {"i", "I"}
        ):
            key = _identity(event)
            for source, target in (
                ("Total Allocated", "peak_allocated_bytes"),
                ("Total Reserved", "peak_reserved_bytes"),
            ):
                value = args.get(source)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value >= 0
                ):
                    memory[key][target] = max(memory[key][target], int(value))
            capacity = args.get("Device Capacity", args.get("Total memory"))
            if capacity is not None:
                capacity_number = _number(capacity, "device capacity")
                if capacity_number < 0 or not capacity_number.is_integer():
                    raise ValueError(f"invalid device capacity: {capacity!r}")
                memory[key]["capacity_bytes"] = max(
                    memory[key].get("capacity_bytes", 0), int(capacity_number)
                )
            continue
        if event.get("ph") != "X":
            continue
        ts = int(round(_number(event.get("ts"), "ts") * 1000))
        dur = int(round(_number(event.get("dur"), "dur") * 1000))
        if dur < 0:
            raise ValueError("negative event duration")
        kind = _kind(name, cat, args)
        corr = args.get(
            "correlation", args.get("Correlation id", args.get("correlation_id"))
        )
        source = next((str(args[key]) for key in _SOURCE_KEYS if args.get(key)), None)
        record = {
            "name": name or "<unnamed>",
            "kind": kind,
            "start_ns": ts,
            "end_ns": ts + dur,
            "duration_ns": dur,
            "correlation": None if corr is None else str(corr),
        }
        if kind == "runtime":
            runtimes.append(record)
            if corr is not None and source:
                rank, device = _identity(event)
                correlation_sources[(rank, device, str(corr))] = source
        elif kind in {"kernel", "comm", "memcpy", "memset"}:
            gpu[_identity(event)].append(record)

    if not gpu:
        raise ValueError("trace has no ROCm/HIP GPU events")

    runtime_view: list[dict[str, Any]] = []
    lost_view: list[dict[str, Any]] = []
    overlap_view: list[dict[str, Any]] = []
    aggregate: dict[tuple[str, str], list[int]] = defaultdict(list)
    anchors: dict[str, int] = defaultdict(int)
    for (rank, device), events in sorted(
        gpu.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        intervals = [(event["start_ns"], event["end_ns"]) for event in events]
        busy = _duration(intervals)
        start, end = min(x[0] for x in intervals), max(x[1] for x in intervals)
        wall = end - start
        runtime_view.append(
            {
                "rank": rank,
                "device": device,
                "wall_ns": wall,
                "gpu_busy_ns": busy,
                "gpu_idle_ns": wall - busy,
                "utilization": busy / wall if wall else 0.0,
            }
        )
        merged = _union(intervals)
        gaps = [
            merged[index + 1][0] - merged[index][1] for index in range(len(merged) - 1)
        ]
        short = [
            event["duration_ns"]
            for event in events
            if event["kind"] == "kernel" and event["duration_ns"] < 20_000
        ]
        lost_view.append(
            {
                "rank": rank,
                "device": device,
                "gap_count": len(gaps),
                "gap_ns": sum(gaps),
                "largest_gap_ns": max(gaps, default=0),
                "short_kernel_count": len(short),
                "short_kernel_ns": sum(short),
            }
        )
        comm = [
            (event["start_ns"], event["end_ns"])
            for event in events
            if event["kind"] == "comm"
        ]
        compute = [
            (event["start_ns"], event["end_ns"])
            for event in events
            if event["kind"] == "kernel"
        ]
        overlap = _intersection(comm, compute)
        comm_ns, compute_ns = _duration(comm), _duration(compute)
        overlap_view.append(
            {
                "rank": rank,
                "device": device,
                "compute_ns": compute_ns,
                "communication_ns": comm_ns,
                "overlap_ns": overlap,
                "communication_overlap_fraction": overlap / comm_ns if comm_ns else 0.0,
            }
        )
        for event in events:
            category = event["kind"]
            if event["kind"] == "kernel":
                if _QUANT.search(event["name"]):
                    category = "quant_pack"
                elif _MXFP4.search(event["name"]) and _GEMM.search(event["name"]):
                    category = "mxfp4_gemm"
                elif _GEMM.search(event["name"]):
                    category = "gemm"
            aggregate[(category, event["name"])].append(event["duration_ns"])
            correlation = event["correlation"] or ""
            source = correlation_sources.get((rank, device, correlation))
            if source is None:
                source = correlation_sources.get(("unknown", "unknown", correlation))
            if source:
                anchors[source] += event["duration_ns"]

    kernels = [
        {
            "category": category,
            "name": name,
            "calls": len(values),
            "total_ns": sum(values),
            "mean_ns": sum(values) / len(values),
        }
        for (category, name), values in aggregate.items()
    ]
    kernels.sort(key=lambda row: (-row["total_ns"], row["name"]))
    memory_view = []
    for (rank, device), values in sorted(
        memory.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        row: dict[str, Any] = {"rank": rank, "device": device, **values}
        if values.get("capacity_bytes"):
            if values["peak_reserved_bytes"] > values["capacity_bytes"]:
                raise ValueError("peak reserved memory exceeds device capacity")
            row["headroom_bytes"] = (
                values["capacity_bytes"] - values["peak_reserved_bytes"]
            )
        memory_view.append(row)
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "backend": "rocm",
        "trace": str(trace_path),
        "capabilities": {
            "runtime_events": bool(runtimes),
            "runtime_correlation": bool(correlation_sources),
            "rank_identity": all(rank != "unknown" for rank, _ in gpu),
            "communication": any(row["communication_ns"] for row in overlap_view),
            "allocator_memory": bool(memory_view),
        },
        "counts": {
            "gpu_events": sum(len(events) for events in gpu.values()),
            "runtime_events": len(runtimes),
        },
        "runtime": runtime_view,
        "lost_time": lost_view,
        "overlap": overlap_view,
        "kernels": kernels[:20],
        "memory": memory_view,
    }
    if anchors:
        result["code_anchors"] = [
            {"source": source, "gpu_time_upper_bound_ns": cost}
            for source, cost in sorted(anchors.items(), key=lambda item: -item[1])[:10]
        ]
    return result


def write_profile(trace: str | Path, output: str | Path) -> dict[str, Any]:
    result = adapt_trace(trace)
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
