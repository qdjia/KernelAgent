"""Compact Kineto launch receipts. No CUDA or compiler imports during replay."""

import json
from time import perf_counter

from kernelagent.analysis.activity import capture_trace, export_trace
from kernelagent.analysis.graph import valid_time
from kernelagent.runtime.triton import launch_block, row_anchor, row_schedule, warps

LABEL = "kernelagent.candidate"
# Long-lived CUDA processes on Windows can lose the first launches of a
# Kineto session. Prime outside the marker. Only correlated work counts.
PRIME = 8


def extract(events, device):
    """Link by CPU thread, nesting and unique driver correlation, never GPU time overlap."""
    spans = [e for e in events if e.get("ph") == "X"]
    scopes = [e for e in spans if e.get("cat") == "user_annotation" and e["name"] == LABEL]
    kernels = [e for e in spans if e.get("cat") == "kernel"]
    receipt = dict(device=device, scopes=len(scopes), kernels=len(kernels), launches=[], work=[])
    if len(scopes) != 1:
        return receipt
    (scope,) = scopes

    def inside(e, region):
        return (
            e["tid"] == region["tid"]
            and e["pid"] == region["pid"]
            and region["ts"] <= e["ts"] <= region["ts"] + region["dur"]
        )

    local = [
        e for e in spans if e.get("cat") in ("cpu_op", "cuda_driver", "cuda_runtime") and inside(e, scope)
    ]
    graphs = [e for e in local if e["name"].startswith("## Call CompiledFxGraph ")]
    for event in local:
        if event["cat"] in ("cuda_driver", "cuda_runtime") and "LaunchKernel" in event["name"]:
            receipt["launches"].append(
                dict(
                    correlation=event["args"].get("correlation"),
                    fx=next((e["name"].split()[3] for e in graphs if inside(event, e)), None),
                )
            )
    ids = {r["correlation"] for r in receipt["launches"]}
    for event in kernels:
        a = event["args"]
        if a.get("correlation") in ids:
            receipt["work"].append(
                dict(
                    name=event["name"],
                    duration_us=event["dur"],
                    **{k: a.get(k) for k in ("correlation", "device", "stream", "grid", "block")},
                )
            )
    return receipt


def verdict(receipt, symbols, fx, *, exact=False):
    if "error" in receipt:
        return "profiler_unavailable"
    launches, work = receipt["launches"], receipt["work"]
    if not receipt["scopes"] or not receipt["kernels"]:
        return "empty_trace"
    ids = [e["correlation"] for e in launches]
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(type(i) is not int for i in ids)
        or (sorted(ids) != sorted(e["correlation"] for e in work))
    ):
        return "execution_unconfirmed"
    if (
        receipt["scopes"] != 1
        or len(work) > receipt["kernels"]
        or len({e["stream"] for e in work}) != 1
        or any(
            e["device"] != receipt["device"]
            or type(e["stream"]) is not int
            or not valid_time(e["duration_us"])
            or not e["name"]
            for e in work
        )
    ):
        return "dispatch_mismatch"
    names = [e["name"] for e in work]
    if any(names.count(name) != 1 for name in symbols) or exact and symbols and names != symbols:
        return "dispatch_mismatch"
    if any(
        e["name"] in symbols and e["name"].startswith("_ka_") and e["block"] != [warps(e["name"]) * 32, 1, 1]
        for e in work
    ):
        return "dispatch_mismatch"
    if fx and (not any(e["fx"] for e in launches) or exact and not all(e["fx"] for e in launches)):
        return "backend_fallback"


def observe(fn, args, symbols, fx, *, exact=False):
    import torch

    # Warm the activity buffer outside the tagged invocation. These bookends
    # are never eligible evidence and never enter CUDA Events samples.
    device = torch.cuda.current_device()
    guard = torch.zeros(1, device="cuda")
    attempts = []
    for _ in range(2):
        torch.cuda.synchronize()
        start = perf_counter()
        with capture_trace() as (trace, failure):
            for _ in range(PRIME):
                guard.add_(1)
            torch.cuda.synchronize()
            with torch.profiler.record_function(LABEL):
                fn(*args)
            guard.add_(1)
            torch.cuda.synchronize()
        row = (
            dict(error="profiler_unavailable")
            if failure
            else extract(json.loads(export_trace(trace))["traceEvents"], device)
        )
        row["prime"] = PRIME
        row["ms"] = (perf_counter() - start) * 1000
        attempts.append(row)
        if verdict(row, symbols, fx, exact=exact) not in ("empty_trace", "execution_unconfirmed"):
            break
    return attempts


def validate(attempts, symbols, fx, *, exact=False):
    if not 1 <= len(attempts) <= 2 or any(not valid_time(r["ms"]) for r in attempts):
        raise ValueError("invalid confirmation budget")
    for row in attempts:
        if "prime" in row and row["prime"] != PRIME:
            raise ValueError("invalid trace priming")
        if "error" in row:
            if row["error"] != "profiler_unavailable" or set(row) - {"error", "ms", "prime"}:
                raise ValueError("invalid profiler failure")
            continue
        counters = [row[k] for k in ("device", "kernels", "scopes")]
        for event in row["work"]:
            counters.extend(event[k] for k in ("device", "stream", "correlation"))
            for key in ("grid", "block"):
                if len(event[key]) != 3 or any(type(n) is not int or n < 1 for n in event[key]):
                    raise ValueError("invalid launch dimensions")
        if any(type(x) is not int or x < 0 for x in counters) or len(row["work"]) > row["kernels"]:
            raise ValueError("invalid dispatch counters")
    for row in attempts[:-1]:
        if verdict(row, symbols, fx, exact=exact) not in ("empty_trace", "execution_unconfirmed"):
            raise ValueError("unexpected dispatch retry")
    return verdict(attempts[-1], symbols, fx, exact=exact)


def schedule(kernel, case):
    if (anchor := row_anchor(kernel)) is not None:
        s = row_schedule(case["args"][anchor]["shape"], kernel)
        grid = s["grid"]
    else:
        from math import prod

        block = launch_block(kernel)
        grid = -(-prod(case["args"][0]["shape"]) // block)
    return [grid, 1, 1], [warps(kernel) * 32, 1, 1]
