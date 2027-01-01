"""Compact Kineto launch receipts. No CUDA or compiler imports during replay."""

import json
from contextlib import contextmanager
from time import perf_counter

from kernelagent.analysis.activity import CONTROL, capture_trace, export_trace, prime_trace
from kernelagent.analysis.graph import valid_time
from kernelagent.runtime.triton import launch_block, row_anchor, row_schedule, warps

LABEL = "kernelagent.candidate"
# Long-lived CUDA processes on Windows can lose the first launches of a
# Kineto session. Prime outside the marker. Only correlated work counts.
PRIMES = (32, 256)
INCOMPLETE = ("empty_trace", "execution_unconfirmed")


def extract(events, device, label=LABEL):
    """Link by CPU thread, nesting and unique driver correlation, never GPU time overlap."""
    spans = [e for e in events if e.get("ph") == "X"]
    scopes = [e for e in spans if e.get("cat") == "user_annotation" and e["name"] == label]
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
    if "error" in receipt or (receipt.get("control") == 0 and not receipt["work"]):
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
            or not valid_time(e["duration_us"]) or e["duration_us"] == 0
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
    if receipt.get("control") == 0:
        return "profiler_unavailable"


def incomplete(row, symbols, fx, exact):
    issue = verdict(row, symbols, fx, exact=exact)
    return issue in INCOMPLETE or issue == "profiler_unavailable" and row.get("control") == 0


def observe(fn, args, symbols, fx, *, exact=False, bind=False, reference=None):
    import torch

    # Warm the activity buffer outside the tagged invocation. These bookends
    # are never eligible evidence and never enter CUDA Events samples.
    device = torch.cuda.current_device()
    guard = torch.zeros(1, device="cuda")
    attempts = []
    for prime in PRIMES:
        torch.cuda.synchronize()
        start = perf_counter()
        with capture_trace() as (trace, failure):
            prime_trace(guard, prime)
            with observe_graphs(fx and bind) as graphs, torch.profiler.record_function(LABEL):
                fn(*args)
            guard.add_(1)
            torch.cuda.synchronize()
        if failure:
            row = dict(error="profiler_unavailable")
        else:
            events = json.loads(export_trace(trace))["traceEvents"]
            row = extract(events, device)
            # Count only distinct correlated device events from the separate add_ scope.
            control = extract(events, device, CONTROL)
            row["control"] = len({e["correlation"] for e in control["work"]
                                  if e["device"] == device and e["duration_us"] > 0
                                  and e["correlation"] is not None})
        if fx and bind and not failure:
            row["artifacts"] = graphs
            if reference is not None:
                # Correctness may invoke the wrapper several times. Never collapse different graphs.
                row["warm_graphs"] = reference[:1] if all(g == reference[0] for g in reference) else reference
        row["prime"] = prime
        row["ms"] = (perf_counter() - start) * 1000
        attempts.append(row)
        if not incomplete(row, symbols, fx, exact):
            break
    return attempts


def validate(attempts, symbols, fx, *, exact=False, expected=None):
    if not 1 <= len(attempts) <= 2 or any(not valid_time(r["ms"]) for r in attempts):
        raise ValueError("invalid confirmation budget")
    for i, row in enumerate(attempts):
        if "control" in row:
            if (row.get("prime") != PRIMES[i] or type(row["control"]) is not int
                    or not 0 <= row["control"] <= min(row["prime"], row["kernels"] - len(row["work"]))):
                raise ValueError("invalid control activity")
        elif row.get("prime", 8) != 8 and not ("error" in row and row["prime"] == PRIMES[i]):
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
        if not incomplete(row, symbols, fx, exact):
            raise ValueError("unexpected dispatch retry")
    issue = verdict(attempts[-1], symbols, fx, exact=exact or (expected and expected.get("whole")))
    return issue or (mismatch(attempts[-1], expected) if expected else None)


def schedule(kernel, case):
    if (anchor := row_anchor(kernel)) is not None:
        s = row_schedule(case["args"][anchor]["shape"], kernel)
        grid = s["grid"]
    else:
        from math import prod

        block = launch_block(kernel)
        grid = -(-prod(case["args"][0]["shape"]) // block)
    return [grid, 1, 1], [warps(kernel) * 32, 1, 1]


def contract(symbol, cases, device, *, compiled=False):
    """Derive launch geometry from the emitted specialization and frozen cut inputs."""
    if type(device) is not int or device < 0:
        raise ValueError("invalid CUDA ordinal")
    scenes = {}
    for scene, case in cases.items():
        work = {}
        if symbol:
            grid, block = schedule(symbol, case)
            work[symbol] = dict(grid=grid, block=block)
        scenes[scene] = dict(device=device, work=work, compiled=compiled)
    return scenes


def mismatch(row, expected):
    if row["device"] != expected["device"]:
        return "dispatch_mismatch"
    for event in row["work"]:
        geometry = expected["work"].get(event["name"])
        if expected["work"] and not geometry and event["name"].startswith("_ka_"):
            return "dispatch_mismatch"
        if geometry and any(event[k] != v for k, v in geometry.items()):
            return "dispatch_mismatch"
    if expected["compiled"]:
        graphs = row.get("artifacts")
        if not graphs or len(graphs) != 1:
            return "backend_fallback"
        if "whole" in expected and row.get("warm_graphs") != graphs:
            return "dispatch_mismatch"
        graph = graphs[0]
        keys = {e["correlation"]: e["fx"] for e in row["launches"] if e["fx"]}
        actual = [e["name"] for e in row["work"] if e["correlation"] in keys]
        if (not graph["key"] or set(keys.values()) != {graph["key"]}
                or not graph["symbols"] or sorted(actual) != sorted(graph["symbols"])):
            return "dispatch_mismatch"


@contextmanager
def observe_graphs(enabled):
    """Inspect the callable independently of Kineto. Outside all CUDA Events intervals."""
    graphs = []
    if not enabled:
        yield graphs
        return
    import ast
    from torch._inductor.output_code import CompiledFxGraph

    original = CompiledFxGraph.__call__

    def record(graph, *args, **kwargs):
        # Only claim generated launches whose symbols are in the actual compiled wrapper.
        symbols = [n.func.value.id for n in ast.walk(ast.parse(graph.source_code))
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "run" and isinstance(n.func.value, ast.Name)]
        graphs.append(dict(key=graph._fx_graph_cache_key, symbols=symbols))
        return original(graph, *args, **kwargs)

    CompiledFxGraph.__call__ = record
    try:
        yield graphs
    finally:
        CompiledFxGraph.__call__ = original
