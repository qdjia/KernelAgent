"""Bounded attribution of synchronous, single-stream PyTorch regions."""
import inspect
from contextlib import ExitStack
from statistics import median
from time import perf_counter

from kernelagent.analysis.activity import capture_trace, read_trace


def profile_regions(operation, sites, *, inputs=(), repeats=5):
    """operation(*inputs) runs the workload once. sites lists the parent module first.

    For a standalone Python function use an empty mapping. Event intervals and
    correlated Kineto scopes come from separate passes, never from a benchmark.
    """
    import torch

    timings = {key: [] for key in sites} or {"entry": []}
    signatures = {key: [] for key in timings}
    metadata = {}
    tracing = False
    active = {}

    def begin(key, fn, args, kwargs):
        signature = tuple((tuple(x.shape), str(x.dtype)) for x in (*args, *kwargs.values())
                          if isinstance(x, torch.Tensor))
        if tracing:
            ctx = torch.profiler.record_function(key)
            ctx.__enter__()
            active[key] = ctx
            code = inspect.unwrap(fn).__code__
            metadata.setdefault(key, dict(source=fn.__module__, line=code.co_firstlineno, trace=[]))["trace"].append(signature)
        else:
            signatures[key].append(signature)
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            timings[key].append(events)
            events[0].record()

    def end(key):
        if tracing:
            active.pop(key).__exit__(None, None, None)
        else:
            timings[key][-1][1].record()

    def run():
        if sites:
            return operation(*inputs)
        begin("entry", operation, inputs, {})
        try:
            return operation(*inputs)
        finally:
            end("entry")

    operation(*inputs)
    torch.cuda.synchronize()
    with ExitStack() as hooks:
        for key, module in sites.items():
            hooks.enter_context(module.register_forward_pre_hook(
                lambda m, args, kwargs, key=key: begin(key, m.forward, args, kwargs), with_kwargs=True))
            hooks.enter_context(module.register_forward_hook(
                lambda m, args, out, key=key: end(key), always_call=True))
        for _ in range(repeats):
            run()
        torch.cuda.synchronize()
        tracing = True
        started = perf_counter()
        with capture_trace() as (trace, failure):
            run()
            torch.cuda.synchronize()
        trace_ms = (perf_counter() - started)*1000
        data = read_trace(trace, set(timings))
    scopes = data["scopes"]
    parent = next(iter(timings))
    rows = {}
    for key, scope in scopes.items():
        events = [data["activities"][i] for i in scope["activity_ids"]]
        samples = [a.elapsed_time(b)*1000 for a,b in timings[key]]
        if not samples:
            continue
        details = metadata[key]
        trace = details.pop("trace")
        consistent = signatures[key] == trace * repeats
        variants = {}
        for sig, sample in zip(signatures[key], samples, strict=True):
            variants.setdefault(sig, []).append(sample)
        layouts = [dict(inputs=[dict(shape=list(shape), dtype=dtype) for shape, dtype in sig],
                        event_us=times, per_call_us=median(times)) for sig, times in variants.items()]
        if len(layouts) == 1 and consistent:
            details["inputs"] = layouts[0]["inputs"]
        else:
            details.update(variants=layouts, trace_matches=consistent)
        rows[key] = dict(**details, calls=scope["calls"], cpu_us=scope["cpu_us"],
                         kernels=scope["kernel_count"], activity_us=scope["cuda_us"],
                         operations=sorted({e["name"][:100] for e in events if e["kind"] == "kernel"})[:5],
                         event_us=samples, per_call_us=median(samples))
    region = scopes[parent]["activity_ids"]
    streams = {data["activities"][i]["stream"] for i in region}
    limitation = failure or data["limitation"]
    if len(streams) != 1:
        limitation = "No single-stream attribution"
    total = rows[parent]["per_call_us"] * rows[parent]["calls"]
    for key, row in rows.items():
        scope = scopes[key]
        linked = "variants" not in row and scope["activity_ids"] and set(scope["activity_ids"]) <= set(region)
        share = row["per_call_us"] * row["calls"]/total if total and linked and not limitation else None
        row["share"] = share if share and share <= 1 and len(row["event_us"]) == repeats*row["calls"] else None
    return dict(parent=parent, regions=rows, trace_ms=trace_ms, limitation=limitation)
