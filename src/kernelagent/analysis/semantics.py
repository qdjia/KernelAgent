"""Static traffic estimates over a verified Visible dispatch graph."""
from math import prod

from kernelagent.analysis.graph import references


def describe(row, nodes, values, facts):
    """Count logical operand traffic, not DRAM transactions or hardware utilization."""
    members = set(row["nodes"])
    kinds, reductions, broadcasts = set(), [], []
    reads = writes = internal = operations = 0
    unknown = False
    outputs = {}
    gates = set()
    reduced = set()
    for key in row["nodes"]:
        node = nodes[key]
        op = node["operator"].split(".")[1]
        args = list(references(node["arguments"]))
        for ref in node["outputs"]:
            out, info = values[ref], facts[ref]
            outside = sorted(set(info["consumers"]) - members)
            outputs[ref] = dict(consumers=len(info["consumers"]), outside=outside,
                                returned=info["returned"], storage=out["storage"])
            if info["alias"]:
                kinds.add("view")
                continue
            writes += info["bytes"]
            if not outside and not info["returned"] and info["consumers"]:
                internal += info["bytes"]
            if "materialization" in info:
                kinds.add(info["materialization"]["kind"])
            size = prod(out["shape"])
            if op in ("mm", "bmm", "addmm"):
                kinds.add("matmul")
                operations += 2 * size * values[args[-2]]["shape"][-1]
            elif op in ("mean", "sum", "amax"):
                kinds.add("reduction")
                positional = node["arguments"][0]
                axes = positional[1]["list"] if len(positional) > 1 and positional[1] else []
                if not axes:
                    axes = list(range(len(values[args[0]]["shape"])))
                reductions.append([key, axes])
                reduced.add(ref)
                operations += prod(values[args[0]]["shape"])
            elif node["pointwise"]:
                kinds.add("pointwise")
                for x in args:
                    if values[x]["shape"] != out["shape"]:
                        kinds.add("broadcast")
                        broadcasts.append([x, ref])
                if op in ("sigmoid", "silu"):
                    gates.add(ref)
                if op == "mul" and gates.intersection(args):
                    kinds.add("gating")
                if op in ("add", "mul", "sub", "div", "neg", "abs", "relu"):
                    operations += size
                else:
                    unknown = True
            else:
                unknown = True
            if reduced.intersection(args):
                reduced.add(ref)
                if op in ("rsqrt", "reciprocal") or op == "div" and args[-1] in reduced:
                    kinds.add("normalization_pattern")
            reads += sum(facts[x]["bytes"] for x in args)
    return dict(structures=sorted(kinds), tensors=outputs, reduction_axes=reductions,
                broadcasts=broadcasts, logical_read_bytes=reads, logical_write_bytes=writes,
                internal_write_bytes=internal, estimated_ops=None if unknown else operations,
                ops_per_logical_byte=operations/(reads+writes) if not unknown and reads+writes else None)


def hypothesis(row, fact, max_pairs):
    """Rank eligible cuts, keeping diagnostic estimates separate from measured time."""
    launches, routes = fact["kernels"], fact["routes"]
    details = row["semantics"]
    traffic = details["logical_read_bytes"] + details["logical_write_bytes"]
    fraction = 2 * details["internal_write_bytes"] / max(traffic, 1)
    # Relative ranking only: weight observed time by launch and logical traffic opportunity.
    launch_fraction = 1 - 1 / max(1, launches)
    risk = row["strategy"] == "row"
    score = row["activity_us"] * (launch_fraction + fraction) / (2 + int(risk))
    direction = "fuse reduction and pointwise" if risk else "fuse pointwise and broadcast"
    diagnoses = ["launch"] if launches > 1 else []
    if fraction:
        diagnoses.append("materialization")
    if risk:
        diagnoses.append("reduction_order")
    if details["broadcasts"]:
        diagnoses.append("broadcast_reuse")
    if "inductor" in routes:
        diagnoses.append("compiler")
    return dict(semantics=details, priority=score,
                hypothesis=dict(diagnoses=diagnoses, direction=direction, target=fact["id"], avoidable_launches=max(0, launches-1),
                                logical_fraction=fraction, mechanism="avoid intermediate store/reload",
                                risk=fact["risk"], actions=routes,
                                max_screen_pairs=max_pairs,
                                veto="numeric, dispatch, whole entry, independent confirmation or rebuild"))
