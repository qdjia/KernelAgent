"""Straight-line source boundaries, checked against one Visible dispatch graph."""
import ast
from copy import deepcopy

from kernelagent.analysis.graph import references
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization import fusion, reduction

IMPORTS = "import torch\nimport torch.nn.functional as F\n"
LIBRARY = {"linear", "mm", "matmul", "bmm", "conv2d", "softmax", "layer_norm"}
CALLS = LIBRARY | fusion.UNARY | fusion.BINARY.keys() | reduction.UNARY | {
    "pow", "square", "mean", "sum", "amax", "float", "half", "to", "tanh", "gelu", "transpose", "contiguous"}


def function(names, body):
    return IMPORTS + "def op(" + ", ".join(names) + "):\n" + "".join(
        "    " + ast.unparse(stmt) + "\n" for stmt in body)


def parse(source, entry=None):
    if len(source.encode("utf8")) > 128 << 10:
        raise ValueError("isolate one entry under 128 KiB")
    tree = ast.parse(source)
    choices = {}
    for node in tree.body:
        if isinstance(node, ast.Import) and ast.unparse(node) in IMPORTS.splitlines() + ["import torch.nn as nn"]:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        module = isinstance(node, ast.ClassDef)
        if module and (len(node.bases) != 1 or ast.unparse(node.bases[0]) not in ("torch.nn.Module", "nn.Module")
                       or len(node.body) != 1 or node.keywords or not isinstance(node.body[0], ast.FunctionDef)
                       or node.body[0].name != "forward"):
            raise ValueError("only stateless nn.Module.forward with explicit parameters is supported")
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.decorator_list or node.name in choices:
            raise ValueError(f"unsupported top-level code at line {node.lineno}")
        choices[node.name] = (node.body[0] if module else node, module)
    if len(choices) > 1:
        raise ValueError("isolate one entry in a standalone file")
    if entry is None and len(choices) == 1:
        entry = next(iter(choices))
    if entry not in choices:
        raise ValueError(f"choose --entry from {list(choices)}")
    fn, module = choices[entry]
    args = fn.args
    names = [a.arg for a in args.args][int(module):]
    if (fn.decorator_list or not names or args.defaults or args.posonlyargs
            or args.kwonlyargs or args.vararg or args.kwarg or not isinstance(fn.body[-1], ast.Return)):
        raise ValueError("isolate one entry with positional tensor parameters and one return")
    occupied = {"torch", "nn", "F", "op", "_ka_region", "triton", "tl", "libdevice"}
    if entry in {"_prepare", "_launch"} or entry.startswith("_ka_"):
        raise ValueError("entry identifier conflicts with generated kernel")
    bound = set(names)
    blocks = []
    for i, stmt in enumerate(fn.body):
        target = None
        if i < len(fn.body)-1:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise ValueError(f"expected single assignment at line {stmt.lineno}")
            target = stmt.targets[0].id
            if target in bound:
                raise ValueError(f"reassignment at line {stmt.lineno}")
        deps = []
        library = False
        if stmt.value is None:
            raise ValueError("expected one tensor return")
        for n in ast.walk(stmt.value):
            if isinstance(n, ast.Name):
                if n.id in bound:
                    deps.append(n.id)
                elif n.id not in {"torch", "F"}:
                    raise ValueError(f"external dependency {n.id}")
            elif isinstance(n, ast.Call):
                if not isinstance(n.func, ast.Attribute) or n.func.attr not in CALLS:
                    raise ValueError(f"unsupported call at line {n.lineno}")
                if n.func.attr in ("relu", "silu") and len(n.args) > 1:
                    raise ValueError(f"positional inplace argument at line {n.lineno}")
                library |= n.func.attr in LIBRARY
            elif isinstance(n, ast.MatMult):
                library = True
            elif isinstance(n, ast.keyword) and n.arg in (None, "out", "inplace"):
                raise ValueError("mutation or dynamic arguments")
            elif not isinstance(n, (ast.Attribute, ast.Load, ast.keyword, ast.Constant, ast.BinOp, ast.operator,
                                    ast.UnaryOp, ast.USub)):
                raise ValueError(f"unsupported expression at line {stmt.lineno}")
        if target:
            bound.add(target)
        if bound & occupied or entry in occupied - {"op"} or blocks and blocks[-1]["end"] >= stmt.lineno:
            raise ValueError("conflicting identifiers or overlapping statement lines")
        blocks.append(dict(target=target, uses=list(dict.fromkeys(deps)), start=stmt.lineno,
                           end=stmt.end_lineno, library=library))
    return dict(entry=entry, module=module, names=names, blocks=blocks), fn.body


def groups(blocks):
    # Split at library calls and disconnected components. Never cut an expression.
    start = 0
    defined = set()
    for i, b in enumerate(blocks):
        if defined and (b["library"] or not defined.intersection(b["uses"])):
            yield start, i
            start, defined = i, set()
        if b["library"]:
            yield i, i+1
            start = i+1
        else:
            defined.add(b["target"])
    if defined:
        yield start, len(blocks)


def extract(body, row):
    first, end = row["span"]
    outputs = row["output"]
    prefix = function(row["parameters"], [*body[:first], ast.Return(ast.Tuple(
        [ast.Name(x, ast.Load()) for x in row["inputs"]], ast.Load()))])
    tail = [ast.Return(ast.Name(outputs, ast.Load()))] if outputs else []
    return prefix, function(row["inputs"], body[first:end] + tail)


def analyze(spec, body, profile):
    graph = profile["graph"]
    if "reason" in graph:
        raise ValueError(graph["reason"])
    nodes, values = graph["nodes"], graph["values"]
    blocks = spec["blocks"]
    refs = {name: f"i{i}" for i, name in enumerate(spec["names"])}
    activities = profile["activities"]
    hot = []
    for i, j in groups(blocks):
        part = blocks[i:j]
        lines = range(part[0]["start"], part[-1]["end"]+1)
        group = [n for n in nodes if n["line"] in lines]
        ids = [n["id"] for n in group]
        events = {k for r in profile["rows"] if r["node"] in ids for k in r["activity_ids"]}
        time = sum(activities[k]["duration_us"] for k in sorted(events))/profile["repeats"]
        inside = {v for n in group for v in n["outputs"]}
        needed = {v for n in group for v in references(n["arguments"])} - inside
        outside = set(references(graph["returns"]))
        for n in nodes:
            if n["id"] not in ids:
                outside.update(references(n["arguments"]))
        produced = [b["target"] for b in part]
        deps = sorted({x for b in part for x in b["uses"]} - set(produced))
        external = [refs.get(x) for x in deps]
        last = group[-1]["outputs"] if group else []
        row = dict(span=[i, j], lines=[lines.start, lines.stop-1], inputs=deps, parameters=spec["names"],
                   output=produced[-1], internal=produced[:-1], nodes=ids, external=external,
                   escapes=sorted(inside & outside), activity_us=time, kernels=sum(
                       activities[k]["kind"] == "kernel" for k in events)/profile["repeats"])
        hot.append(row)
        if part[0]["library"]:
            row["skip"] = "library boundary"
        elif not time or profile["limitation"]:
            row["skip"] = "incomplete activity"
        elif (len(last) != 1 or inside & outside != set(last) or needed != set(external)
              or any(x in b["uses"] for x in produced[:-1] for b in blocks[j:])):
            row["skip"] = "shared, escaping or unresolved intermediate"
        else:
            mapping = {x: f"i{k}" for k, x in enumerate(external)}
            sub = deepcopy(group)
            for n in sub:
                for a in n["arguments"][0]:
                    if isinstance(a, dict) and a.get("ref") in mapping:
                        a["ref"] = mapping[a["ref"]]
            cut = dict(inputs=[{"ref": x} for x in mapping.values()], nodes=sub, returns={"ref": last[0]},
                       values={mapping.get(x, x): dict(values[x], storage=mapping.get(values[x]["storage"],
                                                                                     values[x]["storage"]))
                               for x in sorted(needed | inside)})
            config = reduction.CONFIG if any(n["operator"] in reduction.REDUCTIONS for n in group) else fusion.SCHEDULED
            try:
                program = fusion.lower(extract(body, row)[1], "op", cut, config=config)
            except ValueError as exc:
                row["skip"] = str(exc)
            else:
                row["strategy"] = "row" if "anchor" in program else "pointwise"
        if produced[-1] and len(last) == 1:
            refs[produced[-1]] = last[0]
    hot.sort(key=lambda r: -r["activity_us"])
    return hot


def splice(source, row, candidate):
    lines = source.splitlines(keepends=True)
    first, last = row["lines"]
    indent = lines[first-1][:len(lines[first-1])-len(lines[first-1].lstrip())]
    lhs = row["output"]+" = " if row["output"] else "return "
    if lines[first-1].lstrip().startswith("def "):
        offset = parse(source)[1][0].col_offset
        indent = lines[first-1].encode()[:offset].decode()
    lines[first-1:last] = [indent + lhs + "_ka_region(" + ", ".join(row["inputs"]) + ")\n"]
    return "".join(lines) + "\n" + candidate.replace("def op(", "def _ka_region(", 1)


def ranked(rows, profile):
    """Display legal cuts separately from hotspots. Never add overlapping intervals."""
    nodes = {n["id"]: n["operator"] for n in profile["graph"]["nodes"]}
    values = profile["graph"]["values"]
    total = sum(a["duration_us"] for a in profile["activities"]) / profile["repeats"]
    return [
        dict(lines=r["lines"], id=fingerprint([r["nodes"], r["lines"], r["external"]])[:16],
             operations=[nodes[k] for k in r["nodes"]], strategy=r["strategy"],
             inputs={name: values[key] for name, key in zip(r["inputs"], r["external"], strict=True)},
             output=values[r["escapes"][0]], calls_per_entry=1, trace_repeats=profile["repeats"],
             activity_share=r["activity_us"]/total, activity_us=r["activity_us"],
             risk="reduction order and broadcast" if r["strategy"] == "row" else "cast and rounding boundaries")
        for r in rows if "strategy" in r
    ]
