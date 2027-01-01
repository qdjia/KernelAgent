"""Legal implementations for a verified, single-output graph cut."""
import ast
import math
import re

from kernelagent.analysis import graph, regions, semantics
from kernelagent.benchmarking.reliability import POLICY
from kernelagent.optimization import fusion, reduction
from kernelagent.optimization.native import native_candidate
from kernelagent.runtime.inductor import direct_unavailable, unavailable


def weighted(code, program):
    """Move a final FP32 feature multiply into the library's optional weight slot."""
    module = ast.parse(code)
    expr = module.body[-1].body[0].value
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
        return
    weight, call = expr.left, expr.right
    if isinstance(weight, ast.Call):
        call, weight = weight, call
    if (isinstance(weight, ast.Name) and isinstance(call, ast.Call)
            and ast.unparse(call.func) == "torch.nn.functional.rms_norm"
            and set(program["dtypes"]) == {"float32"}
            and program["scopes"][program["arguments"].index(weight.id)] == "feature"):
        call.keywords.append(ast.keyword(arg="weight", value=weight))
        module.body[-1].body[0].value = call
        return ast.unparse(module) + "\n"


def opportunities(plan, profile):
    spec, body, text, origins = regions.parse(plan["source"], plan["entry"], normalize=True)
    analysis = graph.analyze(profile, dict(name="visible", args=plan["inputs"]["visible"]), [], text.splitlines())
    semantic = plan.get("version", 0) >= 13
    programs = {}
    rows = regions.analyze(spec, body, profile, programs=programs, semantic=semantic)
    if semantic:
        nodes = {n["id"]: n for n in profile["graph"]["nodes"]}
        for row in rows:
            row["semantics"] = semantics.describe(row, nodes, profile["graph"]["values"], analysis["values"])
    facts = iter(regions.ranked(rows, profile))
    env = plan["environment"]
    choices = {}
    for row in rows:
        start, end = row["span"]
        row["source_lines"] = [min(i for i, _ in origins[start:end]), max(j for _, j in origins[start:end])]
        if "strategy" not in row:
            continue
        fact, program = next(facts), programs[start]
        prefix, code = regions.extract(body, row)
        native = native_candidate(code, program, {})
        routes = {}
        if native:
            routes["native"] = native["edits"][0][2]
        if not direct_unavailable(env):
            routes["triton"] = fusion.emit(program)
        if not unavailable(env):
            routes["inductor"] = code
        if ("triton" in routes and plan.get("version") == 6 and "anchor" in program
                and program["scopes"][-1] == "element"
                and all(s == "element" for s in program["scopes"][:len(program["arguments"])])):
            routes["tile2"] = fusion.emit(dict(program, tile_rows=2))
        if not routes:
            row["skip"] = "no available backend"
            continue
        extra = weighted(routes["native"], program) if native else None
        # A proxy for work replaceable by one launch, not a predicted speedup.
        launches = row["kernels"]
        key = row["id"] = fact["id"]
        fact.update(source_lines=row["source_lines"], kernels=launches,
                    elements=math.prod(fact["output"]["shape"]), routes=list(routes),
                    expression=code, can_fold_weight=bool(extra))
        if plan.get("version", 0) >= 7:
            fact.update(nodes=row["nodes"], dependencies=program["steps"], precision=program["config"]["precision"])
            if "triton" in routes and "anchor" in program:
                fact.update(tiles=reduction.tile_sizes(program), axis=program["axis"], roles=program["scopes"],
                            block=program["visible"]["block"])
        if semantic:
            fact.update(semantics.hypothesis(row, fact, 12 * plan["timing"]["rounds"] * (1 + POLICY["repeats"])))
        else:
            fact["priority"] = row["activity_us"] * (1 - .5 / max(1, launches))
        choices[key] = dict(row=row, fact=fact, routes=routes, program=program, prefix=prefix, weighted=extra)
    order = sorted(choices, key=lambda k: (-choices[k]["fact"]["priority"], k))
    if semantic:
        for rank, key in enumerate(order, 1):
            cut = choices[key]
            cut["row"].update(rank=rank, priority=cut["fact"]["priority"])
            if rank > 3:
                cut["row"]["skip"] = "outside top three by observed activity, traffic and reduction risk"
    return rows, {k: choices[k] for k in order[:3]}, text


def implementation(cut, action):
    route = action["route"]
    if route == "weighted":
        return cut["weighted"], None
    if route in ("launch", "triton", "tile2", "tile"):
        p = cut["program"]
        if route == "tile2":
            p = dict(p, tile_rows=2)
        if route == "tile":
            if action["rows"] not in cut["fact"]["tiles"]:
                raise ValueError("unsupported row tile")
            p = dict(p, tile_rows=action["rows"])
        if route in ("launch", "tile"):
            if "anchor" not in p:
                p = dict(p, config=dict(p["config"], block=action["block"]))
            if action["warps"] != 4:
                p = dict(p, warps=action["warps"])
        return fusion.emit(p), "_ka_" + fusion.program_key(p)
    return cut["routes"][route], None


def splice(text, edits):
    """Apply edits in reverse order. Private helper and JIT names are per cut."""
    lines = text.splitlines(keepends=True)
    helpers = []
    last = len(lines) + 1
    for cut, action in sorted(edits, key=lambda e: e[0]["row"]["lines"], reverse=True):
        row = cut["row"]
        first, end = row["lines"]
        if end >= last:
            raise ValueError("overlapping regions")
        last = first
        code, kernel = implementation(cut, action)
        name = "_ka_cut_" + row["id"]
        if name in text or kernel and (kernel in text or any(kernel in block for block in helpers)):
            raise ValueError("generated identifier collision")
        code = re.sub(r"\b(_prepare|_launch)\b", lambda m: name + m[0], code)
        code = code.replace("def op(", f"def {name}(", 1)
        if action["route"] == "inductor":
            code += f"\n{name} = torch.compile({name}, fullgraph=True, dynamic=False)\n"
        helpers.append(code)
        indent = lines[first-1][:len(lines[first-1])-len(lines[first-1].lstrip())]
        lhs = row["output"]+" = " if row["output"] else "return "
        lines[first-1:end] = [indent + lhs + name + "(" + ", ".join(row["inputs"]) + ")\n"]
    return "".join(lines) + "\n" + "\n".join(helpers)
