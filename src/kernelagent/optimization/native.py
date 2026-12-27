"""Library substitutions for verified last-axis row programs (no GPU imports)."""
from hashlib import sha256

from kernelagent.optimization.generation import ast_id


def native_candidate(source, program, original, *, legacy=False):
    """Use the same normalized operands and cast boundaries as row fusion."""
    stages = program.get("reductions")
    if not stages or program["axis"] != 1 or any(s["cast"] for s in stages):
        return
    names = program["arguments"]
    if "torch" in names or program["entry"] == "torch":
        return
    steps = program["steps"]
    offset = len(names)
    refs = {f"v{i}": name for i, name in enumerate(names)}
    start = stages[0]["output"]
    op = stages[0]["op"]
    # The core must be an exact FP32 chain. Preserve affine preprocessing,
    # explicit casts and final weighting as part of the timed entry.
    if op == "amax":
        kind = "softmax"
        x = f"v{stages[0]['operand']}"
        expected = [("amax", [x]), ("sub", [x, f"v{start}"]), ("exp", [f"v{start+1}"]),
                    ("sum", [f"v{start+2}"]), ("div", [f"v{start+2}", f"v{start+3}"])]
    elif op == "mean":
        kind = "rms_norm"
        start -= 1
        if start < offset or start + 5 > offset + len(steps):
            return
        x = steps[start-offset][1][0]
        args = steps[start-offset+2][1]
        if len(args) != 2 or not isinstance(args[1], (int, float)) or args[1] <= 0:
            return
        eps = args[1]
        expected = [("mul", [x, x]), ("mean", [f"v{start}"]), ("add", [f"v{start+1}", eps]),
                    ("rsqrt", [f"v{start+2}"]), ("mul", [x, f"v{start+3}"])]
    else:
        return
    types = program["dtypes"] + [step[2] for step in steps]
    if (not isinstance(x, str) or types[int(x[1:])] != "float32"
            or steps[start-offset:start-offset+5] != [[name, args, "float32"] for name, args in expected]):
        return
    width = names[program["anchor"]]
    for i, (name, args, dtype) in enumerate(steps, offset):
        if start <= i < start + 4:
            continue
        if i == start + 4:
            value = refs[x]
            expr = (f"torch.softmax({value}, dim=-1)" if kind == "softmax" else
                    f"torch.nn.functional.rms_norm({value}, ({value if legacy else width}.shape[-1],), eps={eps!r})")
        elif any(isinstance(v, str) and v not in refs for v in args):
            return  # An intermediate inside the replaced region escapes.
        elif name == "_to_copy":
            expr = f"{refs[args[0]]}.to(torch.{dtype})"
        elif name in ("add", "sub", "mul", "div"):
            left, right = (refs.get(v, repr(v)) for v in args)
            symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[name]
            expr = f"({left} {symbol} {right})"
        else:
            return
        # Bound source expansion for shared subexpressions.
        if len(expr) > 4096:
            return
        refs[f"v{i}"] = expr
    code = f"import torch\n\ndef {program['entry']}({', '.join(names)}):\n    return {expr}\n"
    return dict(original, id="native-" + kind, strategy="native_" + kind, origin="local_generation",
                direct_inputs=False, edits=[[0, len(source.encode()), code]], ast_sha256=ast_id(code),
                source_sha256=sha256(code.encode()).hexdigest(),
                hypothesis="Use a native last-axis reduction without custom compilation",
                risk="Check FP32 reduction order, rounding, broadcasts and output layout")
