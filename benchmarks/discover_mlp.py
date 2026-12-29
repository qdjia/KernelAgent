"""Real, pinned SmolLM2 MLP. Expose weights as arguments, no modification to Transformers."""
import argparse
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

from benchmarks.real_workload import PROMPTS, generate
from kernelagent.runtime.program import entry_costs
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.runtime.trials import cached, read_checkpoint
from kernelagent.capture.attention_capture import MODEL, REVISION, load_smol
from kernelagent.runtime.inputs import load_entry
from kernelagent.agent.discovery import TIMING, rebuild, run, verify
from kernelagent.studies.model_transfer import LAYER

SOURCE = """import torch
import torch.nn.functional as F


class Block(torch.nn.Module):
    def forward(self, hidden, gate, up, down):
        a = F.linear(hidden, gate)
        b = F.linear(hidden, up)
        y = F.silu(a) * b
        return F.linear(y, down)
"""


# The full FP32 post-attention branch, including its residual. Keep the same projections.
BRANCH = SOURCE.replace("hidden, gate, up, down):", """x, weight, gate, up, down):
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden = weight * (x * torch.rsqrt(variance + {epsilon}))""").replace(
    "return F.linear(y, down)", "projected = F.linear(y, down)\n        return x + projected")


FINAL = """import torch

def apply(x, scale):
    x2 = x.square()
    var = x2.mean(-1, keepdim=True)
    inv = torch.rsqrt(var + {epsilon})
    return (x * inv) * scale
"""


def capture(assets, branch, final=False, layer_index=LAYER):
    import torch

    model, tokenizer, hashes, version = load_smol(assets, REVISION, layer_index, "float32")
    layer = model.model.layers[layer_index]
    mlp = layer.mlp
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    if branch or final:
        norm = model.model.norm if final else layer.post_attention_layernorm
        weights = (norm.weight, *weights)
    source = BRANCH.format(epsilon=norm.variance_epsilon) if branch else SOURCE
    if final:
        source = FINAL.format(epsilon=norm.variance_epsilon)
        weights = (norm.weight,)
        adapter = load_entry(source, "<adapter>", "apply")
    else:
        adapter = load_entry(source, "<adapter>", "Block")().eval()
    rows = {"prefill": [], "decode": []}
    with ExitStack() as hooks:
        hooks.enter_context((norm if branch or final else mlp).register_forward_pre_hook(
            lambda m, args: inputs.append(args[0])))
        hooks.enter_context((norm if final else layer if branch else mlp).register_forward_hook(
            lambda m, args, y: outputs.append(y)))
        for prompt in PROMPTS:
            inputs, outputs = [], []
            generate(model, tokenizer, prompt)
            for label, (x, y) in zip(rows, zip(inputs[:2], outputs[:2], strict=True), strict=True):
                args = (x.flatten(0, 1), *weights)
                torch.testing.assert_close(adapter(*args).view_as(y), y, rtol=0, atol=0)
                rows[label].append(args)
    return source, rows, dict(model=MODEL, revision=REVISION, assets=hashes, transformers=version, layer="model.norm" if final else layer_index,
                      prompts=PROMPTS, attention=model.config._attn_implementation, adapter="bitwise verified")


CASES = ("branch", "mlp", "last")
MODES = ("local", "selection", "feedback")


def experiment(root, assets, task, phase, mode):
    import torch

    with torch.no_grad(), execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
        source, rows, origin = capture(assets, task == "branch", task == "last")
    run(root/mode, source, captured=rows[phase], origin=dict(origin, phase=phase),
        agent=mode, reference=root/"local" if mode != "local" else None)


def study(args):
    # Six tasks, two authorized modes, at most three non-retried calls each.
    design = dict(sources=[SOURCE, BRANCH, FINAL], prompts=list(PROMPTS), revision=REVISION,
                  modes=list(MODES), tasks=list(CASES), slots=3, pair_budget=126, expected_calls=100000)
    if args.live and not args.assets:
        raise ValueError("--live requires --assets")
    path = args.root/"design.json"
    if args.assets:
        cached(path, fingerprint(design), lambda: design)
    if read_checkpoint(path) != design:
        raise ValueError("workload design changed")
    model = None
    results = {mode: [] for mode in MODES}
    for task in CASES:
        for phase in ("prefill", "decode"):
            root = args.root/task/phase
            reference = None
            for mode in MODES if not args.assets or args.live else ("local",):
                folder = root/mode
                if args.assets and not (folder/"region.json").exists():
                    with get_context("spawn").Pool(1) as pool:
                        pool.apply(experiment, (root, args.assets, task, phase, mode))
                r = verify(folder)
                plan = read_checkpoint(folder/"plan.json")
                origin = plan["origin"]
                expected_source = {"branch": BRANCH, "last": FINAL, "mlp": SOURCE}[task].format(epsilon=1e-5)
                if (plan["source"] != expected_source or plan["timing"] != TIMING or origin["model"] != MODEL
                        or origin["revision"] != REVISION or origin["prompts"] != design["prompts"]
                        or origin["layer"] != ("model.norm" if task == "last" else LAYER)):
                    raise ValueError("run does not match the pinned workload")
                common = dict(plan, agent="local", model=None)
                profile = read_checkpoint(folder/"profile.json", fingerprint(plan))
                reference = reference or (common, profile)
                if mode != "local":
                    model = model or plan["model"]
                if ((common, profile) != reference or plan["agent"] != mode or plan["model"] != model and mode != "local"
                        or plan["limit"] != design["slots"] or plan["budget"] != design["pair_budget"]
                        or plan["expected_calls"] != design["expected_calls"] or plan["origin"]["phase"] != phase
                        or any(a["source"] != "real_api" for a in r["calls"])):
                    raise ValueError("different inputs, profile or policy")
                results[mode].append(r)
                if r["recommended"]:
                    winner = next(t for t in r["trials"] if t["id"] == r["selected"])
                    for scene, cost in entry_costs(winner, r["deployment"], plan["expected_calls"]).items():
                        print(task, phase, mode, scene, "break_even_calls", cost["break_even_calls"],
                              "deployment_ratio", round(cost["baseline_total_ms"]/cost["candidate_total_ms"], 4))
                print(task, phase, mode, len(r["regions"]), r["reason"], r["used_pairs"], r["costs"]["model_calls"],
                      r["costs"]["tokens"].get("total_tokens", 0), r["elapsed_ms"] and round(r["elapsed_ms"]), flush=True)
    for mode, runs in results.items():
        if not runs:
            continue
        trials = [t for r in runs for t in r["trials"]]
        steps = [v for t in trials for group in ("local", "entry") for v in t.get(group, {}).values()]
        elapsed = [r["elapsed_ms"] for r in runs]
        calls = [a for r in runs for a in r["calls"]]
        new = [t for t in trials if t.get("action", {}).get("route") in ("weighted", "launch")]
        print(mode, dict(tasks=len(runs), recommended=sum(r["recommended"] for r in runs),
                         attempts=len(trials), pairs=sum(v["pairs"] for v in steps),
                         gpu_pair_ms=round(sum(v["gpu_ms"] for v in steps)),
                         search_ms=None if None in elapsed else round(sum(elapsed)),
                         generated=len(new), generated_correct=sum(t["local"]["visible"]["check"]["passed"] for t in new),
                         validated=sum(a["status"] == "validated" for a in calls),
                         requests=sum(r["costs"]["model_calls"] for r in runs),
                         model_ms=round(sum(r["costs"]["model_ms"] for r in runs)),
                         tokens=sum(r["costs"]["tokens"].get("total_tokens", 0) for r in runs)))


def confirm(root, assets):
    import torch

    with torch.no_grad(), execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
        for task in CASES:
            for phase in ("prefill", "decode"):
                for mode in MODES:
                    folder = root/task/phase/mode
                    if not verify(folder)["recommended"]:
                        continue
                    _, rows, _ = capture(assets, task == "branch", task == "last")
                    result = rebuild(folder, rows[phase])
                    if "failure" in result:
                        raise ValueError(result)
                    print(task, phase, mode, result["checks"])


def stability(root, assets):
    """Blocked crossover on the same real Decode activation, including an identity control."""
    import time
    from kernelagent.agent.search import baseline_drift, score
    from kernelagent.runtime.program import entry, metadata
    from kernelagent.runtime.trials import measure_pairs, freeze_text

    if assets:
        source, rows, _ = capture(assets, False, True)
        args = rows["decode"][0]
        freeze_text(root/"original.py", source)
        baseline = entry(root/"original.py", dict(entry="apply", module=False))
        import torch
        functions = dict(native=lambda x,w: torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-5)*w,
                         weighted=lambda x,w: torch.nn.functional.rms_norm(x, (x.shape[-1],), w, 1e-5),
                         identity=baseline)
        for fn in functions.values():
            torch.testing.assert_close(fn(*args), baseline(*args), rtol=.001, atol=.0001)
    else:
        args = ()
    spec = dict(delay_s=1, extra=[0,1024], timing=TIMING, routes=["native","weighted","identity"], repeats=3)
    path = root/"control.json"
    if assets:
        cached(path, fingerprint(spec), lambda: metadata(args))
    binding = fingerprint([spec, read_checkpoint(path, fingerprint(spec))])
    for i in range(spec["repeats"]):
        order = spec["routes"][i:] + spec["routes"][:i]
        for extra in spec["extra"][::(-1)**i]:
            trials, ratios = [], {}
            for name in order:
                key = f"{i}-{extra}-{name}"
                folder = root/key
                def measure():
                    start = time.perf_counter()
                    time.sleep(spec["delay_s"])
                    for _ in range(extra):
                        baseline(*args)
                    torch.cuda.synchronize()
                    return (time.perf_counter()-start)*1000
                wait = folder/"wait.json"
                token = fingerprint([binding, key])
                if assets:
                    cached(wait, token, measure)
                delay = read_checkpoint(wait, token)
                row = measure_pairs(folder, "visible", dict(baseline=baseline,candidate=functions[name]) if assets else {},
                                    args, TIMING, token, lambda *_: None, binding=dict(candidate_id=key, interval={}),
                                    quality=True, replay=not assets)
                trials.append(dict(measurements={"visible":row}))
                value, reason = score({"visible":{"passed":True}}, trials[-1]["measurements"])
                if value:
                    ratios[name] = value
                print(key, round(row["threshold_ms"]*1000,2), round(row["speedup"],2), reason,
                      round(sum(p["gpu_wall_ms"] for p in row["pairs"])), round(delay))
            print(i, extra, "drift", baseline_drift(trials), "rank", sorted(ratios,key=ratios.get,reverse=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--branch", action="store_true", help="include post-attention normalization and skip connection")
    parser.add_argument("--study", action="store_true", help="compare the three region policies")
    parser.add_argument("--live", action="store_true", help="authorize model decisions in the study")
    parser.add_argument("--rebuild", action="store_true", help="recheck the published study entries on fresh captures")
    parser.add_argument("--stability", action="store_true")
    args = parser.parse_args()
    if args.stability:
        if args.assets:
            import torch
            with torch.no_grad(), execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
                stability(args.root, args.assets)
        else:
            stability(args.root, None)
        raise SystemExit
    if args.rebuild:
        if not args.assets or args.live or args.study:
            parser.error("--rebuild requires --assets only")
        confirm(args.root, args.assets)
        raise SystemExit
    if args.study:
        study(args)
        raise SystemExit
    if args.live:
        parser.error("--live requires --study")
    if args.assets:
        import torch
        with torch.no_grad(), execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
            source, rows, origin = capture(args.assets, args.branch)
    for phase in ("prefill", "decode"):
        root = args.root/phase
        if args.assets:
            run(root, source, captured=rows[phase], origin=dict(origin, phase=phase))
        print(phase, verify(root))
