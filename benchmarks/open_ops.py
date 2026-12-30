"""Small public adaptations, synthetic probes and captured entries. No leaderboard equivalence."""
import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import geometric_mean

from benchmarks.discover_mlp import BRANCH, LAYER, capture
from kernelagent.agent.decision import call_metrics
from kernelagent.agent.discovery import GPU, SCENES, TIMING, rebuild, run, verify
from kernelagent.agent.model_api import model_settings
from kernelagent.agent.regions import choose
from kernelagent.analysis.regions import parse
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.evidence.portfolio import sha256
from kernelagent.runtime.program import entry_costs, verified_rebuild
from kernelagent.runtime.inputs import inputs_for, load_entry
from kernelagent.runtime.trials import cached, read_checkpoint

KB = "https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/"
HF = "https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/activations.py"
TV = "https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/resnet.py"
VISION = "import torch\ndef join(skip, path):\n    return torch.relu(path + skip)\n"
# Name, split, depth, tensor count and public formula. Widths and seeds are frozen below.
TASKS = [
    ("swish", "dev", 1, 1, "t * torch.sigmoid(t)"),
    ("library", "dev", 1, 1, "torch.softmax(t, dim=1)"),
    ("affine", "dev", 3, 3, "torch.relu(t + u) * v"),
    ("sharing", "dev", 1, 1, "s=t.sigmoid()\n    z=s*t\n    return z @ s.transpose(0, 1)"),
    ("mutation", "dev", 1, 1, "t.add_(1)"),
    ("center", "validation", 3, 2, "(t-t.mean(-1, True))*u"),
    ("gelu", "validation", 1, 2, "torch.nn.functional.gelu(t + u)"),
    ("dynamic", "validation", 1, 1, "t if t.sum()>0 else -t"),
    ("view", "held", 1, 1, "t.transpose(0, 1)"),
    ("rescale", "held", 1, 2, "torch.sigmoid(u-t) * (u+t)"),
    ("quick", "held", 3, 1, "t * torch.sigmoid(1.702*t)"),
    ("scaled", "held", 3, 1, "s=t*0.125\n    e=torch.exp(s-s.amax(-1, True))\n    return e/e.sum(-1, True)"),
    ("vision", "held", 3, 0, VISION),
    ("branch", "validation", 3, 0, BRANCH.format(epsilon=1e-5)),
]
ONLINE = ("quick", "scaled", "vision", "branch")
NEGATIVE = ("mutation", "dynamic", "view", "sharing", "library")
SOURCES = dict(swish=KB+"25_Swish.py", library=KB+"23_Softmax.py", quick=HF, vision=TV,
               branch="SmolLM2-135M-Instruct@c134cb42e51e0d1f29041149173377c623c99b25")


def manifest():
    data = {}
    for name, split, slots, count, expr in TASKS:
        source = expr
        if count:
            body = expr if "\n" in expr else "return " + expr
            source = f"import torch\ndef compute({', '.join('tuv'[:count])}):\n    {body}\n"
        cases = []
        for i, scene in enumerate(SCENES):
            spec = dict(shape=[[512,1024], [257,768], [111,512]][i], dtype="float32", device="cuda")
            cases.append(dict(name=scene, args=[spec]*count, seed=90+i))
        data[name] = dict(source=source, split=split, slots=slots, pairs=126 if slots == 3 else 9,
                          upstream=SOURCES.get(name, "synthetic"), cases=cases if count else None,
                          online=name in ONLINE, negative=name in NEGATIVE)
    return dict(tasks=data, timing=TIMING, calls=100000)


def resnet(assets, layer=2):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18

    image, weights = assets/"dog.jpg", assets/"resnet18-f37072fd.pth"
    if torchvision.__version__.split("+")[0] != "0.26.0":
        raise ValueError("requires torchvision 0.26.0")
    model = resnet18()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    block = getattr(model.eval().cuda(),f"layer{layer}")[0]
    values = []
    def record(module, args, out):
        values.append(out.clone())
    block.bn2.register_forward_hook(record)
    block.downsample.register_forward_hook(record)
    block.register_forward_hook(record)
    x = ResNet18_Weights.IMAGENET1K_V1.transforms()(Image.open(image).convert("RGB"))
    adapter = load_entry(VISION, "<join>", "join")
    rows = []
    for view in (x, x.flip(-1), x.flip(-2)):
        values.clear()
        model(view.unsqueeze(0).cuda())
        path, skip, out = values
        torch.testing.assert_close(adapter(skip, path), out, rtol=0, atol=0)
        rows.append((skip, path))
    return rows, dict(model="ResNet18", version=torchvision.__version__, weights=sha256(weights),
                      image=sha256(image), views=["original","horizontal","vertical"], layer=f"layer{layer}.0 residual")


def samples(task, assets):
    import torch

    if task["cases"]:
        settings = dict(TIMING, scenarios=task["cases"][:2], final=task["cases"][2])
        if task["upstream"] == HF:
            from transformers.activations import QuickGELUActivation
            op = load_entry(task["source"], "<quick>", "compute")
            for case in task["cases"]:
                args, _ = inputs_for(case)
                torch.testing.assert_close(op(*args), QuickGELUActivation()(*args), rtol=0, atol=0)
        return dict(settings=settings)
    if task["source"] == VISION:
        rows, origin = resnet(assets, task.get("layer",2))
    else:
        source, captured, origin = capture(assets/"smol", True, layer_index=task.get("layer", LAYER))
        if source != task["source"]:
            raise ValueError("SmolLM2 source mismatch")
        rows = captured["prefill"]
    return dict(captured=rows, origin=origin)


def collect(root, task, mode, assets, reference, memory):
    import torch

    with torch.no_grad(), execution_lock(GPU):
        data = samples(task, assets)
    r = run(root, task["source"], **data, agent=mode, limit=task["slots"], pair_budget=task["pairs"],
            reference=reference, memory=memory, version=5)
    if r["recommended"]:
        with execution_lock(GPU):
            cached(root/"recheck.json", fingerprint(r), lambda: rebuild(root, data.get("captured")))


def execute(path, task, mode, assets, *, reference=None, memory=None):
    if (path/"region.json").exists() and ((path/"recheck.json").exists() or not verify(path)["recommended"]):
        return
    print("collect", path, flush=True)
    with get_context("spawn").Pool(1) as pool:
        pool.apply(collect, (path, task, mode, assets, reference, memory))


def frozen(folder, plan, result, model, replay):
    # Only arms with frozen Visible results may be queried. Never substitute a different arm.
    if not replay:
        folder.mkdir(exist_ok=True)
    records = result["public"]
    cuts = {}
    for step in records:
        key = step["action"]["id"]
        fact = next(r for r in result["regions"] if r["id"] == key)
        cuts.setdefault(key, dict(fact=fact, routes=[]))["routes"].append(step["action"]["route"])
    history, calls = [], []
    request = dict(plan, model=model, agent="selection", fixed=fingerprint(records))
    for _ in records:
        action = choose(folder, request, cuts, history, calls, plan["budget"]-sum(
            h["local"]["pairs"]+h.get("entry",{}).get("pairs",0) for h in history), replay)
        if action["route"] == "stop":
            break
        history.append(next(s for s in records if s["action"] == action))
    if replay and len(list(folder.glob('decision-*.json'))) != len(calls):
        raise ValueError('unexpected fixed evidence request')
    return history, calls


def metrics(r):
    trials = r["trials"]
    steps = [v for t in trials for phase in ("local","entry") for v in t.get(phase, {}).values()]
    local = [t["local"]["visible"] for t in trials if "local" in t]
    entry = [t["entry"]["visible"] for t in trials if t["entry"]]
    actions = r["decisions"]
    unstable = [(phase,scene) for t in trials for phase in ("local","entry")
                for scene,v in t.get(phase,{}).items() if v["outcome"] == "measurement_unstable"]
    terminal = r["reason"] == "global_instability"
    costs = r["costs"]
    novel = {a["candidate"] for a in actions if a["source"] == "generated"}
    # Older memory runs only sealed the pre-memory default. Its counterfactual is unknown.
    unknown = "experience" in r and any("effective" not in a and "legal" in a for a in actions)
    return dict(tasks=1, supported=1, changed=int(not unknown and any(a["changed"] for a in actions)),
                attribution_unknown=int(unknown), changed_wins=0, direct_wins=0, fallback_wins=0,
                revision_wins=0, rebuilt=0, unstable_local=unstable.count(("local","visible")),
                unstable_entry=unstable.count(("entry","visible")),
                unstable_selection=sum(scene=="selection" for _,scene in unstable),
                unstable_terminal=int(terminal), recovered=int(bool(unstable) and r["recommended"]),
                requests=costs["model_calls"], tokens=costs["tokens"].get("total_tokens",0), model_ms=costs["model_ms"],
                total_ms=r.get("total_ms") or 0, missing_total=int(r.get("total_ms") is None),
                environment_failed=int(any(v["outcome"] == "environment_unavailable" for v in steps)),
                novel=len(novel), novel_wins=0,
                revisions=sum(a["relation"] == "revision" for a in actions),
                fallbacks=sum(a["source"] == "fallback" for a in actions),
                stops=sum(a["source"] == "stop" for a in actions),  regions=len(r["regions"]), discovered=int(bool(r["regions"])),
                generated_tasks=int(bool(trials)), generated=len(local), joint_trials=len(trials)-len(local), attempted=len(trials),
                correct=sum(v["check"]["passed"] for v in local),
                local_pass=sum(v["outcome"] == "passed" for v in local),
                joined=len(entry), entry_correct=sum(v["check"]["passed"] for v in entry),
                entry_pass=sum(v["outcome"] == "passed" for v in entry),
                recommended=int(r["recommended"]), unstable=int(bool(unstable)),
                pairs=r["used_pairs"], gpu_ms=sum(v["gpu_ms"] for v in steps),
                settle_ms=sum(v.get("settle_ms", 0) for v in steps), elapsed_known_ms=r["elapsed_ms"] or 0, missing_elapsed=int(r["elapsed_ms"] is None))


def deployment(target, r, counts, calls):
    """Return the worst amortized scene. No gain credited without a verified rebuild."""
    from math import floor

    if not r["recommended"]:
        return 1.0, None
    reply = read_checkpoint(target/"recheck.json", fingerprint(r))
    request = dict(identity=r["deployment"]["identity"], timing=TIMING)
    counts["rebuilt"] = int(verified_rebuild(request, reply))
    if not counts["rebuilt"]:
        return 1.0, None
    winner = next(a for a in r["decisions"] if a["candidate"] == r["selected"])
    changed = not counts["attribution_unknown"] and winner["changed"]
    counts.update(changed_wins=int(changed), fallback_wins=int(winner["source"] == "fallback"),
                  direct_wins=int(changed and winner["source"] in ("generated","selected")),
                  revision_wins=int(changed and winner["relation"] == "revision"),
                  novel_wins=int(changed and winner["source"] == "generated"))
    trial = next(t for t in r["trials"] if t["id"] == r["selected"])
    costs = entry_costs(trial, r["deployment"], calls)
    counts["steady_min"] = min(s["stats"]["speedup"] for s in trial["entry"].values())
    counts["startup_ms"] = max(c["extra_ms"] for c in costs.values())
    payback = None
    if r.get("total_ms") is not None:
        counts["net_ms"] = min(c["baseline_total_ms"] - c["candidate_total_ms"]
                               for c in costs.values()) - r["total_ms"]
        payback = max(floor((r["total_ms"] + costs[k]["extra_ms"]) /
                      (s["stats"]["baseline_ms"] - s["stats"]["candidate_ms"])) + 1
                      for k,s in trial["entry"].items())
    return min(v["baseline_total_ms"]/v["candidate_total_ms"] for v in costs.values()), payback


def report(totals, ratios):
    for name, counter in totals.items():
        counter = dict(counter)
        winners = ratios.get(name, [])
        if "supported" in counter:
            # These tasks ran the original on this device. Static rejections have no baseline.
            n = counter["supported"]
            counter.update(comparable=n, conditional_geomean=geometric_mean(winners) if winners else None,
                           all_geomean=geometric_mean(winners + [1.]*(n-len(winners))) if n else None)
        print(name, {k:round(v,4) if isinstance(v,float) else v for k,v in counter.items()})


def study(root, assets=None, live=False, split=None):
    design = manifest()
    path = root/"design.json"
    if assets:
        cached(path, fingerprint(design), lambda: design)
    if design != read_checkpoint(path):
        raise ValueError("task definitions changed")
    if live and not assets:
        raise ValueError("live requires assets")
    model_path = root/"model.json"
    if live:
        model = model_settings("planner")["planner_model"]
        if not model or cached(model_path, fingerprint(design), lambda: model)[0] != model:
            raise ValueError("missing or changed planner")
    if not model_path.exists() and any((root/n/m).exists() for n in ONLINE
                                        for m in ("feedback","fixed","selection")):
        raise ValueError("model manifest missing from online study")
    online = live or (not assets and model_path.exists())
    if online:
        model = read_checkpoint(model_path, fingerprint(design))
        print("planner", model)
    totals, ratios = {}, {}
    for name, task in design["tasks"].items():
        if split and task["split"] != split:
            continue
        folder = root/name
        try:
            parse(task["source"], normalize=True)
        except ValueError as e:
            if name not in NEGATIVE:
                raise
            print(name, "static rejection", e)
            totals.setdefault("all-local", Counter()).update(tasks=1)
            continue
        modes = ["local"]
        if task["online"] and online:
            modes += ["selection","feedback"] if ONLINE.index(name)%2 else ["feedback","selection"]
        common = None
        for mode in modes:
            target = folder/mode
            if assets:
                execute(target, task, mode, assets, reference=folder/"local" if mode != "local" else None)
            r = verify(target)
            plan = read_checkpoint(target/"plan.json")
            if (plan["source"] != task["source"] or plan["agent"] != mode or plan["limit"] != task["slots"]
                    or plan["budget"] != task["pairs"] or plan["timing"] != TIMING
                    or plan["expected_calls"] != design["calls"] or mode != "local" and plan["model"] != model):
                raise ValueError("different workload or policy")
            if task["cases"] and [*plan["origin"]["scenarios"], plan["origin"]["final"]] != task["cases"]:
                raise ValueError("different input specification")
            bound = dict(plan, agent=None, model=None), read_checkpoint(target/"profile.json", fingerprint(plan))
            common = common or bound
            if bound != common:
                raise ValueError("online workloads differ")
            labels = (["all-local"] if mode == "local" else []) + ([mode] if task["online"] else [])
            counts = metrics(r)
            if any(c["source"] != "real_api" for c in r["calls"]):
                raise ValueError("unverified model provider")
            winner = next((d["source"] for d in r["decisions"] if d["candidate"] and d["candidate"] == r.get("selected")), "-")
            print(name, mode, r["reason"], winner, [(d["source"],d["relation"]) for d in r["decisions"]], flush=True)
            if r["recommended"]:
                ratio, _ = deployment(target, r, counts, design["calls"])
                print("deployment", round(ratio,3), "rebuild", counts["rebuilt"])
                if counts["rebuilt"]:
                    for label in labels:
                        ratios.setdefault(label, []).append(ratio)
            counts["negative_wins"] = int(task["negative"] and counts["rebuilt"])
            for label in labels:
                totals.setdefault(label, Counter()).update(counts)
            if mode == "local" and task["online"] and online:
                seen, calls = frozen(folder/"fixed", plan, r, model, not live)
                if any(c["source"] != "real_api" for c in calls):
                    raise ValueError("unverified fixed model")
                cost = call_metrics(calls)
                ids = [s["candidate"] for s in seen]
                totals.setdefault("fixed", Counter()).update(tasks=1, requests=cost["model_calls"],
                    tokens=cost["tokens"].get("total_tokens",0), model_ms=cost["model_ms"],
                    fallbacks=sum(cost["fallbacks"].values()), covered=int(counts["rebuilt"] and r.get("selected") in ids),
                    winners=counts["rebuilt"], stopped=int(len(seen)<len(r["public"])))
                print(name, "fixed", ids, "of", [s["candidate"] for s in r["public"]],
                      "selected", r.get("selected"), cost["model_calls"], cost["tokens"].get("total_tokens",0),
                      round(cost["model_ms"]), flush=True)
    report(totals, ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path, help="collect with local assets, omit for offline replay")
    parser.add_argument("--split", choices=("dev","validation","held"))
    parser.add_argument("--live", action="store_true", help="authorize fixed and online model decisions")
    study(**vars(parser.parse_args()))
