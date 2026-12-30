"""Frozen development -> disjoint transfer. Replaying a study never contacts the model."""
import argparse
from collections import Counter
from pathlib import Path

from benchmarks.open_ops import deployment, execute, manifest, metrics, report
from kernelagent.agent.experience import observations, retrieve, store
from kernelagent.agent.discovery import SCENES, TIMING, verify
from kernelagent.agent.model_api import model_settings
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.portfolio import verify_manifest
from kernelagent.optimization.regions import opportunities
from kernelagent.runtime.trials import cached, read_checkpoint

ARMS = ("local", "memory", "agent", "combined")
CANCEL = "s = t.sum(-1, True)\n    return (s - t.mean(-1, True)*1023)*t*10000"


def design():
    public = manifest()["tasks"]
    data = {}

    def add(key, ref, shape=None, expr=None, layer=None):
        task = dict(public[ref], slots=2, pairs=90)
        for unused in ("online", "negative", "split"):
            del task[unused]
        if expr:
            task.update(source="import torch\ndef transform(t):\n    " + expr + "\n", upstream="synthetic")
        if layer is not None:
            task["layer"] = layer
        if shape:
            rows, width = shape
            task["cases"] = [dict(name=scene, args=[dict(dtype="float32", device="cuda", shape=[n,width])],
                                  seed=410+i+10*len(data))
                             for i,(scene,n) in enumerate(zip(SCENES,(rows,rows//2+1,rows//3+1)))]
        data[key] = task

    for name in ("scaled", "quick", "branch", "vision", "affine", "center", "swish"):
        add(name, name)
    add("sensitive", "quick", (384,1023), CANCEL)
    dev = list(data)
    add("wider", "scaled", (640,1536))
    add("rewrite", "quick", (512,1024), "q = 1.702*t\n    return t * torch.sigmoid(q)")
    add("layer", "branch", layer=8)
    add("small", "quick", (9,64))
    add("constant", "quick", (512,1024), "return t * torch.sigmoid(1.75*t)")
    add("unseen", "quick", (171,512), "return torch.relu(t*t-0.5)")
    add("mature", "library", (205,512))
    add("cancel", "quick", (416,1023), CANCEL)
    order = {}
    for i, key in enumerate(list(data)[len(dev):]):
        arms = ARMS if i < 4 else ARMS[:2]
        j = i % len(arms)
        order[key] = list(arms[j:] + arms[:j])
    return dict(dev=dev, order=order, tasks=data, timing=TIMING, calls=100000)


def numeric():
    # Separate stress pair. The original independent reductions stay in the main denominator.
    tasks = {}
    for i, name in enumerate(("numeric-dev", "numeric-test")):
        task = design()["tasks"][("sensitive", "cancel")[i]]
        task["source"] = """import torch
def residual(t):
    centered = t - t.mean(-1, True)
    return centered.sum(-1, True) * t * 10000
"""
        for case in task["cases"]:
            case["seed"] += 200
        tasks[name] = task
    return tasks


def snapshot(root, write=False):
    records = {}
    for name in design()["dev"] + ["numeric-dev"]:
        path = root/name
        result = verify(path)
        for row in observations(path, result):
            records[fingerprint(row)] = row
    if write:
        if store(root/"experience.db", records.values()) != records:
            raise ValueError("non-development records in snapshot")
        cached(root/"snapshot.json", fingerprint(records), lambda: records)
    if read_checkpoint(root/"snapshot.json") != records:
        raise ValueError("snapshot does not reproduce from development evidence")
    return records


def transfer(root, assets, live):
    d = design()
    for key, value in [("design", d), ("numeric", numeric())]:
        if cached(root/f"{key}.json", fingerprint(value), lambda:value)[0] != value:
            raise ValueError("changed experiment")
    if live and not (root/"model.json").exists() and any((root/name).exists() for name in d["order"]):
        raise ValueError("start a fresh directory to preserve the four-arm rotation")
    protocol = dict(design=fingerprint(d), arms=list(ARMS if live else ARMS[:2]),
                    model=model_settings("planner")["planner_model"] if live else None)
    cached(root/"protocol.json", fingerprint(protocol), lambda:protocol)
    for name in d["dev"]:
        execute(root/name, d["tasks"][name], "local", assets)
    execute(root/"numeric-dev", numeric()["numeric-dev"], "local", assets)
    snapshot(root, write=True)
    if live:
        model = model_settings("planner")["planner_model"]
        if not model or cached(root/"model.json", fingerprint(d), lambda:model)[0] != model:
            raise ValueError("missing or changed model")
    failures = 0
    tasks = d["tasks"] | numeric()
    for name, arms in dict(d["order"], **{"numeric-test":ARMS[:2]}).items():
        for arm in arms:
            if arm in ARMS[2:] and not live:
                continue
            path = root/name/arm
            execute(path, tasks[name], "feedback" if arm in ARMS[2:] else "local", assets,
                    memory=root/"experience.db" if arm in ("memory","combined") else None)
            result = verify(path)
            print(result["reason"], result["used_pairs"], result["costs"]["model_calls"], flush=True)
            for audit in result["calls"]:
                failures = 0 if audit["returned"] else failures+1
                if failures >= 3:
                    raise RuntimeError("three consecutive service failures")


def check_task(path, task, arm, model, records, *, version=4, mode=None):
    plan = read_checkpoint(path/"plan.json")
    use = arm in ("memory","combined")
    online = arm in ARMS[2:]
    if (plan["source"] != task["source"] or plan["version"] != version or plan["memory"] != use
            or plan["agent"] != (mode or ("feedback" if online else "local"))
            or plan["model"] != (model if online else None)
            or plan["limit"] != task["slots"] or plan["budget"] != task["pairs"]
            or plan["timing"] != TIMING or plan["expected_calls"] != 100000):
        raise ValueError("task or policy changed")
    origin = plan["origin"]
    if task["cases"]:
        if [*origin["scenarios"], origin["final"]] != task["cases"]:
            raise ValueError("input protocol changed")
    elif task["upstream"].startswith("SmolLM2"):
        if origin["layer"] != task.get("layer",6) or not task["upstream"].endswith(origin["revision"]):
            raise ValueError("model or layer changed")
    elif origin["model"] != "ResNet18":
        raise ValueError("capture changed")
    r = verify(path)
    if any(c["source"] != "real_api" for c in r["calls"]):
        raise ValueError("substituted model source")
    if use:
        profile = read_checkpoint(path/"profile.json",fingerprint(plan))
        expected = retrieve(plan, opportunities(plan,profile)[1], records)
        if r["experience"]["status"] != "ok" or expected != r["experience"]["matches"]:
            raise ValueError("history not derived from frozen development set")
    return r, dict(plan, memory=False, model=None, agent="local")


def summarize(root):
    d = design()
    if d != read_checkpoint(root/"design.json") or numeric() != read_checkpoint(root/"numeric.json"):
        raise ValueError("changed experiment")
    # The released v4 study was four-arm. Never infer a smaller protocol from missing files.
    explicit = (root/"protocol.json").exists()
    protocol = read_checkpoint(root/"protocol.json") if explicit else None
    local = explicit and protocol["arms"] == list(ARMS[:2])
    if local and ((root/"model.json").exists() or any((root/t/a).exists() for t in d["order"] for a in ARMS[2:])):
        raise ValueError("model arms present in local-only study")
    model = None if local else read_checkpoint(root/"model.json",fingerprint(d))
    expected = dict(design=fingerprint(d), arms=list(ARMS[:2] if local else ARMS), model=model)
    if (not local and not model) or (explicit and protocol != expected):
        raise ValueError("study protocol mismatch")
    if not explicit:
        verify_manifest(root.resolve())
    records = snapshot(root)
    tasks = d["tasks"] | numeric()
    totals, ratios = {}, {}
    order = {n:("dev",) for n in d["dev"]+["numeric-dev"]}
    order.update(d["order"], **{"numeric-test":ARMS[:2]})
    folders = {name if arm == "dev" else f"{name}/{arm}" for name, arms in order.items()
               for arm in arms if model or arm not in ARMS[2:]}
    actual = {p.parent.relative_to(root).as_posix() for p in root.rglob("region.json")
              if p.relative_to(root).parts[0] in order}
    if actual != folders:
        raise ValueError("incomplete or duplicate transfer arms")
    print("planner",model,"snapshot",fingerprint(records),Counter(v["outcome"] for v in records.values()))
    for name, arms in order.items():
        task = tasks[name]
        common = None
        for arm in arms:
            if not model and arm in ARMS[2:]:
                continue
            path = root/name if arm == "dev" else root/name/arm
            r,bound = check_task(path,task,arm,model,records, version=5 if explicit else 4)
            common = common or bound
            if common != bound:
                raise ValueError("different execution or inputs between arms")
            counts = metrics(r)
            ratio, payback = deployment(path,r,counts,d["calls"])
            exp = r.get("experience", {})
            first = next(iter(r["public"]),{})
            hints = [h for group in exp.get("matches",{}).values() for h in group]
            counts.update(hits=int(bool(hints)), retrieval_ms=exp.get("ms",0),
                          preferred=int("first" in exp), early_stop=int(bool(exp.get("early_stop"))),
                          first_correct=int(first.get("local",{}).get("passed",False)),
                          first_gain=int(first.get("local",{}).get("outcome")=="passed"),
                          first_won=int(counts["rebuilt"] and bool(first) and first["candidate"]==r.get("selected")),
                          confirmed=int(counts["rebuilt"] and "first" in exp and first["candidate"]==r.get("selected")))
            if name.startswith("numeric-"):
                labels = ["numeric-"+arm]
            elif name in d["order"] and arm in ARMS[:2]:
                labels = ["eight-"+arm]
                if len(arms)==4:
                    labels.append("four-"+arm)
            else:
                labels = [arm]
            for label in labels:
                totals.setdefault(label,Counter()).update(counts)
                if counts["rebuilt"]:
                    ratios.setdefault(label,[]).append(ratio)
            print(name, arm, r["reason"], "deployment",round(ratio,3), "payback",payback,
                  "pairs", counts["pairs"], "ms",round(counts["total_ms"]),
                  [(a["source"],a["executed"] and a["executed"]["route"]) for a in r["decisions"]])
    report(totals,ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--assets",type=Path,help="collect on CUDA (omit for offline verification)")
    parser.add_argument("--live",action="store_true",help="authorize the two model arms, up to 16 calls")
    args = parser.parse_args()
    if args.live and not args.assets:
        parser.error("--live requires --assets")
    if args.assets:
        transfer(args.root,args.assets,args.live)
    summarize(args.root)
