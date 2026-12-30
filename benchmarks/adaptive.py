"""Six policies, same inputs and ceiling. No CUDA or API access on replay."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.open_ops import deployment, execute, metrics, report
from benchmarks.transfer import check_task, design, snapshot
from kernelagent.agent.discovery import SCENES, TIMING
from kernelagent.agent.experience import store
from kernelagent.agent.model_api import model_settings
from kernelagent.agent.regions import ADAPT
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.portfolio import verify_manifest
from kernelagent.runtime.trials import cached, read_checkpoint

POLICIES = dict(local="local", memory="local", agent="adaptive", combined="adaptive",
                early="early", grid="grid")
# Prespecified holdouts. The seventh block repeats one task, never counts as a seventh operator.
NEW = {
    "gate": (768, 1280, 2, "t * torch.sigmoid(u) + u"),
    "rms": (640, 896, 1, "t * torch.rsqrt(t.pow(2).mean(-1, True) + 0.00001)"),
    "mix": (256, 1536, 2, "torch.relu(t - u) * (t + 0.375)"),
    "energy": (512, 1023, 1, "(t - t.mean(-1, True)).pow(2) * t"),
}


def development():
    # Reuse the verified public development observations; never learn from a test arm.
    with TemporaryDirectory() as tmp, ZipFile(Path(__file__).parents[1]/"portfolio/transfer.zip") as z:
        dev = set(design()["dev"]) | {"numeric-dev", "snapshot.json"}
        for name in z.namelist():
            if name.split("/")[0] in dev:
                z.extract(name, tmp)
        return snapshot(Path(tmp))


def protocol(model, records):
    previous = design()["tasks"]
    tasks = {name:previous[name] for name in ("wider", "layer")}
    for i, (name, (rows, width, count, expr)) in enumerate(NEW.items()):
        source = f"import torch\ndef compute({', '.join('tu'[:count])}):\n    return {expr}\n"
        cases = [dict(name=scene, seed=2500+10*i+j,
                      args=[dict(device="cuda", dtype="float32", shape=[n,width])]*count)
                 for j,(scene,n) in enumerate(zip(SCENES,(rows, rows//2+1, rows//3+1)))]
        tasks[name] = dict(source=source, cases=cases, upstream="synthetic", slots=2, pairs=90)
    order = {}
    arms = list(POLICIES)
    for i,key in enumerate(tasks):
        order[key] = arms[i:] + arms[:i]
    order["repeat"] = arms[::-1]
    return dict(version=5, tasks=tasks, order=order, repeated="wider", policies=POLICIES,
                model=model, prompt=fingerprint(ADAPT), snapshot=fingerprint(records),
                timing=TIMING, calls=100000)


def outcomes(r, counts):
    """One terminal label per trial. Process and GPU clocks are nested, not additive."""
    decisions = r["decisions"]
    trials = r["trials"]
    revisions = {a["candidate"] for a in decisions if a["relation"] == "revision"}
    for t in trials:
        stages = [t[k][scene] for scene in SCENES[:2] for k in ("local","entry") if scene in t[k]]
        for scene, entry in t["entry"].items():
            if "stats" in entry:
                stats = entry["stats"]
                print("  entry", t["id"], scene, entry["outcome"], "paired_delta_us",
                      round(1000*median(stats["deltas_ms"]),3), "AA_us",round(1000*stats["threshold_ms"],3))
        label = stages[-1]["outcome"]
        if label == "correctness_failed":
            label = stages[-1]["check"]["kind"]
        counts["last_"+label] = counts.get("last_"+label,0)+1
    first = r.get("first_correct_ms")
    tokens = r["costs"]["tokens"]
    memory = r.get("experience",{})
    counts.update(unique=len({t["id"] for t in trials}),
                  changed_actions=sum(d["changed"] for d in decisions),
                  legal=sum(d.get("evidence_valid",False) for d in decisions),
                  revision_correct=sum(t["id"] in revisions and t["local"]["visible"]["check"]["passed"]
                                       for t in trials),
                  invalid=sum(c.get("reason") in ("invalid_output","invalid_facts") for c in r["calls"]),
                  input_tokens=tokens.get("prompt_tokens",0), output_tokens=tokens.get("completion_tokens",0),
                  reordered=sum(d["memory_changed"] for d in decisions),
                  preferred=int("first" in memory), early=int(any(d["source"]=="early" for d in decisions)),
                  historical_stop=int(memory.get("early_stop",False)),
                  unconfirmed_preference=int("first" in memory and not decisions[0]["deployed"]),
                  first_ms=first or 0, first_known=int(first is not None),
                  jit_ms=sum(s["check"].get("execution",{}).get("jit_ms") or 0
                             for t in trials for s in t["local"].values()))


def compare_revision(path, folder, *, live=False):
    """Paired post-study check: deployed code versus its parent, not versus Torch."""
    from kernelagent.runtime import program
    from kernelagent.runtime.inputs import inputs_for
    from kernelagent.runtime.trials import sysinfo
    from kernelagent.agent.discovery import GPU, verify
    from kernelagent.benchmarking.pair import execution_lock

    r = verify(path)
    plan = read_checkpoint(path/"plan.json")
    winner, = (a for a in r["decisions"] if a["deployed"] and a["relation"] == "revision")
    parent = path/winner["parent"]/"experiment.py"
    binding = dict(result=fingerprint(r),parent=winner["parent"],candidate_id=winner["candidate"],
                   repetition=folder.name)
    case = dict(args=plan["inputs"]["visible"])
    if live:
        import torch

        with torch.no_grad(), execution_lock(GPU):
            args = inputs_for(plan["origin"]["scenarios"][0])[0]
            if program.metadata(args) != case["args"] or sysinfo() != plan["runtime"]:
                raise ValueError("changed confirmation inputs or device")
            spec = dict(entry=plan["entry"], module=False)
            current = (program.entry(parent,spec), program.entry(path/"experiment.py",spec), args)
            program.compare(folder,"visible",plan,binding,case,current)
    trial, _ = program.compare(folder,"visible",plan,binding,case)
    print("parent vs revision",folder.name,trial["outcome"],trial["pairs"],
          {k:v for k,v in trial.get("stats",{}).items() if k in ("baseline_ms","candidate_ms","threshold_ms","speedup")})
    return trial["outcome"]


def study(root, assets=None):
    records = development()
    if assets:
        model = model_settings("planner")["planner_model"]
        spec = protocol(model, records)
        if not model or store(root/"development.db", records.values()) != records:
            raise ValueError("missing planner or contaminated development database")
        for name, value in (("protocol",spec), ("model",model), ("snapshot",records)):
            cached(root/f"{name}.json", fingerprint(value), lambda:value)
    spec = read_checkpoint(root/"protocol.json")
    model = read_checkpoint(root/"model.json")
    if (not model or spec != protocol(model, records) or read_checkpoint(root/"snapshot.json") != records):
        raise ValueError("experiment does not match frozen six-arm protocol")
    expected = {f"{name}/{arm}" for name,arms in spec["order"].items() for arm in arms}
    actual = {p.parent.relative_to(root).as_posix() for p in root.rglob("region.json")}
    if actual - expected or not assets and actual != expected:
        raise ValueError("unexpected trial set")
    if not assets:
        verify_manifest(root.resolve())
    totals, ratios = {}, {}
    confirmations = []
    failures = 0
    for name, arms in spec["order"].items():
        task = spec["tasks"][spec["repeated"] if name == "repeat" else name]
        bound = None
        for arm in arms:
            path = root/name/arm
            mode = POLICIES[arm]
            if assets:
                memory = root/"development.db" if arm in ("combined","memory") else None
                execute(path,task,mode,assets,memory=memory)
            r, plan = check_task(path,task,arm,model,records,version=5,mode=mode)
            bound = bound or plan
            if bound != plan:
                raise ValueError("mismatched experimental inputs or environment")
            for call in r["calls"]:
                failures = 0 if call["returned"] else failures+1
                if assets and failures >= 3:
                    raise RuntimeError("consecutive model service errors")
            counts = metrics(r)
            ratio, payback = deployment(path,r,counts,spec["calls"])
            if any(a["deployed"] and a["relation"] == "revision" for a in r["decisions"]):
                confirmations.append((path,counts))
            if mode == "adaptive":
                counts["skipped"] = len(r["decisions"]) - counts["requests"]
            if not counts.get("rebuilt") and r["total_ms"] is not None:
                counts["net_ms"] = -r["total_ms"]
            print(name, arm, r["reason"], "deployment",round(ratio,4),"payback",payback,
                  "pairs",r["used_pairs"],"calls",counts["requests"],
                  "first_ms",r["first_correct_ms"],"total_ms",r["total_ms"],
                  "steady",counts.get("steady_min"),"net_ms",counts.get("net_ms"),flush=True)
            outcomes(r,counts)
            if name != "repeat":
                totals.setdefault(arm,Counter()).update(counts)
                if counts.get("rebuilt"):
                    ratios.setdefault(arm,[]).append(ratio)
    for path, counts in confirmations:
        # The v5 release has one three-process contrast. Live runs are development data.
        if assets:
            print("development only: needs independent parent checks", path)
            continue
        if len(confirmations) != 1 or path != root/"energy/combined":
            raise ValueError("unexpected v5 release confirmation set")
        checks = [compare_revision(path, root/"confirmation"/str(i)) for i in range(1,4)]
        totals[path.name].update(parent_unstable=checks.count("measurement_unstable"),
                                 parent_improved=int(counts["rebuilt"] and checks == ["passed"]*3))
    if not confirmations and (root/"confirmation").exists():
        raise ValueError("inapplicable parent contrast")
    report(totals,ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--live",action="store_true",help="authorize CUDA and at most 14 real requests")
    args = parser.parse_args()
    if bool(args.assets) != args.live:
        parser.error("collection requires --live and --assets together")
    if args.live:
        args.root.mkdir(parents=True,exist_ok=True)
    study(args.root,args.assets)
