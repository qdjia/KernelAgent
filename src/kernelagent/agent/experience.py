"""Verified regional observations. No source, data tensors or executable payloads."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization.regions import opportunities
from kernelagent.runtime.trials import read_checkpoint


def signature(plan, cut):
    """Canonicalize argument numbering by first use. Keep operation and operand order."""
    p, fact = cut["program"], cut["fact"]
    names = p["arguments"]
    order = list(dict.fromkeys(int(v[1:]) for _, args, _ in p["steps"] for v in args
                               if isinstance(v, str) and int(v[1:]) < len(names)))
    positions = {original: index for index, original in enumerate(order)}
    ids = {f"v{i}": f"v{k}" for i, k in positions.items()}
    steps = [[op, [ids.get(x, x) for x in args], dtype] for op,args,dtype in p["steps"]]
    tensors = [fact["inputs"][names[i]] for i in order] + [fact["output"]]
    layout = [{k:t[k] for k in ("shape","stride","contiguous","offset","dtype")} for t in tensors]
    aliases = {}
    ports = [(len(t["shape"]), t["dtype"], aliases.setdefault(t["storage"],len(aliases))) for t in tensors]
    scopes = p.get("scopes", [])
    reductions = p.get("reductions")
    if reductions:
        reductions = [dict(r, operand=positions.get(r["operand"], r["operand"])) for r in reductions]
    semantics = dict(ports=ports, axis=p.get("axis"), reductions=reductions,
                     scopes=[scopes[i] for i in order]+scopes[len(order):] if scopes else [],
                     output="return" if not cut["row"]["output"] else "intermediate",
                     escapes=len(cut["row"]["escapes"]), tolerance=[plan["timing"][k] for k in ("rtol","atol")])
    pattern = [[op,[v if isinstance(v,str) else "#" for v in args],dtype] for op,args,dtype in steps]
    # Reuse v4 signatures. Only schedules legal for the current region can transfer.
    contract = 4 if plan["version"] in (5,6,7,8,9) else min(10,plan["version"])
    platform = fingerprint([plan["runtime"], plan["environment"], p["config"], plan["timing"], contract])
    return dict(platform=platform, family=fingerprint([semantics,pattern]), semantics=fingerprint([semantics,steps]),
                layout=layout, kernels=fact["kernels"], elements=fact["elements"],
                width=p.get("visible", {}).get("width"))


def observations(root, result):
    """Called only on verified completed runs. A positive requires the entire deployed entry."""
    plan = read_checkpoint(root/"plan.json")
    profile = read_checkpoint(root/"profile.json", fingerprint(plan))
    cuts = opportunities(plan, profile)[1]
    source = fingerprint(result)
    for trial in result["trials"]:
        if "action" not in trial:
            continue
        action = trial["action"]
        steps = [trial[group][scene] for scene in ("visible","selection") for group in ("local","entry")
                 if scene in trial[group]]
        outcome = steps[-1]["outcome"]
        won = trial["id"] == result.get("selected")
        if outcome == "correctness_failed" and steps[-1]["check"].get("kind") != "numeric":
            continue
        outcome = {"performance_regression":"regression","no_material_gain":"within_noise"}.get(outcome,outcome)
        if not won and outcome not in ("regression","correctness_failed","not_amortized","within_noise"):
            continue
        entry = None
        if won:
            entry = (min(r["stats"]["speedup"] for rep in result["confirmation"]["repeats"] for r in rep["rows"].values())
                     if "confirmation" in result else min(s["score"] for s in trial["entry"].values()))
        recipe = {}
        if plan["version"] >= 11:
            recipe = dict(version=plan["version"], delivery_ms=result["economics"]["delivery_ms"],
                          evidence=fingerprint(result.get("confirmation")), reason=result["reason"])
        yield dict(**recipe, source=source, candidate=trial["id"], signature=signature(plan,cuts[action["id"]]),
                   config={k:v for k,v in action.items() if k != "id"}, horizon=plan["expected_calls"],
                   outcome="deployed" if won else outcome,
                   cost_ms=round(sum(s["gpu_ms"] + s["check"].get("execution",{}).get("elapsed_ms",0)
                                     for s in steps), 3),
                   local=trial["local"]["visible"].get("score"), entry=entry)


def store(path, records=(), *, forget=None):
    """Explicit local import or removal. Each observation is content-addressed."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS experience (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        if forget:
            db.execute("DELETE FROM experience WHERE id=?", (forget,))
        db.executemany("INSERT OR IGNORE INTO experience VALUES (?,?)",
                       ((fingerprint(r),json.dumps(r)) for r in records))
        return {key:json.loads(value) for key,value in db.execute("SELECT id,record FROM experience ORDER BY id")}


def match(now, old, *, legacy=False):
    if now["platform"] != old["platform"] or now["family"] != old["family"]:
        return None
    if now["semantics"] != old["semantics"]:
        return "similar"
    if now["layout"] == old["layout"]:
        return "exact"
    if legacy:
        return "scale"
    # Only dense layouts scale predictably. Don't extrapolate strided view contracts.
    for a, b in zip(now["layout"], old["layout"], strict=True):
        if a == b:
            continue
        if (a["offset"] != b["offset"] or not a["contiguous"] or not b["contiguous"]
                or a["shape"] == b["shape"] or a["dtype"] != b["dtype"]
                or [d == 1 for d in a["shape"]] != [d == 1 for d in b["shape"]]):
            return "reference"
    return "scale"


def retrieve(plan, cuts, records):
    def distance(x, y):
        return max(x,y)/min(x,y) if x and y else 1

    for digest, record in records.items():
        if digest != fingerprint(record):
            raise ValueError("changed experience")
    matches = {}
    for key, cut in cuts.items():
        now = signature(plan, cut)
        for digest, record in records.items():
            old = record["signature"]
            kind = match(now, old, legacy=plan["version"] < 5)
            if not kind:
                continue
            factor = max(distance(now[k], old[k]) for k in ("elements","width"))
            outcome = record["outcome"]
            priority = "reference"
            if kind in ("exact", "scale") and factor <= 4:
                if outcome == "deployed" and plan["expected_calls"] >= record["horizon"]:
                    priority = "prefer"
                elif outcome == "correctness_failed" or kind == "exact" and (
                        outcome == "regression" or outcome == "not_amortized" and plan["expected_calls"] <= record["horizon"]):
                    priority = "defer"
            config = record["config"]
            if plan["version"] >= 7 and config == {"route": "tile2"}:
                config = dict(route="tile", rows=2, warps=4)
            matches.setdefault(key, []).append(dict(evidence=digest, match=kind, factor=factor, priority=priority,
                config=config, outcome=record["outcome"], elements=old["elements"], width=old["width"],
                cost_ms=record["cost_ms"]))
    for items in matches.values():
        if plan["version"] >= 5:
            # Resolve before ranking: neither recency, cost nor SQLite ordering breaks ties.
            configs = {}
            for h in items:
                if h["match"] in ("exact", "scale") and h["factor"] <= 4:
                    configs.setdefault(fingerprint(h["config"]), []).append(h)
            for group in configs.values():
                outcomes = {h["outcome"] for h in group}
                if "correctness_failed" in outcomes:
                    priority = "defer"
                elif len(outcomes) > 1:
                    priority = "reference"
                else:
                    continue
                for h in group:
                    h.update(priority=priority, conflict=len(outcomes) > 1)
            items.sort(key=lambda h: (h["priority"] == "reference", h["match"] != "exact",
                                      h["factor"], h["evidence"]))
            continue
        items.sort(key=lambda x:(x["match"]=="similar", x["factor"], x["cost_ms"], x["evidence"]))
    return matches


def lookup(path, plan, cuts):
    start = perf_counter()
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
            records = {k:json.loads(v) for k,v in db.execute("SELECT id,record FROM experience")}
        matches = retrieve(plan,cuts,records)
    except (sqlite3.Error, ValueError, KeyError, TypeError) as error:
        return dict(status=type(error).__name__, matches={}, ms=(perf_counter()-start)*1000)
    return dict(status="ok", matches=matches, ms=(perf_counter()-start)*1000)


def divergence(control, treatment):
    """Only the first difference on a shared Visible history is a matched intervention."""
    for plain, guided in zip(control["trace"], treatment["trace"]):
        if not plain["context"] or plain["context"] != guided["context"]:
            break
        key = guided["key"]
        if plain["key"] == key:
            continue
        if not guided["decision"] or "executed" not in guided or "executed" not in plain:
            break
        if key and key not in treatment["keys"]:
            break
        d = guided["decision"][0]
        action = guided["executed"]
        if key and not action:
            break
        if d["policy"] == "memory" and action == d["effective"]:
            source = "memory"
        elif (d["proposed"] and d["proposed"] == action and action != d["effective"]
              and d["effective"] == plain["executed"]):
            source = "model"
        else:
            break
        return dict(context=guided["context"], source=source, default=plain["executed"],
                    proposed=d["proposed"], adopted=action, key=key, stopped=key is None,
                    reordered=bool(key and key in control["keys"]))


def incremental(change, winner, control):
    return bool(change and change["key"] and not change["reordered"]
                and winner == change["key"] and not control)


def attribution(matches, exposed, policies, exclusive, verified):
    """Memory relative to Local. A stop or a reordered delivery is never a new implementation."""
    change = divergence(policies["local"], policies["memory"]) if matches else None
    if change and change["source"] != "memory":
        change = None
    return dict(memory_retrieved=int(bool(matches)), memory_exposed=int(bool(matches and exposed)),
                memory_affected_decision=int(bool(change and change["key"])),
                memory_increment_verified=int(exclusive and incremental(
                    change, verified.get("memory"), verified.get("local"))))
