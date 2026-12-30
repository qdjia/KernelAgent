"""One frozen Visible observation, independent choices, one execution per distinct entry."""

import argparse
import ast
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks import adaptive, open_ops
from benchmarks.reliability import audit_process, audit_summary
from kernelagent.agent import discovery, experience, regions
from kernelagent.agent.decision import call_metrics
from kernelagent.agent.model_api import model_settings
from kernelagent.agent.search import baseline_drift
from kernelagent.analysis.graph import valid_time
from kernelagent.analysis.regions import parse
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.benchmarking.reliability import POLICY, calibrate, compare
from kernelagent.evidence.portfolio import verify_manifest
from kernelagent.optimization.regions import implementation, opportunities, splice
from kernelagent.runtime import inductor, program
from kernelagent.runtime.inputs import inputs_for, load_entry, profile_entry
from kernelagent.runtime.trials import (
    cached,
    check_candidate,
    label_profile,
    read_checkpoint,
    replay_files,
    sysinfo,
)

SCENES = discovery.SCENES
ARMS = adaptive.POLICIES
GAIN = "confirmed_improvement"
HORIZONS = (10000, 100000, 1000000)
# Two stages × two scenes, each with AA on both sides and alternating AB.
PAIR_CAP = 4 * 3 * discovery.TIMING["rounds"] * (1 + POLICY["repeats"])


def design(model, records):
    tasks = adaptive.protocol(model, records)["tasks"]
    tasks["deep"] = dict(tasks["layer"], layer=13)
    tasks["vision3"] = dict(open_ops.manifest()["tasks"]["vision"], layer=3)
    for task in tasks.values():
        task.update(slots=2, pairs=2 * PAIR_CAP)
    return dict(
        version=6,
        tasks=tasks,
        order=list(tasks),
        policies=ARMS,
        planner=model,
        prompt=fingerprint(regions.SHARED),
        snapshot=fingerprint(records),
        timing=discovery.TIMING,
        protocol=POLICY,
        calls=100000,
        horizons=list(HORIZONS),
        audit_runs=3,
        scope="two candidates, two scenes, cut and entry; pilot and direct contrasts external",
    )


def seal(path, value, live):
    expected = fingerprint(value)
    stored = cached(path, expected, lambda: value)[0] if live else read_checkpoint(path)
    if fingerprint(stored) != expected:
        raise ValueError(f"changed frozen evidence: {path.name}")


def duration(path, key, live, start, minimum=0):
    # An interrupted wall interval is unknown. Never charge only its resumed tail.
    ms = (
        cached(path, key, lambda: None if start is None else (perf_counter() - start) * 1000)[0]
        if live
        else read_checkpoint(path, key)
    )
    if ms is not None and (not valid_time(ms) or ms < minimum):
        raise ValueError("inconsistent stage duration")
    return ms


def prepare(root, task, protocol, assets, *, capture=open_ops.samples):
    spec, _, normalized, _ = parse(task["source"], normalize=True)
    live = bool(assets)
    path = root / "plan.json"
    start = None if path.exists() else perf_counter()
    source = task["source"]
    inputs = base = None
    if live:
        data = capture(task, assets)
        rows = data["captured"] if not task["cases"] else [inputs_for(c)[0] for c in task["cases"]]
        inputs = dict(zip(SCENES, rows, strict=True))
        plan = dict(
            version=protocol["version"],
            entry=spec["entry"],
            source=source,
            runtime=sysinfo(),
            timing=protocol["timing"],
            environment=inductor.environment(),
            inputs={k: program.metadata(v) for k, v in inputs.items()},
            origin=data.get("origin", task["cases"]),
            expected_calls=protocol["calls"],
            contract=22,
            compiler=dict(expected_calls=protocol["calls"]),
            study=fingerprint(protocol),
        )
        seal(path, plan, True)
    plan = read_checkpoint(path)
    origin = plan["origin"]
    if (
        plan["source"] != source
        or plan["entry"] != spec["entry"]
        or plan["study"] != fingerprint(protocol)
        or plan["timing"] != protocol["timing"]
        or plan["expected_calls"] != protocol["calls"]
        or plan["version"] != protocol["version"]
        or plan["contract"] != 22
        or plan["compiler"] != dict(expected_calls=protocol["calls"])
        or len({fingerprint(plan["inputs"][k]) for k in SCENES}) != 3
    ):
        raise ValueError("changed workload")
    if task["cases"]:
        if origin != task["cases"]:
            raise ValueError("changed samples")
        for case in origin:
            for arg, meta in zip(case["args"], plan["inputs"][case["name"]], strict=True):
                if any(meta[k] != v for k, v in arg.items()):
                    raise ValueError("changed tensor specification")
    elif protocol["version"] == 7:
        if origin != task["origin"]:
            raise ValueError("changed upstream source")
    elif (
        origin["layer"] != (task["layer"] if spec["module"] else "layer3.0 residual")
        or spec["module"]
        and not task["upstream"].endswith(origin["revision"])
    ):
        raise ValueError("changed model capture")
    program.artifact(root / "original.py", source, not live)
    program.artifact(root / "normalized.py", normalized, not live)
    key = fingerprint(plan)

    def trace():
        target = program.entry(root / "normalized.py", spec)
        if not check_candidate(base, target, inputs["visible"], dict(plan["timing"], rtol=0, atol=0))["passed"]:
            raise ValueError("normalization changed output")
        return label_profile(
            profile_entry(target, root / "normalized.py", inputs["visible"], graph=True),
            normalized.splitlines(),
            "visible",
        )

    file = root / "profile.json"
    if live:
        base = program.entry(root / "original.py", spec)
        cached(file, key, trace)
    profile = read_checkpoint(file, key)
    _, cuts, text = opportunities(plan, profile)
    pilot = calibrate(root, plan, (base, inputs["visible"]) if live else None)
    initial = regions.default_action(regions.legal(cuts, [], True), [], cuts)
    frozen = dict(initial=initial, profile=fingerprint(profile), pilot=pilot, plan=key)
    setup = duration(root / "setup.json", fingerprint(frozen), live, start, pilot["gpu_ms"])
    return dict(
        plan=dict(plan, timing=dict(plan["timing"], block_size=pilot["block"]), frozen=frozen),
        cuts=cuts,
        text=text,
        observations={},
        spec=spec,
        base=base,
        inputs=inputs,
        setup=setup,
    )


def identity(code):
    return fingerprint(ast.dump(ast.parse(code)))[:20]


def trial(root, state, action, scene):
    start = perf_counter()
    plan, inputs = state["plan"], state["inputs"]
    live = bool(inputs)
    cut = state["cuts"][action["id"]]
    text = splice(state["text"], [(cut, action)])
    key = identity(text)
    folder = root / key
    record = folder/"confirmation" if state.get("confirm") else folder
    if (record / "local" / "0" / f"{scene}.json").exists():
        start = None
    program.patch(folder, plan["source"], text, not live)
    code, kernel = implementation(cut, action)
    program.artifact(folder / "local" / "candidate.py", code, not live)
    context = fingerprint([plan, action["id"]])
    cases, values = discovery.boundary(root, cut, inputs, context)
    current = None
    if live:
        current = (
            load_entry(cut["fact"]["expression"], "<cut>", "op"),
            load_entry(code, folder / "local" / "candidate.py", "op", kernel=kernel),
            values[scene],
        )
    local = dict(kernel=kernel, case=cases[scene], compiled=bool(kernel) or action["route"] == "inductor")
    observations = state["observations"].setdefault(key, {})
    rows = dict(
        local=compare(
            record / "local",
            plan,
            scene,
            action["id"],
            key,
            current,
            local=local,
            observations=observations.setdefault(action["id"], []),
        )
    )
    # Also observe complete entries when the cut is correct but its timing is inconclusive.
    if all(a["check"]["passed"] for a in rows["local"]["attempts"]):
        if live:
            current = (state["base"], program.entry(folder / "experiment.py", state["spec"]), inputs[scene])
        rows["entry"] = compare(
            record / "entry", plan, scene, "original", key, current, observations=observations.setdefault("entry", [])
        )
    cost = duration(
        record / f"{scene}-wall.json", fingerprint(rows), live, start, sum(r["gpu_ms"] for r in rows.values())
    )
    return dict(rows=rows, wall_ms=cost, pairs=sum(r["pairs"] for r in rows.values()))


def observe(root, state):
    plan, cuts = state["plan"], state["cuts"]
    action = plan["frozen"]["initial"]
    first = identity(splice(state["text"], [(cuts[action["id"]], action)]))
    measured = trial(root, state, action, "visible")
    public = observation(action, first, measured)
    menu = regions.options(regions.legal(cuts, [public], True), cuts, [public])
    shared = dict(
        observation=public,
        visible=plan["inputs"]["visible"],
        runtime=plan["runtime"],
        regions=[c["fact"] for c in cuts.values()],
        menu=menu,
        timing=plan["timing"],
        remaining=PAIR_CAP * (2 if plan["version"] == 7 else 1),
        calls=plan["expected_calls"],
    )
    seal(root / "state.json", shared, bool(state["inputs"]))
    return measured, shared


def observation(action, first, measured):
    public = dict(action=action, candidate=first, gpu_ms=sum(r["gpu_ms"] for r in measured["rows"].values()))
    for phase, row in measured["rows"].items():
        a = row["attempts"][0]
        fact = discovery.evidence(a, 6)
        fact.update(outcome=row["outcome"], attempts=len(row["attempts"]))
        if "stats" in a:
            fact.update(
                delta_ms=median(a["stats"]["deltas_ms"]), mad_ms=a["intervals"]["candidate"]["cuda_ms"]["mad"]
            )
        public[phase] = fact
    return public


def planner():
    settings = model_settings("planner")
    return dict(
        id=settings["planner_model"],
        endpoint=fingerprint(settings["base_url"]),
        effort=settings["reasoning_effort"],
        max_tokens=768,
        timeout=75,
    )


def proposals(root, protocol, records, live):
    """Complete the whole decision matrix before any follow-up, even across workloads."""
    decisions = {}
    if live and planner() != protocol["planner"]:
        raise ValueError("planner configuration differs")
    for name in protocol["order"]:
        path = root / name
        state = prepare(path, protocol["tasks"][name], protocol, None)
        _, shared = observe(path, state)
        context = fingerprint(shared)
        cuts = state["cuts"]
        history = [shared["observation"]]
        # Retrieve by the original v4 platform and tolerances, never transfer a timing verdict.
        matches = experience.retrieve(read_checkpoint(path / "plan.json"), cuts, records)
        results = {}
        for arm, mode in ARMS.items():
            folder = path / arm
            if live:
                folder.mkdir(exist_ok=True)
            policy = dict(
                agent=mode,
                shared=context,
                version=6,
                limit=2,
                expected_calls=shared["calls"],
                timing=shared["timing"],
                runtime=shared["runtime"],
                model=protocol["planner"]["id"],
            )
            hints = dict(matches=matches) if arm in ("memory", "combined") else None
            calls, trace = [], []
            action = (
                None
                if arm == "early"
                else regions.choose(
                    folder, policy, cuts, history, calls, shared["remaining"], not live, memory=hints, trace=trace
                )
            )
            if any(c["source"] != "real_api" for c in calls):
                raise ValueError("substituted model")
            if not action or action["route"] == "stop":
                action, key = None, None
            else:
                if action not in shared["menu"]:
                    raise ValueError("illegal follow-up")
                key = identity(splice(state["text"], [(cuts[action["id"]], action)]))
            results[arm] = dict(
                state=context,
                action=action,
                key=key,
                costs=call_metrics(calls),
                valid=all(c["status"] == "validated" for c in calls),
                decision=trace[0] if trace else dict(reason="keep_incumbent"),
            )
            if live:
                print(name, arm, action, [(c["status"], c.get("reason")) for c in calls], flush=True)
        decisions[name] = dict(policies=results, matches=matches)
    seal(root / "decisions.json", decisions, live)
    return decisions


def passed(stage):
    return all(row["outcome"] == GAIN for row in stage["rows"].values())


def evaluate(path, state, policies):
    live = bool(state["inputs"])
    parent, shared = observe(path, state)
    initial = shared["observation"]
    first = initial["candidate"]
    actions = {first: initial["action"]}
    for proposal in policies.values():
        if proposal["state"] != fingerprint(shared):
            raise ValueError("different public states")
        if proposal["key"]:
            actions.setdefault(proposal["key"], proposal["action"])
    trials = {first: dict(visible=parent)}
    for key in sorted(actions.keys() - {first}):
        trials[key] = dict(visible=trial(path, state, actions[key], "visible"))
        if live:
            print(
                path.name,
                key,
                actions[key]["route"],
                [x["outcome"] for x in trials[key]["visible"]["rows"].values()],
                flush=True,
            )
    screen(path, state, policies, trials, actions)
    return trials


def screen(path, state, policies, trials, actions):
    """Freeze all public decisions before the first private measurement."""
    shortlist = [key for key, stage in trials.items() if passed(stage["visible"])]
    seal(path / "selection.json", dict(decisions=fingerprint(policies), shortlist=shortlist), bool(state["inputs"]))
    for key in shortlist:
        trials[key]["selection"] = trial(path, state, actions[key], "selection")


def collect(root, name, assets):
    import torch

    protocol = read_checkpoint(root / "protocol.json")
    with torch.no_grad(), execution_lock(discovery.GPU):
        state = prepare(root / name, protocol["tasks"][name], protocol, assets)
        if (root / "decisions.json").exists():
            evaluate(root / name, state, read_checkpoint(root / "decisions.json")[name]["policies"])
        else:
            observe(root / name, state)


def wall_sum(values):
    values = list(values)
    return None if None in values else sum(values)


def select(keys, trials, observations):
    by_scope = {}
    for key in keys:
        for scope, data in observations[key].items():
            by_scope.setdefault(scope, []).extend(data)
    if any(baseline_drift(data) for data in by_scope.values()):
        return None, "global_instability"
    eligible = {}
    for key in keys:
        rows = trials[key]
        if "selection" in rows and all(map(passed, rows.values())):
            eligible[key] = min(s["rows"]["entry"]["attempts"][0]["score"] for s in rows.values())
    if not eligible:
        return None, "no_confirmed_entry"
    return max(eligible, key=eligible.get), "shortlist"


def deploy(path, state, key, trial):
    inputs, plan, spec = state["inputs"], state["plan"], state["spec"]
    winner = dict(id=key, entry={s: r["rows"]["entry"]["attempts"][0] for s, r in trial.items()})
    folder = path / key
    start = None if (folder / "deployment.json").exists() else perf_counter()
    result, reason = program.final(path, spec, plan, winner, inputs, separate=True)
    ms = duration(folder / "deploy-wall.json", fingerprint(result), inputs, start)
    status = dict(reason=reason, verified=False, wall_ms=ms, recheck_ms=0)
    if reason == "passed":
        request = dict(identity=result["identity"], spec=spec, timing=plan["timing"], runtime=plan["runtime"])
        file = folder / "recheck.json"
        digest = fingerprint(result)
        start = None if file.exists() else perf_counter()
        if inputs:
            cached(file, digest, lambda: program.independent_process(path, request, inputs, folder))
        reply = read_checkpoint(file, digest)
        status.update(
            recheck_ms=duration(folder / "recheck-wall.json", fingerprint(reply), inputs, start),
            verified=program.verified_rebuild(request, reply),
            failure=reply.get("failure"),
        )
        if status["verified"]:
            costs = program.entry_costs(winner, result, plan["expected_calls"])
            status["margins"] = [
                [r["stats"]["baseline_ms"] - r["stats"]["candidate_ms"], costs[s]["extra_ms"]]
                for s, r in winner["entry"].items()
            ]
            status["speedup"] = min(c["baseline_total_ms"] / c["candidate_total_ms"] for c in costs.values())
    return status


def decisions(path, state, policies, trials):
    first = next(iter(trials))
    chosen = {}
    for arm, p in policies.items():
        keys = p.get("keys") or [first] + ([p["key"]] if p["key"] else [])
        stages = [s for k in keys for s in trials[k].values()]
        count = sum(s["pairs"] for s in stages)
        if count > (3 if state["plan"]["version"] == 7 else 2) * PAIR_CAP:
            raise ValueError("comparison exceeded budget")
        key, reason = select(keys, trials, state["observations"])
        chosen[arm] = dict(selected=key, reason=reason, pairs=count, trial_ms=wall_sum(s["wall_ms"] for s in stages))
    seal(path / ("confirmed-choices.json" if state.get("confirm") else "choices.json"), dict(trials=fingerprint(trials), choices=chosen), bool(state["inputs"]))
    deployments = {
        k: deploy(path, state, k, trials[k]) for k in trials if any(p["selected"] == k for p in chosen.values())
    }
    return chosen, deployments


def contrasts(path, state, trials, index):
    """Post-selection only. Compare every distinct pair of checked entries, reversing order by process."""
    from itertools import combinations

    live = bool(state["inputs"])
    rows = {}
    for a, b in combinations(trials, 2):
        entry = [trials[k]["visible"]["rows"].get("entry") for k in (a, b)]
        name = a + "-" + b
        if not all(row and all(r["check"]["passed"] for r in row["attempts"]) for row in entry):
            rows[name] = None
            continue
        left, right = (a, b) if index == 1 else (b, a)
        current = None
        if live:
            current = (
                *(program.entry(path / k / "experiment.py", state["spec"]) for k in (left, right)),
                state["inputs"]["visible"],
            )
        rows[name] = compare(
            path / "direct" / name / str(index), dict(state["plan"], contrast=index), "visible", left, right, current
        )
    return rows


def finish(root, name, assets=None, index=0):
    protocol = read_checkpoint(root / "protocol.json")
    path = root / name
    policies = read_checkpoint(root / "decisions.json")[name]["policies"]
    state = prepare(path, protocol["tasks"][name], protocol, assets)
    trials = evaluate(path, state, policies)
    choices, deployments = decisions(path, state, policies, trials)
    if assets:
        rows = contrasts(path, state, trials, index)
        seal(path / f"direct-{index}.json", fingerprint(rows), True)
        print(name, index, "verified", [(k, v["verified"]) for k, v in deployments.items()], flush=True)
        return
    direct = [contrasts(path, state, trials, i) for i in (1, 2)]
    for i, rows in enumerate(direct, 1):
        seal(path / f"direct-{i}.json", fingerprint(rows), False)
    pairs = sum(s["pairs"] for t in trials.values() for s in t.values())
    checks = sum(r["pairs"] for rows in direct for r in rows.values() if r)
    pilot = state["plan"]["frozen"]["pilot"]
    if len(list(path.rglob("pairs/*.json"))) != pairs + checks + pilot["pairs"]:
        raise ValueError("extra or missing measurement")
    if len(list(path.rglob("decision-*.json"))) != sum(p["costs"]["model_calls"] for p in policies.values()):
        raise ValueError("extra or missing model call")
    return dict(
        trials=trials,
        choices=choices,
        deployments=deployments,
        direct=direct,
        pairs=pairs,
        direct_pairs=checks,
        setup=state["setup"],
        pilot=pilot,
        policies=policies,
    )


def repeat(root, assets, index):
    import torch

    with torch.no_grad(), execution_lock(discovery.GPU):
        for name in read_checkpoint(root / "protocol.json")["order"]:
            finish(root, name, assets, index)


def head_to_head(direct, target, reference):
    if not target or not reference or target == reference:
        return "not_applicable"
    if len(direct) != 2:
        return "inconclusive"
    order = []
    for i, rows in enumerate(direct):
        name = reference + "-" + target
        forward = name in rows
        row = rows.get(name if forward else target + "-" + reference)
        if not row:
            return "unavailable"
        if row["outcome"] not in (GAIN, "performance_regression"):
            return "inconclusive"
        stats = row["attempts"][0]["stats"]
        if row["outcome"] == "performance_regression" and max(stats["deltas_ms"]) >= -max(
            stats["threshold_ms"], stats["candidate_ms"] * POLICY["minimum_gain"]
        ):
            return "inconclusive"
        order.append((row["outcome"] == GAIN) == (forward != bool(i)))
    return "win" if all(order) else "loss" if not any(order) else "inconclusive"


def economics(deployment, ms):
    from math import floor

    margins = deployment.get("margins", []) if deployment.get("verified") else []
    saved = [min((gain * n - fixed for gain, fixed in margins), default=0.0) for n in HORIZONS]
    if ms is None:
        return dict(payback=None, savings=saved, utility=None)
    payback = max((floor((ms + fixed) / gain) + 1 for gain, fixed in margins), default=None)
    return dict(payback=payback, savings=saved, utility=[v - ms for v in saved])


def delivery(deployment, cost):
    recheck = deployment.get("recheck_ms", 0)
    full = wall_sum((cost, recheck))
    values = economics(deployment, full)
    return dict(rebuild_ms=recheck, delivery_ms=full, full_payback=values["payback"], full_net=values["utility"])


def arm_cost(setup, choice, costs, deployment):
    model = None if costs["model_durations_unknown"] else costs["model_ms"]
    cost = wall_sum((setup, choice["trial_ms"], model, deployment.get("wall_ms", 0)))
    return dict(cost=cost, pairs=choice["pairs"], **economics(deployment, cost), **delivery(deployment, cost))


def outcomes(data):
    policies, trials = data["policies"], data["trials"]
    first = next(iter(trials))
    keys = {arm: p["key"] for arm, p in policies.items()}
    counts = Counter(keys.values())
    result = {}
    for arm, p in policies.items():
        k = p["key"]
        chosen = data["choices"][arm]
        winner = chosen["selected"]
        deployment = data["deployments"].get(winner, {})
        verified = deployment.get("verified", False)
        valid = p["valid"]
        executed = bool(k and k != first)
        checked = executed and all(
            "entry" in s["rows"] and all(a["check"]["passed"] for a in s["rows"]["entry"]["attempts"])
            for s in trials[k].values()
        )
        wins = {}
        for other, ref in dict(parent=first, grid=keys["grid"], local=keys["local"]).items():
            wins[other] = head_to_head(data["direct"], k, ref) if valid else "not_applicable"
        default = keys["local"]
        changed = valid and k != default
        deployed = bool(valid and executed and winner == k and verified)
        result[arm] = dict(
            valid=valid,
            proposed=valid and bool(k),
            executed=executed,
            correct=checked,
            unique=valid and bool(k) and counts[k] == 1,
            changed=changed,
            recommended=deployment.get("reason") == "passed",
            verified=verified,
            winner=winner if verified else None,
            direct=wins,
            baseline_improved=deployed,
            parent_improved=deployed and wins["parent"] == "win",
            counterfactual_win=deployed and counts[k] == 1 and changed and all(v == "win" for v in wins.values()),
            speedup=deployment.get("speedup", 1.0),
            **arm_cost(data["setup"], chosen, p["costs"], deployment),
        )
    best = max(x["savings"][1] for x in result.values())
    for arm, row in result.items():
        row["regret"] = best - row["savings"][1]
        row["stop_regret"] = row["regret"] if not keys[arm] and row["valid"] else None
    return result


def contributions(direct, authors, verified):
    """One credit per implementation. Never give the planner ownership of its fallback."""
    credit = Counter()
    first = next(iter(authors))
    if first in verified.values():
        credit["public"] += 1
    for key, names in authors.items():
        if key == first or not names:
            continue
        model = names & {"agent", "combined"}
        group = ("shared" if model and names-model else "model_only" if model else
                 "memory_only" if names=={"memory"} else "deterministic")
        credit[group+"_proposed"] += 1
        if not any(verified.get(a)==key for a in names):
            continue
        if all(head_to_head(direct,key,ref)=="win" for ref in authors if ref!=key):
            credit[group+"_won"] += 1
            if len(names)==1:
                credit["exclusive_"+next(iter(names))] += 1
                if names == {"combined"}:
                    credit["memory_increment"] += 1
    return credit


def transfer(a, b, arms):
    x, y = arms[a], arms[b]
    if not (x["valid"] and y["valid"]):
        return "insufficient"
    if x["winner"] == y["winner"]:
        return "neutral"
    if x["winner"] and y["winner"]:
        return "insufficient"
    return "positive" if y["winner"] else "negative"


def report(all_tasks):
    from statistics import geometric_mean

    rows = {k: outcomes(data) for k, data in all_tasks.items()}
    for name, data in all_tasks.items():
        authors = {k:{a for a,p in data["policies"].items() if p["key"]==k and p["valid"]}
                   for k in data["trials"]}
        print(name, "contributions",dict(contributions(data["direct"],authors,{a:r["winner"] for a,r in rows[name].items()})))
        print(
            name,
            "initial",
            next(iter(data["trials"])),
            "direct",
            [(k, [rows_[k]["outcome"] if rows_[k] else "-" for rows_ in data["direct"]]) for k in data["direct"][0]],
        )
        for arm, r in rows[name].items():
            print(arm, data["policies"][arm]["key"], r["winner"], r["direct"], "payback", r["payback"])
        for key, status in data["deployments"].items():
            print("deployment", key, status["reason"], "verified", status["verified"], status.get("speedup"))
    for arm in ARMS:
        selected = [row[arm] for row in rows.values()]
        counts = Counter()
        for x, data in zip(selected, all_tasks.values()):
            counts.update({k: int(v) for k, v in x.items() if isinstance(v, bool)})
            costs = data["policies"][arm]["costs"]
            counts.update(
                pairs=x["pairs"],
                requests=costs["model_calls"],
                tokens=costs["tokens"].get("total_tokens", 0),
                model_ms=costs["model_ms"],
                deployment_regret=x["regret"],
                stop_regret=x["stop_regret"] or 0,
                stops=int(x["stop_regret"] is not None),
            )
            for k, v in x["direct"].items():
                counts[k + "_" + v] += 1
        cost = wall_sum(x["cost"] for x in selected)
        print(arm, "rebuild ms", wall_sum(x["rebuild_ms"] for x in selected), "delivery ms",
              wall_sum(x["delivery_ms"] for x in selected), "full payback", [x["full_payback"] for x in selected])
        net = (
            None
            if cost is None
            else [round(sum(x["utility"][i] for x in selected) / 1000, 3) for i in range(len(HORIZONS))]
        )
        counts["default_agreement"] = counts["valid"] - counts["changed"]
        print(arm, len(selected), dict(counts), "deployment geomean", geometric_mean(x["speedup"] for x in selected),
              "search ms", cost, "net seconds", net)
    for a, b in [("local", "memory"), ("agent", "combined")]:
        print(
            a,
            b,
            Counter(transfer(a, b, row) for row in rows.values()),
            "pairs saved",
            sum(row[a]["pairs"] - row[b]["pairs"] for row in rows.values()),
        )
    trials = [s for d in all_tasks.values() for t in d["trials"].values() for s in t.values()]
    measurements = [r for s in trials for r in s["rows"].values()]
    direct = [r for d in all_tasks.values() for block in d["direct"] for r in block.values() if r]
    print(
        "measurement attempts",
        Counter((r["attempts"][0]["outcome"], r["attempts"][-1]["outcome"]) for r in measurements),
    )
    print("direct", Counter(r["outcome"] for r in direct))
    print(
        "physical",
        dict(
            tasks=len(rows),
            entries=sum(len(d["trials"]) for d in all_tasks.values()),
            pairs=sum(s["pairs"] for s in trials),
            direct_pairs=sum(r["pairs"] for r in direct),
            pilot_pairs=sum(d["pilot"]["pairs"] for d in all_tasks.values()),
            gpu_ms=sum(r["gpu_ms"] for r in measurements),
            direct_ms=sum(r["gpu_ms"] for r in direct),
            pilot_ms=sum(d["pilot"]["gpu_ms"] for d in all_tasks.values()),
            retry_ms=sum(r["retry_ms"] for r in measurements),
            jit_ms=sum(
                a["check"].get("execution", {}).get("jit_ms") or 0 for r in measurements for a in r["attempts"]
            ),
            trial_wall_ms=wall_sum(t["wall_ms"] for t in trials),
            prep_ms=wall_sum(d["setup"] for d in all_tasks.values()),
            deploy_ms=wall_sum(
                v
                for d in all_tasks.values()
                for s in d["deployments"].values()
                for v in (s["wall_ms"], s["recheck_ms"])
            ),
        ),
    )
    return rows


def study(root, *, publish=None):
    root = root.resolve()
    if publish is None:
        names = verify_manifest(root)
    files = set()
    token = replay_files.set(files)
    try:
        result = replay(root)
    finally:
        replay_files.reset(token)
    expected = {p.relative_to(root).as_posix() for p in files if p.is_relative_to(root)}
    if publish is not None:
        names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix in (".json",".py",".diff")}
    if names != expected:
        raise ValueError(f"undeclared experiment files: {sorted(names ^ expected)[:3]}")
    if publish:
        from zipfile import ZIP_DEFLATED, ZipFile
        from kernelagent.evidence.portfolio import sha256

        with ZipFile(publish, "x", compression=ZIP_DEFLATED) as archive:
            manifest = []
            for name in sorted(expected):
                manifest.append(f"{sha256(root/name)}  {name}\n")
                archive.write(root/name, name)
            archive.writestr("SHA256SUMS", "".join(manifest))
    return result


def replay(root):
    protocol = read_checkpoint(root / "protocol.json")
    records = adaptive.development()
    if protocol["version"] == 7:
        from benchmarks.synthesis import replay as replay_plans
        return replay_plans(root, protocol, records)
    config = protocol["planner"]
    if (not config["id"] or config["timeout"] != 75 or config["max_tokens"] != 768
            or design(config, records) != protocol):
        raise ValueError("changed shared experiment protocol")
    seal(root / "snapshot.json", records, False)
    audit_summary(root / "audit", protocol["audit_runs"])
    proposals(root, protocol, records, False)
    tasks = {n: finish(root, n) for n in protocol["order"]}
    return report(tasks)


def run(root, assets):
    from multiprocessing import get_context

    records = adaptive.development()
    protocol = design(planner(), records)
    if not protocol["planner"]["id"]:
        raise ValueError("missing planner")
    seal(root / "protocol.json", protocol, True)
    seal(root / "snapshot.json", records, True)
    with get_context("spawn").Pool(1, maxtasksperchild=1) as worker:
        for i in range(1, protocol["audit_runs"] + 1):
            worker.apply(audit_process, (root / "audit", i))
        for name in protocol["order"]:
            if not (root / name / "state.json").exists():
                worker.apply(collect, (root, name, assets))
        proposals(root, protocol, records, True)
        for name in protocol["order"]:
            worker.apply(collect, (root, name, assets))
        for i in (1, 2):
            worker.apply(repeat, (root, assets, i))


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--live", action="store_true", help="authorize up to 16 real requests and serial CUDA")
    parser.add_argument("--synthesis", action="store_true", help="collect three-candidate plan trials (up to 12 real calls)")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--publish", type=Path, help="verify a completed working directory and create a new ZIP")
    args = parser.parse_args()
    if bool(args.assets) != args.live or args.live and not args.publish:
        parser.error("collection requires --assets, --live and --publish")
    if args.live:
        if args.synthesis:
            from benchmarks.synthesis import run as collect_plans
            collect_plans(args.root,args.assets)
        else:
            run(args.root, args.assets)
    if args.root.is_file():
        with TemporaryDirectory(prefix="ka-") as tmp, ZipFile(args.root) as evidence:
            if len(set(evidence.namelist())) != len(evidence.filelist):
                raise ValueError("duplicate archive members")
            evidence.extractall(tmp)
            study(Path(tmp))
    else:
        study(args.root, publish=args.publish)
