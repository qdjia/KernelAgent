"""Budgeted search on public program regions. Only the frozen shortlist sees Selection."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from kernelagent.agent import experience
from kernelagent.agent.decision import call_metrics
from kernelagent.agent.model_api import model_settings
from kernelagent.agent.regions import OFFLINE, attribution, choose
from kernelagent.agent.search import baseline_drift
from kernelagent.analysis import regions
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking import confirmation, costs, reliability
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.optimization.regions import implementation, opportunities, splice
from kernelagent.runtime import dispatch, inductor, program
from kernelagent.runtime.inputs import (inputs_for, load_entry, profile_entry, validate_inputs, witness_plan)
from kernelagent.runtime.intake import specification
from kernelagent.runtime.trials import cached, check_candidate, freeze_text, label_profile, read_checkpoint, sysinfo

TIMING = dict(warmup=128, samples=21, block_size=16, rounds=3, rtol=.001, atol=.0001)
GPU = Path.home()/".kernelagent/gpu-benchmark.lock"
SCENES = ("visible", "selection", "final")


def run(root, source, entry=None, constraints=None, settings=None, *, captured=None, origin=None,
        reference=None, agent="local", limit=3, pair_budget=None, expected_calls=100000, memory=None, version=13, model_limit=None):
    begin = perf_counter()
    import torch

    spec, body, normalized, _ = regions.parse(source, entry, normalize=True)
    lifted = regions.function(spec["names"], body)
    with torch.no_grad(), execution_lock(root/".run.lock"):
        with execution_lock(GPU):
            if captured is None:
                if settings is None:
                    scenes, _ = specification(lifted, "op", constraints or {}, 64 << 20, None, 71)
                    settings = dict(TIMING, **scenes)
                settings = validate_inputs(settings, lifted, "op")
                if "final" not in settings:
                    raise ValueError("provide visible, selection and final")
                captured = [inputs_for(c)[0] for c in (*settings["scenarios"], settings["final"])]
                origin = settings
            timing = {k: settings[k] for k in TIMING} if settings else TIMING
            inputs = dict(zip(SCENES, captured, strict=True))
            metadata = {k:program.metadata(v) for k,v in inputs.items()}
            if len({fingerprint(v) for v in metadata.values()}) != 3:
                raise ValueError("independent samples required")
            unit = 3*timing["rounds"]
            version = read_checkpoint(root/"plan.json")["version"] if (root/"plan.json").is_file() else version
            plan = dict(version=version, source=source, entry=spec["entry"], runtime=sysinfo(), timing=timing,
                        environment=inductor.environment(), inputs=metadata, origin=origin, agent=agent,
                        expected_calls=expected_calls, compiler=dict(expected_calls=expected_calls), contract=22,
                        model=model_settings("planner")["planner_model"] if agent not in OFFLINE and model_limit != 0 else None,
                        limit=limit, budget=pair_budget if pair_budget is not None else unit*(4*limit+2))
            if version >= 7:
                plan["measurement"] = reliability.POLICY
                if pair_budget is None:
                    plan["budget"] = 2 + unit * (1 + reliability.POLICY["repeats"]) * (4 * limit + 2)
                if plan["budget"] < 2 + unit * (1 + reliability.POLICY["repeats"]):
                    raise ValueError("reserve two calibration pairs and one complete comparison with retry")
            if version >= 10:
                plan["device_index"] = torch.cuda.current_device()
                if pair_budget is None:
                    plan["budget"] += confirmation.budget(timing)
            if version >= 11:
                cap = 0 if agent in OFFLINE else limit
                plan["model_limit"] = cap if model_limit is None else model_limit
                if type(plan["model_limit"]) is not int or not 0 <= plan["model_limit"] <= cap:
                    raise ValueError(f"max-model-calls must be 0..{cap} for {agent}")
            elif model_limit is not None:
                raise ValueError("start a new run to change model budget")
            if version >= 4:
                plan["memory"] = memory is not None
            if not 1 <= limit <= 3 or plan["budget"] < unit or expected_calls < 1:
                raise ValueError(f"expected 1..3 candidates, positive horizon and at least {unit} pairs")
            if agent not in OFFLINE and plan.get("model_limit",limit) and not plan["model"]:
                raise ValueError("provide the authorized planner using uv run --env-file .env")
            if fingerprint(cached(root/"plan.json", fingerprint(plan), lambda: plan)[0]) != fingerprint(plan):
                raise ValueError("stored plan differs")
            freeze_text(root/"original.py", source)
            freeze_text(root/"normalized.py", normalized)
            if (root/"region.json").exists():
                return verify(root)
            baseline = program.entry(root/"original.py", spec)
            target = program.entry(root/"normalized.py", spec)

            def trace():
                if reference:
                    prior = read_checkpoint(reference/"plan.json")
                    if fingerprint(dict(prior, agent=agent, model=plan["model"])) != fingerprint(plan):
                        raise ValueError("shared Visible experiment conditions differ")
                    return read_checkpoint(reference/"profile.json", fingerprint(prior))
                check = check_candidate(baseline, target, inputs["visible"], dict(timing, rtol=0, atol=0))
                if not check["passed"]:
                    raise ValueError(f"normalization failed: {check}")
                return label_profile(profile_entry(target, root/"normalized.py", inputs["visible"], graph=True),
                                     normalized.splitlines(), "visible")

            profile, profile_reused = cached(root/"profile.json", fingerprint(plan), trace)
        started = perf_counter()
        result = search(root, plan, profile, spec, (baseline, inputs), memory, begin=begin)
        result["elapsed_ms"] = None if profile_reused else (perf_counter()-started)*1000
        if version >= 4:
            result["total_ms"] = None if profile_reused else (perf_counter()-begin)*1000
            if version >= 5 and profile_reused:
                result["first_correct_ms"] = None
        if version >= 8:
            result["economics"] = delivery_costs(result)
        cached(root/"region.json", fingerprint(result), lambda: result)
    return verify(root)


def delivery_costs(result):
    status = result.get("deployment", {})
    rebuild = status.get("recheck_ms", 0)
    total = result["total_ms"]
    search_ms = None if total is None or rebuild is None else total - rebuild
    if search_ms is not None and search_ms < 0:
        raise ValueError("rebuild exceeds delivery time")
    return dict(search_ms=search_ms, horizons=list(costs.HORIZONS), **costs.net(status, search_ms),
                **costs.delivery(status, search_ms))


def boundary(root, cut, inputs, context):
    """Seal actual prefix identities and independent alternate samples, without storing activations."""
    path = root/(cut["row"]["id"]+".json")
    values = {}
    if inputs:
        prefix = load_entry(cut["prefix"], "<prefix>", "op")
        values = {name:prefix(*xs) for name,xs in inputs.items()}

    def freeze():
        cases = [dict(name=k, seed=71+i, args=program.metadata(xs)) for i,(k,xs) in enumerate(values.items())]
        digests = {c["name"]:[a["digest"] for a in c["args"]] for c in cases}
        if len({tuple(d) for d in digests.values()}) != 3:
            raise ValueError("cut would reuse a held-out sample")
        witnesses = witness_plan(dict(scenarios=cases[:2], final=cases[-1]), digests, materialized=values)
        return [dict(c, witnesses=witnesses[c["name"]]) for c in cases]

    if inputs:
        cases, reused = cached(path, context, freeze)
    else:
        cases, reused = read_checkpoint(path, context), True
    if reused:
        if inputs and any(program.metadata(values[c["name"]]) != c["args"] for c in cases):
            raise ValueError("region boundary changed")
        digests = {c["name"]:[a["digest"] for a in c["args"]] for c in cases}
        witness_plan(dict(scenarios=cases[:2], final=cases[-1]), digests,
                     sealed={c["name"]:c["witnesses"] for c in cases})
    return {c["name"]:c for c in cases}, values


def launch_contract(plan, spec, cut, action, cases):
    """Bind actual prefix values to input ports and the regenerated implementation."""
    from kernelagent.optimization.reduction import shapes_for

    program_spec = cut["program"]
    _, symbol = implementation(cut, action)
    if set(cases) != set(SCENES):
        raise ValueError("incomplete cut boundary")
    for scene, case in cases.items():
        ports = dict(zip(spec["names"], plan["inputs"][scene], strict=True))
        args = case["args"]
        for name, dtype, arg in zip(cut["row"]["inputs"], program_spec["dtypes"], args, strict=True):
            if (arg["dtype"] != dtype or arg["device"] != "cuda" or arg.get("layout", "contiguous") != "contiguous"
                    or name in ports and ports[name] != arg):
                raise ValueError("cut input differs from entry contract")
        if symbol:
            if "anchor" in program_spec:
                shapes = shapes_for(args[program_spec["anchor"]]["shape"])
                expected = [shapes[role] for role in program_spec["scopes"][:len(args)]]
            else:
                expected = [args[0]["shape"]] * len(args)
            if [arg["shape"] for arg in args] != expected:
                raise ValueError("inconsistent launch input shapes")
    launches = dispatch.contract(symbol, cases, plan["device_index"], compiled=action["route"] == "inductor")
    if plan["version"] >= 11:
        whole = cut["row"]["span"] == [0, len(regions.parse(plan["source"], plan["entry"], normalize=True)[1])]
        for row in launches.values():
            row["whole"] = whole
    return launches


def evidence(result, version):
    public = {k:result[k] for k in ("outcome", "gpu_ms", "pairs")}
    if version >= 12:
        public["eligible"] = confirmation.promising(result)
    check = result["check"]
    public.update({k:check[k] for k in ("passed", "kind", "max_abs_error") if k in check})
    if "execution" in check:
        public.update({k:check["execution"][k] for k in ("kernels", "elapsed_ms", "actual")})
    if version >= 5:
        if check.get("kind") == "numeric":
            public["error_summary"] = [line[:140] for line in check["reason"].splitlines()
                                       if line.startswith(("Mismatched elements:", "Greatest absolute difference:"))]
        if "execution" in check:
            public.update({k:v for k,v in check["execution"].items()
                           if k in ("block","num_warps","jit_ms","graphs","failure")})
    if "stats" in result:
        public.update({k:result["stats"][k] for k in ("baseline_ms","candidate_ms","speedup","threshold_ms")})
    return public


def independent(a, b, graph):
    """No overlap or transitive dependency in either direction."""
    left, right = set(a["nodes"]), set(b["nodes"])
    if left & right:
        return False
    owners = {}
    for node in graph["nodes"]:
        parents = set().union(*(owners.get(x, set()) for x in regions.references(node["arguments"])))
        key = node["id"]
        if key in left and parents & right or key in right and parents & left:
            return False
        for out in node["outputs"]:
            owners[out] = parents | {key}
    return True


def search(root, plan, profile, spec, live=None, memory=None, *, begin=None):
    rows, cuts, text = opportunities(plan, profile)
    baseline, inputs = live or (None, None)
    replay = not live
    context = fingerprint([plan, profile])
    hints = None
    if plan.get("memory"):
        path = root/"experience.json"
        snapshot = read_checkpoint(path, context) if replay else cached(
            path, context, lambda: experience.lookup(memory, plan, cuts))[0]
        if not valid_time(snapshot["ms"]):
            raise ValueError("invalid retrieval time")
        context = fingerprint([context, snapshot])
        hints = dict(snapshot)
    unit = plan["timing"]["rounds"]*3
    remaining = plan["budget"]
    independent_gate = plan["version"] >= 10
    reserve = confirmation.budget(plan["timing"]) if independent_gate else 0
    reliable = plan["version"] >= 7
    if reliable:
        if plan["measurement"] != reliability.POLICY:
            raise ValueError("unknown measurement protocol")
        with execution_lock(GPU) if live else nullcontext():
            pilot = reliability.calibrate(root, plan, (baseline, inputs["visible"]) if live else None)
        remaining -= pilot["pairs"]
        unit *= 1 + reliability.POLICY["repeats"]
        plan = dict(plan, timing=dict(plan["timing"], block_size=pilot["block"]), pilot=pilot, context=context)
    economic = plan["version"] >= 11
    if economic:
        plan["pilot_ms"] = pilot["center_ms"]
        startup = costs.marginal(plan, [], call_metrics([]), remaining-reserve)
        estimate = costs.exploration_estimate(startup, plan["version"])
        viable = startup["upper_ms"] > estimate
        if plan["version"] >= 12:
            startup["exploration_estimate_ms"] = estimate
    trace = [] if plan["version"] >= 5 else None
    calls, history, trials = [], [], []
    boundaries, drift, patches = {}, {}, {}
    blocked = False
    drifted = set()
    first_correct = None

    def test(t, phase, scene):
        with execution_lock(GPU) if live else nullcontext():
            return measure(t, phase, scene)

    def measure(t, phase, scene):
        nonlocal remaining, blocked
        folder = root/t["id"]/phase
        folder_id = dict(candidate_id=t["id"], phase=phase, context=context)
        current = None
        compiled, kernel = False, None
        scope = phase
        if phase == "local":
            action = t["action"]
            key = action["id"]
            cut = cuts[key]
            scope = key
            code, kernel = implementation(cut, action)
            compiled = bool(kernel) or action["route"] == "inductor"
            program.artifact(folder/"candidate.py", code, replay)
            source = cut["fact"]["expression"]
            if key not in boundaries:
                boundaries[key] = boundary(root, cut, inputs, fingerprint([context, key]))
            cases, values = boundaries[key]
            case = cases[scene]
            if live:
                current = (load_entry(source, "<cut>", "op"),
                           load_entry(code, folder/"candidate.py", "op", kernel=kernel), values[scene])
        else:
            case = dict(args=plan["inputs"][scene])
            if live:
                current = (baseline, program.entry(root/t["id"]/"experiment.py", spec), inputs[scene])
        group = drift.setdefault(scope, [])
        if reliable:
            local = dict(case=case, kernel=kernel, compiled=compiled) if phase == "local" else None
            row = reliability.compare(folder, plan, scene, scope, t["id"], current, local=local, observations=group)
            attempts = row.pop("attempts")
            result = dict(attempts[0], **row, retries=attempts[1:])
        else:
            result, measurements = program.compare(folder, scene, plan, dict(folder_id, inputs=fingerprint(case)),
                                                   case, current, kernel=kernel, compiled=compiled)
            group.append(dict(measurements=measurements))
        t[phase][scene] = result
        remaining -= result["pairs"]
        if baseline_drift(group):
            drifted.add(scope)
            blocked |= not independent_gate
        blocked |= result["outcome"] == "measurement_path_changed"
        return passed(result)

    def join(t, actions):
        code = splice(text, [(cuts[a["id"]],a) for a in actions])
        patches[t["id"]] = code
        program.patch(root/t["id"], plan["source"], code, replay)
        return test(t, "entry", "visible")

    def passed(record):
        if independent_gate and record:
            return confirmation.promising(record)
        return record.get("outcome") == ("confirmed_improvement" if reliable else "passed")

    stop = "candidate_limit"
    # Reserve Selection for every promising path before offering another Visible experiment.
    reserved = reserve if economic or remaining >= 4*unit + reserve else 0
    for _ in range(plan["limit"]):
        if economic and not viable and plan["agent"] not in ("feedback", "selection"):
            stop = "horizon_too_short"
            break
        required = 4*unit if economic or independent_gate and history else unit
        if remaining-reserved < required:
            stop = "pair_budget"
            break
        action = choose(root, plan, cuts, history, calls, remaining-reserved, replay, memory=hints, trace=trace)
        if not action or action["route"] == "stop":
            stop = "agent_stop" if action else "no_more_routes"
            if trace and trace[-1]["reason"] in ("visible_entry_passed", "cannot_validate_entry",
                                                "remaining_savings_below_spend", "no_marginal_headroom",
                                                "submit_retested_recipe", "submit_stable_entry", "submit_screened_alternatives"):
                stop = trace[-1]["reason"]
            if hints and hints.get("early_stop"):
                stop = "retested_entry_passed"
            break
        cut = cuts[action["id"]]
        code, _ = implementation(cut, action)
        key = fingerprint([action, code])[:20]
        parent = history[-1]["candidate"] if history else None
        if plan["version"] >= 3:
            parent = next((c["output"].get("parent") for c in reversed(calls)
                           if abs(c["turn"]) == len(history)+1 and "output" in c), None)
        trial = dict(id=key, parent=parent, action=action, local={}, entry={})
        trials.append(trial)
        local_gain = test(trial, "local", "visible")
        if begin is not None and first_correct is None and trial["local"]["visible"]["check"]["passed"]:
            first_correct = (perf_counter()-begin)*1000
        record = evidence(trial["local"]["visible"], plan["version"])
        if local_gain and not blocked and remaining-max(reserved, reserve) >= 3*unit and join(trial, [action]):
            reserved += 2*unit
        public = dict(action=action, candidate=key, local=record, gpu_ms=record["gpu_ms"])
        if trial["entry"]:
            public["entry"] = evidence(trial["entry"]["visible"], plan["version"])
            public["gpu_ms"] += public["entry"]["gpu_ms"]
        history.append(public)
        if blocked:
            stop = "global_instability"
            break

    promising = [t for t in trials if passed(t["entry"].get("visible", {}))]
    # At most one joint experiment, on disjoint dataflows with independent local gains.
    if (not blocked and stop != "agent_stop" and remaining-reserved >= 2*unit
            and (trace is None or len(trials) < plan["limit"] and stop == "no_more_routes")):
        gains = [t for t in trials if passed(t["local"]["visible"]) and t["entry"]]
        if gains:
            a = gains[0]
            b = next((t for t in gains if independent(cuts[a["action"]["id"]]["row"],
                                                      cuts[t["action"]["id"]]["row"], profile["graph"])), None)
            extra = sum(t not in promising for t in (a,b)) if b else 0
            if b and remaining-reserved >= (2+extra)*unit:
                parents = [a["id"], b["id"]]
                joint = dict(id=fingerprint(parents)[:20], parents=parents, entry={})
                trials.append(joint)
                if join(joint, [a["action"],b["action"]]):
                    promising.append(joint)

    # No decisions below this point can feed the model.
    shortlist = [] if blocked else [t["id"] for t in promising]
    seal = fingerprint([context, calls, history, shortlist, remaining])
    path = root/"selection.json"
    saved = read_checkpoint(path, seal) if replay else cached(path, seal, lambda: shortlist)[0]
    if saved != shortlist:
        raise ValueError("selection differs from public evidence")
    winners = []
    for t in promising:
        if blocked:
            break
        parents = t.get("parents", [t["id"]])
        local = [r for r in trials if r["id"] in parents]
        for r in local:
            if not blocked and "selection" not in r["local"]:
                test(r, "local", "selection")
        if not blocked and all(passed(r["local"]["selection"]) for r in local) and test(t, "entry", "selection"):
            winners.append(t)
    if remaining < 0:
        raise ValueError("exceeded pair budget")
    result = dict(identity=context, hotspots=rows, regions=[c["fact"] for c in cuts.values()], stop=stop, trials=trials,
                  recommended=False, calls=calls, costs=call_metrics(calls), used_pairs=plan["budget"]-remaining,
                  public=history, reason="global_instability" if blocked else "no_confirmed_entry")
    if reliable:
        result["pilot"] = pilot
    if economic:
        result["startup"] = dict(startup, worthwhile=viable, affordable=plan["budget"]>=2+4*unit+reserve)
    if independent_gate:
        result["exploration_drift"] = sorted(drifted)
        if blocked:
            result["reason"] = "measurement_path_changed"
        elif not winners:
            result["reason"] = stop if stop in ("pair_budget","horizon_too_short") else "no_promising_entry"
    if winners and not blocked:
        winner = max(winners, key=lambda t:min(r["stats"]["speedup"] if independent_gate else r["score"]
                                               for r in t["entry"].values()))
        # Only copy a deployment into the public root after independent validation.
        with execution_lock(GPU) if live else nullcontext():
            if independent_gate:
                actions = [r["action"] for r in trials if r["id"] in winner.get("parents", [winner["id"]])]
                launches = {}
                for action in actions:
                    key = action["id"]
                    contracts = launch_contract(plan, spec, cuts[key], action, boundaries[key][0])
                    for name, contract in contracts.items():
                        scene = launches.setdefault(name, dict(device=contract["device"], work={}, compiled=False))
                        if "whole" in contract:
                            scene["whole"] = contract["whole"]
                        scene["work"].update(contract["work"])
                        scene["compiled"] |= contract["compiled"]
                confirmed = confirmation.confirm(root, spec, plan, winner["id"], actions, launches,
                                                 fingerprint([seal, trials]), inputs)
                result["confirmation"] = confirmed
                result["used_pairs"] += confirmed["pairs"]
                if result["used_pairs"] > plan["budget"]:
                    raise ValueError("confirmation exceeded pair budget")
                reason = confirmed["reason"]
                deployment = confirmed.pop("deployment", None)
            elif plan["version"] >= 8:
                deployment = program.validate_delivery(root, spec, plan, winner, inputs)
                reason = deployment["reason"]
                if reason == "passed" and not deployment["verified"]:
                    reason = "rebuild_failed"
            else:
                deployment, reason = program.final(root, spec, plan, winner, inputs)
        if reason == "passed":
            program.patch(root, plan["source"], patches[winner["id"]], replay)
            result["selected"] = winner["id"]
        if deployment is not None:
            result["deployment"] = deployment
        result.update(reason=reason, recommended=reason == "passed")
    if trace is not None:
        result["first_correct_ms"] = first_correct
    if plan["version"] >= 3:
        result["decisions"] = attribution(result, trace)
    if hints:
        result["experience"] = hints
    if hints and trace is None:
        for step in result["decisions"]:
            if step["source"] == "local" and step["executed"] and (
                    step["executed"] == hints.get("first") or step["executed"] != step["default"]):
                step["source"] = "memory"
    return result


def verify(root):
    plan = read_checkpoint(root/"plan.json")
    if "version" not in plan:
        from kernelagent.studies.discovery import verify as legacy
        return legacy(root)
    if (plan["version"] not in range(2, 14)
            or (plan["version"] >= 4 and type(plan.get("memory")) is not bool)
            or (plan["version"] < 4 and "memory" in plan)
            or plan["contract"] != 22 or plan["compiler"]["expected_calls"] != plan["expected_calls"]
            or plan["agent"] not in (*OFFLINE, "selection", "feedback", "cost-aware", "adaptive")
            or plan["version"] < 5 and plan["agent"] in ("adaptive", "early", "grid")
            or 5 <= plan["version"] < 11 and ((plan["agent"] in OFFLINE) != (plan["model"] is None))
            or plan["version"] >= 11 and (type(plan["model_limit"]) is not int
                or not 0 <= plan["model_limit"] <= (0 if plan["agent"] in OFFLINE else plan["limit"])
                or bool(plan["model_limit"]) != bool(plan["model"]))
            or not 1 <= plan["limit"] <= 3 or plan["expected_calls"] < 1
            or len({fingerprint(plan["inputs"][k]) for k in SCENES}) != 3):
        raise ValueError("unknown region protocol")
    spec, _, text, _ = regions.parse(plan["source"], plan["entry"], normalize=True)
    program.artifact(root/"original.py", plan["source"], True)
    program.artifact(root/"normalized.py", text, True)
    profile = read_checkpoint(root/"profile.json", fingerprint(plan))
    result = search(root, plan, profile, spec)
    saved = read_checkpoint(root/"region.json")
    result["elapsed_ms"] = saved["elapsed_ms"]
    if plan["version"] >= 4:
        result["total_ms"] = total = saved["total_ms"]
        if (total is None) != (saved["elapsed_ms"] is None) or total is not None and (
                not valid_time(total) or total < saved["elapsed_ms"]):
            raise ValueError("invalid end-to-end time")
    if plan["version"] >= 5:
        first = result["first_correct_ms"] = saved["first_correct_ms"]
        passed = next((t for t in result["public"] if t["local"]["passed"]), None)
        if ((first is not None) != (total is not None and passed is not None)
                or first is not None and (not valid_time(first) or not passed["local"]["gpu_ms"] <= first <= total)):
            raise ValueError("invalid time to first correct local trial")
    minimum = result["costs"]["model_ms"]
    if plan["version"] >= 4:
        minimum += result.get("experience", {}).get("ms", 0)
        minimum += sum(v["gpu_ms"] + v.get("settle_ms", 0) for t in result["trials"]
                       for stage in ("local", "entry") for v in t.get(stage, {}).values())
    if plan["version"] >= 7:
        minimum += result["pilot"]["gpu_ms"]
    if "confirmation" in result:
        wall = result["confirmation"]["wall_ms"]
        if wall is None and saved["total_ms"] is not None:
            raise ValueError("unknown confirmation duration")
        minimum += wall or 0
    if plan["version"] >= 8:
        result["economics"] = delivery_costs(result)
        if "deployment" in result:
            status = result["deployment"]
            wall = costs.wall_sum([status["wall_ms"], status["recheck_ms"]])
            if wall is None:
                if saved["total_ms"] is not None:
                    raise ValueError("unrecorded deployment duration")
            else:
                minimum += wall
    if saved["elapsed_ms"] is not None and (not valid_time(saved["elapsed_ms"]) or saved["elapsed_ms"] < minimum):
        raise ValueError("invalid search time")
    if len(list(root.glob("decision-*.json"))) != len(result["calls"]) or len(list(root.rglob("pairs/*.json"))) != result["used_pairs"]:
        raise ValueError("unexpected decision or measurement outside the search budget")
    if not result["recommended"] and any((root/name).exists() for name in ("experiment.py", "experiment.diff")):
        raise ValueError("unverified entry exposed as a deployment")
    if plan["version"] >= 11 and result["costs"]["model_calls"] > plan["model_limit"]:
        raise ValueError("model request limit exceeded")
    if fingerprint(result) != fingerprint(saved):
        raise ValueError("program result differs from sealed evidence")
    if plan["version"] == 2:
        result["decisions"] = attribution(result)
    return result


def rebuild(root, captured=None):
    result = verify(root)
    if not result["recommended"]:
        return dict(failure="no_recommendation")
    plan = read_checkpoint(root/"plan.json")
    if "version" not in plan:
        return dict(failure="legacy_region")
    if captured is None:
        origin = plan["origin"]
        if "scenarios" not in origin:
            return dict(failure="capture_required")
        captured = [inputs_for(c)[0] for c in (*origin["scenarios"], origin["final"])]
    inputs = dict(zip(SCENES, captured, strict=True))
    if {k:program.metadata(v) for k,v in inputs.items()} != plan["inputs"]:
        raise ValueError("different deployment inputs")
    spec = regions.parse(plan["source"], plan["entry"], normalize=True)[0]
    timing = dict(plan["timing"], block_size=result["pilot"]["block"]) if "pilot" in result else plan["timing"]
    identity = result["deployment"]["identity"]
    if "confirmation" in result:
        plan = dict(plan, launches=result["confirmation"]["launches"])
    request = program.request_for(root, spec, dict(plan, timing=timing), identity)
    confirmation = program.independent_process(root, request, inputs)
    if "failure" not in confirmation and not all(c["passed"] for c in confirmation["checks"].values()):
        return dict(failure="validation", checks=confirmation["checks"])
    return confirmation


def brief(root, result):
    """Separate deployment after search from the full investment decision."""
    key = result.get("selected")
    summary = {k: result[k] for k in ("recommended", "reason", "stop", "used_pairs")}
    summary.update(
        selected=key,
        startup={
            k: result["startup"][k] for k in ("horizon", "upper_ms", "exploration_estimate_ms",
                                              "next_ms", "worthwhile", "affordable") if k in result["startup"]
        },
        costs={
            k: result["costs"][k] for k in ("model_calls", "model_ms", "tokens", "model_durations_unknown")
        },
        economics={
            k: result["economics"][k] for k in ("search_ms", "rebuild_ms", "delivery_ms", "full_payback")
        },
        record=str(root / "region.json"),
    )
    if "confirmation" in result:
        summary["confirmation"] = result["confirmation"]["reason"]
    if result["regions"] and "hypothesis" in result["regions"][0]:
        summary["opportunities"] = [
            {k:r[k] for k in ("id","source_lines","priority","activity_us","kernels","hypothesis")}
            for r in result["regions"]
        ]
    if key:
        action = next(t for t in result["trials"] if t["id"] == key).get("action")
        summary.update(
            code=str(root / "experiment.py"),
            action=action,
            candidate_type=action["route"] if action else "joint",
            speedup_with_startup=result["deployment"]["speedup"],
        )
        if "confirmation" in result:
            rows = result["confirmation"]["repeats"]
            summary["steady_speedups"] = {
                k: [r["rows"][k]["stats"]["speedup"] for r in rows] for k in confirmation.SCENES
            }
            process = read_checkpoint(root / key / "deployment.json", result["deployment"]["identity"])
            summary.update(
                setup_ms=process["setup_ms"],
                first_ms=process["first_ms"],
                deployment_payback=costs.net(result["deployment"], 0)["payback"],
                passed_final_and_rebuild=result["deployment"]["verified"],
            )
            payback = result["economics"]["full_payback"]
            summary["full_roi_positive"] = (
                None if payback is None else payback <= result["startup"]["horizon"]
            )
    summary["advice"] = "deploy_verified_candidate" if key else "keep_original"
    return summary


if __name__ == "__main__":
    request = json.load(sys.stdin)
    full = request.pop("full", True)
    root = Path(sys.argv[1])
    result = run(root, **request)
    print(json.dumps(result if full or "startup" not in result else brief(root, result), indent=2))
