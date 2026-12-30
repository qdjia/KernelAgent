"""Round-synchronous plan synthesis on held-out operator workloads. No cross-arm feedback."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from benchmarks import adaptive
from benchmarks import counterfactual as cf
from benchmarks.real_workload import PROMPTS
from kernelagent.agent import discovery, experience, regions
from kernelagent.agent.decision import call_metrics
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.capture.attention_capture import (
    MODEL,
    PINNED_SHA256,
    REVISION,
    load_smol,
)
from kernelagent.optimization.regions import splice
from kernelagent.runtime.inputs import inputs_for, load_entry
from kernelagent.runtime.trials import read_checkpoint

SLOTS = 3
MODEL_ARMS = {"agent", "combined"}


def design(model, records):
    return dict(
        version=7,
        tasks=tasks(),
        policies=cf.ARMS,
        planner=model,
        prompt=fingerprint(regions.SYNTHESIS),
        snapshot=fingerprint(records),
        timing=discovery.TIMING,
        protocol=cf.POLICY,
        slots=SLOTS,
        calls=100000,
        pairs=SLOTS * cf.PAIR_CAP,
        horizons=list(cf.HORIZONS),
        direct_runs=2,
    )


def round_robin(path, state, protocol, records):
    """Seal all intentions before executing the union. History follows each arm, never the physical cache."""
    live = bool(state["inputs"])
    parent, public = cf.observe(path, state)
    first = public["observation"]["candidate"]
    trials = {first: dict(visible=parent)}
    cuts = state["cuts"]
    matches = experience.retrieve(read_checkpoint(path / "plan.json"), cuts, records)
    arms = {a: dict(keys=[first], calls=[], trace=[], active=a != "early") for a in cf.ARMS}
    for turn in range(2, SLOTS + 1):
        actions = {}
        proposals = {}
        for arm, mode in cf.ARMS.items():
            p = arms[arm]
            if not p["active"]:
                continue
            history = [public["observation"]]
            for key, step in zip(p["keys"][1:], p["trace"], strict=True):
                history.append(cf.observation(step["executed"], key, trials[key]["visible"]))
            policy = dict(
                agent=mode,
                shared=fingerprint(public),
                version=7,
                limit=SLOTS,
                expected_calls=public["calls"],
                timing=public["timing"],
                runtime=public["runtime"],
                model=protocol["planner"]["id"],
            )
            folder = path / arm
            if live:
                folder.mkdir(exist_ok=True)
            memory = dict(matches=matches) if arm in ("combined", "memory") else None
            trace = []
            action = regions.choose(
                folder,
                policy,
                cuts,
                history,
                p["calls"],
                (SLOTS - turn + 1) * cf.PAIR_CAP,
                not live,
                memory=memory,
                trace=trace,
            )
            audit = next((c for c in p["calls"] if c["turn"] == turn), None)
            if audit and audit["source"] != "real_api":
                raise ValueError("simulated model not allowed")
            key = None
            if action and action["route"] != "stop":
                key = cf.identity(splice(state["text"], [(cuts[action["id"]], action)]))
                if key in p["keys"]:
                    raise ValueError("already executed this implementation")
                p["keys"].append(key)
                actions.setdefault(key, action)
            else:
                p["active"] = False
            step = dict(
                context=fingerprint([public, history]),
                decision=trace,
                key=key,
                executed=action,
                audit=fingerprint(audit),
                parent=history[-1]["candidate"],
            )
            proposals[arm] = step
            p["trace"].append(step)
            if live:
                print(path.name, turn, arm, key, action, audit and audit["status"], flush=True)
        cf.seal(path / f"round-{turn}.json", proposals, live)
        for key in sorted(actions.keys() - trials.keys()):
            trials[key] = dict(visible=cf.trial(path, state, actions[key], "visible"))
    for p in arms.values():
        p["costs"] = call_metrics(p["calls"])
        p["valid"] = all(c["status"] == "validated" for c in p["calls"])
    all_actions = {first: public["observation"]["action"]}
    all_actions.update({s["key"]: s["executed"] for p in arms.values() for s in p["trace"] if s["key"]})
    cf.screen(path, state, arms, trials, all_actions)
    choices, deployments = cf.decisions(path, state, arms, trials)
    return dict(
        policies=arms,
        actions=all_actions,
        trials=trials,
        choices=choices,
        deployments=deployments,
        setup=state["setup"],
        pilot=state["plan"]["frozen"]["pilot"],
        matches=matches,
    )


def confirmation(path, state, data):
    """One isolated dispatch check per unobserved implementation. Never feed it to the planner."""
    trials = data["trials"]
    missing = []
    for key, trial in trials.items():
        row = trial["visible"]["rows"]["local"]
        if row["outcome"] == "execution_unconfirmed" and not row["pairs"]:
            execution = row["attempts"][0]["check"]["execution"]
            if execution.get("kernels") == 0 and "empty_trace_ms" in execution:
                missing.append(key)
    # A deployment that has already seen Final is terminal, even after a veto.
    if not missing or data["deployments"]:
        return data
    live = bool(state["inputs"])
    cf.seal(path / "confirmation.json", dict(version=1, keys=missing, source=fingerprint(trials)), live)
    actions = data["actions"]
    updated = dict(trials)
    state = dict(state, confirm=True)
    for key in missing:
        state["observations"].pop(key)
        updated[key] = dict(visible=cf.trial(path, state, actions[key], "visible"))
        if live:
            print(
                "dispatch confirmation",
                path.name,
                key,
                updated[key]["visible"]["rows"]["local"]["outcome"],
                flush=True,
            )
    for key in missing:
        if cf.passed(updated[key]["visible"]):
            updated[key]["selection"] = cf.trial(path, state, actions[key], "selection")
    choices, deployed = cf.decisions(path, state, data["policies"], updated)
    # The first unconfirmed checks took time even though they used no pairs.
    for arm, p in data["policies"].items():
        original = [trials[k]["visible"]["wall_ms"] for k in p["keys"] if k in missing]
        choices[arm]["trial_ms"] = cf.wall_sum([choices[arm]["trial_ms"], *original])
    return dict(data, trials=updated, choices=choices, deployments=deployed)


def worker(root, assets, index):
    import torch

    protocol = read_checkpoint(root / "protocol.json")
    records = read_checkpoint(root / "snapshot.json")
    if protocol != design(protocol["planner"], records) or (index == 0 and cf.planner() != protocol["planner"]):
        raise ValueError("frozen synthesis protocol differs")
    with torch.no_grad(), execution_lock(discovery.GPU):
        for name, task in protocol["tasks"].items():
            path = root / name
            state = cf.prepare(path, task, protocol, assets, capture=samples)
            if index == 0:
                round_robin(path, state, protocol, records)
                continue
            frozen = dict(state, inputs=None)
            data = round_robin(path, frozen, protocol, records)
            data = confirmation(path, state if index == -1 else frozen, data)
            if index > 0:
                direct = cf.contrasts(path, state, data["trials"], index)
                cf.seal(path / f"direct-{index}.json", fingerprint(direct), True)
                print("direct", index, name, flush=True)


def account(data):
    policies = data["policies"]
    owners = {k: {a for a, p in policies.items() if k in p["keys"]} for k in data["trials"]}
    verified = {
        a: c["selected"]
        for a, c in data["choices"].items()
        if data["deployments"].get(c["selected"], {}).get("verified")
    }
    # The first entry is shared. A fallback is paid for but is not model authorship.
    results = {}
    for arm, p in policies.items():
        choice = data["choices"][arm]
        win = verified.get(arm)
        deploy = data["deployments"].get(choice["selected"], {})
        results[arm] = dict(
            winner=win,
            speedup=deploy.get("speedup", 1.0),
            valid=p["valid"],
            **cf.arm_cost(data["setup"], choice, p["costs"], deploy),
        )
    authors = {
        key: {
            a
            for a in names
            if a not in MODEL_ARMS
            or any(
                t["key"] == key and t["decision"][0]["proposed"] == t["executed"] for t in policies[a]["trace"]
            )
        }
        for key, names in owners.items()
    }
    return results, cf.contributions(data["direct"], authors, verified)


def replay(root, protocol, records):
    config = protocol["planner"]
    if (
        not config["id"]
        or config["timeout"] != 75
        or config["max_tokens"] != 768
        or design(config, records) != protocol
    ):
        raise ValueError("changed synthesis protocol")
    cf.seal(root / "snapshot.json", records, False)
    totals = Counter()
    calls = {arm: [] for arm in cf.ARMS}
    rows = {}
    for name, task in protocol["tasks"].items():
        path = root / name
        state = cf.prepare(path, task, protocol, None)
        data = round_robin(path, state, protocol, records)
        print(name, "first pass", Counter(c["reason"] for c in data["choices"].values()))
        data = confirmation(path, state, data)
        direct = []
        for i in (1, 2):
            comparisons = cf.contrasts(path, state, data["trials"], i)
            cf.seal(path / f"direct-{i}.json", fingerprint(comparisons), False)
            direct.append(comparisons)
        data["direct"] = direct
        rows[name], credit = account(data)
        totals.update(credit)
        print(name, "contribution", dict(credit), "memory hits", len(data["matches"]))
        for k, t in data["trials"].items():
            print(
                k,
                [
                    (s, [(a, r["outcome"], r["pairs"]) for a, r in stage["rows"].items()])
                    for s, stage in t.items()
                ],
            )
            for scene, stage in t.items():
                for scope, row in stage["rows"].items():
                    attempt = row["attempts"][0]
                    if "stats" in attempt:
                        print(
                            scene,
                            scope,
                            "ms",
                            {
                                field: attempt["stats"][field]
                                for field in ("baseline_ms", "candidate_ms", "threshold_ms", "speedup")
                            },
                        )
            print("direct", k, {ref: cf.head_to_head(direct, k, ref) for ref in data["trials"] if ref != k})
        for arm, p in data["policies"].items():
            calls[arm].extend(p["calls"])
            print(arm, p["keys"], data["choices"][arm]["reason"], rows[name][arm])
        for a, b in (("local", "memory"), ("agent", "combined")):
            print(a, b, cf.transfer(a, b, rows[name]))
        stages = [s for t in data["trials"].values() for s in t.values()]
        comparisons = [r for batch in direct for r in batch.values() if r]
        print(
            "physical",
            sum(s["pairs"] for s in stages),
            "pilot",
            data["pilot"]["pairs"],
            "search GPU ms",
            sum(r["gpu_ms"] for s in stages for r in s["rows"].values()),
            "direct pairs",
            sum(r["pairs"] for r in comparisons),
            "direct GPU ms",
            sum(r["gpu_ms"] for r in comparisons),
        )
    print("contribution", dict(totals))
    for arm, requests in calls.items():
        selected = [task[arm] for task in rows.values()]
        costs = call_metrics(requests)
        print(
            arm,
            "verified",
            sum(bool(x["winner"]) for x in selected),
            "/",
            len(rows),
            "logical pairs",
            sum(x["pairs"] for x in selected),
            "requests",
            costs["model_calls"],
            "tokens",
            costs["tokens"].get("total_tokens"),
            "model ms",
            None if costs["model_durations_unknown"] else costs["model_ms"],
            "search ms",
            cf.wall_sum(x["cost"] for x in selected),
            "rebuild ms",
            cf.wall_sum(x["rebuild_ms"] for x in selected),
            "delivery ms",
            cf.wall_sum(x["delivery_ms"] for x in selected),
        )
    return rows


def run(root, assets):
    import subprocess
    import sys

    records = adaptive.development()
    protocol = design(cf.planner(), records)
    if not protocol["planner"]["id"]:
        raise ValueError("missing planner")
    cf.seal(root / "protocol.json", protocol, True)
    cf.seal(root / "snapshot.json", records, True)
    for index in (0, -1, 1, 2):
        subprocess.run(
            [sys.executable, "-m", "benchmarks.synthesis", str(root), str(assets), str(index)], check=True
        )


# Upstream fragments, Transformers v4.57.6 (Apache-2.0). Boundaries checked before timing.
def tasks():
    hf = "https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/"
    origin = dict(
        model=MODEL,
        revision=REVISION,
        assets=PINNED_SHA256,
        transformers="4.57.6",
        layer=17,
        phase="prefill",
        prompts=list(PROMPTS),
        attention="sdpa",
    )
    llama = dict(cases=[], upstream=hf + "llama/modeling_llama.py", license="Apache-2.0")
    dims = [(385, 1537), (191, 1537), (81, 1537)]
    cases = [
        dict(
            name=scene, seed=810 + i, args=[dict(device="cuda", dtype="float32", shape=s) for s in ([n, w], [w])]
        )
        for i, (scene, (n, w)) in enumerate(zip(cf.SCENES, dims))
    ]
    return dict(
        gemma=dict(
            upstream=hf + "gemma/modeling_gemma.py",
            license="Apache-2.0",
            cases=cases,
            source="""import torch
def offset_norm(x, weight):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return y * (1.0 + weight)
""",
        ),
        prenorm=dict(
            **llama,
            origin=dict(origin, site="input_layernorm", dtype="float16"),
            source="""import torch
def prenorm(x, weight):
    hidden = x.float()
    variance = hidden.pow(2).mean(-1, keepdim=True)
    return weight * (hidden * torch.rsqrt(variance + 1e-5)).half()
""",
        ),
        swiglu=dict(
            **llama,
            origin=dict(origin, site="mlp.down_proj.input", dtype="float32"),
            source="""import torch
def gate(gate, up):
    return torch.nn.functional.silu(gate) * up
""",
        ),
    )


def samples(task, assets):
    import torch
    import transformers

    if transformers.__version__ != "4.57.6":
        raise ValueError("requires Transformers 4.57.6")
    adapter = load_entry(task["source"], "<adapter>", cf.parse(task["source"])[0]["entry"])
    if task["cases"]:
        from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

        for case in task["cases"]:
            x, weight = inputs_for(case)[0]
            norm = GemmaRMSNorm(x.shape[-1]).cuda()
            norm.weight.copy_(weight)
            torch.testing.assert_close(adapter(x, weight), norm(x), atol=0, rtol=0)
        return {}
    origin = task["origin"]
    model, tokenizer, _, _ = load_smol(assets / "smol", REVISION, origin["layer"], origin["dtype"])
    layer = model.model.layers[origin["layer"]]
    captured = []
    for prompt in origin["prompts"]:
        with ExitStack() as hooks:
            x = tokenizer(prompt, return_tensors="pt").to("cuda")
            args, outputs = [], []
            if origin["site"] == "input_layernorm":

                def norm_hook(mod, inputs, out):
                    args.extend([inputs[0].flatten(0, 1), mod.weight])
                    outputs.append(out)

                hooks.enter_context(layer.input_layernorm.register_forward_hook(norm_hook))
            else:
                for projection in (layer.mlp.gate_proj, layer.mlp.up_proj):
                    hooks.enter_context(
                        projection.register_forward_hook(lambda mod, inputs, out: args.append(out.flatten(0, 1)))
                    )
                hooks.enter_context(
                    layer.mlp.down_proj.register_forward_pre_hook(lambda mod, inputs: outputs.append(inputs[0]))
                )
            model(**x, logits_to_keep=1, use_cache=True)
        torch.testing.assert_close(adapter(*args), outputs[0].flatten(0, 1), atol=0, rtol=0)
        captured.append(tuple(args))
    return dict(captured=captured, origin=origin)


if __name__ == "__main__":
    import sys

    worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
