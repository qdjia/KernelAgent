"""Archived controls and held-out policy comparisons, with a single frozen primary per policy."""

import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks import counterfactual as cf
from benchmarks import synthesis
from kernelagent.agent import discovery, experience
from kernelagent.benchmarking import confirmation, costs
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.optimization.regions import splice
from kernelagent.runtime import program
from kernelagent.runtime.trials import read_checkpoint

CONTROLS = {"prenorm": ["785ed1f0049383fd64be", "b22d691e2fef143adb95"], "gemma": ["6cac6af48a953685c26e"]}


def launch_contract(path, state, action):
    plan = state["plan"]
    cut = state["cuts"][action["id"]]
    cases, _ = discovery.boundary(path, cut, state["inputs"], fingerprint([plan, action["id"]]))
    return discovery.launch_contract(plan, state["spec"], cut, action, cases)


def verified_record(path, state, key, action, deployment, wall):
    cut = state["cuts"][action["id"]]
    plan = read_checkpoint(path / "plan.json")
    noise = [
        [
            r["stats"]["threshold_ms"]
            for r in read_checkpoint(path / key / "confirm" / str(i) / "done.json")["rows"].values()
        ]
        for i in range(confirmation.REPETITIONS)
    ]
    return dict(
        signature=experience.signature(plan, cut),
        config={k: v for k, v in action.items() if k != "id"},
        outcome="deployed",
        horizon=plan["expected_calls"],
        cost_ms=wall,
        evidence=fingerprint(deployment),
        gains=deployment["margins"],
        noise=noise,
        limits="contiguous rows; recheck dtype, tail and reduction error on every new shape",
    )


def controls(root, assets=None):
    records = {}
    with ZipFile(Path(__file__).resolve().parents[1] / "portfolio/verified.zip") as archive:
        for name, keys in CONTROLS.items():
            task = synthesis.tasks()[name]
            path = root / "controls" / name
            protocol = dict(version=10, timing=discovery.TIMING, calls=100000, keys=keys)
            state = cf.prepare(path, task, protocol, assets, capture=synthesis.samples)
            plan = state["plan"]
            previous = json.loads(archive.read(f"{name}/plan.json"))["result"]
            for field in ("inputs", "runtime", "environment", "source", "origin"):
                if previous[field] != plan[field]:
                    raise ValueError("historical control changed: " + field)
            actions = {
                s["key"]: s["executed"]
                for i in (2, 3)
                for s in json.loads(archive.read(f"{name}/round-{i}.json"))["result"].values()
            }
            for key in keys:
                action = actions[key]
                cut = state["cuts"][action["id"]]
                code = splice(state["text"], [(cut, action)])
                if program.identity(code) != key or code.encode() != archive.read(
                    f"{name}/{key}/experiment.py"
                ):
                    raise ValueError("changed archived implementation")
                program.patch(path / key, plan["source"], code, not assets)
                result = confirmation.confirm(
                    path,
                    state["spec"],
                    plan,
                    key,
                    action,
                    launch_contract(path, state, action),
                    "archived control",
                    state["inputs"],
                    diagnostic=True,
                )
                deployment = result["deployment"]
                wall = costs.wall_sum([state["setup"], result["wall_ms"], deployment["wall_ms"]])
                print(
                    "control",
                    name,
                    key,
                    result["reason"],
                    deployment,
                    costs.delivery(deployment, wall),
                    flush=True,
                )
                if result["reason"] == "passed":
                    record = verified_record(
                        path, state, key, action, deployment, costs.wall_sum([wall, deployment["recheck_ms"]])
                    )
                    records[fingerprint(record)] = record
    return records


def decide(path, state, arms, trials, actions):
    live = bool(state["inputs"])

    def screen(stage):
        return len(stage["rows"]) == 2 and all(map(confirmation.promising, stage["rows"].values()))

    shortlist = [k for k, t in trials.items() if screen(t["visible"])]
    cf.seal(path / "selection.json", dict(policies=fingerprint(arms), shortlist=shortlist), live)
    eligible = {}
    for key in shortlist:
        stage = trials[key]["selection"] = cf.trial(path, state, actions[key], "selection")
        if screen(stage):
            eligible[key] = min(
                s["rows"]["entry"]["attempts"][0]["stats"]["speedup"] for s in trials[key].values()
            )
    choices = {}
    for arm, p in arms.items():
        stages = [s for k in p["keys"] for s in trials[k].values()]
        key = max((k for k in p["keys"] if k in eligible), key=eligible.get, default=None)
        choices[arm] = dict(
            selected=key,
            reason="frozen" if key else "no_promising_entry",
            pairs=sum(s["pairs"] for s in stages),
            trial_ms=costs.wall_sum(s["wall_ms"] for s in stages),
        )
        if choices[arm]["pairs"] > cf.PAIR_CAP * synthesis.SLOTS:
            raise ValueError("exploration budget exceeded")
    decision = dict(trials=fingerprint(trials), choices=choices)
    cf.seal(path / "choices.json", decision, live)
    digest = fingerprint(decision)
    results = {}
    for key in sorted({c["selected"] for c in choices.values() if c["selected"]}):
        results[key] = confirmation.confirm(
            path,
            state["spec"],
            state["plan"],
            key,
            actions[key],
            launch_contract(path, state, actions[key]),
            digest,
            state["inputs"],
        )
    for choice in choices.values():
        if choice["selected"]:
            result = results[choice["selected"]]
            choice.update(
                reason=result["reason"],
                pairs=choice["pairs"] + result["pairs"],
                trial_ms=costs.wall_sum([choice["trial_ms"], result["wall_ms"]]),
            )
    if state["plan"]["version"] >= 11:
        state["receipts"] = results
    return choices, {k: r["deployment"] for k, r in results.items() if "deployment" in r}


def design(planner, records):
    tasks = synthesis.tasks()
    held = {}
    for name, prompts in (
        (
            "prenorm",
            [
                "Explain why the Moon looks larger near the horizon and propose a simple experiment.",
                "Design a low-cost soil moisture sensor for a community garden. " * 7,
                "Write a short dialogue about repairing a bicycle.",
            ],
        ),
        (
            "swiglu",
            [
                "Describe how a radio telescope records distant galaxies. " * 4,
                "Compare a queue with a stack and give an example of each.",
                "A team mapped a cave using only ropes and a compass. " * 5,
            ],
        ),
    ):
        task = tasks[name]
        held[name] = dict(task, origin=dict(task["origin"], prompts=prompts))
    return dict(
        version=10,
        planner=planner,
        tasks=held,
        calls=100000,
        slots=synthesis.SLOTS,
        timing=discovery.TIMING,
        protocol=cf.POLICY,
        policies=cf.ARMS,
        prompt=fingerprint(synthesis.regions.GUIDED),
        snapshot=fingerprint(records),
        selection="one maximin entry per policy",
        repeats=confirmation.REPETITIONS,
        pairs=synthesis.SLOTS * cf.PAIR_CAP + confirmation.budget(discovery.TIMING) + 2,
    )


def scores(data):
    rows = {}
    for arm, p in data["policies"].items():
        choice = data["choices"][arm]
        key = choice["selected"]
        deployed = data["deployments"].get(key, {})
        model = p["costs"]
        calls = p["calls"]
        first = [c for c in calls if c["turn"] > 0]
        accepted = {abs(c["turn"]) for c in calls if c["status"] == "validated"}
        proposed = set()
        changed = set()
        for step in p["trace"]:
            if not step["key"]:
                continue
            decision = step["decision"][0]
            if step["executed"] == decision["proposed"]:
                if step["executed"] != decision["effective"]:
                    changed.add(step["key"])
                if "controller" not in decision:  # v10/11 counted agreement with the default.
                    proposed.add(step["key"])
        won = choice["reason"] == "passed"
        rows[arm] = dict(
            primary=key,
            reason=choice["reason"],
            deployed=won,
            model_authored=won and (key in changed or key in proposed),
            changed=len(changed),
            original=len(first),
            legal=sum(c["status"] == "validated" for c in first),
            corrected=len(accepted),
            duplicates=sum(c.get("detail", "").startswith("duplicate schedule") for c in calls),
            fallbacks=len(first) - len(accepted),
            deployment_speedup=deployed.get("speedup"),
            calls=model["model_calls"],
            tokens=model["tokens"],
            model_ms=model["model_ms"],
            **cf.arm_cost(
                data["setup"],
                dict(choice, pairs=choice["pairs"] + data["pilot"]["pairs"]),
                model,
                deployed,
            ),
        )
    return rows


def study(root, protocol=None, assets=None):
    live = bool(assets)
    records = controls(root, assets)
    planner = cf.planner() if live else protocol["planner"]
    if not planner["id"] or planner["timeout"] != 75 or planner["max_tokens"] != 768:
        raise ValueError("unexpected planner configuration")
    expected = design(planner, records)
    cf.seal(root / "snapshot.json", records, live)
    cf.seal(root / "protocol.json", expected, live)
    report = {}
    transfer = {}
    for name in [*expected["tasks"], "transfer"]:
        if name == "transfer":
            if not transfer:
                break
            source = expected["tasks"]["prenorm"]
            task = dict(
                source,
                origin=dict(
                    source["origin"],
                    prompts=[
                        "Why do glaciers move slowly even on a gentle slope? Explain for a curious teenager.",
                        "Compare glass with crystalline solids. Describe an everyday example of each material.",
                        "How do honeybees keep a colony warm in winter? Include the role of food stores.",
                    ],
                ),
            )
            records = transfer
            expected = dict(expected, tasks={name: task}, snapshot=fingerprint(records))
            cf.seal(root / "transfer/snapshot.json", records, live)
            cf.seal(root / "transfer/protocol.json", expected, live)
        else:
            task = expected["tasks"][name]
        path = root / name
        state = cf.prepare(path, task, expected, assets, capture=synthesis.samples)
        data = synthesis.round_robin(path, state, expected, records, decide=decide)
        rows = report[name] = scores(data)
        for arm, row in rows.items():
            print(name,arm,row,flush=True)
        releases = {
            r["primary"]: fingerprint(data["deployments"][r["primary"]])
            for r in rows.values()
            if r["deployed"]
        }
        cf.seal(path / "releases.json", releases, live)
        # The preceding comparison is locked. Only its verified Grid baseline seeds
        # this separate forward transfer test, never either original evaluation arm.
        grid = rows["grid"]
        if name == "prenorm" and grid["deployed"]:
            key = grid["primary"]
            record = verified_record(
                path, state, key, data["actions"][key], data["deployments"][key], grid["delivery_ms"]
            )
            transfer[fingerprint(record)] = record
        print(
            "memory",
            name,
            experience.attribution(
                data["matches"],
                data["exposed"],
                data["policies"],
                True,
                {a: r["primary"] for a, r in rows.items() if r["deployed"]},
            ),
        )
    return report


if __name__ == "__main__":
    import argparse

    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--live", action="store_true", required=True, help="authorize up to 18 real planner requests"
    )
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    with torch.no_grad(), execution_lock(discovery.GPU):
        study(args.root, assets=args.assets)
    cf.study(args.root, publish=args.publish)
