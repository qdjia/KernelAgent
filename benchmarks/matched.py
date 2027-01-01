"""Matched adaptive control. Freeze every workload before the first policy decision."""

from pathlib import Path

from benchmarks import counterfactual as cf, economy, synthesis
from kernelagent.agent import experience, regions
from kernelagent.benchmarking.costs import wall_sum
from kernelagent.benchmarking.pair import fingerprint


def design(planner, recipes):
    protocol = economy.design(planner, recipes)
    old = protocol["tasks"]
    base = old["prenorm"]
    tasks = dict(prenorm=base, resnorm=old["resnorm"], layer9=economy.transfer_task(base))
    for layer, prompt in [
        (6, "How does ocean salinity affect circulation?"),
        (
            13,
            "Describe how recycled paper becomes a notebook and list the steps in order.",
        ),
    ]:
        prompts = [prompt, (prompt + " ") * 4, "Explain for a young reader. " + prompt]
        tasks[f"layer{layer}"] = dict(base, origin=dict(base["origin"], layer=layer, prompts=prompts))
    gate = old["swiglu"]
    tasks["mlp"] = dict(
        gate,
        origin=dict(gate["origin"], layer=11, site="mlp_tail"),
        source="""import torch
def project(gate, up, weight):
    mixed = torch.nn.functional.silu(gate) * up
    return torch.nn.functional.linear(mixed, weight)
""",
    )
    return dict(
        protocol,
        version=12,
        tasks=tasks,
        prompt=fingerprint(regions.MATCHED),
        policies=dict(protocol["policies"], adaptive_local="adaptive"),
        groups=dict(
            reuse=["prenorm"],
            transfer=["layer9", "layer6", "layer13"],
            unfamiliar=["resnorm", "mlp"],
        ),
        contrasts={"agent": "adaptive_local", "memory": "local", "combined": "agent"},
        outcomes=[
            "first matched divergence",
            "verified deployment",
            "full net ms",
            "logical pairs",
        ],
    )


def group(prior, plan):
    if plan["source"] != prior["source"]:
        return "unfamiliar"
    return (
        "reuse" if plan["inputs"] == prior["inputs"] and plan["origin"] == prior["origin"] else "transfer"
    )


def contrast(policies, rows, control, treatment):
    """Charge the entire path, but attribute only an adopted action at a common prefix."""
    left, right = rows[control], rows[treatment]
    delta = None
    if None not in (left["delivery_ms"], right["delivery_ms"]):
        delta = right["delivery_ms"] - left["delivery_ms"]
    # Combined and Agent use independent model draws. Their cost delta is descriptive.
    if treatment == "combined":
        return dict(control=control, extra_ms=delta, isolated=False)
    path = policies[treatment]
    change = experience.divergence(policies[control], path)
    a = left["primary"] if left["deployed"] else None
    b = right["primary"] if right["deployed"] else None
    stop = None
    if path["trace"] and not path["trace"][-1]["key"]:
        last = path["trace"][-1]
        stop = (
            "model_stop"
            if last["executed"]
            else last["decision"][0]["reason"]
            if last["decision"]
            else "no_route"
        )
    return dict(
        control=control,
        change=change,
        extra_ms=delta,
        stop=stop,
        saved_same_ms=-delta if change and a and a == b and delta is not None and delta < 0 else None,
        incremental=experience.incremental(change, b, a),
        missed=bool(change and a and not b and a not in path["keys"]),
    )


def audit(path, data, state, rows, protocol):
    # Rebuild these views from sealed trials. Do not write another copy of the journals.
    contrasts = {}
    for arm, control in protocol["contrasts"].items():
        result = contrast(data["policies"], rows, control, arm)
        change = result.get("change")
        if change and change["key"]:
            key = change["key"]
            trial = data["trials"][key]
            change["checks"] = {
                f"{scene}/{stage}": [
                    ("ok" if a["check"]["passed"] else a["check"].get("kind", "failed"))
                    for a in record["attempts"]
                ]
                for scene, stages in trial.items()
                for stage, record in stages["rows"].items()
            }
            change["frozen"] = rows[arm]["primary"] == key
            change["result"] = rows[arm]["reason"] if change["frozen"] else "not_selected"
        contrasts[arm] = result
        print(path.name, arm, "vs", control, result)
    for key, receipt in state["receipts"].items():
        trial = data["trials"][key]["visible"]
        execution = trial["rows"]["local"]["attempts"][0]["check"].get("execution", {})
        deployment = data["deployments"].get(key)
        print(
            "primary",
            key,
            "visible local jit/first ms",
            execution.get("jit_ms"),
            execution.get("first_ms"),
            "confirmation ms",
            receipt["wall_ms"],
            "result",
            receipt["reason"],
        )
        if deployment:
            process = cf.read_checkpoint(path / key / "deployment.json", deployment["identity"])
            print(
                "deployment ms",
                deployment["wall_ms"],
                "setup",
                process.get("setup_ms"),
                "first baseline/candidate",
                process.get("first_ms"),
                "rebuild",
                deployment["recheck_ms"],
            )
    for arm, row in rows.items():
        search = wall_sum(
            [
                data["setup"],
                *(
                    stage["wall_ms"]
                    for k in data["policies"][arm]["keys"]
                    for stage in data["trials"][k].values()
                ),
            ]
        )
        print(
            arm,
            "search excl API ms",
            search,
            "net ms",
            row["full_net"],
            "skips",
            row["skips"],
        )
    return dict(contrasts=contrasts)


def evaluate(root, protocol=None, assets=None):
    live = bool(assets)
    recipes, prior = economy.development()
    expected = design(cf.planner() if live else protocol["planner"], recipes)
    cf.seal(root / "protocol.json", expected, live)
    cf.seal(root / "recipes.json", recipes, live)
    states = {
        name: cf.prepare(root / name, task, expected, assets, capture=synthesis.samples)
        for name, task in expected["tasks"].items()
    }
    for name, state in states.items():
        if name not in expected["groups"][group(prior, state["plan"])]:
            raise ValueError("workload does not match the frozen experience split: " + name)
    cf.seal(
        root / "workloads.json",
        {name: fingerprint(s["plan"]) for name, s in states.items()},
        live,
    )
    report = {
        name: economy.compare(root / name, state, expected, recipes, audit=audit)
        for name, state in states.items()
    }
    economy.totals(report)
    return report


def main(study, description, requests):
    import argparse
    import torch

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help=f"authorize up to {requests} planner requests",
    )
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    with torch.no_grad(), cf.execution_lock(cf.discovery.GPU):
        study(args.root, assets=args.assets)
    cf.study(args.root, publish=args.publish)


if __name__ == "__main__":
    main(evaluate, __doc__, 24)
