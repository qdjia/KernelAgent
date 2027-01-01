"""Same-budget strategy comparison. Only delivery-qualified entries enter a duel."""

from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks import confirmation as study, counterfactual as cf, synthesis
from kernelagent.benchmarking import confirmation, reliability
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime import program
from kernelagent.runtime.trials import read_checkpoint


def duels(path, state, keys):
    keys = sorted(keys)
    if len(keys) < 2:
        return {}
    live = bool(state["inputs"])
    out = state.get("direct_root", path)
    spec = dict(
        candidates={k: fingerprint((path / k / "experiment.py").read_text("utf8")) for k in keys},
        order=[1, 2],
        scenes=list(confirmation.SCENES),
        plan=fingerprint(state["plan"]),
    )
    cf.seal(out / "duels.json", spec, live)
    state = dict(state, plan=dict(state["plan"], duels=fingerprint(spec)))
    report = {}
    for scene in confirmation.SCENES:
        rows = [cf.contrasts(path, state, keys, i, scene=scene, published=True) for i in spec["order"]]
        for a, b in combinations(keys, 2):
            pair = a + "-" + b
            results = [r[pair] for r in rows]
            report.setdefault(pair, {})[scene] = dict(
                right=cf.head_to_head(rows, b, a),
                ratios=[r["attempts"][0].get("stats", {}).get("speedup") for r in results],
                outcomes=[r["outcome"] for r in results],
                pairs=sum(r["pairs"] for r in results),
                gpu_ms=sum(r["gpu_ms"] for r in results),
            )
    cf.seal(out / "direct.json", report, live)
    return report


def development(root=None, assets=None):
    # Recompute the published releases before using any recipe or comparator.
    with TemporaryDirectory(prefix="ka-j-") as tmp:
        old = Path(tmp)
        with ZipFile(Path(__file__).resolve().parents[1] / "portfolio/confirmation.zip") as z:
            z.extractall(old)
        with redirect_stdout(None):
            results = cf.study(old)["transfer"]
        path = old / "transfer"
        recipe = read_checkpoint(path / "snapshot.json")
        if root is None:
            return recipe, read_checkpoint(old / "prenorm/plan.json")
        keys = {r["primary"] for r in results.values() if r["deployed"]}
        plan = read_checkpoint(path / "plan.json")
        spec = cf.parse(plan["source"], normalize=True)[0]
        inputs = live = None
        if assets:
            task = read_checkpoint(path / "protocol.json")["tasks"]["transfer"]
            inputs = dict(zip(cf.SCENES, synthesis.samples(task, assets)["captured"], strict=True))
            if (
                {k: program.metadata(v) for k, v in inputs.items()} != plan["inputs"]
                or cf.sysinfo() != plan["runtime"]
                or cf.inductor.environment() != plan["environment"]
            ):
                raise ValueError("different direct comparison conditions")
            live = program.entry(path / "original.py", spec), inputs["visible"]
        pilot = reliability.calibrate(root, plan, live)
        plan = dict(plan, pilot=pilot, timing=dict(plan["timing"], block_size=pilot["block"]))
        state = dict(plan=plan, inputs=inputs, spec=spec, direct_root=root)
        print("historical", duels(path, state, keys), flush=True)
        return recipe


def design(planner, recipes):
    from kernelagent.agent.regions import ECONOMIC
    from kernelagent.benchmarking.costs import PRIOR

    if not planner["id"] or planner["max_tokens"] != 768 or planner["timeout"] != 75:
        raise ValueError("unexpected planner configuration")
    tasks = study.design(planner, {})["tasks"]
    base = tasks["prenorm"]
    prompts = [
        "What is the difference between a solar and a lunar eclipse?",
        "A carpenter builds a wooden bridge over a mountain stream. " * 4,
        "How does a wind turbine generate electricity? Explain in three steps.",
    ]
    tasks["resnorm"] = dict(
        base,
        origin=dict(base["origin"], site="residual_post_norm", prompts=prompts),
        source="""import torch
def post_norm(skip, branch, weight):
    hidden = (skip + branch).float()
    variance = hidden.pow(2).mean(-1, keepdim=True)
    return weight * (hidden * torch.rsqrt(variance + 1e-5)).half()
""",
    )
    tasks["rotary"] = dict(
        base,
        origin=dict(base["origin"], site="rotate_query", dtype="float32", prompts=prompts),
        source="""import torch
def rotate_query(query, cosine, rotated, sine):
    return query * cosine + rotated * sine
""",
    )
    return dict(
        version=11,
        tasks=tasks,
        policies=dict(cf.ARMS, neighbor="neighbor"),
        slots=synthesis.SLOTS,
        calls=1000000,
        model_limit=2,
        timing=study.discovery.TIMING,
        planner=planner,
        prior=PRIOR,
        prompt=fingerprint(ECONOMIC),
        snapshot=fingerprint(recipes),
        protocol=cf.POLICY,
        pairs=synthesis.SLOTS * cf.PAIR_CAP + 2 + confirmation.budget(study.discovery.TIMING),
        selection="freeze one maximin per arm",
        repeats=confirmation.REPETITIONS,
        direct="released entries only, two orders, both scenes, no retries",
    )


def transfer_task(base):
    origin = dict(
        base["origin"],
        layer=9,
        prompts=[
            "How can a gardener use rainfall records to plan irrigation during a dry summer? Explain with an example.",
            "A team is mapping the seabed from a small research vessel. " * 5,
            "Describe the process of recycling glass bottles into new containers in four steps.",
        ],
    )
    return dict(base, origin=origin)


def evaluate(root, protocol=None, assets=None):
    live = bool(assets)
    recipes = development(root / "history", assets)
    expected = design(cf.planner() if live else protocol["planner"], recipes)
    cf.seal(root / "protocol.json", expected, live)
    cf.seal(root / "recipes.json", recipes, live)
    report = {}
    # Separate prospective transfer check. The four original tasks and snapshot stay frozen.
    for name in [*expected["tasks"], "transfer"]:
        path = root / name
        if name == "transfer":
            expected = dict(expected, tasks={name: transfer_task(expected["tasks"]["prenorm"])})
            cf.seal(path / "protocol.json", expected, live)
        task = expected["tasks"][name]
        state = cf.prepare(path, task, expected, assets, capture=synthesis.samples)
        report[name] = compare(path, state, expected, recipes)
    totals(report)
    return report


def totals(report):
    common = [name for name, task in report.items()
              if all(row["delivery_ms"] is not None for row in task["arms"].values())]
    print("common cost set", common)
    for arm in next(iter(report.values()))["arms"]:
        rows = [task["arms"][arm] for task in report.values()]
        valid = sum(r["delivery_ms"] is not None for r in rows)
        paired = [report[n]["arms"][arm] for n in common]
        print(arm, "delivered", sum(r["deployed"] for r in rows), "/", len(rows),
              "cost available/missing", valid, len(rows)-valid,
              "common delivery ms", sum(r["delivery_ms"] for r in paired) if paired else None,
              "common net ms at 1M", sum(r["full_net"][-1] for r in paired) if paired else None)


def compare(path, state, expected, recipes, *, audit=None):
    name = path.name
    live = bool(state["inputs"])
    data = synthesis.round_robin(path, state, expected, recipes, decide=study.decide)
    rows = study.scores(data)
    released = {
        r["primary"]: fingerprint(data["deployments"][r["primary"]])
        for r in rows.values()
        if r["deployed"]
    }
    cf.seal(path / "releases.json", released, live)
    direct = duels(path, state, released)
    result = metrics(data, state, rows, direct, expected)
    cf.seal(path / "metrics.json", result, live)
    if audit:
        result.update(audit(path, data, state, rows, expected))
    print(
        name,
        "physical pairs",
        result["physical_pairs"],
        "stage ms",
        result["measured_stage_ms"],
        "memory",
        result["memory"],
        "direct",
        direct,
    )
    print(
        "policy | verdict | candidate | deployment x | first correct ms | delivery ms | payback calls | pairs | API | tokens | API ms"
    )
    for arm, row in rows.items():
        print(
            arm,
            row["reason"],
            row["primary"],
            row["deployment_speedup"],
            row["first_correct_ms"],
            row["delivery_ms"],
            row["full_payback"],
            row["pairs"],
            row["calls"],
            row["tokens"].get("total_tokens"),
            row["model_ms"],
            sep=" | ",
        )
    return result


def metrics(data, state, rows, direct, protocol):
    from kernelagent.agent.experience import attribution
    from kernelagent.benchmarking.costs import wall_sum

    decisions = data["policies"]
    for arm, row in rows.items():
        p = decisions[arm]
        correct = []
        for key in p["keys"]:
            stage = data["trials"][key]["visible"]
            correct.append(stage["wall_ms"])
            if "entry" in stage["rows"] and stage["rows"]["entry"]["attempts"][0]["check"]["passed"]:
                break
        else:
            correct = []
        if correct:
            correct += [c["elapsed_ms"] for c in p["calls"] if abs(c["turn"]) <= len(correct)]
        row["first_correct_ms"] = wall_sum([data["setup"], *correct]) if correct else None
        row["skips"] = [
            s["decision"][0]["reason"] if s["decision"] else "no_route"
            for turn, s in enumerate(p["trace"], 2)
            if not any(abs(c["turn"]) == turn for c in p["calls"])
        ]
        if row["pairs"] > protocol["pairs"] or row["calls"] > protocol["model_limit"]:
            raise ValueError("policy exceeded a hard budget")
    stages = [s for t in data["trials"].values() for s in t.values()]
    receipts = list(state["receipts"].values())
    physical = [data["pilot"], *stages, *receipts]
    direct_rows = [s for pair in direct.values() for s in pair.values()]
    ms = [data["setup"], *(s["wall_ms"] for s in stages), *(r["wall_ms"] for r in receipts)]
    for deployment in data["deployments"].values():
        ms.extend([deployment["wall_ms"], deployment["recheck_ms"]])
    memory = attribution(
        data["matches"],
        data["exposed"],
        decisions,
        True,
        {a: r["primary"] for a, r in rows.items() if r["deployed"]},
    )
    return dict(
        arms=rows,
        memory=memory,
        physical_pairs=sum(s["pairs"] for s in physical),
        measured_stage_ms=wall_sum(ms),
        direct_pairs=sum(s["pairs"] for s in direct_rows),
        direct_gpu_ms=sum(s["gpu_ms"] for s in direct_rows),
        confirmed=len(receipts),
    )


if __name__ == "__main__":
    import argparse
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="authorize up to 16 planner requests plus 4 for transfer",
    )
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    with torch.no_grad(), cf.execution_lock(study.discovery.GPU):
        evaluate(args.root, assets=args.assets)
    cf.study(args.root, publish=args.publish)
