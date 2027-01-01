"""Frozen unseen entries. Matched adaptive policies plus a fixed Inductor reference."""
from benchmarks import counterfactual as cf, economy, matched, synthesis
from kernelagent.agent import regions
from kernelagent.benchmarking.pair import fingerprint


def design(planner):
    protocol = economy.design(planner, {})
    base = synthesis.tasks()
    tasks = {}
    for name, capture, layer, source, prompts in (
        ("modulate", "prenorm", 4, """import torch
def modulate(x, weight):
    signal = x * weight
    return x * torch.sigmoid(signal) + signal
""", ["How does a submarine control its depth?", "Explain the physics of a glider. " * 6,
      "Why does the ocean appear blue on a sunny day?"]),
        ("pool", "swiglu", 21, """import torch
def pool(gate, up):
    mix = gate.sigmoid() * up
    probability = torch.softmax(mix, dim=-1)
    return (probability * gate + up) * 0.5
""", ["Translate a recipe for sourdough bread into French. " * 3,
      "Find three differences between moss and a fern.", "Summarize the history of the compass. " * 7]),
        ("join", "decoder_join", 12, """import torch
def join(gate, up, down, skip, weight):
    mixed = torch.nn.functional.silu(gate) * up
    branch = torch.nn.functional.linear(mixed, down)
    hidden = branch + skip
    variance = hidden.pow(2).mean(-1, keepdim=True)
    return weight * (hidden * torch.rsqrt(variance + 1e-5))
""", ["Explain how to estimate the height of a tree using shadows. " * 4,
      "Design a tabletop sundial.", "List three experiments that demonstrate inertia. " * 2]),
    ):
        original = base.get(capture, base["swiglu"])
        origin = dict(original["origin"], layer=layer, prompts=prompts)
        if capture == "decoder_join":
            origin["site"] = capture
        tasks[name] = dict(original, source=source, origin=origin, capture=capture,
                           implementation="upstream slice" if capture == "decoder_join" else "derived workload")
    return dict(protocol, version=13, tasks=tasks, prompt=fingerprint(regions.DIAGNOSTIC),
                groups={"held_out_operator": list(tasks)}, reference="inductor",
                policies={"adaptive_local": "adaptive", "agent": "adaptive"},
                contrasts={"agent": "adaptive_local"},
                outcomes=["attributed cuts", "observed rank", "numeric and dispatch", "confirmed entry",
                          "deployment", "delivery cost", "strict payback", "incremental delivery"])


def samples(task, assets):
    # Check real forward hooks against the original module, not against derived workloads.
    if task["capture"] != "decoder_join":
        source = synthesis.tasks()[task["capture"]]["source"]
        task = dict(task, source=source)
    return synthesis.samples(task, assets)


def audit(path, data, state, rows, protocol):
    """Report the observed candidate union, never extrapolate recall to untested cuts."""
    results = matched.audit(path, data, state, rows, protocol)
    table = {}
    for key, scenes in data["trials"].items():
        action = data["actions"][key]
        rank = state["cuts"][action["id"]]["row"]["rank"]
        observations = {}
        for scene, stage in scenes.items():
            for scope, record in stage["rows"].items():
                attempt = record["attempts"][0]
                check = attempt["check"]
                execution = check.get("execution", {})
                trace = execution.get("trace", [])
                stats = attempt.get("stats", {})
                observations[f"{scene}/{scope}"] = dict(
                    outcome=record["outcome"], failure=check.get("kind"),
                    error=check.get("max_abs_error", execution.get("numeric_error")),
                    dispatch=check["passed"] if trace else None,
                    preparation_ms=execution.get("elapsed_ms"),
                    baseline_ms=stats.get("baseline_ms"), candidate_ms=stats.get("candidate_ms"),
                    speedup=stats.get("speedup"),
                )
        table[key] = dict(rank=rank, action=action, observations=observations)
        print(path.name, key, "rank", rank, action["route"], observations)
    return dict(results, candidates=table)


def evaluate(root, protocol=None, assets=None):
    live = bool(assets)
    expected = design(cf.planner() if live else protocol["planner"])
    cf.seal(root / "protocol.json", expected, live)
    states = {name: cf.prepare(root / name, task, expected, assets, capture=samples)
              for name, task in expected["tasks"].items()}
    cf.seal(root / "workloads.json", {
        name: fingerprint([state["plan"], [cut["fact"] for cut in state["cuts"].values()]])
        for name, state in states.items()
    }, live)
    report = {name: economy.compare(root / name, state, expected, {}, audit=audit)
              for name, state in states.items()}
    economy.totals(report)
    return report


if __name__ == "__main__":
    matched.main(evaluate, __doc__, 6)
