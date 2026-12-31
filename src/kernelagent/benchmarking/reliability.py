"""Whole-entry comparisons. One diagnostic repeat cannot rescue a failed gate."""

from statistics import median

from kernelagent.benchmarking.costs import MINIMUM_GAIN
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.benchmarking.quality import intervals
from kernelagent.runtime import program
from kernelagent.runtime.trials import measure_pairs

POLICY = dict(target_ms=2, blocks=[32, 64, 128], minimum_gain=MINIMUM_GAIN, repeats=1)


def calibrate(folder, plan, live=None):
    # Freeze one interval for all comparisons, including direct tests. Only original Visible data.
    pilot = dict(plan["timing"], samples=9, rounds=2)
    binding = dict(candidate_id="pilot", context=fingerprint(plan), timing=pilot)
    fn, args = live or (None, ())
    rows = measure_pairs(
        folder,
        "pilot",
        {"baseline": fn},
        args,
        pilot,
        fingerprint(binding),
        lambda *_: None,
        compare=False,
        binding=binding,
        replay=not live,
    )["pairs"]
    center = median(x for row in rows for x in row["medians_ms"])
    blocks = POLICY["blocks"]
    block = next((b for b in blocks if b * center >= POLICY["target_ms"]), blocks[-1])
    return dict(
        block=block,
        center_ms=center,
        gpu_ms=sum(r["gpu_wall_ms"] for r in rows),
        pairs=len(rows),
        digest=fingerprint(rows),
    )


def classify(result):
    outcome = result["outcome"]
    if outcome == "passed":
        stats = result["stats"]
        if min(stats["deltas_ms"]) <= max(stats["threshold_ms"], stats["baseline_ms"] * POLICY["minimum_gain"]):
            return "no_material_gain"
        return "confirmed_improvement"
    return {
        "within_noise": "no_material_gain",
        "regression": "performance_regression",
        "measurement_insufficient_data": "inconclusive",
    }.get(outcome, outcome)


def compare(folder, plan, scene, left, right, live=None, *, legacy=False, local=None, observations=None,
            diagnostic_retry=True):
    case = local["case"] if local else dict(args=plan["inputs"][scene])
    binding = dict(candidate_id=right, reference=left, plan=fingerprint(plan))
    attempts = []
    for i in range(1 if legacy or not diagnostic_retry else 1 + POLICY["repeats"]):
        result, data = program.compare(
            folder / str(i),
            scene,
            plan,
            dict(binding, attempt=i),
            case,
            live,
            **({k: local[k] for k in ("kernel", "compiled")} if local else {}),
        )
        if observations is not None:
            observations.append(dict(measurements=data))
        if data:
            pairs = data[scene]["pairs"]
            result["intervals"] = {k: intervals(pairs, k) for k in ("baseline", "candidate")}
            result["samples"] = fingerprint(pairs)
        attempts.append(result)
        if result["outcome"] != "measurement_unstable":
            break
    first = attempts[0]
    outcome = first["outcome"] if legacy else classify(first)
    if len(attempts) > 1 and result["outcome"] != "measurement_unstable":
        outcome = "inconclusive" if result["check"]["passed"] else result["outcome"]
    return dict(
        outcome=outcome,
        attempts=attempts,
        pairs=sum(a["pairs"] for a in attempts),
        gpu_ms=sum(a["gpu_ms"] for a in attempts),
        retry_ms=sum(a["gpu_ms"] + a.get("settle_ms", 0) for a in attempts[1:]),
    )
