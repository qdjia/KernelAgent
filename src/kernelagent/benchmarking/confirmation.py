"""Freeze one primary before any fresh measurements. No post-selection rescue."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from kernelagent.agent.search import baseline_drift
from kernelagent.benchmarking import reliability
from kernelagent.benchmarking.costs import signal, wall_sum
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime import dispatch, program
from kernelagent.runtime.trials import cached, read_checkpoint, sysinfo

REPETITIONS = 2
SCENES = ("visible", "selection")


def budget(timing):
    return REPETITIONS * (2 + len(SCENES) * 3 * timing["rounds"])


def promising(row):
    # Only a point estimate for screening. No timing from this stage qualifies for delivery.
    attempts = row["attempts"] if "attempts" in row else [row, *row.get("retries", [])]
    return signal(row["outcome"], attempts[0].get("stats")) and all(
        r["check"]["passed"] and r["outcome"] != "measurement_path_changed" for r in attempts
    )


def seal(path, value, live):
    key = fingerprint(value)
    saved = cached(path, key, lambda: value)[0] if live else read_checkpoint(path, key)
    if fingerprint(saved) != key:
        raise ValueError("changed frozen evidence: " + path.name)


def repeat(folder, plan, spec, key, index, inputs=None):
    live = bool(inputs)
    root = folder / "confirm" / str(index)
    request = program.request_for(folder, spec, plan, key)
    # A resumed partial process can finish its ledger, but its samples no
    # longer constitute one fresh independent run. Never start a third run.
    interrupted = root / "interrupted.json"
    mixed = interrupted.exists() or (live and root.exists() and not (root / "done.json").exists())
    if mixed:
        seal(interrupted, dict(freeze=plan["freeze"], repeat=index), live)
    if live:
        base = program.entry(folder.parent / "original.py", spec)
        candidate = program.entry(folder / "experiment.py", spec)
    pilot = reliability.calibrate(root, dict(plan, repeat=index), (base, inputs["visible"]) if live else None)
    run = dict(plan, repeat=index, calibration=pilot, timing=dict(plan["timing"], block_size=pilot["block"]))
    rows, observations = {}, []
    pairs = pilot["pairs"]
    gpu = pilot["gpu_ms"]
    for name in SCENES:
        current = (base, candidate, inputs[name]) if live else None
        if request["symbols"] or request["fx"]:
            path = root / f"{name}-scope.json"
            context = fingerprint([run, request, name])
            if live:
                bind = request["fx"] and plan["version"] >= 11
                with dispatch.observe_graphs(bind) as graphs:
                    if request["fx"] and not path.exists():
                        candidate(*inputs[name])
                cached(
                    path,
                    context,
                    lambda: dispatch.observe(
                        candidate, inputs[name], request["symbols"], request["fx"], bind=True, reference=graphs if bind else None
                    ),
                )
            attempts = read_checkpoint(path, context)
            issue = dispatch.validate(
                attempts, request["symbols"], request["fx"], expected=plan["launches"][name]
            )
            if issue:
                rows[name] = dict(outcome=issue)
                continue
        # Exactly one round set per scene and process. Apply the current gates, no adaptive retries.
        batch = reliability.compare(
            root, run, name, "original", key, current, diagnostic_retry=False, observations=observations
        )
        result = batch["attempts"][0]
        rows[name] = dict(
            outcome=batch["outcome"],
            stats=result.get("stats"),
            error=result["check"].get("max_abs_error"),
            samples=result.get("samples"),
        )
        pairs += result["pairs"]
        gpu += result["gpu_ms"]
    receipt = dict(rows=rows, pairs=pairs, gpu_ms=gpu, block=pilot["block"])
    if plan["version"] >= 11:
        receipt.update(repeat=index, freeze=plan["freeze"], calibration=fingerprint(pilot))
    if mixed:
        receipt["interrupted"] = True
    seal(root / "done.json", receipt, live)
    return receipt, observations


def adjudicate(repeats, observations):
    if len(repeats) != REPETITIONS:
        raise ValueError("incomplete independent measurements")
    if any("repeat" in r for r in repeats) and [r.get("repeat") for r in repeats] != list(range(REPETITIONS)):
        raise ValueError("invalid confirmation order")
    if any(r.get("interrupted") for r in repeats):
        return None, "interrupted_measurement"
    failures = [
        r["rows"][s]["outcome"]
        for r in repeats
        for s in SCENES
        if r["rows"][s]["outcome"] != "confirmed_improvement"
    ]
    if failures:
        return None, failures[0]
    if baseline_drift(observations):
        return None, "baseline_drift"

    # Charge the weakest observed absolute margin for each workload.
    def saving(row):
        return row["stats"]["baseline_ms"] - row["stats"]["candidate_ms"]

    entry = {s: min((r["rows"][s] for r in repeats), key=saving) for s in SCENES}
    if min(map(saving, entry.values())) <= 0:
        return None, "no_material_gain"
    return entry, "confirmed"


def confirm(path, spec, plan, key, action, launches, selection, inputs, *, diagnostic=False):
    folder = path / key
    live = bool(inputs)
    freeze = dict(
        protocol=plan["version"],
        candidate=key,
        action=action,
        selection=selection,
        plan=fingerprint(plan),
        source=fingerprint((folder / "experiment.py").read_text("utf8")),
        launches=launches,
        order=list(SCENES),
        repeats=REPETITIONS,
        pairs=budget(plan["timing"]),
        criteria=reliability.POLICY,
        diagnostic=diagnostic,
    )
    seal(folder / "freeze.json", freeze, live)
    run = dict(plan, launches=launches, freeze=fingerprint(freeze))
    results, observations = [], []
    for index in range(REPETITIONS):
        root = folder / "confirm" / str(index)
        start = None if root.exists() else perf_counter()
        if live and not (root / "done.json").exists():
            import torch

            with TemporaryDirectory(prefix="ka-confirm-") as tmp:
                tensors = Path(tmp) / "inputs.pt"
                torch.save({s: inputs[s] for s in SCENES}, tensors)
                job = dict(plan=run, spec=spec, key=key, index=index)
                subprocess.run(
                    [sys.executable, "-m", __name__, str(folder), str(tensors)],
                    input=json.dumps(job).encode(),
                    check=True,
                )
        result, observed = repeat(folder, run, spec, key, index)
        result["wall_ms"] = program.duration(
            root / "wall.json", fingerprint(result), live, start, result["gpu_ms"]
        )
        results.append(result)
        observations.extend(observed)
    entry, reason = adjudicate(results, observations)
    summary = dict(
        key=key,
        repeats=results,
        reason=reason,
        pairs=sum(r["pairs"] for r in results),
        wall_ms=wall_sum(r["wall_ms"] for r in results),
        launches=launches,
    )
    if entry or diagnostic:
        winner = dict(id=key, entry=entry or {})
        deployment = program.validate_delivery(path, spec, run, winner, inputs, inspect_only=diagnostic)
        summary["deployment"] = deployment
        if entry:
            summary["reason"] = (
                "rebuild_failed"
                if deployment["reason"] == "passed" and not deployment["verified"]
                else deployment["reason"]
            )
    return summary


if __name__ == "__main__":
    import torch

    folder, tensors = map(Path, sys.argv[1:])
    job = json.load(sys.stdin)
    plan = job["plan"]
    inputs = torch.load(tensors, weights_only=True)
    if (
        sysinfo() != plan["runtime"]
        or torch.cuda.current_device() != plan["device_index"]
        or fingerprint((folder.parent / "original.py").read_text("utf8")) != fingerprint(plan["source"])
        or fingerprint((folder / "experiment.py").read_text("utf8"))
        != read_checkpoint(folder / "freeze.json")["source"]
        or any(program.metadata(inputs[s]) != plan["inputs"][s] for s in SCENES)
    ):
        raise ValueError("confirmation workload changed")
    with torch.no_grad():
        repeat(folder, inputs=inputs, **job)
