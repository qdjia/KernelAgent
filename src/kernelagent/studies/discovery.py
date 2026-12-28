"""One graph cut, one existing search, one independent full-entry decision."""
import difflib
import hashlib
import json
import sys
from pathlib import Path

from kernelagent.agent.search import score
from kernelagent.analysis import graph, regions
from kernelagent.benchmarking.experiment import load_object
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.capture.attention_input import pack_tensor, tensor_bytes
from kernelagent.evidence.portfolio import sha256
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.inputs import inputs_for, load_entry, profile_entry, validate_inputs
from kernelagent.runtime.intake import specification
from kernelagent.runtime.trials import (cached, check_candidate, freeze_text, label_profile, measure_pairs,
                                        read_checkpoint, sysinfo, verify_check)
from kernelagent.runtime.triton import Direct, symbol
from kernelagent.workbench.service import Workbench

LOCK = Path.home()/".kernelagent/gpu-benchmark.lock"
TIMING = dict(warmup=128, samples=21, block_size=16, rounds=3, rtol=.001, atol=.0001)


def entrypoint(source, path, spec, kernel=None):
    fn = load_entry(source, path, spec["entry"], kernel=kernel)
    return fn().eval() if spec["module"] else fn


def opportunities(plan, profile):
    spec, body = regions.parse(plan["source"], plan["entry"])
    if plan["visible"] != dict(name="visible", args=plan["inputs"]["visible"]):
        raise ValueError("Visible graph input differs from entry")
    graph.analyze(profile, plan["visible"], [], plan["source"].splitlines())
    rows = regions.analyze(spec, body, profile)
    chosen = next((r for r in rows if "strategy" in r), None)
    return rows, chosen


def run(root, source, entry=None, constraints=None, settings=None, *, captured=None, origin=None):
    import torch

    root.mkdir(parents=True, exist_ok=True)
    spec, body = regions.parse(source, entry)
    lifted = regions.function(spec["names"], body)
    with torch.no_grad(), execution_lock(LOCK):
        runtime = sysinfo()
        if captured is None:
            if settings is None:
                scenes, _ = specification(lifted, "op", constraints or {}, 64 << 20, None, 71)
                settings = dict(TIMING, **scenes)
            settings = validate_inputs(settings, lifted, "op")
            if "final" not in settings:
                raise ValueError("provide visible, selection and final")
            cases = [*settings["scenarios"], settings["final"]]
            captured = [inputs_for(c)[0] for c in cases]
            origin = settings
        timing = {k: settings[k] for k in TIMING} if settings else TIMING

        def metadata(x):
            if not isinstance(x, torch.Tensor) or not x.is_cuda or not x.is_contiguous():
                raise ValueError("expected contiguous CUDA tensor arguments")
            return dict(shape=list(x.shape), device="cuda", dtype=str(x.dtype)[6:],
                        digest=hashlib.sha256(tensor_bytes(x)).hexdigest())

        names = ["visible", "selection", "final"]
        args = dict(zip(names, captured, strict=True))
        inputs = {key: [metadata(x) for x in xs] for key, xs in args.items()}
        visible = dict(name="visible", args=inputs["visible"])
        plan = dict(source=source, entry=spec["entry"], runtime=runtime, timing=timing, origin=origin,
                    inputs=inputs, visible=visible)
        if (root/"plan.json").exists():
            if read_checkpoint(root/"plan.json") != plan:
                raise ValueError("changed source, input or runtime; use a fresh directory")
        else:
            cached(root/"plan.json", fingerprint(plan), lambda: plan)
        path = root/"original.py"
        freeze_text(path, source)
        fn = entrypoint(source, path, spec)
        if (root/"region.json").exists():
            return verify(root)
        fn(*args["visible"])
        profile, _ = cached(root/"profile.json", fingerprint(plan), lambda: label_profile(
            profile_entry(fn, path, args["visible"], graph=True), source.splitlines(), "visible"))
        rows, chosen = opportunities(plan, profile)
        if chosen:
            prefix, code = regions.extract(body, chosen)
            before = load_entry(prefix, "<prefix>", "op")
            scenes = []
            for i, (name, xs) in enumerate(args.items()):
                tensors = before(*xs)
                if any(not t.is_contiguous() for t in tensors):
                    raise ValueError("non-contiguous region boundary")
                scenes.append(dict(name=name, seed=71+i, args=[
                    dict(shape=list(x.shape), dtype=str(x.dtype)[6:], device="cuda", data=pack_tensor(x)["data"])
                    for x in tensors]))
            local = dict(timing, scenarios=scenes[:2], final=scenes[-1])
    if chosen:
        archive = root/"local.zip"
        if not archive.exists():
            work = Workbench(root/"work", wait=True)
            uid = fingerprint([plan, chosen])[:32]
            if not (work.job_dir(uid)/"job.json").exists():
                work.submit_source(uid, "region.py", code, json.dumps(local), "op", "Reduce region latency",
                                   backend="auto", expected_calls=100000, max_candidates=2, compile_budget=2,
                                   pair_budget=12*timing["rounds"])
            elif work.status(uid)["status"] == "recoverable":
                work.resume(uid)
            if work.status(uid)["status"] != "finished":
                raise RuntimeError(f"region worker failed: {work.status(uid)['status']} {uid}")
            (work.run_dir(uid)/"evidence.zip").rename(archive)
    with torch.no_grad(), execution_lock(LOCK):
        result, _ = conclude(root, plan, rows, chosen, (fn, args, local) if chosen else None)
        cached(root/"region.json", fingerprint(result), lambda: result)
    return verify(root)


def conclude(root, plan, rows, chosen, live=None):
    result = dict(hotspots=rows, target=chosen and chosen["nodes"], recommended=False,
                  identity=fingerprint(plan), reason="no supported region")
    if not chosen:
        return result, {}
    spec, body = regions.parse(plan["source"], plan["entry"])
    timing = plan["timing"]
    with open_source_evidence(root/"local.zip") as (bundle, _):
        s = load_object(bundle/"summary.json")
        if live and s["inputs"] != live[2]:
            raise ValueError("region inputs differ from actual entry")
        if (s["run_id"] != fingerprint([plan, chosen])[:32]
                or (bundle/"original.py").read_text("utf8") != regions.extract(body, chosen)[1]
                or s["runtime"] != plan["runtime"] or any(s["inputs"][k] != v for k,v in timing.items())):
            raise ValueError("local experiment differs from cut")
        report = dict(local_outcomes={t["candidate_id"]: t["outcome"] for t in s["attempts"]},
                      routes=[o["id"] for o in s["selection"]["eligible"]],
                      local_limits=s["limits"], local_costs=s["costs"])
        result.update(local=sha256(root/"local.zip"), selected=s["selected"], reason=s["stop"])
        trial = next((t for t in s["attempts"] if t["candidate_id"] == s["selected"]), None)
        if not trial:
            trial = next((t for t in s["attempts"] if symbol(t["candidate_id"])
                          and t["outcome"] == "within_noise"), None)
            if not trial:
                return result, report
        name = trial["candidate_id"]
        if name.startswith("inductor-"):
            result["reason"] = "compiled callable cannot be spliced as source"
            return result, report
        candidate = (bundle/trial["folder"]/"candidate.py").read_text("utf8")
    patched = regions.splice(plan["source"], chosen, candidate)
    diff = "".join(difflib.unified_diff(plan["source"].splitlines(True), patched.splitlines(True),
                                        "original.py", "experiment.py"))
    for file, text in (("experiment.py", patched), ("experiment.diff", diff)):
        if live:
            freeze_text(root/file, text)
        elif (root/file).read_text("utf8") != text:
            raise ValueError("patch differs from selected candidate")
    binding = dict(candidate_id=name, context=fingerprint(result))
    if live:
        fn, args, _ = live
        optimized = entrypoint(patched, root/"experiment.py", spec, symbol(name))
        engine = Direct(optimized.forward if spec["module"] else optimized, symbol(name)) if symbol(name) else None

    def check(scene):
        path = root/f"{scene}.json"
        key = fingerprint([binding, scene])
        if live:
            before = engine.calls if engine else 0
            def validate():
                record = check_candidate(fn, optimized, args[scene], timing)
                if engine and record["passed"] and (engine.mismatch or engine.calls-before != 2):
                    raise ValueError("unconfirmed Triton dispatch")
                return record
            record, _ = cached(path, key, validate)
        else:
            record = read_checkpoint(path, key)
        verify_check({}, record, timing)
        return record

    checks = {k: check(k) for k in ("visible", "selection")}
    measured = {}
    if all(c["passed"] for c in checks.values()):
        for scene in checks:
            data = measure_pairs(root, scene, dict(baseline=fn, candidate=optimized) if live else {},
                                 args[scene] if live else (), timing, fingerprint(binding), lambda *_: None,
                                 binding=binding, quality=True, replay=not live)
            measured[scene] = {k:v for k,v in data.items() if k not in ("pairs", "reused_pairs")}
    _, outcome = score(checks, measured)
    if not s["recommended"]:
        result["diagnostic"] = name
        result["entry_outcome"] = outcome
        outcome = "local_not_recommended"
    elif outcome == "passed":
        checks["final"] = check("final")
        if not checks["final"]["passed"]:
            outcome = "final_failed"
    result.update(checks=checks, measured=measured, reason=outcome, recommended=outcome == "passed")
    return result, report


def verify(root):
    plan = read_checkpoint(root/"plan.json")
    if (root/"original.py").read_text("utf8") != plan["source"]:
        raise ValueError("entry source changed")
    profile = read_checkpoint(root/"profile.json", fingerprint(plan))
    rows, chosen = opportunities(plan, profile)
    result, report = conclude(root, plan, rows, chosen)
    if read_checkpoint(root/"region.json") != result:
        raise ValueError("region decision differs")
    return dict(result, **report, opportunities=regions.ranked(rows, profile),
                basis="Visible GPU activity per entry, excluding unsafe cuts and library calls. "
                      "Activity share is not a latency saving. Only full-entry pairs support publication.")


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), **json.load(sys.stdin)), indent=2))
