"""One paired protocol for cut experiments, entry comparisons and offline replay."""
import ast
import difflib
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

from kernelagent.agent.search import score
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.costs import estimate
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.capture.attention_input import tensor_bytes
from kernelagent.runtime import dispatch, inductor
from kernelagent.runtime.deployment import isolated, validate_reply
from kernelagent.runtime.inputs import load_entry
from kernelagent.runtime.trials import (cached, check_candidate, freeze_text, measure_pairs, pair_schedule,
                                        read_checkpoint, replay_files, sysinfo, verify_check)


def identity(code):
    return fingerprint(ast.dump(ast.parse(code)))[:20]


def metadata(values):
    import torch

    result = []
    for x in values:
        if not isinstance(x, torch.Tensor) or not x.is_cuda or not x.is_contiguous():
            raise ValueError("expected contiguous CUDA tensor arguments")
        result.append(dict(shape=list(x.shape), device="cuda", dtype=str(x.dtype)[6:],
                           digest=hashlib.sha256(tensor_bytes(x)).hexdigest()))
    return result


def entry(path, spec):
    fn = load_entry(path.read_text("utf8"), path, spec["entry"])
    return fn().eval() if spec["module"] else fn


def artifact(path, text, replay):
    if replay:
        if replay_files.get() is not None:
            replay_files.get().add(path)
        if path.read_bytes() != text.encode():
            raise ValueError(f"{path.name} differs from generated implementation")
    else:
        freeze_text(path, text)


def patch(folder, source, text, replay):
    diff = difflib.unified_diff(source.splitlines(True), text.splitlines(True), "original.py", "experiment.py")
    artifact(folder/"experiment.py", text, replay)
    artifact(folder/"experiment.diff", "".join(diff), replay)


def compare(folder, scene, plan, binding, case, live=None, *, kernel=None, compiled=False):
    if plan["version"] >= 10:
        case = dict(case, device_index=plan["device_index"])
    timing = plan["timing"]
    if plan["version"] >= 11 and compiled:
        case["whole"] = True
    binding = dict(binding, scenario=scene, interval=dict(calls_per_sample=timing["block_size"]))
    if compiled:
        binding.update(execution_id=fingerprint(binding), calls_per_arm=inductor.calls_per_arm(timing))
    context = fingerprint(binding)
    path = folder/f"{scene}.json"
    engine = None
    scoped = plan["version"] >= 8

    def validate():
        nonlocal engine
        base, candidate, args = live
        if compiled:
            check, engine = inductor.prepare(base, candidate, args, dict(timing, kernel=kernel, case=case, scoped=scoped), context)
            return check
        return check_candidate(base, candidate, args, timing)

    check = cached(path, context, validate)[0] if live else read_checkpoint(path, context)
    verify_check(case, check, timing)
    if compiled:
        inductor.validate_preparation(check, context, case=case, kernel=kernel, scoped=scoped)
    data = {}
    if check["passed"]:
        files = [folder/"pairs"/f"{name}.json" for name, _, _ in pair_schedule(scene, timing["rounds"])]
        if compiled:
            records = list(inductor.restart_records(folder, case, context, kernel=kernel, scoped=scoped))
            binary = check["execution"].get("binary")
            if inductor.restart_failure(records, binary):
                raise ValueError("persisted semantic or dispatch failure on restart")
            if live and not engine and not all(f.exists() for f in files):
                rebuilt = inductor.record_restart(folder, case, validate(), context, kernel=kernel, scoped=scoped)
                if not rebuilt[1]["passed"] or inductor.restart_failure([rebuilt], binary):
                    raise ValueError("execution could not be restored; see " + rebuilt[0].name)
        if plan["version"] >= 3:
            # Equal conditioning after API waits and compilation, outside timed intervals.
            def settle():
                import torch
                start = perf_counter()
                for _ in range(1024):
                    live[0](*live[2])
                torch.cuda.synchronize()
                return (perf_counter()-start)*1000
            warm = folder/f"settle-{scene}.json"
            elapsed = cached(warm, context, settle)[0] if live else read_checkpoint(warm, context)
            if not valid_time(elapsed):
                raise ValueError("invalid conditioning cost")
        data[scene] = measure_pairs(folder, scene, dict(baseline=live[0], candidate=live[1]) if live else {},
                                    live[2] if live else (), timing, context, lambda *_: None, binding=binding,
                                    compiled=engine, quality=True, replay=not live)
    decision = inductor.evaluate({scene: check}, data, plan, score)
    pairs = data.get(scene, {}).get("pairs", [])
    result = dict(decision, check=check, pairs=len(pairs), gpu_ms=sum(p["gpu_wall_ms"] for p in pairs))
    if pairs:
        if plan["version"] >= 3:
            result.update(settle_ms=elapsed)
        result.update(stats={k:v for k,v in data[scene].items() if k not in ("pairs", "reused_pairs")})
    return result, data


def request_for(folder, spec, plan, identity):
    request = dict(identity=identity, spec=spec, timing=plan["timing"], runtime=plan["runtime"])
    if plan["version"] >= 8:
        code = (folder/"experiment.py").read_text("utf8")
        tree = ast.parse(code)
        symbols = [f.name for f in tree.body if isinstance(f, ast.FunctionDef)
                   and any(ast.unparse(d) == "triton.jit" for d in f.decorator_list)]
        fx = any(isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.compile" for n in ast.walk(tree))
        if "launches" in plan:
            request["launches"] = plan["launches"]
            if any(set(row["work"]) != set(symbols) or row["compiled"] != fx
                   for row in request["launches"].values()):
                raise ValueError("launch contract differs from generated source")
        elif plan["version"] >= 10:
            raise ValueError("missing launch contract")
        request.update(source=fingerprint(code), symbols=symbols, fx=fx, input_specs=plan["inputs"])
    return request


def deploy(folder, spec, inputs, timing, identity, runtime, *, source=None, symbols=None, fx=False, input_specs=None, launches=None):
    """Run the delivered module in a clean Python process, including one independent Final."""
    import torch
    import importlib.util

    if sysinfo() != runtime:
        return dict(failure="environment_mismatch")
    root = Path(folder)
    if source and fingerprint((root/"experiment.py").read_text("utf8")) != source:
        return dict(failure="input_mismatch")
    original = entry(root/"original.py", spec)
    checks, first = {}, {}
    start = perf_counter()
    module = importlib.util.spec_from_file_location("ka_experiment", root/"experiment.py")
    target = importlib.util.module_from_spec(module)
    module.loader.exec_module(target)
    candidate = getattr(target, spec["entry"])
    if spec["module"]:
        candidate = candidate().eval()
    setup = (perf_counter()-start)*1000
    with torch.no_grad():
        for name, args in torch.load(inputs, weights_only=True).items():
            if launches and any(x.device.index != launches[name]["device"] for x in args):
                return dict(failure="input_mismatch", scenario=name)
            if input_specs and metadata(args) != input_specs[name]:
                return dict(failure="input_mismatch", scenario=name)
            first[name] = []
            for fn in (original, candidate):
                torch.cuda.synchronize()
                start = perf_counter()
                fn(*args)
                torch.cuda.synchronize()
                first[name].append((perf_counter()-start)*1000)
            bind = fx and launches and "whole" in launches[name]
            with dispatch.observe_graphs(bind) as graphs:
                check = checks[name] = check_candidate(original, candidate, args, timing)
            if check["passed"] and (symbols or fx):
                check["dispatch"] = dispatch.observe(candidate, args, symbols, fx, bind=bool(launches),
                                                      reference=graphs if bind else None)
                issue = dispatch.validate(check["dispatch"], symbols, fx, expected=launches and launches[name])
                if issue:
                    return dict(failure="execution", kind=issue, scenario=name)
    return dict(identity=identity, checks=checks, first_ms=first, setup_ms=setup)


def independent_process(folder, request, inputs, trial_dir=None):
    import torch

    with TemporaryDirectory(prefix="ka-entry-") as temp:
        path = Path(temp)/"inputs.pt"
        for name in ("original.py", "experiment.py"):
            source = trial_dir if trial_dir and name == "experiment.py" else folder
            copyfile(source/name, path.parent/name)
        torch.save(inputs, path)
        return isolated("program", dict(request, inputs=str(path), folder=temp))


def verified_rebuild(request, reply):
    """Older discovery.rebuild receipts only retained checks after a failed reload."""
    if reply.get("failure") == "validation" and "checks" in reply:
        checks = reply["checks"]
        if (set(checks) != {"visible", "selection", "final"} or all(c["passed"] for c in checks.values())
                or set(reply) != {"failure", "checks"}):
            raise ValueError("inconsistent failed rebuild")
        for check in checks.values():
            verify_check({}, check, request["timing"])
        return False
    validate_reply("program", request, reply, None)
    return "failure" not in reply and all(c["passed"] for c in reply["checks"].values())


def final(folder, spec, plan, winner, inputs, *, separate=False, launches=None):
    key = fingerprint([plan, winner])
    if launches:
        plan = dict(plan, launches=launches)
    request = request_for(folder/winner["id"], spec, plan, key)

    path = (folder/winner["id"] if separate else folder)/"deployment.json"
    if inputs:
        result = cached(path, key, lambda: independent_process(folder, request, inputs, folder/winner["id"]))[0]
    else:
        result = read_checkpoint(path, key)
    validate_reply("program", request, result, None)
    if "failure" in result:
        return result, "deployment_failed"
    if not all(c["passed"] for c in result["checks"].values()):
        return result, "validation_failed"
    costs = entry_costs(winner, result, plan["expected_calls"], observed=True)
    adjusted = entry_costs(winner, result, plan["expected_calls"])
    if not adjusted:
        return dict(result, costs=costs), "diagnostic_only"
    outcome = "passed" if all(v and v["candidate_total_ms"] < v["baseline_total_ms"]
                              for v in adjusted.values()) else "not_amortized"
    return dict(result, costs=costs), outcome


def entry_costs(winner, process, calls, *, observed=False):
    """Keep observed first calls for audit. Never credit library startup to a patch."""
    costs = {}
    for scene, row in winner["entry"].items():
        first_b, first_c = process["first_ms"][scene]
        stats = row["stats"]
        base = stats["baseline_ms"]
        costs[scene] = estimate(base, stats["candidate_ms"], calls, eager_first=first_b if observed else min(base, first_b),
                                compiled_first=first_c, wrapper=process["setup_ms"])
    return costs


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


def validate_delivery(path, spec, plan, winner, inputs, *, inspect_only=False, launches=None):
    """Separate cold deployment and rebuild receipts. An interrupted timer stays unknown."""
    folder = path / winner["id"]
    start = None if (folder / "deployment.json").exists() else perf_counter()
    result, reason = final(path, spec, plan, winner, inputs, separate=True, launches=launches)
    ms = duration(folder / "deploy-wall.json", fingerprint(result), inputs, start)
    status = dict(reason=reason, verified=False, wall_ms=ms, recheck_ms=0)
    if plan["version"] >= 8:
        status["identity"] = fingerprint([plan, winner])
    if reason == "passed" or inspect_only and reason in ("not_amortized", "diagnostic_only"):
        request = request_for(folder, spec, dict(plan, launches=launches) if launches else plan, result["identity"])
        file = folder / "recheck.json"
        digest = fingerprint(result)
        start = None if file.exists() else perf_counter()
        if inputs:
            cached(file, digest, lambda: independent_process(path, request, inputs, folder))
        reply = read_checkpoint(file, digest)
        status.update(
            recheck_ms=duration(folder / "recheck-wall.json", fingerprint(reply), inputs, start),
            verified=verified_rebuild(request, reply),
            failure=reply.get("failure"),
        )
        if status["verified"] and request.get("symbols") and "launches" not in request:
            # Independent processes can use different streams. The same input and
            # generated wrapper must still launch the same Triton specialization.
            def observed(receipt):
                return {scene: [(e["name"], e["grid"], e["block"]) for e in check["dispatch"][-1]["work"]
                                if e["name"] in request["symbols"]]
                        for scene, check in receipt["checks"].items()}

            if observed(result) != observed(reply):
                status.update(verified=False, failure="dispatch_mismatch")
        if status["verified"] and reason == "passed":
            costs = entry_costs(winner, result, plan["expected_calls"])
            status["margins"] = [
                [r["stats"]["baseline_ms"] - r["stats"]["candidate_ms"], costs[s]["extra_ms"]]
                for s, r in winner["entry"].items()
            ]
            status["speedup"] = min(c["baseline_total_ms"] / c["candidate_total_ms"] for c in costs.values())
    return status
