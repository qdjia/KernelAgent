"""One paired protocol for cut experiments, entry comparisons and offline replay."""
import difflib
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

from kernelagent.agent.search import score
from kernelagent.benchmarking.costs import estimate
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.capture.attention_input import tensor_bytes
from kernelagent.runtime import inductor
from kernelagent.runtime.deployment import isolated, validate_reply
from kernelagent.runtime.inputs import load_entry
from kernelagent.runtime.trials import (cached, check_candidate, freeze_text, measure_pairs, pair_schedule,
                                        read_checkpoint, sysinfo, verify_check)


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
        if path.read_bytes() != text.encode():
            raise ValueError(f"{path.name} differs from generated implementation")
    else:
        freeze_text(path, text)


def patch(folder, source, text, replay):
    diff = difflib.unified_diff(source.splitlines(True), text.splitlines(True), "original.py", "experiment.py")
    artifact(folder/"experiment.py", text, replay)
    artifact(folder/"experiment.diff", "".join(diff), replay)


def compare(folder, scene, plan, binding, case, live=None, *, kernel=None, compiled=False):
    timing = plan["timing"]
    binding = dict(binding, scenario=scene, interval=dict(calls_per_sample=timing["block_size"]))
    if compiled:
        binding.update(execution_id=fingerprint(binding), calls_per_arm=inductor.calls_per_arm(timing))
    context = fingerprint(binding)
    path = folder/f"{scene}.json"
    engine = None

    def validate():
        nonlocal engine
        base, candidate, args = live
        if compiled:
            check, engine = inductor.prepare(base, candidate, args, dict(timing, kernel=kernel, case=case), context)
            return check
        return check_candidate(base, candidate, args, timing)

    check = cached(path, context, validate)[0] if live else read_checkpoint(path, context)
    verify_check(case, check, timing)
    if compiled:
        inductor.validate_preparation(check, context, case=case, kernel=kernel)
    data = {}
    if check["passed"]:
        files = [folder/"pairs"/f"{name}.json" for name, _, _ in pair_schedule(scene, timing["rounds"])]
        if compiled:
            records = list(inductor.restart_records(folder, case, context, kernel=kernel))
            binary = check["execution"].get("binary")
            if inductor.restart_failure(records, binary):
                raise ValueError("persisted semantic or dispatch failure on restart")
            if live and not engine and not all(f.exists() for f in files):
                rebuilt = inductor.record_restart(folder, case, validate(), context, kernel=kernel)
                if not rebuilt[1]["passed"] or inductor.restart_failure([rebuilt], binary):
                    raise ValueError("execution could not be restored; see " + rebuilt[0].name)
        data[scene] = measure_pairs(folder, scene, dict(baseline=live[0], candidate=live[1]) if live else {},
                                    live[2] if live else (), timing, context, lambda *_: None, binding=binding,
                                    compiled=engine, quality=True, replay=not live)
    decision = inductor.evaluate({scene: check}, data, plan, score)
    pairs = data.get(scene, {}).get("pairs", [])
    result = dict(decision, check=check, pairs=len(pairs), gpu_ms=sum(p["gpu_wall_ms"] for p in pairs))
    if pairs:
        result.update(stats={k:v for k,v in data[scene].items() if k not in ("pairs", "reused_pairs")})
    return result, data


def deploy(folder, spec, inputs, timing, identity, runtime):
    """Run the delivered module in a clean Python process, including one independent Final."""
    import torch
    import importlib.util

    if sysinfo() != runtime:
        return dict(failure="environment_mismatch")
    root = Path(folder)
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
            first[name] = []
            for fn in (original, candidate):
                torch.cuda.synchronize()
                start = perf_counter()
                fn(*args)
                torch.cuda.synchronize()
                first[name].append((perf_counter()-start)*1000)
            checks[name] = check_candidate(original, candidate, args, timing)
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


def final(folder, spec, plan, winner, inputs):
    key = fingerprint([plan, winner])
    request = dict(identity=key, spec=spec, timing=plan["timing"], runtime=plan["runtime"])

    path = folder/"deployment.json"
    if inputs:
        result = cached(path, key, lambda: independent_process(folder, request, inputs, folder/winner["id"]))[0]
    else:
        result = read_checkpoint(path, key)
    validate_reply("program", request, result, None)
    if "failure" in result:
        return result, "deployment_failed"
    if not all(c["passed"] for c in result["checks"].values()):
        return result, "validation_failed"
    costs = {}
    for name, row in winner["entry"].items():
        b, c = result["first_ms"][name]
        stats = row["stats"]
        costs[name] = estimate(stats["baseline_ms"], stats["candidate_ms"], plan["expected_calls"],
                               eager_first=b, compiled_first=c, wrapper=result["setup_ms"])
    # Do not credit the patch with CUDA/library initialization paid by the first baseline.
    if any(not v or v["candidate_total_ms"] >= min(v["baseline_total_ms"],
               winner["entry"][k]["stats"]["baseline_ms"] * plan["expected_calls"]) for k, v in costs.items()):
        return dict(result, costs=costs), "not_amortized"
    return dict(result, costs=costs), "passed"
