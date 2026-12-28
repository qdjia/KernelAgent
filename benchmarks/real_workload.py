"""Freeze actual layer inputs, one independent greedy request per role."""
import argparse
import hashlib
import inspect
from contextlib import ExitStack, contextmanager, nullcontext
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.evaluate_agent import LLAMA, WARM_TIMING, cache_diagnostics, real_study
from benchmarks.evaluate_triton import check_pairs, contrast, verify_direct
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.studies.model_transfer import ForwardSteps, LAYER, STAGE_SETTINGS, logit_check
from kernelagent.studies.callsite import PEAK_SCOPE, context_identity, verify_context, verify_legacy_context
from kernelagent.runtime.inputs import inputs_for, load_entry, measure_entry
from kernelagent.runtime.trials import check_candidate, measure_pairs
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.capture.attention_capture import MODEL, REVISION, load_smol
from kernelagent.capture.attention_input import describe, pack_tensor

PROMPTS = (
    "Explain how bees communicate with one another when they find a new source of nectar.",
    ("A volunteer team is building a small weather station. Every minute it logs a timestamp, temperature, "
     "humidity and wind speed. Some sensors restart during storms. The file has missing timestamps, repeated rows, "
     "and several channels with different units. Explain how you would design a Python program to process a month "
     "of readings on an old laptop without loading the entire file into memory. Include a short example that "
     "validates a single line, keeps a daily minimum and maximum, and counts invalid rows. Describe how a second "
     "volunteer could check that the report is correct using ten hand-written observations. End with a checklist "
     "for the next maintenance visit, including how to detect clock drift and record which sensors were replaced."),
    "A town near a mountain lake is planning a winter festival. Visitors arrive by train, and the last return train leaves shortly after sunset. Suggest a realistic schedule for a family with two small children, including a warm indoor activity, a short nature walk, a lunch stop and enough time to catch the train.",
)


def generate(model, tokenizer, prompt):
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda")
    return model.generate(**tokens, max_new_tokens=3, min_new_tokens=3, do_sample=False,
                          use_cache=True, pad_token_id=tokenizer.eos_token_id)


def survey(model, tokenizer, prompt, names):
    """Only use the public request for attribution and prioritization."""
    from kernelagent.analysis.attribution import profile_regions

    batch = tokenizer(prompt, return_tensors="pt").to("cuda")
    token = int(model(**batch, logits_to_keep=1).logits[0, -1].argmax())
    steps = ForwardSteps(model, batch.input_ids[0].tolist(), batch.attention_mask[0].tolist(), token)
    layer = model.model.layers[LAYER]
    sites = {"layer": layer, **dict(layer.named_children()), "activation": layer.mlp.act_fn}
    reports = {}
    for phase in ("prefill", "decode"):
        if phase == "prefill":
            def op():
                return steps.prefill(steps.ids)
        else:
            # Trace one cached step without including Prefill.
            prepared = steps.prepare_decode()[1]
            length = prepared.get_seq_length()
            def op():
                prepared.crop(length)
                return steps.decode(steps.token, prepared)
        report = profile_regions(op, sites)
        for key, row in report["regions"].items():
            supported = key in names
            row["routes"] = ["native", "triton", "inductor"] if supported else []
            row["reason"] = ("captured normalization with affine weight" if supported else
                             "library attention; no SDPA replacement" if key == "self_attn" else
                             "no isolated supported rewrite at this boundary")
        reports[phase] = report
    return reports


def choose_site(reports):
    from statistics import mean

    sites = {}
    for report in reports.values():
        for name, row in report["regions"].items():
            if row["routes"] and row["share"] is not None:
                sites.setdefault(name, []).append(row["share"])
    if not sites:
        raise ValueError("no supported region with attributable activity")
    return max(sorted(sites), key=lambda name: mean(sites[name]))


def capture(assets, path):
    import torch
    from transformers.models.llama import modeling_llama

    meta = dict(model=MODEL, revision=REVISION, layer=LAYER, prompts=list(PROMPTS),
                upstream="transformers/models/llama/modeling_llama.py:LlamaDecoderLayer.input_layernorm",
                upstream_sha256=hashlib.sha256(Path(modeling_llama.__file__).read_bytes()).hexdigest(),
                license="Apache-2.0", tasks={}, profiles={})
    for dtype in ("float32", "float16"):
        model, tokenizer, assets_hash, version = load_smol(assets, REVISION, LAYER, dtype)
        layer = model.model.layers[LAYER]
        names = [name for name, module in layer.named_children() if
                 getattr(module, "variance_epsilon", 0) > 0 and module.weight.ndim == 1]
        with torch.no_grad():
            reports = survey(model, tokenizer, PROMPTS[0], names)
        meta["profiles"].update({phase + dtype[-2:]: r for phase, r in reports.items()})
        if "site" not in meta:
            meta["site"] = choose_site(meta["profiles"])
            meta["upstream"] = meta["upstream"].rsplit(".", 1)[0] + "." + meta["site"]
        norm = getattr(layer, meta["site"])
        meta.update(assets=assets_hash, transformers=version, tokenizer=type(tokenizer).__name__,
                    attention=model.config._attn_implementation, line=inspect.getsourcelines(norm.forward)[1])
        source = "import torch\n" + LLAMA.replace("1e-6", repr(norm.variance_epsilon))
        scope = {}
        exec(source, scope)
        scenes = {phase: [] for phase in ("prefill", "decode")}

        def observe(module, args, output):
            calls.append((args[0], output))

        with torch.no_grad():
            for prompt in PROMPTS:
                calls = []
                with norm.register_forward_hook(observe):
                    ids = generate(model, tokenizer, prompt)
                for phase, (x, out) in zip(scenes, calls[:2], strict=True):
                    if not x.is_contiguous() or not norm.weight.is_contiguous():
                        raise ValueError("expected contiguous pre-norm activations and weights")
                    matrix = x.view(-1, x.shape[-1])
                    got = scope["op"](matrix, norm.weight).view_as(x)
                    torch.testing.assert_close(got, out, rtol=0, atol=0, check_stride=True)
                    tensors = [pack_tensor(t) for t in (matrix, norm.weight)]
                    scenes[phase].append(dict(input=describe(x), output=describe(out),
                                              output_sha256=fingerprint(pack_tensor(out)),
                                              tokens=ids[0, -3:].tolist(),
                                              args=[dict(shape=t["shape"], dtype=dtype, device="cuda", data=t["data"])
                                                    for t in tensors]))
        for phase, rows in scenes.items():
            meta["tasks"][phase + dtype[-2:]] = dict(source=source, rows=rows)
    save_result(path, meta)


def process_mask():
    import ctypes

    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not ctypes.windll.kernel32.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)):
        raise ctypes.WinError()
    return mask.value


def context_control(assets, folder, summary, spec, capture, identity, trial):
    """Rebuild the verified implementation and patch only matching calls, outside the timing loop."""
    import torch
    from transformers.models.llama import modeling_llama
    from kernelagent.benchmarking.timing import measure
    from kernelagent.runtime.triton import Direct, symbol
    from kernelagent.capture.attention_input import tensor_bytes

    scope = identity["scope"]
    case = summary["inputs"]["scenarios"][identity["request"]]
    dtype = case["args"][0]["dtype"]
    model, tokenizer, hashes, version = load_smol(assets, REVISION, LAYER, dtype)
    if (hashes, version, model.config._attn_implementation, hashlib.sha256(Path(modeling_llama.__file__).read_bytes()).hexdigest()) != (
            capture["assets"], capture["transformers"], capture["attention"], capture["upstream_sha256"]):
        raise ValueError("upstream environment changed")
    layer = model.model.layers[LAYER]
    path = folder / trial["folder"] / "candidate.py"
    fn = load_entry(path.read_text("utf8"), path, "op", kernel=symbol(identity["candidate"]))
    engine = None
    if identity["binary"]:
        engine = Direct(fn, symbol(identity["candidate"]))
        engine.expected = identity["binary"]
    elif identity["candidate"].startswith("inductor-"):
        from kernelagent.runtime.inductor import Compiled
        engine = Compiled(fn)
        fn = engine.fn
    prompt = capture["prompts"][identity["request"]]
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    matrix, weight = inputs_for(case)[0]
    norms = {name: getattr(layer, name) for name in identity["sites"]}
    originals = {name: module.forward for name, module in norms.items()}
    observed = {}
    checks = {}

    def guard(name, counting):
        def replace(x):
            if x.shape != hidden.shape or x.stride() != hidden.stride() or x.dtype != hidden.dtype:
                if counting:
                    checks[name]["fallback"] += 1
                return originals[name](x)
            y = fn(x.view_as(matrix), norms[name].weight).view_as(x)
            if counting:
                checks[name]["hits"] += 1
            return y
        return replace

    @contextmanager
    def installed(counting=False):
        with ExitStack() as stack:
            for name, module in norms.items():
                stack.enter_context(patch.object(module, "forward", guard(name, counting)))
            yield

    def invoke(x):
        return layer(x, **kwargs)

    def wrapped(x):
        with installed():
            return invoke(x)

    def timed(op, args, settings):
        with installed() if op is wrapped else nullcontext():
            if scope == "layer":
                return measure_entry(invoke, args, settings)
            return measure(operation, args, **clocks, prepare=prepare)

    def digest(x):
        return hashlib.sha256(tensor_bytes(x)).hexdigest()

    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), TemporaryDirectory() as tmp:
        expected = generate(model, tokenizer, prompt)
        steps = ForwardSteps(model, inputs.input_ids[0].tolist(), inputs.attention_mask[0].tolist(),
                             int(expected[0, -3]))
        decode = scope == "model-decode"
        operation = steps.decode if decode else steps.prefill
        args = (steps.token if decode else steps.ids,)
        prepare = steps.prepare_decode if decode else None
        clocks = {k: STAGE_SETTINGS[k] for k in ("warmup", "samples", "block_size")}

        def forward():
            if scope == "layer":
                return model(**inputs, use_cache=False).logits
            return operation(*(prepare() if prepare else args)).logits

        def record(module, args, kwargs):
            observed[module] = (args[0], kwargs)

        with ExitStack() as hooks:
            for module in (layer, *norms.values()):
                hooks.enter_context(module.register_forward_pre_hook(record, with_kwargs=True))
            logits = forward()
        hidden, kwargs = observed[layer]
        target = norms[capture["site"]]
        if not torch.equal(observed[target][0].view_as(matrix), matrix) or not torch.equal(target.weight, weight):
            raise ValueError("model activation or weight differs from the frozen operator")
        timing = spec["timing"]
        for name, module in norms.items():
            if (type(module) is not type(target) or module.variance_epsilon != target.variance_epsilon
                    or describe(module.weight) != describe(weight) or describe(observed[module][0]) != describe(hidden)):
                raise ValueError("incompatible replacement site")
            check = check_candidate(originals[name], guard(name, False), (observed[module][0],), timing)
            if not check["passed"]:
                raise ValueError(check)
            checks[name] = dict(operator=check, hits=0, fallback=0, weight=digest(module.weight))
        evidence = dict(identity=identity, sites=checks)
        if scope == "layer":
            evidence["layer"] = check_candidate(invoke, wrapped, (hidden,), timing)
            if not evidence["layer"]["passed"]:
                raise ValueError(evidence["layer"])
        before = engine.calls if engine else 0
        with installed(True):
            actual = forward()
        if engine and (engine.calls-before != len(norms) or engine.graphs != 1):
            raise ValueError("unconfirmed compiled dispatch")
        evidence["binary"] = engine.last_binary if identity["binary"] else None
        with installed():
            repeat = forward()
            tokens = generate(model, tokenizer, prompt)
        if not torch.equal(tokens, expected) or not torch.equal(logits.argmax(-1), actual.argmax(-1)):
            raise ValueError("model predictions changed")
        errors = logit_check(logits, actual, {k: timing[k] for k in ("rtol", "atol")})
        if errors["baseline_token"] == model.generation_config.eos_token_id:
            # min_new_tokens masks EOS on both of the first two generation steps.
            evidence["suppression"] = dict(eos=model.generation_config.eos_token_id,
                next_tokens=[int(y[0,-1].topk(2).indices[1]) for y in (logits, actual)])
        restored = all(module.forward == originals[name] for name,module in norms.items())
        evidence.update(logits=errors, logits_max_error=errors["max_abs_error"], tokens=tokens[0,-3:].tolist(),
                        restored=restored, restored_hash=digest(forward()), baseline_hash=digest(logits),
                        candidate_hash=digest(actual), repeat_hash=digest(repeat),
                        peak_allocated=torch.cuda.memory_allocated())
        if "schedule" in identity:
            evidence.update(threads=torch.get_num_threads(), affinity=process_mask(),
                            peak_scope=PEAK_SCOPE)
        verify_context(evidence, identity, capture, timing)
        binding, protocol = context_spec(spec, scope, evidence)
        if scope == "layer":
            args = (hidden,)
        torch.cuda.reset_peak_memory_stats()
        row = measure_pairs(Path(tmp), "visible", dict(baseline=invoke, candidate=wrapped), args, protocol,
                            fingerprint(binding), lambda *_: None, measure=timed, binding=binding, quality=True)
        for pair in row["pairs"]:
            del pair["evidence"]
        if any(module.forward != originals[name] for name, module in norms.items()):
            raise ValueError("replacement still installed after measurement")
        evidence.update(peak_allocated=torch.cuda.max_memory_allocated(), pairs=row["pairs"])
        return evidence


def context_spec(spec, scope, evidence=None):
    protocol = spec["timing"] if scope == "layer" else STAGE_SETTINGS
    context = spec if scope == "layer" else [spec, protocol]
    if evidence:
        context = [context, {k:v for k,v in evidence.items() if k not in ("pairs","peak_allocated")}]
    return dict(candidate_id="layer-prefill" if scope=="layer" else scope, context=fingerprint(context)), protocol


def pilot(root, reference, collect=False, *, affinity=False):
    """Paired Visible calibration. Rotate protocols; never select the fastest repeat."""
    from kernelagent.benchmarking.quality import intervals
    from kernelagent.studies.calibration import gpu_snapshot

    if collect and affinity and process_mask().bit_count() != 1:
        raise ValueError("--pinned requires a single logical CPU in the process affinity mask")
    path = root/("pinned.json" if affinity else "pilot.json")
    data = load_object(path) if path.exists() else {}
    negative = root/("negative-pinned.json" if affinity else "negative-default.json")
    controls = load_object(negative) if negative.exists() else {}
    for name in ("prefill32", "decode32", "decode16"):
        with open_source_evidence(reference/f"{name}-0-local.zip") as (folder, _):
            summary = load_object(folder/"summary.json")
            trial = next(t for t in summary["attempts"] if t["candidate_id"].startswith("native-"))
            settings = summary["inputs"]
            case = settings["scenarios"][0]
            if collect:
                import torch
                args = inputs_for(case)[0]
                paths = (folder/"original.py", folder/trial["folder"]/"candidate.py")
                base, native = (load_entry(path.read_text("utf8"), path, "op") for path in paths)
                with torch.no_grad():
                    check = check_candidate(base, native, args, settings)
                if not check["passed"]:
                    raise ValueError(check)

                def run_pair_set(candidate, timing, binding):
                    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), TemporaryDirectory() as tmp:
                        row = measure_pairs(Path(tmp), "visible", dict(baseline=base, candidate=candidate), args,
                                            timing, fingerprint(binding), lambda *_: None, binding=binding)
                        for pair in row["pairs"]:
                            del pair["evidence"]
                        return row["pairs"]

            order = [16] if affinity else [16, 1, 64]
            for repeat in range(3):
                for block in order[repeat:] + order[:repeat]:
                    tag = f"{name}-{repeat}-{block}"
                    if affinity:
                        tag += "-pinned"
                    timing = dict(WARM_TIMING, block_size=block)
                    binding = dict(candidate_id=trial["candidate_id"], sha=trial["candidate_sha256"],
                                   case=fingerprint(case), protocol=tag, interval=dict(calls_per_sample=block))
                    if collect and tag not in data:
                        data[tag] = dict(snapshot=gpu_snapshot(), pairs=run_pair_set(native, timing, binding))
                        save_result(path, data)
                    pair_data = data[tag]["pairs"]
                    stats = check_pairs(pair_data, binding, timing)
                    host = intervals(pair_data, "baseline")
                    print(tag, stats["quality"]["status"], stats["verdict"], round(stats["threshold_ms"]*500, 3),
                          round(sum(p["gpu_wall_ms"] for p in pair_data), 2), round(host["correlation"], 3),
                          *(round(host[k]["median"]*1000, 2) for k in ("cuda_ms", "submission_ms", "synchronized_ms")))
            binding = dict(candidate_id="original", sha=summary["source_sha256"], case=fingerprint(case),
                           protocol=negative.stem, interval=dict(calls_per_sample=16))
            timing = dict(WARM_TIMING, block_size=16)
            if collect and name not in controls:
                controls[name] = run_pair_set(base, timing, binding)
                save_result(negative, controls)
            result = check_pairs(controls[name], binding, timing)
            print(name, negative.stem, result["quality"]["status"], result["verdict"])


@contextmanager
def chosen_archive(root, key, suite, folder, summary):
    """Fixed arm order, independent of speed. A diagnostic may never impersonate a winner."""
    if summary["recommended"]:
        yield folder, summary, None
        return
    for i, (name, _, mode) in enumerate(suite["order"]):
        archive = root/f"{key}-0-{mode}.zip"
        if name != key or mode == "local" or not archive.exists():
            continue
        with open_source_evidence(archive) as (bundle, _):
            other = load_object(bundle/"summary.json")
            if (suite["ids"][i] != other["run_id"] or other["inputs"] != summary["inputs"]
                    or other["source_sha256"] != summary["source_sha256"] or other["runtime"] != summary["runtime"]):
                raise ValueError("wrong call-site run")
            if other["recommended"]:
                yield bundle, other, None
                return
    trial = next((t for t in summary["attempts"] if t["correctness"]["visible"]["passed"]), None)
    if not trial:
        raise ValueError("no checked candidate for a model comparison")
    yield folder, summary, trial["candidate_id"]


def controls(root, assets=None, pinned=False):
    """Post-search diagnostics. Never supply these results to an agent."""
    record = load_object(root/"capture.json")
    suite = load_object(root/"suite.json")
    definition = real_study(record, suite["contract"])
    if definition["capture"] != suite["capture"] or definition["cases"] != suite["cases"]:
        raise ValueError("workload changed")
    if suite["contract"] >= 21:
        profiles = record["profiles"]
        if record["site"] != choose_site({k: p for k,p in profiles.items() if k.endswith("32")}):
            raise ValueError("selected region differs from the public FP32 survey")
        print(record["model"], record["upstream"], "layer", record["layer"])
        for label, profile in profiles.items():
            print(label, "instrumented layer shares (nested, not additive):",
                  {n: f'{r["share"]:.1%}' if r["share"] is not None else "unknown"
                   for n,r in profile["regions"].items()})
    for key, task in definition["cases"].items():
        with open_source_evidence(root/f"{key}-0-local.zip") as (folder, _):
            s = load_object(folder/"summary.json")
            plan = load_object(folder/"plan.json")["result"]
            if suite["ids"][suite["order"].index([key, 0, "local"])] != s["run_id"]:
                raise ValueError("wrong control run")
            if s["inputs"] != task["settings"] or (folder/"original.py").read_text("utf8") != task["source"]:
                raise ValueError("control does not match the captured workload")
            path = root/f"{key}-controls.json"
            if assets and not path.exists():
                # Isolate Kineto and loaded compiler extensions across configurations.
                with get_context("spawn").Pool(1) as pool:
                    save_result(path, pool.apply(contrast, (folder, s)))
            direct = load_object(path)
            results = verify_direct(direct, plan, s)
            if key.endswith("32"):
                if key == "prefill32":
                    cache_diagnostics(root, folder, plan, s, bool(assets))
                scopes = ["layer", "model-prefill"] if key == "prefill32" else ["model-decode"]
                if suite["contract"] >= 21 and key == "prefill32":
                    scopes.extend(("expanded-prefill", "long-prefill"))
                chosen = chosen_archive(root, key, suite, folder, s) if suite["contract"] >= 21 else nullcontext()
                with chosen as selected:
                    for scope in scopes:
                        site = root/("pinned" if pinned else ".")/f"{scope}.json"
                        spec = direct["spec"]
                        if suite["contract"] < 21:
                            outcome = load_object(site)
                            verify_legacy_context(record["tasks"][key]["rows"][0], outcome, spec["timing"], scope)
                            print(scope, "legacy diagnostic only; no hit counts, logit witnesses or restoration hashes")
                            binding, timing = context_spec(spec, scope)
                        else:
                            bundle, summary, diagnostic = selected
                            identity, trial = context_identity(summary, record, key, scope, diagnostic)
                            if suite["contract"] >= 22:
                                identity["schedule"] = "single" if pinned else "default"
                            if scope == "layer" and task["region"]["share"] and "visible" in trial["measurements"]:
                                speedup = trial["measurements"]["visible"]["speedup"]
                                gain = task["region"]["share"] * (1 - 1/speedup)
                                print(f"Projected layer latency reduction at fixed other costs: {gain:.2%}")
                            if assets and not site.exists():
                                save_result(site, context_control(assets, bundle, summary, spec, record, identity, trial))
                            outcome = load_object(site)
                            verify_context(outcome, identity, record, spec["timing"])
                            binding, timing = context_spec(spec, scope, outcome)
                            print(scope, identity["purpose"], identity["candidate"], "hits/fallback",
                                  {k: (v["hits"], v["fallback"]) for k,v in outcome["sites"].items()},
                                  "max logit error", outcome["logits_max_error"], "restored")
                        results[scope] = check_pairs(outcome["pairs"], binding, timing)
            for label, row in results.items():
                print(key, label, *(round(row[x]*1000, 3) for x in ("baseline_ms", "candidate_ms", "threshold_ms")),
                      round(row["speedup"], 4), row["quality"]["status"], row["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", type=Path, help="freeze three requests from pinned SmolLM2 assets")
    group.add_argument("--assets", type=Path, help="measure missing controls using pinned model weights")
    group.add_argument("--pilot", choices=["measure", "replay"], help="compare frozen Visible timing protocols")
    parser.add_argument("--reference", type=Path, help="verified Native control archives for the pilot")
    parser.add_argument("--pinned", action="store_true", help="record the separate block-16 process-affinity control")
    args = parser.parse_args()
    if args.pilot:
        if not args.reference:
            parser.error("--pilot needs --reference")
        pilot(args.root, args.reference, args.pilot == "measure", affinity=args.pinned)
    elif args.capture:
        args.root.mkdir(parents=True, exist_ok=True)
        if (args.root/"capture.json").exists() or (args.root/"suite.json").exists():
            parser.error("use an empty directory for capture")
        with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
            capture(args.capture, args.root/"capture.json")
    else:
        controls(args.root, args.assets, args.pinned)
