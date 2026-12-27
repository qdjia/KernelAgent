"""Freeze actual layer inputs, one independent greedy request per role."""
import argparse
import hashlib
import inspect
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.evaluate_agent import LLAMA, cache_diagnostics, real_study
from benchmarks.evaluate_triton import contrast, verify_direct
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.studies.model_transfer import ForwardSteps, LAYER, STAGE_SETTINGS
from kernelagent.runtime.inputs import inputs_for, load_entry, measure_entry
from kernelagent.runtime.trials import (check_candidate, measure_pairs, paired_statistics, pair_schedule,
                                        verify_check, verify_pair_record)
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.capture.attention_capture import MODEL, REVISION, load_smol
from kernelagent.capture.attention_input import describe, pack_tensor

PROMPTS = (
    "Explain how bees communicate with one another when they find a new source of nectar.",
    "Write a short Python example that reads a text file one line at a time, counts the words in each line and prints the total without loading the entire file into memory.",
    "A town near a mountain lake is planning a winter festival. Visitors arrive by train, and the last return train leaves shortly after sunset. Suggest a realistic schedule for a family with two small children, including a warm indoor activity, a short nature walk, a lunch stop and enough time to catch the train.",
)


def generate(model, tokenizer, prompt):
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda")
    return model.generate(**tokens, max_new_tokens=3, min_new_tokens=3, do_sample=False,
                          use_cache=True, pad_token_id=tokenizer.eos_token_id)


def capture(assets, path):
    import torch
    from transformers.models.llama import modeling_llama

    meta = dict(model=MODEL, revision=REVISION, layer=LAYER, prompts=list(PROMPTS),
                upstream="transformers/models/llama/modeling_llama.py:LlamaDecoderLayer.input_layernorm",
                upstream_sha256=hashlib.sha256(Path(modeling_llama.__file__).read_bytes()).hexdigest(),
                license="Apache-2.0", tasks={})
    for dtype in ("float32", "float16"):
        model, tokenizer, assets_hash, version = load_smol(assets, REVISION, LAYER, dtype)
        norm = model.model.layers[LAYER].input_layernorm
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


def context_control(assets, folder, summary, spec, capture, scope):
    """Replay a decoder layer or one model step; rebuild decode caches outside each event."""
    import torch
    from kernelagent.benchmarking.timing import measure

    model, tokenizer, hashes, version = load_smol(assets, REVISION, LAYER, "float32")
    if (hashes, version, model.config._attn_implementation) != (
            capture["assets"], capture["transformers"], capture["attention"]):
        raise ValueError("upstream environment changed")
    layer = model.model.layers[LAYER]
    norm = layer.input_layernorm
    trial = summary["attempts"][0]
    path = folder / trial["folder"] / "candidate.py"
    fn = load_entry(path.read_text("utf8"), path, "op", kernel=spec["symbol"])
    original = norm.forward
    prompt = capture["prompts"][0]
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    matrix, weight = inputs_for(spec["scenario"])[0]
    calls = []

    def record(module, args, kwargs):
        calls.append((args[0], kwargs))

    def replace(x):
        if x.shape != hidden.shape or x.stride() != hidden.stride() or x.dtype != hidden.dtype:
            return original(x)
        return fn(x.view_as(matrix), norm.weight).view_as(x)

    def invoke(x):
        return layer(x, **kwargs)

    def wrapped(x):
        with patch.object(norm, "forward", replace):
            return invoke(x)

    def timed(op, args, settings):
        with patch.object(norm, "forward", replace) if op is wrapped else nullcontext():
            if scope == "layer":
                return measure_entry(invoke, args, settings)
            return measure(operation, args, **clocks, prepare=prepare)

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

        with layer.register_forward_pre_hook(record, with_kwargs=True):
            logits = forward()
        hidden, kwargs = calls[-1]
        if not torch.equal(hidden.view_as(matrix), matrix) or not torch.equal(norm.weight, weight):
            raise ValueError("module activation or weight differs from the frozen operator")
        timing = spec["timing"]
        operator = check_candidate(original, replace, (hidden,), timing)
        if not operator["passed"]:
            raise ValueError(operator)
        checks = dict(operator=operator)
        if scope == "layer":
            checks["layer"] = check_candidate(invoke, wrapped, (hidden,), timing)
            if not checks["layer"]["passed"]:
                raise ValueError(checks["layer"])
        with patch.object(norm, "forward", replace):
            actual = forward()
            tokens = generate(model, tokenizer, prompt)
        torch.testing.assert_close(logits, actual, rtol=timing["rtol"], atol=timing["atol"])
        if not torch.equal(tokens, expected) or not torch.equal(logits.argmax(-1), actual.argmax(-1)):
            raise ValueError("layer replacement changed predicted tokens")
        if norm.forward != original or not torch.equal(forward(), logits):
            raise ValueError("original model was not restored")
        binding, protocol = context_spec(spec, scope)
        if scope == "layer":
            args = (hidden,)
        torch.cuda.reset_peak_memory_stats()
        row = measure_pairs(Path(tmp), "visible", dict(baseline=invoke, candidate=wrapped), args, protocol,
                            fingerprint(binding), lambda *_: None, measure=timed, binding=binding, quality=True)
        for pair in row["pairs"]:
            del pair["evidence"]
        return dict(**checks, peak_allocated=torch.cuda.max_memory_allocated(),
                    logits_max_error=(logits-actual).abs().max().item(),
                    tokens=tokens[0, -3:].tolist(), restored=True, pairs=row["pairs"])


def context_spec(spec, scope):
    if scope == "layer":
        return dict(candidate_id="layer-prefill", context=fingerprint(spec)), spec["timing"]
    return dict(candidate_id=scope, context=fingerprint([spec, STAGE_SETTINGS])), STAGE_SETTINGS


def controls(root, assets=None):
    """Post-search diagnostics. Never supply these results to an agent."""
    record = load_object(root/"capture.json")
    suite = load_object(root/"suite.json")
    definition = real_study(record, suite["contract"])
    if definition["capture"] != suite["capture"] or definition["cases"] != suite["cases"]:
        raise ValueError("workload changed")
    for key, task in definition["cases"].items():
        with open_source_evidence(root/f"{key}-0-local.zip") as (folder, _):
            s = load_object(folder/"summary.json")
            plan = load_object(folder/"plan.json")["result"]
            if s["inputs"] != task["settings"] or (folder/"original.py").read_text("utf8") != task["source"]:
                raise ValueError("control does not match the captured workload")
            path = root/f"{key}-controls.json"
            if assets and not path.exists():
                # Isolate Kineto and loaded compiler extensions across configurations.
                with get_context("spawn").Pool(1) as pool:
                    save_result(path, pool.apply(contrast, (folder, s)))
            direct = load_object(path)
            results = verify_direct(direct, plan, s)
            eligible = key.endswith("32") and direct["checks"]["triton"].get("passed")
            if eligible:
                if key == "prefill32":
                    cache_diagnostics(root, folder, plan, s, bool(assets))
                scopes = ("layer", "model-prefill") if key == "prefill32" else ("model-decode",)
                for scope in scopes:
                    site = root/f"{scope}.json"
                    spec = direct["spec"]
                    if assets and not site.exists():
                        save_result(site, context_control(assets, folder, s, spec, record, scope))
                    outcome = load_object(site)
                    if not outcome["restored"] or outcome["tokens"] != record["tasks"][key]["rows"][0]["tokens"]:
                        raise ValueError("restoration or generated tokens differ")
                    for output in (("operator", "layer") if scope == "layer" else ("operator",)):
                        verify_check(spec["scenario"], outcome[output], spec["timing"])
                        if not outcome[output]["passed"]:
                            raise ValueError("failed call-site validation")
                    binding, timing = context_spec(spec, scope)
                    schedule = pair_schedule("visible", timing["rounds"])
                    for pair, (name, phase, order) in zip(outcome["pairs"], schedule, strict=True):
                        verify_pair_record(pair, binding["candidate_id"]+"/"+name, phase, order, binding, timing["samples"])
                    results[scope] = paired_statistics(outcome["pairs"], quality=True)
            for label, row in results.items():
                print(key, label, *(round(row[x]*1000, 3) for x in ("baseline_ms", "candidate_ms", "threshold_ms")),
                      round(row["speedup"], 4), row["quality"]["status"], row["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", type=Path, help="freeze three requests from pinned SmolLM2 assets")
    group.add_argument("--assets", type=Path, help="measure missing controls using pinned model weights")
    args = parser.parse_args()
    if args.capture:
        args.root.mkdir(parents=True, exist_ok=True)
        if any(args.root.iterdir()):
            parser.error("use an empty directory for capture")
        capture(args.capture, args.root/"capture.json")
    else:
        controls(args.root, args.assets)
