"""Serial GPU ablation. Only --first and --live authorize requests. Default: offline replay."""
import argparse
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from benchmarks.agent_metrics import best_observed, results
from benchmarks.evaluate_backend import rotate
from benchmarks.evaluate_triton import CONTRACT, ROW_TIMING, TIMING, WARM_TIMING, contrast, triton_trial, verify_direct
from kernelagent.agent.hypotheses import GUIDED, PROMPT
from kernelagent.agent.model_api import model_settings
from kernelagent.benchmarking.costs import CACHES, assessment
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.deployment import launch, verify_rebuild
from kernelagent.runtime.inductor import policy, symbol
from kernelagent.workbench.service import Workbench

GOAL = "Reduce end-to-end entry cost vs Eager at the expected call count. Avoid unjustified experiments."
LIMITS = dict(max_candidates=2, compile_budget=2, pair_budget=36)
MODES = ["planner", "feedback", "local"]


# Transformers v4.57.6 (Apache-2.0), models/llama/modeling_llama.py:53.
# LlamaRMSNorm.forward with self.weight lifted and default variance_epsilon inlined.
LLAMA = """def op(hidden_states, weight):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + 1e-6)
    return weight * hidden_states.to(input_dtype)
"""


def row_inputs(timing, roles, width, dtype, heads=None):
    scenes = []
    for name, seed, rows, n in (("visible", 7, 1024, width), ("selection", 11, 967, width-1), ("final", 131, 513, 1024)):
        if heads is None:
            shapes = dict(e=[rows, n], f=[n], r=[rows, 1], b=[1, n])
            args = [dict(shape=shapes[r], device="cuda", dtype=dtype) for r in roles]
        else:
            args = [dict(shape=[3, width], device="cuda", dtype=dtype, data=heads[len(scenes)])]
        scenes.append(dict(name=name, seed=seed, args=args))
    return dict(timing, scenarios=scenes[:2], final=scenes[2])


def row_study(contract=CONTRACT):
    timing = ROW_TIMING if contract >= 17 else TIMING
    # Inputs in signature order. Only the first scene is exposed to the planner.
    workloads = [
        ("llama", LLAMA, "ef", 2048, "float32", "auto"),
        ("square", "def op(x): return x * (x.square().mean(-1, True) + 1e-5).rsqrt()", "e", 768, "float32", "triton"),
        ("weighted", "def op(x,w): return w * (x.float() * (x.float().square().mean(-1, True)+1e-5).rsqrt()).half()", "ef", 512, "float16", "auto"),
        ("residual", "def op(x,y):\n    z = x+y\n    return z / ((z*z).mean(-1, True)+0.01).sqrt()", "ee", 1024, "float32", "auto"),
        ("scaled", "def op(x): return x + (x+1).sum(-1, True)*0.001", "e", 4096, "float32", "triton"),
        ("center", "def op(x,r): return (x-x.mean(-1, True))*r", "er", 1025, "float32", "auto"),
        ("offset", "def op(x,b): return x * ((x+b).square().mean(-1, True)+1).reciprocal()", "eb", 1537, "float32", "triton"),
        ("axis", "def op(x): return x-x.mean(0, True)", "e", 128, "float32", "triton"),
    ]
    cases = {}
    for label, source, roles, width, dtype, backend in workloads:
        cases[label] = dict(source="import torch\n" + source.rstrip() + "\n",
                            settings=row_inputs(timing, roles, width, dtype),
                            backend=backend, expected_calls=100000)
    order = [[label, 0, mode] for j, label in enumerate(cases) for mode in rotate(MODES, j)]
    return dict(cases=cases, order=order, limits=dict(LIMITS, kernel_search="single"), control="llama-0-local",
                goal=GOAL, contract=contract, prompt=fingerprint(GUIDED), metrics="worst-scene-or-one-v2")


def decode_heads():
    """Reconstruct post-mask, pre-softmax logits of SmolLM2 from the frozen layer call."""
    import torch
    from kernelagent.capture.attention_input import pack_tensor
    from kernelagent.capture.replay import restore_capture

    path = Path(__file__).resolve().parents[1]/"portfolio/source-eager-attention/evidence.zip"
    with open_source_evidence(path) as (folder, _):
        cap = load_object(folder/"input-spec.json")["scenarios"][1]["capture"]
    if fingerprint(cap) != "dbf1a34a7562e883073b43b515bc37dc317d7400a8ac26d0aa3017089a09777f":
        raise ValueError("decode capture changed")
    (q, k, _, mask, scale, _, groups, _), expected = restore_capture(cap)
    logits = (q @ k.repeat_interleave(groups, dim=1).transpose(-2, -1) * scale + mask).reshape(9, 129)
    torch.testing.assert_close(logits.float().softmax(-1).half(), expected[1].reshape_as(logits), rtol=0, atol=0)
    return [pack_tensor(part.contiguous())["data"] for part in logits.chunk(3)]


def real_study(record, contract):
    from kernelagent.capture.attention_capture import MODEL, PINNED_SHA256, REVISION

    if (record["model"] != MODEL or record["revision"] != REVISION or record["assets"] != PINNED_SHA256
            or len(set(record["prompts"])) != 3
            or list(record["tasks"]) != ["prefill32", "decode32", "prefill16", "decode16"]):
        raise ValueError("expected three independent requests and the pinned SmolLM2 workload")
    cases = {}
    for label, task in record["tasks"].items():
        rows = [dict(name=name, seed=seed, args=row["args"]) for name, seed, row in
                zip(("visible", "selection", "final"), (7, 11, 131), task["rows"], strict=True)]
        if len({fingerprint(row["args"][0]) for row in rows}) != 3:
            raise ValueError("repeated hidden state across independent requests")
        cases[label] = dict(source=task["source"], backend="auto", expected_calls=100000,
                            settings=dict(WARM_TIMING, scenarios=rows[:2], final=rows[2]))
        if contract >= 21:
            region = record["profiles"][label]["regions"]
            target = region[record["site"]]
            cases[label].update(expected_calls=100000 if label.startswith("decode") else 1000,
                                region=dict(entry_us=target["per_call_us"], layer_us=region["layer"]["per_call_us"],
                                            share=target["share"], calls=target["calls"]))
    modes = MODES + ["cost-aware"] if contract >= 21 else MODES
    if contract >= 22:
        modes = ["feedback", "local", "cost-aware"]
    order = [[name, 0, mode] for i, name in enumerate(cases) for mode in rotate(modes, i)]
    return dict(cases=cases, order=order, limits=dict(LIMITS, kernel_search="single"), goal=GOAL,
                contract=contract, prompt=fingerprint(GUIDED), capture=fingerprint(record),
                metrics="worst-scene-or-one-v2")


def dual_study(path):
    if path.exists():
        settings = load_object(path)["cases"]["decode"]["settings"]
        heads = [s["args"][0]["data"] for s in (*settings["scenarios"], settings["final"])]
    else:
        heads = decode_heads()
    if fingerprint(heads) != "ca8c6ebc65697803d5a43884657acd2c4c0103686132bf52789524c627f2a8d3":
        raise ValueError("frozen head partition changed")
    base = row_study(load_object(path)["contract"] if path.exists() else CONTRACT)
    timing = WARM_TIMING
    cases = {k: base["cases"][k] for k in ("llama", "weighted", "axis")}
    for task in cases.values():
        task["settings"].update(timing)
    cases["chain"] = study()["cases"]["chain"]
    for label, args, roles, before, after, width, backend in [
        ("softmax", "x", "e", "x", "", 1025, "triton"),
        ("temperature", "x", "e", "x * 0.75", "", 768, "auto"),
        ("bias", "x,b", "ef", "x + b", "", 513, "auto"),
        ("two", "x,y", "ee", "x + y", "", 2048, "auto"),
        ("post", "x,w", "ef", "x", " * w", 127, "auto"),
        ("decode", "x", "e", "x.float()", ".half()", 129, "auto"),
    ]:
        source = (f"import torch\ndef op({args}):\n    z = {before}\n"
                  f"    n = (z - z.amax(-1, True)).exp()\n    return (n / n.sum(-1, True)){after}\n")
        if label == "decode":
            inputs = row_inputs(timing, roles, width, "float16", heads)
        else:
            inputs = row_inputs(timing, roles, width, "float32")
        cases[label] = dict(source=source, settings=inputs, backend=backend, expected_calls=100000)
    order = [[label, 0, mode] for j, label in enumerate(cases) for mode in rotate(MODES, j)]
    return dict(base, cases=cases, order=order, control="softmax-0-local")


def study(contract=CONTRACT):
    cases = {}
    workloads = [
        ("chain", "x,y", "(x.sigmoid()*x+y)*0.5", 4195328, "triton", 100000),
        # Transformers 4.57.6 activations.py:118, QuickGELUActivation.forward, drop self and annotations.
        ("quick", "input", "input * torch.sigmoid(1.702 * input)", 4194307, "triton", 100000),
        ("reuse", "x", "x.sigmoid()*x + x.sigmoid()", 4194309, "auto", 100000),
        ("branches", "x,y", "x.abs()*x.abs() + y.sigmoid()*y.sigmoid()", 3145733, "auto", 100000),
        ("novel", "x,y", "(x-y*0.25).relu() * (y+0.5).sigmoid() - x", 2097169, "triton", 100000),
        ("shared", "x,y", "(x-y).abs() * (x-y).abs() + x", 2097179, "auto", 100000),
        ("tiny", "x", "x.relu()*x + 0.125", 1027, "triton", 2),
        ("view", "x", "x.view(-1)", 32771, "triton", 100000),
    ]
    timing = TIMING
    if contract >= 15:
        timing = WARM_TIMING
        _, params, expr, _, backend, _ = workloads[0]
        workloads.append(("grid", params, expr, 4099, backend, 1000000))
    for label, params, expr, width, backend, calls in workloads:
        scenes = [dict(name=name, seed=seed, args=[dict(shape=[width-offset], dtype="float32", device="cuda")
                                                for _ in params.split(",")])
                  for name, seed, offset in (("visible", 7, 0), ("selection", 11, 127), ("final", 131, 251))]
        cases[label] = dict(source=f"import torch\ndef op({params}):\n    return {expr}\n",
                            settings=dict(timing, scenarios=scenes[:2], final=scenes[-1]),
                            backend=backend, expected_calls=calls)
    order = [[label, i, mode] for j, label in enumerate(cases)
             for i in range(2 if label in ("chain", "reuse", "grid") else 1) for mode in rotate(MODES, i+j)]
    if contract >= 15:
        # Preflight is a real multi-route task, counted in its original arm.
        order.insert(0, order.pop(order.index(["reuse", 0, "planner"])))
        return dict(cases=cases, order=order, limits=dict(LIMITS, pair_budget=45, kernel_search="feedback"),
                    goal=GOAL, contract=contract, prompt=fingerprint(GUIDED), metrics="worst-scene-or-one-v2")
    return dict(cases=cases, order=order, limits=LIMITS, goal=GOAL, contract=14, prompt=fingerprint(PROMPT))


@contextmanager
def cold_cache(root):
    previous = {key: os.environ.get(key) for key in CACHES}
    with TemporaryDirectory(dir=root) as cache:
        try:
            for key in CACHES:
                os.environ[key] = str(Path(cache).resolve()/key[:2])
            yield Path(cache)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key)
                else:
                    os.environ[key] = value


def collect(root, task, mode, uid, target, limits, *, retry_transient):
    work = Workbench(root / "work", wait=True)
    agent = None if mode == "local" else mode
    # A real worker owns each GPU job. Keep its journal until the ZIP is verified.
    with cold_cache(root):
        if not (work.job_dir(uid)/"job.json").exists():
            work.submit_source(uid, "op.py", task["source"], json.dumps(task["settings"]), "op", GOAL,
                               backend=task["backend"], expected_calls=task["expected_calls"], agent=agent,
                               retry_transient=retry_transient, region=task.get("region"), **limits)
        elif work.status(uid)["status"] == "recoverable":
            work.resume(uid)
        if work.status(uid)["status"] != "finished":
            raise RuntimeError(f"inspect worker {uid} under {work.root} before resuming")
        archive = work.run_dir(uid) / "evidence.zip"
        # status() has already verified the completed ZIP. records() checks the frozen assignment.
        archive.rename(target)


def records(root, live=False, first=False, local=False, rows=False, dual=False, real=False):
    path = root / "suite.json"
    if not (live or local) and not path.is_file():
        raise ValueError("missing frozen study for offline replay")
    contract = load_object(path)["contract"] if path.exists() else CONTRACT
    if contract not in range(16 if rows else 14, CONTRACT+1) or contract != CONTRACT and (live or local):
        raise ValueError("use a new directory for live studies")
    if real:
        definition = real_study(load_object(root/"capture.json"), contract)
    else:
        definition = dual_study(path) if dual else row_study(contract) if rows else study(contract)
    limits = definition["limits"]
    if live:
        settings = model_settings("planner")
        model = settings["planner_model"]
        if not model or not settings["base_url"]:
            raise ValueError("missing configured planner or endpoint")
    if not path.exists() and (live or real and local):
        root.mkdir(parents=True, exist_ok=True)
        if any(p.name != "capture.json" or not real for p in root.iterdir()):
            raise ValueError("use an empty study directory")
        save_result(path, dict(definition, model=model if live else None, ids=[uuid4().hex for _ in definition["order"]]))
    frozen = load_object(path)
    ids, expected = frozen.pop("ids"), frozen.pop("model")
    max_calls = sum({"local": 0, "planner": 1, "feedback": 2, "cost-aware": 2}[m] for _, _, m in definition["order"])
    retry = real and contract < 22
    if retry:
        max_calls += sum(m != "local" for _, _, m in definition["order"])
    if (definition != frozen or (live and expected != model) or len(ids) != len(set(ids))
            or len(ids) != len(definition["order"]) or max_calls > (36 if dual or real else 30 if rows else 40)):
        raise ValueError("study definition, identities or planner differ")
    ready = False
    unavailable = 0
    environments = {}
    for uid, (label, repeat, mode) in zip(ids, frozen["order"], strict=True):
        task = frozen["cases"][label]
        target = root / f"{label}-{repeat}-{mode}.zip"
        missing = not target.exists()
        if missing and local and mode != "local":
            continue
        if missing and (root / "metrics.json").exists():
            raise ValueError("missing evidence in completed study")
        if missing and (live or local):
            if real and mode != "local" and unavailable >= 2:
                raise RuntimeError("two consecutive service failures; inspect the endpoint before resuming")
            if mode != "local" and not first and not ready:
                raise RuntimeError("no validated preflight; use --first for one more task or --local")
            if first and mode == "local":
                continue
            print("collecting", label, repeat, mode, file=sys.stderr, flush=True)
            collect(root, task, mode, uid, target, limits, retry_transient=retry)
        with open_source_evidence(target) as (folder, proof):
            s = load_object(folder / "summary.json")
            plan = load_object(folder / "plan.json")["result"]
            config = policy(task["backend"], task["expected_calls"], limits["compile_budget"],
                            version=frozen["contract"]-5, kernel_search=limits.get("kernel_search", "single"))
            agent = None if mode == "local" else dict(strategy=mode, model=expected)
            if agent and "region" in task:
                agent["region"] = task["region"]
            if agent and contract >= 20 and not retry:
                agent["retry_transient"] = False
            decisions = s.get("agent_decisions", [])
            for decision in decisions:
                audit = decision["audit"]
                unavailable = 0 if audit["returned"] else unavailable + 1
            conditions = fingerprint([plan["environment"], plan["input_digests"], plan["runtime"], plan["graph_version"], plan["sm_count"]])
            if (proof["run_id"] != uid or s["contract"] != frozen["contract"] or plan.get("agent") != agent or plan["goal"] != GOAL
                    or plan["compiler"] != config or plan["mode"] != "rules" or plan["search"] != "feedback"
                    or plan["generation"] != "graph-v1" or plan["trace_feedback"]
                    or conditions != environments.setdefault(label, conditions)
                    or s["inputs"] != task["settings"] or (folder/"original.py").read_text("utf8") != task["source"]
                    or any(s["limits"][k] != limits[k] for k in ("pair_budget", "max_candidates"))
                    or any(d["audit"]["source"] != "real_api" for d in decisions)
                    or s["costs"]["models"]["model_calls"] != sum(d["audit"]["attempted"] + ("retry_reason" in d["audit"]) for d in decisions)):
                raise ValueError(f"experiment conditions differ for {target.name}")
            rebuild = root / f"rebuild-{target.stem}.json"
            if rebuild.exists():
                verify_rebuild(load_object(rebuild), s, plan)
            yield label, repeat, mode, s
            ready |= bool(decisions and decisions[0]["audit"]["status"] == "validated")
        if first and missing:
            break


def row_deployment(path, folder, plan, summary, live):
    """Diagnostic only. Rebuild already checked specializations, never authorize Final or publication."""
    trial = triton_trial(summary)
    if not trial:
        return
    binaries = {k: c["execution"]["binary"] for k, c in trial["correctness"].items() if c["passed"]}
    if not binaries:
        return
    kernel = symbol(trial["candidate_id"])
    spec = dict(symbol=kernel, binaries=binaries, scenarios=list(binaries), runtime=plan["runtime"],
                environment=plan["environment"], expected_calls=plan["compiler"]["expected_calls"])
    if live and not path.exists():
        settings = summary["inputs"]
        scenes = [c for c in settings["scenarios"] if c["name"] in binaries]
        with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
            result = launch(folder, plan["entry"], dict(settings, scenarios=scenes), plan=plan, kernel=kernel,
                            candidate=folder/trial["folder"]/"candidate.py", digest=trial["candidate_sha256"],
                            binaries=binaries)
        save_result(path, result)
    return assessment(load_object(path), spec, plan["input_digests"], contract=plan["contract"])


def cache_diagnostics(root, folder, plan, summary, live, prefix=""):
    cold = root / f"{prefix}cold.json"
    reuse = root / f"{prefix}reuse.json"
    with cold_cache(root) if live else nullcontext() as cache:
        resume = live and cold.exists() and not reuse.exists()
        for path, expected in ((cold, "empty"), (reuse, "populated")):
            if resume and path == reuse:
                # The interrupted process's temporary cache is gone. Prime a fresh
                # one without overwriting the committed cold measurement.
                row_deployment(cache/"prime.json", folder, plan, summary, True)
            diagnostic = row_deployment(path, folder, plan, summary, live)
            if not diagnostic or diagnostic["observed"].get("caches", {}).get("TRITON_CACHE_DIR") != expected:
                raise ValueError(f"incorrect cache conditions for {path.name} diagnostic")
            print("diagnostic only", path.name, diagnostic["estimate"], file=sys.stderr)


def fixed_routes(root, live):
    """Counterfactual choices only. Reveal one measured Visible record after each action."""
    from kernelagent.agent import hypotheses
    from kernelagent.agent.decision import CallJournal, call_metrics
    from kernelagent.runtime.trials import cached, read_checkpoint

    def stage(path, identity, produce, *, closed):
        return (read_checkpoint(path, identity), True) if closed else cached(path, identity, produce)

    suite = load_object(root/"suite.json")
    if suite["contract"] != 22 or len(suite["cases"]) != 4:
        raise ValueError("expected the frozen four-workload contract 22 comparison")
    for key, task in suite["cases"].items():
        with open_source_evidence(root/f"{key}-0-local.zip") as (folder, _):
            s = load_object(folder/"summary.json")
            plan = load_object(folder/"plan.json")["result"]
            visible = load_object(folder/"profile.json")["result"][0]
        if visible["name"] != "visible" or s["inputs"] != task["settings"]:
            raise ValueError("invalid common evidence")
        trials = {t["candidate_id"]: t for t in s["attempts"]}
        feedback = {t["candidate_id"]: t for t in s["feedback"]}
        shortlist = s["selection"]["eligible"][:2]
        if len(shortlist) != 2 or {o["id"] for o in shortlist} != trials.keys():
            raise ValueError("both leading public routes need common measurements")
        for mode in ("local", "feedback", "cost-aware"):
            directory = root/"fixed"/key/mode
            if mode != "local":
                plan["agent"] = dict(strategy=mode, model=suite["model"], region=task["region"], retry_transient=False)
                if live:
                    directory.mkdir(parents=True, exist_ok=True)
                    settings = model_settings("planner", timeout=75, planner_calls=2, max_tokens=1024)
                    if settings["planner_model"] != plan["agent"]["model"]:
                        raise ValueError("fixed comparison requires the online model")
            options = shortlist
            steps, seen, history = [], [], []
            budget = plan["limits"]["pair_budget"]
            for turn in (1, 2):
                action = options[0]["id"]
                if mode != "local":
                    forecast = hypotheses.cost_forecast(plan, history, steps, seen, budget)
                    trigger = hypotheses.call_reason(options, history, plan)
                    if trigger and not (mode == "cost-aware" and hypotheses.cost_skip(options, forecast)):
                        payload = hypotheses.request(task["source"], GOAL, visible, options, budget, plan,
                                                     history, steps, forecast=forecast)
                        payload.update(used_pairs=plan["limits"]["pair_budget"]-budget, trigger=trigger)
                        step = hypotheses.decide(directory, stage, not live, plan, settings if live else None,
                            CallJournal(directory/"calls.db", plan["run_id"]), None, payload, turn)
                        steps.append(step)
                        action = step["selected"]
                if action == "stop":
                    break
                history.append(feedback[action])
                seen.append(trials[action])
                budget -= len(trials[action]["measurements"].get("visible", {}).get("pairs", []))
                options = [o for o in options if o["id"] != action]
            costs = call_metrics([d["audit"] for d in steps])
            route = [t["candidate_id"] for t in seen]
            print(key, mode, route, "includes verified winner", s["selected"] in route, costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--real", action="store_true", help="SmolLM2 normalization, three independent requests")
    suite.add_argument("--dual", action="store_true", help="dependent row reductions with captured logits")
    suite.add_argument("--rows", action="store_true", help="last-axis reduction suite and independent control")
    parser.add_argument("--cache-check", action="store_true", help="require cold/reuse row diagnostics, collect with --live")
    parser.add_argument("--fixed", action="store_true", help="compare routes on common local evidence")
    parser.add_argument("--brief", action="store_true", help="show verified operator decisions and costs as a short table")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true", help="one missing live task only")
    group.add_argument("--local", action="store_true", help="complete deterministic controls only")
    group.add_argument("--replay", action="store_true", help="offline verification (default)")
    group.add_argument("--live", action="store_true", help="collect missing tasks with real API")
    args = parser.parse_args()
    if args.fixed and (not args.real or args.first or args.local):
        parser.error("--fixed requires --real with a complete study")
    rows = list(records(args.root, args.first or args.live and not args.fixed, args.first, args.local, args.rows, args.dual, args.real))
    frozen = load_object(args.root/"suite.json")
    report = dict(planned=len(frozen["order"]), verified=len(rows), groups=results(rows))
    complete = len(rows) == report["planned"] and not (args.first or args.local)
    if (args.rows or args.dual) and complete:
        control = args.root / "control.json"
        with open_source_evidence(args.root / (frozen["control"] + ".zip")) as (folder, _):
            summary = load_object(folder / "summary.json")
            if args.live and not control.exists():
                # Windows keeps Triton's extension DLL locked for the importing process's lifetime.
                with cold_cache(args.root), get_context("spawn").Pool(1) as pool:
                    save_result(control, pool.apply(contrast, (folder, summary)))
            plan = load_object(folder / "plan.json")["result"]
            report["control"] = verify_direct(load_object(control), plan, summary)
            report["diagnostic"] = row_deployment(args.root/"deployment.json", folder, plan, summary, args.live)
            if args.cache_check or any(args.root.glob("diagnostic-*.json")):
                cache_diagnostics(args.root, folder, plan, summary, args.live, "diagnostic-")
    path = args.root / "metrics.json"
    if complete and path.exists() and fingerprint(load_object(path)) != fingerprint(report):
        raise ValueError("study metrics differ from verified experiments")
    if args.live and not args.fixed and complete and not path.exists():
        save_result(path, report)
    if args.fixed:
        fixed_routes(args.root, args.live)
        raise SystemExit
    if args.real and complete:
        report["best_observed"] = best_observed(report["groups"])
    if args.brief:
        print("workload mode selected worst_ratio pairs API search_ms worker_ms deployment_calls search_plus_deployment_calls")
        for label, repeat, mode, summary in rows:
            case = report["groups"][mode]["cases"][f"{label}-{repeat}"]
            estimate = case["deployment"] or {}
            print(label, mode, case["selected"] or "keep", round(case["deployed_ratio"], 3), case["pairs"],
                  summary["costs"]["models"]["model_calls"], round(case["search_ms"]),
                  round(summary["elapsed_current_process_ms"]), estimate.get("profitable_calls") or "-",
                  case["research_break_even"] or "-")
    else:
        print(json.dumps(report, indent=2))
