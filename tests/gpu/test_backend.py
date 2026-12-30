import json
import subprocess
import tempfile
import torch
import unittest
from importlib.util import find_spec
from pathlib import Path
from tests.gpu import isolated_profile
from tests.support.compiler import Simulated, cli_reply, simulated
from unittest.mock import patch
from uuid import uuid4
from kernelagent.agent.search import next_turn, score
from kernelagent.benchmarking.costs import estimate
from kernelagent.benchmarking.experiment import save_result
from kernelagent.runtime import deployment, inductor as engine, trials as source_task


class BackendTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @isolated_profile
    def test_real_dispatch_trace_when_cuda_is_installed(self):
        from kernelagent.runtime.inputs import profile_entry

        def operation(x):
            return (x * x + x).clone()

        x = torch.ones(1024, device="cuda")
        operation(x)
        with tempfile.TemporaryDirectory() as parent:
            counts = []
            for name in ("ascii", "中文", "with spaces", "中文 mixed"):
                directory = Path(parent) / name
                directory.mkdir()
                with self.subTest(name=name), patch.object(tempfile, "tempdir", str(directory)):
                    self.assertEqual(Path(tempfile.gettempdir()), directory)
                    result = profile_entry(operation, Path(__file__), (x,), execution=True)
                    self.assertTrue(result["rows"])
                    self.assertTrue(all(row["cpu_us"] > 0 and row["calls"] == 3 for row in result["rows"]))
                    counts.append(result["execution"]["kernel_count"])
                    if result["limitation"]:
                        self.assertTrue(all(row["cuda_us"] is None for row in result["rows"]))
                    else:
                        self.assertEqual(sum(row["kernel_count"] for row in result["rows"]), counts[-1])
                        self.assertGreaterEqual(counts[-1], 6)
                        self.assertEqual(sorted(i for row in result["rows"] for i in row["activity_ids"]),
                                         list(range(len(result["activities"]))))
            self.assertEqual(len(set(counts)), 1)
        from kernelagent.analysis.attribution import profile_regions
        region = profile_regions(operation, {}, inputs=(x,))["regions"]["entry"]
        self.assertEqual(region["inputs"], [{"shape": [1024], "dtype": "torch.float32"}])
        self.assertEqual(len(region["event_us"]), 5)

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA compiler required")
    def test_handwritten_reference_tail(self):
        import triton
        from benchmarks.triton_kernel import fused
        from benchmarks.triton_reference import BLOCK, eager

        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                for size in (17, 1009):
                    x, residual = torch.randn((2, size), device="cuda", dtype=dtype)
                    storage = torch.full((size + BLOCK,), float("nan"), device="cuda", dtype=dtype)
                    fused[(triton.cdiv(size, BLOCK),)](x, residual, storage, size, BLOCK)
                    torch.testing.assert_close(storage[:size], eager(x, residual), rtol=.001, atol=.0001)
                    self.assertTrue(storage[size:].isnan().all())

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA compiler required")
    def test_generated_rounding_tail_and_aliases(self):
        from kernelagent.analysis.graph import Invocation
        from kernelagent.optimization.fusion import emit, lower
        from kernelagent.runtime.inputs import load_entry

        source = "def rounded(x): return (x.half().float() - x).abs()"
        x = torch.ones(5, device="cuda")
        graph = Invocation([x])
        value = x
        for op, args, kwargs in (
            (torch.ops.aten._to_copy.default, (), dict(dtype=torch.float16)),
            (torch.ops.aten._to_copy.default, (), dict(dtype=torch.float32)),
            (torch.ops.aten.sub.Tensor, (x,), {}),
            (torch.ops.aten.abs.default, (), {}),
        ):
            operands = (value, *args)
            value = op(*operands, **kwargs)
            graph.operation(op, 1, operands, kwargs, value)
        plan = lower(source, "rounded", graph.finish(value))
        code = emit(plan)
        self.assertEqual(emit(json.loads(json.dumps(plan))), code)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            path.write_text(code)
            fn = load_entry(code, path, "rounded")
            for shape in [(1,), (3, 337), (2, 4, 128)]:
                x = torch.linspace(.00017, 2.0001, torch.Size(shape).numel(), device="cuda").view(shape)
                original = x.clone()
                first = fn(x)
                second = fn(x)
                self.assertTrue(torch.equal(first, (x.half().float() - x).abs()))
                self.assertTrue(torch.equal(x, original))
                self.assertNotEqual(first.data_ptr(), second.data_ptr())
            with self.assertRaises(ValueError):
                fn(x.transpose(1, 2))
            dll = OSError("relocation")
            dll.winerror = 623
            for error, kind in ((dll, "dll_load"), (subprocess.CalledProcessError(1, "cc"), "toolchain")):
                with self.subTest(kind=kind), patch.object(engine.Direct, "warmup", side_effect=error):
                    kernel = next(k for k in fn.__globals__ if k.startswith("_ka_"))
                    check, _ = engine.prepare(fn, fn, (x,), dict(kernel=kernel), "probe")
                    self.assertFalse(check["passed"])
                    self.assertEqual((check["stage"], check["kind"]), ("compile", kind))
                    self.assertEqual(engine.failure_outcome(kind), "environment_unavailable")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @isolated_profile
    def test_visible_regions_and_repeated_calls(self):
        from kernelagent.analysis import regions
        from kernelagent.analysis.attribution import profile_regions
        from kernelagent.runtime.inputs import profile_entry, load_entry

        x = torch.randn(64, 64, device="cuda")
        activation = torch.nn.Sigmoid()
        report = profile_regions(lambda: (activation(x), activation(x[:7])), {"act": activation})
        self.assertEqual(len(report["regions"]["act"]["variants"]), 2)
        self.assertIsNone(report["regions"]["act"]["share"])
        source = Path("examples/source/gated_projection.py").read_text()
        for code in (source, source.replace("mixed", "z")):
            spec, body = regions.parse(code)
            fn = load_entry(code, "example.py", spec["entry"])()
            args = (x, x.clone(), x.clone(), x.clone())
            profile = profile_entry(fn, "example.py", args, graph=True)
            rows = regions.analyze(spec, body, profile)
            self.assertEqual(sum("strategy" in r for r in rows), 2)
            for row in rows:
                if "strategy" not in row:
                    continue
                _, fragment = regions.extract(body, row)
                patched = regions.splice(code, row, fragment)
                other = load_entry(patched, "changed.py", spec["entry"])()
                for values in (args, tuple(torch.randn_like(x) for _ in args)):
                    torch.testing.assert_close(fn(*values), other(*values))
        for expr in ("if x.any(): return x", "x.add_(1)", "y = F.relu(x, True)", "return x, x"):
            with self.assertRaises(ValueError):
                regions.parse(f"def f(x):\n    {expr}\n    return x")
        code = "def f(x,w):\n    a=x.sigmoid()\n    b=a*x\n    y=b@w\n    return y+a"
        spec, body = regions.parse(code)
        profile = profile_entry(load_entry(code, "f", "f"), "f", (x,x.clone()), graph=True)
        rows = regions.analyze(spec, body, profile)
        self.assertTrue(any("escaping" in r.get("skip","") for r in rows))
        self.assertFalse(any("strategy" in r for r in rows))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @isolated_profile
    def test_region_wait_releases_only_gpu_lock(self):
        from kernelagent.agent.discovery import GPU, run, verify
        from kernelagent.agent.model_api import ModelReply
        from kernelagent.benchmarking.pair import execution_lock

        source = "import torch\ndef area(z): return torch.exp(z) * z\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def stop(role, config, prompt, payload):
                with execution_lock(GPU), self.assertRaises(RuntimeError):
                    with execution_lock(root/".run.lock"):
                        self.fail("same task can be submitted during API wait")
                self.assertEqual(payload["visible"], [])
                self.assertNotIn("final", payload)
                return ModelReply(json.dumps(dict(option=0, hypothesis="short horizon", risk="noise")), {})

            with patch.dict("os.environ", KERNELAGENT_PLANNER_MODEL="scripted"), patch(
                    "kernelagent.agent.decision.ChatBackend.complete", side_effect=stop) as api:
                from kernelagent.agent.experience import store
                db = root/"experience.db"
                store(db)
                run(root, source, agent="feedback", memory=db)
                (root/"region.json").unlink()
                db.unlink()
                result = run(root, source, agent="feedback", memory=db)
                self.assertEqual(result["experience"]["status"], "ok")
                self.assertIsNone(result["total_ms"])
                self.assertEqual(run(root, source, agent="feedback", memory=db), result)
                api.assert_called_once()
            self.assertEqual(result["decisions"][0]["source"], "stop")
            replay = verify(root)
            self.assertEqual(replay["trials"], [])
            self.assertEqual(replay["pilot"]["pairs"], 2)
            self.assertEqual(replay["used_pairs"], replay["pilot"]["pairs"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @isolated_profile
    def test_inline_regions_and_independent_edits(self):
        from kernelagent.analysis import regions
        from kernelagent.agent.discovery import independent
        from kernelagent.optimization.regions import splice
        from kernelagent.runtime.inputs import profile_entry, load_entry

        x = torch.randn(64, 64, device="cuda")
        prefix = "import torch\nimport torch.nn.functional as F\ndef f(x):\n    a=x @ x.transpose(0, 1)\n    "
        for expr in ("b=F.silu(a)*a\n    return b@x", "return (F.silu(a) * a) @ x",
                     "a=F.silu(a)*a\n    return a@x", "return F.linear(\n        F.silu(a)*a, x)"):
            code = prefix + expr
            spec, body, text, locations = regions.parse(code, normalize=True)
            fn = load_entry(text, "f.py", "f")
            torch.testing.assert_close(load_entry(code, "old.py", "f")(x), fn(x), rtol=0, atol=0)
            profile = profile_entry(fn, "f.py", (x,), graph=True)
            rows = regions.analyze(spec, body, profile)
            cut, = [r for r in rows if "strategy" in r]
            self.assertEqual(cut["strategy"], "pointwise")
            self.assertEqual(len(cut["nodes"]), 2)
            self.assertEqual(locations[cut["span"][0]][0], 6 if expr.startswith("return F") else 5)

        code = "import torch\ndef f(x):\n    a=x.sigmoid()*x\n    b=x.relu()+x\n    return a@b"
        spec, body, text, _ = regions.parse(code, normalize=True)
        fn = load_entry(text, "f.py", "f")
        profile = profile_entry(fn, "f.py", (x,), graph=True)
        rows = [r for r in regions.analyze(spec, body, profile) if "strategy" in r]
        self.assertTrue(independent(*rows, profile["graph"]))
        self.assertFalse(independent(rows[0], rows[0], profile["graph"]))
        edits = []
        for i, row in enumerate(rows):
            row["id"] = str(i)
            _, fragment = regions.extract(body, row)
            edits.append((dict(row=row, routes={"native":fragment}), dict(route="native")))
        with self.assertRaises(ValueError):
            splice(text, [edits[0], edits[0]])
        joined = load_entry(splice(text, edits), "joined.py", "f")
        for arg in (x, x[:17,:17].contiguous()):
            torch.testing.assert_close(joined(arg), fn(arg), rtol=0, atol=0)

    def test_probe_protocol(self):
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"triton": "test"})
        x = torch.randn(8)
        op = lambda a, b: a+b
        check, _ = simulated(op, op, (x, x), dict(rtol=1e-5, atol=1e-6), "probe")
        good = dict(check=check, device="simulated", environment=env)
        self.assertEqual(cli_reply("probe", good), (0, good, ""))
        for reply in (subprocess.TimeoutExpired("child", 180), 7, b"broken", {}, {"check":{"passed":True}},
                      dict(failure="timeout", passed=True), dict(failure="unknown"), dict(good, passed=False),
                      dict(good, check=dict(check, passed=1)), dict(good, check=dict(check, execution=[])),
                      dict(check=dict(passed=False, kind="no_cuda", reason="no_cuda")),
                      *(json.dumps(good).replace('"simulated"', token).encode()
                        for token in ('NaN','Infinity','-Infinity','1e500'))):
            with self.subTest(reply=reply):
                status, payload, stderr = cli_reply("probe", reply)
                self.assertEqual((status, stderr), (1, ""))
                self.assertIs(payload["check"]["passed"], False)
                self.assertTrue(payload["check"]["kind"])

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA compiler required")
    def test_deployment_child_mismatch(self):
        settings = dict(rtol=.001, atol=.0001, scenarios=[
            dict(name="visible", seed=7, args=[dict(dtype="float32", shape=[256])])])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "original.py").write_text("def op(x): return x + 1")
            (path / "candidate.py").write_text("def op(x): return x + 2")
            record = deployment.launch(path, "op", settings)
            self.assertEqual(record.get("failure"), "semantic", record)
            self.assertEqual((record["kind"], record["scenario"]), ("numeric", "visible"))

    def test_alternate_holdout_collision(self):
        from kernelagent.runtime.intake import commitments
        from kernelagent.runtime.inputs import alternatives, inputs_for, validation_case, witness_plan

        for seeds, dtype, size in [((7, 11, 334457), "float32", 128), ((2, 3, 4), "bool", 3), ((8, 15, 42), "float32", 256)]:
            with self.subTest(dtype=dtype):
                cases = [dict(name=name, seed=seed, args=[dict(dtype=dtype, shape=[size])])
                         for name, seed in zip(("visible", "selection", "final"), seeds)]
                settings = dict(scenarios=cases[:2], final=cases[-1])
                digests = commitments(settings)
                plan = witness_plan(settings, digests)
                self.assertEqual(plan, witness_plan(settings, digests))
                self.assertEqual(plan, witness_plan(settings, digests, sealed=plan))
                samples = [inputs_for(case, "cpu")[0] for case in cases]
                reserved = [sample[0] for sample in samples]
                for case, sample in zip(cases, samples):
                    planned = validation_case(dict(alternates=plan), case)
                    _, changed = next(alternatives(sample, planned))
                    self.assertFalse(any(torch.equal(changed[0], x) for x in reserved))
                    reserved.append(changed[0])
                plan["visible"][0]["digest"] = digests["final"][0]
                with self.assertRaises(ValueError):
                    witness_plan(settings, digests, sealed=plan)

    def test_small_domain_and_wide_signature(self):
        from kernelagent.runtime.inputs import alternatives, inputs_for, validation_case, witness_plan
        from kernelagent.runtime.intake import commitments

        cases = [dict(name=name, seed=seed, args=[dict(scalar=2), dict(dtype="int64", high=1, shape=[2]),
                 dict(dtype="bool", shape=[2], layout="strided")])
                 for name, seed in zip(("visible", "selection", "final"), (2, 3, 4))]
        settings = dict(scenarios=cases[:2], final=cases[-1])
        plan = dict(alternates=witness_plan(settings, commitments(settings)))
        for case in cases:
            inputs = inputs_for(case, "cpu")[0]
            planned = validation_case(plan, case)
            op = lambda s, i, m: m.clone()
            check = source_task.check_candidate(op, op, inputs, dict(case=planned, rtol=0, atol=0), first=op)
            if check["passed"]:
                index, changed = next(alternatives(inputs, planned))
                self.assertEqual((index, changed[index].stride()), (2, (2,)))
                self.assertIs(changed[1], inputs[1])
            else:
                self.assertEqual(check["kind"], "insufficient")
        self.assertEqual(sum(map(len, plan["alternates"].values())), 1)
        args = tuple(torch.randn(3) for _ in range(9))
        wrong = lambda *xs: sum(xs[:8]) + args[8]
        check = source_task.check_candidate(lambda *xs: sum(xs), wrong, args,
                                            dict(case=dict(args=[{}]*9), atol=0, rtol=0), first=wrong)
        self.assertEqual(check["kind"], "insufficient")
        self.assertIn("8/9", check["reason"])

    def test_child_transport(self):
        from kernelagent.runtime.deployment import isolated

        for output in (None, b"invalid", b"{}", b"[]"):
            def run(cmd, **kwargs):
                if output is not None:
                    Path(cmd[-1]).write_bytes(output)
                return subprocess.CompletedProcess(cmd, 0)
            with patch.object(subprocess, "run", run):
                self.assertEqual(isolated("measure", {}), dict(failure="invalid_response"))
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("worker", 180)):
            self.assertEqual(isolated("measure", {}), dict(failure="timeout"))
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 7)):
            self.assertEqual(isolated("measure", {}), dict(failure="child_error", exit_code=7))

    def test_availability(self):
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"triton": "3.6"})
        for key, reason in (("cuda", "no_cuda"), ("compile_api", "no_compile_api"),
                            ("triton", "triton_missing"), ("backends", "backend_missing")):
            with self.subTest(key=key):
                self.assertEqual(engine.probe(dict(env, **{key: []}))["kind"], reason)
        dll = OSError()
        dll.winerror = 623
        for error, kind in [(dll, "dll_load"), (ImportError(), "toolchain"), (RuntimeError(), "cuda_runtime")]:
            with self.subTest(kind=kind), patch.object(engine, "environment", side_effect=error):
                check = engine.diagnostics()["check"]
                self.assertEqual(check["kind"], kind)
                self.assertEqual(check["stage"], "probe")
                self.assertEqual(check["winerror"], getattr(error, "winerror", None))

    def test_cost_and_quality(self):
        def decide(n, latency=.06, cost=2000.06, quality="stable", passed=True, graphs=1):
            record = dict(passed=passed, execution=dict(wrapper_ms=0, first_ms=cost))
            pair = dict(order=["candidate", "baseline"], execution=dict(graphs=graphs, dispatches=10),
                        binding=dict(calls_per_arm=10))
            measurement = dict(baseline_ms=.1, candidate_ms=latency, speedup=.1 / latency, pairs=[pair],
                               quality=dict(status=quality), verdict=source_task.evaluate([.1-latency]*3, .005))
            return engine.evaluate({"visible": record}, {"visible": measurement},
                                   dict(compiler=engine.policy("auto", n, 1)), score)

        self.assertEqual(decide(None)["economics"]["visible"]["break_even_calls"], 50000)
        self.assertEqual(decide(None)["economics"]["visible"]["profitable_calls"], 50001)
        for n in (1, 10, 100, 50000, 50001, 1000000):
            result = decide(n)
            self.assertEqual(result["outcome"], "passed" if n > 50000 else "not_amortized")
            self.assertAlmostEqual(result["economics"]["visible"]["candidate_total_ms"], 2000.06+(n-1)*.06)
        self.assertEqual(decide(100, cost=None)["outcome"], "insufficient")
        self.assertIsNone(estimate(1, 1, 1, eager_first=1, compiled_first=1, wrapper=0)["profitable_calls"])
        for change, expected in [({"n":100}, "not_amortized"), ({"cost":5000}, "not_amortized"),
                                 ({"latency":.12}, "regression"), ({"latency":.099}, "within_noise"),
                                 ({"graphs":2}, "measurement_path_changed"), ({"passed":False}, "correctness_failed"),
                                 ({"quality":"unstable"}, "measurement_unstable")]:
            with self.subTest(change=change):
                result = decide(**({"n":100000} | change))
                self.assertEqual(result["outcome"], expected)
                self.assertIsNone(result["score"])

    def test_execution_identity_and_budget(self):
        catalog = dict(analysis={"visible":dict(complete=True, coverage=dict(kernel=dict(count=3)),
                                                repeats=1, opportunities=[])},
                       eligible=[dict(id="rewrite", origin="local_generation")])
        plan = dict(source_sha256="base", probe=dict(passed=True), compiler=engine.policy("auto", 100, 1))
        profile = [dict(name="visible", rows=[dict(id="x", operator="op", line=2, cuda_us=8)])]
        expanded = engine.expand(catalog, plan, profile)
        self.assertEqual([r["id"] for r in expanded["eligible"]], ["inductor-original","rewrite","inductor-rewrite"])
        trial = dict(candidate_id="inductor-original", outcome="within_noise", economics={}, measurements={})
        remaining, *_ = next_turn(expanded, [trial], dict(max_candidates=3,pair_budget=36,pairs_per_candidate=18), False)
        self.assertEqual([r["id"] for r in remaining], ["rewrite"])
        plan["probe"] = dict(passed=False, kind="triton_missing")
        expanded["eligible"] = remaining
        self.assertEqual(engine.expand(expanded, plan, profile)["eligible"], remaining)

    def test_study_run_binding(self):
        from benchmarks.evaluate_backend import SLOTS, assignment, runs

        schedule = [dict(rotation=r, group=g, run_id=uuid4().hex) for r, g in SLOTS]
        plan = dict(version=2, environment=dict(torch="test"), runtime=dict(device="test"), schedule=schedule)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for r, g in SLOTS:
                save_result(root / str(r) / str(g) / "run.json", assignment(plan, r, g))
            self.assertEqual(len(list(runs(root, plan))), len(SLOTS))
            first = assignment(plan, 0, 0)
            for change in (first, dict(run_id=first["run_id"]), dict(runtime=dict(device="other")),
                           dict(environment={}), dict(group=2), dict(rotation=2)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    save_result(root / "1/0/run.json", assignment(plan, 1, 0) | change)
                    list(runs(root, plan))

    def test_stale_reduction(self):
        x = torch.arange(1, 10, dtype=torch.float32)
        saved = x.clone()

        def wrong(value):
            return saved.amax()

        check = source_task.check_candidate(torch.amax, wrong, (x,), dict(rtol=0, atol=0), first=wrong)
        self.assertFalse(check["passed"])
        self.assertEqual(check["kind"], "numeric")

    def test_alternates(self):
        from kernelagent.runtime.inputs import alternatives

        def check(op, args, candidate=None, case=None):
            return source_task.check_candidate(op, candidate or op, args, dict(rtol=0, atol=0, case=case),
                                               first=candidate or op)

        for x in (torch.tensor([.5]), torch.ones(8), torch.ones(4, 6)[:, ::2], torch.tensor([True, False])):
            with self.subTest(x=x):
                self.assertTrue(check(torch.clone, (x,))["passed"])
                self.assertEqual(next(alternatives((x,), None))[1][0].stride(), x.stride())
        x, ix = torch.arange(5.), torch.tensor([4, 0])
        args = (x, ix)
        case = dict(args=[{}, dict(high=5)])
        base = lambda a, i: a[i]
        self.assertEqual(len(check(base, args, case=case)["witnesses"]), 2)
        self.assertEqual(check(base, args, lambda a, i: a[ix], case)["kind"], "numeric")
        self.assertEqual(check(torch.clone, (ix*0,), case=dict(args=[dict(high=1)]))["kind"], "insufficient")
        self.assertEqual(check(torch.zeros_like, (x,))["kind"], "insufficient")

    def test_deployment_cost(self):
        from kernelagent.benchmarking.costs import assessment, CACHES

        spec = dict(runtime={}, environment={}, scenarios=["a", "b"], expected_calls=100)
        row = dict(dispatches=100, inputs=["x"], first=dict(eager_ms=2,compiled_ms=50,error=0),
                   remaining=dict(eager_ms=198,compiled_ms=99,error=0))
        record = dict(runtime={}, environment={}, graphs=2, cache_hits=[True, False], calls=100,
                      rows=dict.fromkeys(spec["scenarios"], row), wrapper_ms=102)
        for state in ("empty", "populated", "unknown"):
            record["caches"] = dict.fromkeys(CACHES, state)
            for n in (None, 1, 100, 101):
                spec["expected_calls"] = n
                observed = assessment(record, spec, {"a":["x"],"b":["x"]}, contract=8)
                self.assertEqual((observed["eager_ms"], observed["compiled_ms"]), (400,400))
                self.assertEqual(observed["estimate"]["profitable_calls"], 101)
                self.assertEqual(observed["scope"] == "same_cache_estimate", n == 101 and state != "unknown")

    def test_alternate_input_and_previous_result(self):
        x = torch.arange(30.).reshape(5, 6)[:, ::2]
        buffer = torch.empty_like(x)

        def cached(t):
            return buffer.copy_(t + 2)

        def stale(t):
            return x + 2

        def structured(t):
            return {"i": t.int(), "mask": t > 1}

        add = lambda t: t + 2
        for base, candidate, reason in [
                (add, cached, "numeric"), (add, stale, "numeric"), (add, lambda t: t.add_(2), "mutation"),
                (structured, lambda t: dict(reversed(structured(t).items())), "structure"),
                (structured, lambda t: dict(i=t.int()+1, mask=t > 1), "exact"),
                (structured, lambda t: dict(i=t.int(), mask=t < 1), "exact"),
                (lambda t: t, lambda t: t.clone(), "alias"),
                (lambda t: t.t(), lambda t: t.t().contiguous(), "alias"), (structured, structured, None)]:
            with self.subTest(reason=reason):
                result = source_task.check_candidate(base, candidate, (x,), dict(atol=0, rtol=0), first=candidate)
                self.assertEqual(result.get("kind"), reason)
                self.assertEqual(result["passed"], reason is None)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @isolated_profile
    def test_failed_first_call_and_unconfirmed_dispatch(self):
        def fail(x):
            raise RuntimeError("first call")

        def op(x):
            return x.sin()

        for fn, kind in [(fail, "compile"), (op, "unconfirmed")]:
            with self.subTest(kind=kind), patch("torch.compile", return_value=fn):
                check, _ = engine.prepare(op, op, (torch.arange(64., device="cuda"),), dict(rtol=0,atol=0), "id")
                self.assertEqual(check["kind"], kind)
                engine.validate_preparation(check, "id")

        # Empty Kineto window despite complete dispatch counters. At most one more observation.
        empty = {"activities": []}
        for events in ([], [dict(kind="kernel", name="observed")]):
            compiled = Simulated(op)
            compiled.cached = [False]
            with (patch.object(engine, "Compiled", return_value=compiled),
                  patch.object(engine, "read_trace", side_effect=[empty, {"activities": events}]) as trace):
                check, _ = engine.prepare(op, op, (torch.arange(64., device="cuda"),), dict(rtol=0, atol=0), "id")
            self.assertEqual(trace.call_count, 2)
            self.assertEqual(check["passed"], bool(events))
            self.assertLess(check["execution"]["empty_trace_ms"], check["execution"]["elapsed_ms"])
            engine.validate_preparation(check, "id")
            if not events:
                result = engine.evaluate({"visible": check}, {}, {"contract": 15, "compiler": {"expected_calls": 10}}, score)
                self.assertEqual(result["outcome"], "execution_unconfirmed")
                self.assertIsNone(result["score"])


if __name__ == "__main__":
    unittest.main()
