import os
import shutil
import tempfile
import unittest
from kernelagent.evidence.portfolio import expanded_evidence
from pathlib import Path

from kernelagent.benchmarking.pair import check_output_path
from kernelagent.evidence.portfolio import verify_evidence


class PortfolioTests(unittest.TestCase):
    def test_formal_study_requires_declared_arms_and_frozen_development(self):
        from benchmarks import adaptive, transfer
        from kernelagent.runtime.trials import cached, read_checkpoint
        from kernelagent.benchmarking.pair import fingerprint
        from zipfile import ZipFile

        portfolio = Path(__file__).resolve().parents[2]/"portfolio"
        with tempfile.TemporaryDirectory(prefix="ka-") as tmp:
            root = Path(tmp)
            with ZipFile(portfolio/"transfer.zip") as z:
                for name in ("design.json","numeric.json"):
                    z.extract(name,root)
            with self.assertRaisesRegex(ValueError,"model.json"):
                transfer.summarize(root)
            with ZipFile(portfolio/"adaptive.zip") as z:
                for name in ("protocol.json","model.json","snapshot.json"):
                    z.extract(name,root)
            with self.assertRaisesRegex(ValueError,"trial set"):
                adaptive.study(root)
            for name in ("model", "protocol", "snapshot"):
                path = root/f"{name}.json"
                original = path.read_bytes()
                value = read_checkpoint(path)
                if name == "model":
                    value = "different"
                elif name == "protocol":
                    value["order"]["layer"].append("local")
                else:
                    value["test-sample"] = next(iter(value.values()))
                path.unlink()
                cached(path,fingerprint(value),lambda:value)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError,"protocol"):
                    adaptive.study(root)
                path.write_bytes(original)

    def test_resealed_changed_input_or_budget_rejected_before_measurement(self):
        from benchmarks import transfer
        from kernelagent.runtime.trials import cached
        from kernelagent.benchmarking.pair import fingerprint
        from zipfile import ZipFile
        import json

        with ZipFile(Path(__file__).resolve().parents[2]/"portfolio/adaptive.zip") as z:
            plan = json.loads(z.read("wider/local/plan.json"))["result"]
            task = json.loads(z.read("protocol.json"))["result"]["tasks"]["wider"]
        for key in ("origin","budget","agent"):
            changed = dict(plan)
            if key == "origin":
                changed["origin"] = dict(plan["origin"],final=dict(plan["origin"]["final"],seed=100))
            else:
                changed[key] = 1 if key == "budget" else "adaptive"
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                cached(Path(tmp)/"plan.json",fingerprint(changed),lambda:changed)
                with self.assertRaisesRegex(ValueError,"input protocol|policy"):
                    transfer.check_task(Path(tmp),task,"local",None,{},version=5)

    def test_relocated_bundle_recomputes_and_detects_a_modified_artifact(self):
        source = Path(__file__).resolve().parents[2] / "portfolio" / "live"
        with tempfile.TemporaryDirectory(prefix="ka-") as temporary, expanded_evidence(source) as original:
            root = Path(temporary)
            bundle = shutil.copytree(original, root / "b")
            result = verify_evidence(bundle, root / "recomputed.json")
            self.assertEqual(result["pairs"], 13)
            self.assertEqual(set(result["comparisons"]), {"synthetic", "resnet18"})
            raw = next(bundle.glob("*/ab/*/*/attempts/*/1-*.json"))
            with raw.open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                verify_evidence(bundle)

    @unittest.skipUnless(os.name == "nt", "Windows fallback path limit")
    def test_windows_long_path_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory(prefix="ka-") as temporary:
            output = Path(temporary) / ("x" * 250) / "more"
            with self.assertRaisesRegex(ValueError, "Use a short root"):
                check_output_path(output)
            self.assertFalse(output.parent.exists())

    def test_rebuild_vetoes_every_deployment_credit(self):
        import json
        from zipfile import ZipFile
        from benchmarks.open_ops import deployment, metrics
        from kernelagent.runtime.trials import cached
        from kernelagent.benchmarking.pair import fingerprint

        with ZipFile("portfolio/adaptive.zip") as z:
            r = json.loads(z.read("energy/combined/region.json"))["result"]
        self.assertTrue(r["recommended"])
        checks = dict(r["deployment"]["checks"], final=dict(passed=False,kind="numeric",reason="mismatch"))
        for reply in (dict(failure="timeout"), dict(failure="unavailable"), dict(failure="semantic"),
                      dict(failure="validation", checks=checks)):
            with self.subTest(failure=reply["failure"]), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                cached(path/"recheck.json",fingerprint(r),lambda:reply)
                counts = metrics(r)
                self.assertEqual(deployment(path,r,counts,100000),(1.,None))
                self.assertFalse(any(v for k,v in counts.items() if k.endswith("_wins") or k=="rebuilt"))

    def test_shared_release_and_replay_boundaries(self):
        from benchmarks import counterfactual as cf
        from kernelagent.runtime.trials import read_checkpoint
        from zipfile import ZipFile
        from unittest.mock import patch
        import contextlib
        import io

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/counterfactual.zip") as z:
            root = Path(tmp)
            z.extractall(root)
            with contextlib.redirect_stdout(io.StringIO()), patch(
                    "kernelagent.agent.decision.ChatBackend.complete",side_effect=AssertionError):
                rows = cf.study(root)
                self.assertEqual(len(rows),8)
                self.assertFalse(rows["energy"]["agent"]["unique"])
                self.assertFalse(rows["energy"]["agent"]["counterfactual_win"])
                self.assertEqual(rows["rms"]["early"]["winner"],rows["rms"]["agent"]["winner"])
                self.assertFalse(rows["gate"]["agent"]["changed"])
                self.assertGreater(rows["gate"]["agent"]["cost"],rows["gate"]["local"]["cost"])
                from kernelagent.evidence.portfolio import sha256
                for name in ("extra/plan.json", "decision-20.json"):
                    target = root/name
                    target.parent.mkdir(exist_ok=True)
                    target.write_text("{}")
                    with (root/"SHA256SUMS").open("a") as manifest:
                        manifest.write(f"{sha256(target)}  {name}\n")
                with self.assertRaisesRegex(ValueError,"undeclared experiment"):
                    cf.study(root)
                (root/"SHA256SUMS").unlink()
                with self.assertRaises(FileNotFoundError):
                    cf.study(root)
                file = root/"energy/state.json"
                value = read_checkpoint(file)
                value["remaining"] += 1
                file.unlink()
                cf.seal(file,value,True)
                with self.assertRaisesRegex(ValueError,"state.json"):
                    cf.proposals(root,read_checkpoint(root/"protocol.json"),cf.adaptive.development(),False)

    def test_synthesis_replays_without_gpu_or_model_and_keeps_dispatch_veto(self):
        import contextlib
        import io
        from unittest.mock import patch
        from zipfile import ZipFile

        from benchmarks import counterfactual as cf

        for archive in ("synthesis", "verified"):
            with self.subTest(archive=archive), tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile(
                    f"portfolio/{archive}.zip") as z:
                root = Path(tmp)
                z.extractall(root)
                with contextlib.redirect_stdout(io.StringIO()), patch(
                        "kernelagent.agent.decision.ChatBackend.complete", side_effect=AssertionError):
                    rows = cf.study(root)
                self.assertEqual(set(rows), {"gemma", "prenorm", "swiglu"})
                for task in rows.values():
                    self.assertEqual(set(task), set(cf.ARMS))
                    for row in task.values():
                        self.assertIsNone(row["winner"])
                        self.assertIsNone(row["full_payback"])
                        self.assertEqual(row["delivery_ms"], row["cost"])
                self.assertGreater(rows["gemma"]["agent"]["pairs"], rows["gemma"]["early"]["pairs"])

    def test_scoped_launch_needs_a_linked_kernel(self):
        from kernelagent.runtime import dispatch

        def event(cat, name, ts, correlation=1):
            return dict(cat=cat, name=name, ph="X", ts=ts, dur=4, pid=1, tid=2,
                        args=dict(correlation=correlation, device=0, stream=7, grid=[1]*3, block=[32,1,1]))

        scope = event("user_annotation", dispatch.LABEL, 1)
        launch = event("cuda_driver", "cuLaunchKernel", 3)
        target = event("kernel", "target", 10)
        unrelated = event("kernel", "target", 12, 2)
        def check(events, fx=False):
            return dispatch.verdict(dispatch.extract(events, 0), [] if fx else ["target"], fx, exact=True)

        self.assertEqual(dispatch.validate([dict(error="profiler_unavailable", ms=1)], [], True),
                         "profiler_unavailable")
        for events in ([], [scope], [scope, launch, event("gpu_memcpy","copy",8)]):
            self.assertEqual(check(events), "empty_trace")
        self.assertEqual(check([scope, launch, unrelated]), "execution_unconfirmed")
        self.assertEqual(check([scope, launch, event("kernel","wrong",8)]), "dispatch_mismatch")
        self.assertIsNone(check([scope, launch, target, unrelated]))
        self.assertEqual(check([scope, launch, target], True), "backend_fallback")
        self.assertIsNone(check([scope, event("cpu_op","## Call CompiledFxGraph hash ##",2),
                                 launch, target, event("cuda_driver","cuLaunchKernel",4,2), unrelated], True))

    def test_resealed_compiled_receipt_binds_schedule_binary_and_graph(self):
        from zipfile import ZipFile
        from kernelagent.runtime import inductor
        from copy import deepcopy
        import json

        with ZipFile("portfolio/verified.zip") as z:
            folder = "fixed/552d3a6ca02289d62b2a/local/"
            check = json.loads(z.read(folder+"0/visible.json"))["result"]
            code = z.read(folder+"candidate.py").decode()
            plan = json.loads(z.read("fixed/plan.json"))["result"]
        import ast
        kernel = next(n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.decorator_list)
        case = dict(args=list(reversed(plan["inputs"]["visible"])))
        inductor.validate_preparation(check, check["execution"]["identity"], kernel=kernel, case=case, scoped=True)
        for change in ("grid", "launch_binary", "graphs", "trace", "device"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                copy = deepcopy(check)
                record = copy["execution"]
                if change == "grid":
                    record["trace"][-1]["work"][0]["grid"][0] += 1
                elif change == "device":
                    record["trace"][-1]["device"] = True
                elif change == "trace":
                    del record["trace"]
                else:
                    record[change] = 2 if change == "graphs" else "0"*64
                inductor.validate_preparation(copy, record["identity"], kernel=kernel, case=case, scoped=True)

    def test_restart_across_visible_selection_and_independent_rebuild(self):
        from unittest.mock import patch
        from zipfile import ZipFile
        from benchmarks import counterfactual as cf
        from kernelagent.runtime import trials

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/counterfactual.zip") as z:
            root=Path(tmp)
            for name in z.namelist():
                if name.startswith("layer/") or name in ("decisions.json","protocol.json"):
                    z.extract(name,root)
            protocol=cf.read_checkpoint(root/"protocol.json")
            policies=cf.read_checkpoint(root/"decisions.json")["layer"]["policies"]
            path=root/"layer"
            state=cf.prepare(path,protocol["tasks"]["layer"],protocol,None)
            selection=path/"selection.json"
            visible=path/"state.json"
            for receipt in (visible,selection):
                original=receipt.read_bytes()
                receipt.unlink()
                with self.assertRaisesRegex(ValueError, receipt.name):
                    cf.evaluate(path,state,policies)
                receipt.write_bytes(original)
            state=cf.prepare(path,protocol["tasks"]["layer"],protocol,None)
            data=cf.evaluate(path,state,policies)
            key=next(iter(data))
            file=path/key/"recheck.json"
            reply=trials.load_object(file)["result"]
            file.unlink()
            (file.parent/"recheck-wall.json").unlink()
            state["inputs"]=True
            deployment=file.parent/"deployment.json"
            frozen=deployment.stat().st_mtime_ns
            with patch.object(cf.program,"independent_process",side_effect=InterruptedError), self.assertRaises(InterruptedError):
                cf.deploy(path,state,key,data[key])
            self.assertEqual(deployment.stat().st_mtime_ns, frozen)
            self.assertFalse(file.exists())
            save=trials.save_result
            def interrupt(path, value):
                save(path,value)
                if path==file:
                    raise InterruptedError

            with patch.object(cf.program,"independent_process",return_value=reply) as process:
                with patch.object(trials,"save_result",interrupt), self.assertRaises(InterruptedError):
                    cf.deploy(path,state,key,data[key])
                result=cf.deploy(path,state,key,data[key])
                self.assertEqual(process.call_count,1)
                self.assertTrue(result["verified"])
                self.assertIsNone(result["recheck_ms"])
                self.assertIsNone(cf.delivery(result,10)["delivery_ms"])
                self.assertEqual(result,cf.deploy(path,dict(state,inputs=None),key,data[key]))
