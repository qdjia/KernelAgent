import os
import shutil
import tempfile
import unittest
from kernelagent.evidence.portfolio import expanded_evidence
from pathlib import Path

from kernelagent.benchmarking.pair import check_output_path
from kernelagent.evidence.portfolio import verify_evidence


class PortfolioTests(unittest.TestCase):
    def test_matched_archive_keeps_the_control_and_prior_snapshot_independent(self):
        from contextlib import redirect_stdout
        from zipfile import ZipFile
        from benchmarks import counterfactual as cf
        from kernelagent.runtime.trials import cached, read_checkpoint
        from kernelagent.benchmarking.pair import fingerprint

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/matched.zip") as archive:
            root = Path(tmp)
            archive.extractall(root)
            with redirect_stdout(None):
                report = cf.study(root)
            groups = read_checkpoint(root / "protocol.json")["groups"]
            self.assertTrue(set(groups["reuse"]).isdisjoint(groups["transfer"]))
            self.assertTrue(all(task["arms"]["adaptive_local"]["calls"] == 0 for task in report.values()))
            reuse = report["prenorm"]["contrasts"]["memory"]
            self.assertGreater(reuse["saved_same_ms"], 0)
            self.assertFalse(reuse["incremental"])
            self.assertTrue(reuse["change"]["reordered"])
            self.assertFalse(report["prenorm"]["contrasts"]["agent"]["change"]["frozen"])
            path = root / "recipes.json"
            records = read_checkpoint(path)
            future = read_checkpoint(root / "prenorm/releases.json")
            records[fingerprint(future)] = future
            path.unlink()
            cached(path, fingerprint(records), lambda: records)
            with self.assertRaisesRegex(ValueError, "recipes.json"):
                cf.replay(root)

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

        # The control may prove the collector is live. It cannot substitute for target work.
        def receipt(events, n, count):
            return dict(dispatch.extract(events, 0), ms=1, prime=n, control=count)

        cold = receipt([scope, launch], 32, 0)
        good = receipt([scope, launch, unrelated, target], 256, 1)
        self.assertEqual(dispatch.validate([cold], ["target"], False), "profiler_unavailable")
        self.assertIsNone(dispatch.validate([cold, good], ["target"], False))
        for field, value in (("device", 1), ("grid", [2, 1, 1]), ("block", [64, 1, 1]), ("name", "other")):
            changed = dict(good, work=[dict(good["work"][0], **{field: value})])
            expected = dict(device=0, compiled=False, work={"target": dict(grid=[1]*3, block=[32,1,1])})
            with self.subTest(field=field):
                self.assertEqual(dispatch.validate([cold, changed], ["target"], False, expected=expected),
                                 "dispatch_mismatch")
        missing = receipt([scope, launch, unrelated], 256, 1)
        self.assertEqual(dispatch.validate([cold, missing], ["target"], False), "execution_unconfirmed")
        with self.assertRaises(ValueError):
            dispatch.validate([cold, dict(good, control=2)], ["target"], False)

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

    def test_identical_wrong_deploy_and_rebuild_do_not_prove_a_launch(self):
        import ast
        import json
        from copy import deepcopy
        from zipfile import ZipFile
        from kernelagent.runtime import dispatch, program
        from kernelagent.runtime.deployment import validate_reply

        with ZipFile("portfolio/verified.zip") as archive:
            folder = "fixed/552d3a6ca02289d62b2a/"
            plan = json.loads(archive.read("fixed/plan.json"))["result"]
            tree = ast.parse(archive.read(folder+"experiment.py"))
            symbol = next(n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.decorator_list)
            cases = {name: dict(args=list(reversed(args))) for name, args in plan["inputs"].items()}
            # Independent local observation, not either of the deployment receipts.
            local = json.loads(archive.read(folder+"local/0/visible.json"))["result"]
            expected = dispatch.contract(symbol, cases, local["execution"]["trace"][-1]["device"])
            original, rebuild = [json.loads(archive.read(folder+name+".json"))["result"]
                                 for name in ("deployment", "recheck")]
        request = dict(launches=expected, symbols=[symbol], fx=False,
                       identity=original["identity"], timing=plan["timing"])
        self.assertTrue(program.verified_rebuild(request, rebuild))
        for field, wrong in (("device", 3), ("grid", [1,1,1]), ("block", [32,1,1]), ("name","other")):
            with self.subTest(field=field):
                for receipt in deepcopy((original, rebuild)):
                    row = receipt["checks"]["final"]["dispatch"][-1]
                    row["work"][0][field] = wrong
                    if field == "device":
                        row["device"] = wrong
                    with self.assertRaisesRegex(ValueError, "unconfirmed deployment"):
                        validate_reply("program",request,receipt,None)

    def test_confirmation_is_bounded_sealed_and_replayable(self):
        from unittest.mock import patch
        from zipfile import ZipFile
        from benchmarks import confirmation as study, synthesis
        from kernelagent.benchmarking import confirmation
        from kernelagent.runtime.trials import read_checkpoint

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/confirmation.zip") as archive:
            root = Path(tmp)
            for name in archive.namelist():
                if name.startswith("controls/gemma/"):
                    archive.extract(name,root)
            path = root/"controls/gemma"
            key, = study.CONTROLS["gemma"]
            folder = path/key
            freeze = read_checkpoint(folder/"freeze.json")
            protocol = dict(version=10, timing=study.discovery.TIMING, calls=100000, keys=[key])
            state = study.cf.prepare(path, synthesis.tasks()["gemma"], protocol, None)
            args = (path, state["spec"], state["plan"], key, freeze["action"], freeze["launches"], freeze["selection"])
            with patch.object(confirmation.subprocess,"run",side_effect=AssertionError):
                result = confirmation.confirm(*args, {}, diagnostic=True)
                self.assertNotEqual(result["reason"], "passed")
                self.assertEqual(result["pairs"], freeze["pairs"])
                # Crash after the worker sealed all samples but before parent wall accounting.
                (folder/"confirm/1/wall.json").unlink()
                resumed = confirmation.confirm(*args, {"resident":True}, diagnostic=True)
                self.assertIsNone(resumed["wall_ms"])
                self.assertEqual(result["reason"], resumed["reason"])
                self.assertEqual(resumed, confirmation.confirm(*args, None, diagnostic=True))
                with (folder/"experiment.py").open("a") as f:
                    f.write("# changed after freeze")
                with self.assertRaisesRegex(ValueError, "freeze.json"):
                    confirmation.confirm(*args, None, diagnostic=True)

    def test_rebuild_interruption_never_reopens_confirmation(self):
        import json
        from unittest.mock import patch
        from zipfile import ZipFile
        from benchmarks import counterfactual as cf
        from kernelagent.benchmarking import confirmation
        from kernelagent.runtime import program
        from kernelagent.runtime.trials import read_checkpoint

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/economy.zip") as archive:
            root = Path(tmp)
            for name in archive.namelist():
                if name == "protocol.json" or name.startswith("prenorm/"):
                    archive.extract(name, root)
            path = root/"prenorm"
            protocol = read_checkpoint(root/"protocol.json")
            state = cf.prepare(path, protocol["tasks"]["prenorm"], protocol, None)
            key = read_checkpoint(path/"metrics.json")["arms"]["local"]["primary"]
            folder = path/key
            freeze = read_checkpoint(folder/"freeze.json")
            args = path, state["spec"], state["plan"], key, freeze["action"], freeze["launches"], freeze["selection"]
            reply = json.loads((folder/"recheck.json").read_text())["result"]
            for file in ("recheck.json", "recheck-wall.json"):
                (folder/file).unlink()
            with patch.object(confirmation.subprocess, "run", side_effect=AssertionError), patch.object(
                program, "independent_process", side_effect=[InterruptedError, reply]
            ) as rebuild:
                with self.assertRaises(InterruptedError):
                    confirmation.confirm(*args, {"resident": True})
                result = confirmation.confirm(*args, {"resident": True})
                self.assertEqual(result["reason"], "passed")
                self.assertEqual(result["pairs"], freeze["pairs"])
                self.assertEqual(result, confirmation.confirm(*args, None))
                self.assertEqual(rebuild.call_count, 2)
                # A valid receipt cannot be substituted for the other independent process.
                shutil.copyfile(folder/"confirm/0/done.json", folder/"confirm/1/done.json")
                with self.assertRaisesRegex(ValueError, "done.json"):
                    confirmation.confirm(*args, None)

    def test_public_release_replays_from_independent_measurements(self):
        from contextlib import redirect_stdout
        from zipfile import ZipFile
        from benchmarks import counterfactual as cf

        with tempfile.TemporaryDirectory(prefix="ka-") as tmp, ZipFile("portfolio/confirmation.zip") as archive:
            archive.extractall(tmp)
            with redirect_stdout(None):
                rows = cf.study(Path(tmp))
            self.assertFalse(any(r["deployed"] for r in rows["swiglu"].values()))
            self.assertEqual(rows["prenorm"]["agent"]["reason"], "measurement_unstable")
            agent = rows["transfer"]["agent"]
            self.assertTrue(agent["deployed"] and agent["model_authored"])
            self.assertEqual(agent["fallbacks"], 0)
            self.assertNotEqual(agent["primary"], rows["transfer"]["grid"]["primary"])
            self.assertGreater(agent["full_payback"], agent["payback"])
