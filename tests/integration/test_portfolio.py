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
