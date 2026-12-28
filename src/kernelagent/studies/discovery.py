"""Read-only replay for the original statement-level region archives."""
import difflib

from kernelagent.agent.search import score
from kernelagent.analysis import graph, regions
from kernelagent.benchmarking.experiment import load_object
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.portfolio import sha256
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.trials import measure_pairs, read_checkpoint, verify_check
from kernelagent.runtime.triton import symbol


def opportunities(plan, profile):
    spec, body = regions.parse(plan["source"], plan["entry"])
    if plan["visible"] != dict(name="visible", args=plan["inputs"]["visible"]):
        raise ValueError("Visible graph input differs from entry")
    graph.analyze(profile, plan["visible"], [], plan["source"].splitlines())
    rows = regions.analyze(spec, body, profile)
    chosen = next((r for r in rows if "strategy" in r), None)
    return rows, chosen


def conclude(root, plan, rows, chosen):
    result = dict(hotspots=rows, target=chosen and chosen["nodes"], recommended=False,
                  identity=fingerprint(plan), reason="no supported region")
    if not chosen:
        return result, {}
    _, body = regions.parse(plan["source"], plan["entry"])
    timing = plan["timing"]
    with open_source_evidence(root/"local.zip") as (bundle, _):
        s = load_object(bundle/"summary.json")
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
        if (root/file).read_text("utf8") != text:
            raise ValueError("patch differs from selected candidate")
    binding = dict(candidate_id=name, context=fingerprint(result))

    def check(scene):
        record = read_checkpoint(root/f"{scene}.json", fingerprint([binding, scene]))
        verify_check({}, record, timing)
        return record

    checks = {k: check(k) for k in ("visible", "selection")}
    measured = {}
    if all(c["passed"] for c in checks.values()):
        for scene in checks:
            data = measure_pairs(root, scene, {}, (), timing, fingerprint(binding), lambda *_: None,
                                 binding=binding, quality=True, replay=True)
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
