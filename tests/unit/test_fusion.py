"""The lowering and the evidence contract need no compiler or device."""
import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import agent_metrics, device_control, evaluate_triton as study, row_protocol
from kernelagent.agent import hypotheses
from kernelagent.agent.decision import CallJournal, call_metrics
from kernelagent.agent.model_api import ModelFailure, ModelReply, model_settings
from kernelagent.agent.search import next_turn, search_budget
from kernelagent.agent.feedback import schedule_revision
from kernelagent.benchmarking.costs import research_break_even
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.verify import verify_cost_scope
from kernelagent.optimization.reduction import verify_specializations
from kernelagent.optimization.fusion import SCHEDULED, configured, emit, fusion_candidate, lower, revise
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.trials import calibrate_timing, verify_pair_record


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        from zipfile import ZipFile
        from kernelagent.optimization.regions import opportunities

        with ZipFile(Path(__file__).parents[2]/"portfolio/open-ops.zip") as archive:
            self.plan, profile = (json.loads(archive.read(f"open/branch/local/{name}.json"))["result"]
                                  for name in ("plan", "profile"))
        self.cut = next(c for c in opportunities(self.plan,profile)[1].values() if "axis" in c["program"])

    def test_semantic_identity_and_compatibility(self):
        from kernelagent.agent.experience import match, signature

        base = signature(self.plan, self.cut)
        renamed = deepcopy(self.cut)
        p = renamed["program"]
        names = p["arguments"]
        old = names[0]
        names[0] = "other"
        inputs = renamed["fact"]["inputs"]
        inputs["other"] = inputs.pop(old)
        self.assertEqual(base, signature(self.plan,renamed))
        for key, value in [("axis",0), ("scopes",["row",*p["scopes"][1:]])]:
            changed = dict(renamed, program=dict(p, **{key:value}))
            self.assertIsNone(match(base,signature(self.plan,changed)))
        for key in ("runtime","environment","timing"):
            changed = dict(self.plan, **{key:dict(self.plan[key], version="other")})
            self.assertIsNone(match(base,signature(changed,renamed)))
        self.assertIsNone(match(base,signature(dict(self.plan,timing=dict(self.plan["timing"],rtol=0)),renamed)))
        p["steps"][2][1][-1] = 1e-4
        self.assertEqual(match(base,signature(self.plan,renamed)), "similar")
        p["steps"][2][2] = "float16"
        self.assertIsNone(match(base,signature(self.plan,renamed)))
        escaped = dict(self.cut, row=dict(self.cut["row"],escapes=["a","b"]))
        self.assertIsNone(match(base,signature(self.plan,escaped)))

    def test_first_reduction_follows_renamed_input(self):
        from kernelagent.agent.experience import signature

        # The cut orders arguments by name. A rename can swap their positions.
        program = self.cut["program"]
        program["steps"] = [["mean", ["v1"], "float32"], ["mul", ["v2", "v0"], "float32"]]
        program["reductions"] = [dict(operand=1, output=2, op="mean")]
        program["scopes"] = ["feature", "element", "row", "element"]
        original = signature(self.plan, self.cut)
        program["arguments"].reverse()
        program["scopes"][:2] = ["element", "feature"]
        program["steps"][0][1] = ["v0"]
        program["steps"][1][1] = ["v2", "v1"]
        program["reductions"][0]["operand"] = 0
        self.assertEqual(original, signature(self.plan, self.cut))

    def test_layout_and_conflicting_observations(self):
        from kernelagent.agent.experience import match, retrieve, signature
        from kernelagent.agent.regions import advice

        plan = dict(self.plan,version=5)
        base = signature(plan,self.cut)
        dense = deepcopy(base)
        a = dense["layout"][0]
        a.update(shape=[32,64], stride=[64,1], contiguous=True, offset=0)
        for fields, kind in [
            ({}, "exact"), (dict(shape=[16,96],stride=[96,1]), "scale"),
            (dict(offset=1), "reference"), (dict(stride=[1,32], contiguous=False), "reference"),
            (dict(shape=[1,64]), "reference"),
        ]:
            changed = deepcopy(dense)
            changed["layout"][0].update(fields)
            self.assertEqual(match(dense,changed), kind)
        for outcome, priority in [("correctness_failed","defer"), ("regression","reference"),
                                  ("within_noise","reference")]:
            rows = [dict(signature=base,config=dict(route="native"),outcome=label,horizon=1,cost_ms=ms)
                    for label,ms in [("deployed",1),(outcome,100)]]
            for order in (rows,rows[::-1]):
                matches = retrieve(plan,{"a":self.cut},{fingerprint(r):r for r in order})
                hint, = advice(matches,[dict(id="a",route="native")])
                self.assertEqual(hint["priority"],priority)
                self.assertTrue(hint["conflict"])

    def test_transfer_is_advice_not_a_cached_answer(self):
        from kernelagent.agent.experience import lookup, signature, store
        from kernelagent.agent.regions import choose
        import subprocess
        import sys

        plan = dict(self.plan,version=4,agent="local")
        key = self.cut["fact"]["id"]
        cuts = {key:self.cut}
        old = signature(plan,self.cut)
        old["layout"][0]["shape"] = [123]
        record = dict(signature=old, config=dict(route="triton"), horizon=1,
                      outcome="deployed", cost_ms=50)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"private.db"
            self.assertFalse(lookup(path,plan,cuts)["matches"])
            self.assertEqual(len(store(path,[record,record])),1)
            subprocess.run([sys.executable,"-c","from kernelagent.agent.experience import store; "
                            "import sys; assert len(store(sys.argv[1]))==1",str(path)],check=True)
            memory = lookup(path,plan,cuts)
            self.assertEqual(memory["matches"][key][0]["match"],"scale")
            first = choose(None,plan,cuts,[],[],90,False,memory=memory)
            self.assertEqual(first,dict(id=key,route="triton"))
            history = [dict(action=first,entry=dict(outcome="regression"))]
            self.assertEqual(choose(None,plan,cuts,history,[],72,False,memory=memory)["route"],"native")
            self.assertFalse(store(path,forget=fingerprint(record)))
            negative = dict(record,outcome="correctness_failed",config=dict(route="native"))
            store(path,[negative])
            memory = lookup(path,plan,cuts)
            second = choose(None,plan,cuts,[],[],90,False,memory=memory)
            self.assertNotEqual(second["route"],"native")
            remaining = {key:dict(self.cut,routes=["native"])}
            self.assertEqual(choose(None,plan,remaining,[],[],90,False,memory=memory)["route"],"native")


class DecisionTests(unittest.TestCase):
    def test_effective_default_and_unexecuted_proposals(self):
        from kernelagent.agent.regions import attribution, choose

        info = dict(id="a",routes=["native","triton"])
        cuts = {"a":dict(fact=info, program={}, routes=info["routes"], weighted=None)}
        plan = dict(version=5,agent="feedback",limit=2,model="fake",runtime=dict(device="gpu"),expected_calls=100)
        memory = dict(matches={"a":[dict(config=dict(route="native"),priority="defer",match="exact",
                                       outcome="regression",elements=128,width=None,cost_ms=7)]})
        with TemporaryDirectory() as tmp, patch("kernelagent.agent.regions.model_settings",
                return_value=model_settings(planner_model="fake")), patch(
                "kernelagent.agent.decision.ChatBackend.complete",return_value=ModelReply('{"option":2}',{})):
            calls, trace = [], []
            action = choose(Path(tmp),plan,cuts,[],calls,90,False,memory=memory,trace=trace)
        result = dict(regions=[info],calls=calls,public=[dict(action=action,candidate="T")],selected="T")
        row, = attribution(result,trace)
        self.assertEqual(row["default"]["route"],"native")
        self.assertEqual(row["effective"]["route"],"triton")
        self.assertEqual(row["proposed"],row["executed"])
        self.assertTrue(row["memory_changed"] and row["deployed"])
        self.assertFalse(row["changed"])
        skipped, = attribution(dict(result,public=[]),trace)
        self.assertFalse(skipped["changed"] or skipped["deployed"])

    def test_adaptive_citations_fallback_and_recovery(self):
        from kernelagent.agent.regions import choose, attribution

        info = dict(id="a",routes=["triton","inductor"])
        cuts = {"a":dict(fact=info, program={},routes=info["routes"],weighted=None)}
        plan = dict(version=5,agent="adaptive",limit=2,model="fake",runtime=dict(device="gpu"),
                    timing=dict(rounds=3),expected_calls=100,inputs=dict(selection="secret",final="private"))
        prior = dict(action=dict(id="a",route="triton"),candidate="parent",gpu_ms=1,
                     local=dict(outcome="regression",speedup=.9))
        good = dict(option=2,evidence="E1")
        for reply in (good, dict(good,evidence="E3"), dict(good,evidence="selection"),
                      dict(good,parent="missing"), dict(good,speedup=99),dict(good,option=999),
                      dict(good,option=0),None):
            with self.subTest(reply=reply), TemporaryDirectory() as tmp, patch(
                    "kernelagent.agent.regions.model_settings",return_value=model_settings(planner_model="fake")), patch(
                    "kernelagent.agent.decision.ChatBackend.complete",return_value=ModelReply(json.dumps(reply),{}),
                    side_effect=ModelFailure("timeout") if reply is None else None) as api:
                for replay in (False,False,True):
                    calls, trace = [], []
                    choose(Path(tmp),plan,cuts,[],calls,90,replay,trace=trace)
                    action = choose(Path(tmp),plan,cuts,[prior],calls,81,replay,trace=trace)
                    stages = [prior] + ([] if action["route"]=="stop" else [dict(action=action,candidate="T")])
                    row = attribution(dict(regions=[info],public=stages,calls=calls),trace)[-1]
                    self.assertEqual(row["changed"],reply==good)
                    self.assertNotEqual(action,prior["action"])
                    if reply == good:
                        self.assertEqual((action["route"],row["parent"]),("launch","parent"))
                    elif action["route"]!="stop":
                        self.assertEqual(row["source"],"fallback")
                        self.assertEqual(action,row["effective"])
                api.assert_called_once()
                request = api.call_args.args[-1]
                self.assertNotRegex(json.dumps(request),"secret|private")
                self.assertNotIn(prior["action"],request["options"].values())

    def test_region_decision_replay_and_boundaries(self):
        from kernelagent.agent.regions import choose, validate, legal

        cuts = {k: dict(fact=dict(id=k), program={}, routes={"triton":"code"}, weighted=None)
                for k in ("a", "b", "c")}
        plan = dict(agent="feedback", limit=3, model="fake", expected_calls=500, runtime={"device":"mock"},
                    inputs={"selection":"private-secret", "final":"final-key"})
        change = dict(id="b", route="launch", block=128, warps=2)
        reply = dict(change, hypothesis="reduce idle lanes", risk="underfilled blocks")
        routes = legal(cuts, [], True)
        for invalid in (dict(reply, warps=3), dict(reply, block=256, warps=4), dict(reply, id="foreign"),
                        dict(reply, code="import os")):
            with self.assertRaises(ValueError):
                validate(invalid, routes, cuts, [])
        with self.assertRaises(ValueError):
            validate(reply, routes, cuts, [dict(action=change)])
        self.assertNotIn("launch", legal(cuts, [], False)["a"])
        history = [dict(candidate="1", action=dict(id="a", route="triton"), local=dict(outcome="within_noise"))]
        with TemporaryDirectory() as tmp, patch("kernelagent.agent.regions.model_settings",
                return_value=model_settings(planner_model="fake")), patch(
                "kernelagent.agent.decision.ChatBackend.complete", return_value=ModelReply(json.dumps(reply), {})) as api:
            for replay in (False, False, True):
                calls = []
                actual = choose(Path(tmp), plan, cuts, history, calls, 9, replay)
                self.assertEqual(actual, change)
                self.assertEqual(call_metrics(calls)["model_calls"], 1)
            api.assert_called_once()
            payload = json.dumps(api.call_args.args[-1])
            self.assertIn("within_noise", payload)
            for private in ("private-secret", "final-key"):
                self.assertNotIn(private, payload)
        self.assertNotIn("c", legal(cuts, history+[dict(action=change)], True))

    def test_numbered_decision_quality_and_replay(self):
        from kernelagent.agent.regions import choose

        cuts = {"x": dict(fact=dict(id="x"), program={}, routes={"triton":"code"}, weighted=None)}
        plan = dict(version=4, agent="feedback", limit=2, model="fake", expected_calls=100,
                    runtime={"device":"mock"}, inputs={"selection":"secret","final":"sealed"})
        for value, quality, valid in [
            ({"option":2}, "missing", True),
            (dict(option=2,risk=1), "incomplete", True),
            (dict(option=2,risk="tail",hypothesis="x"*400), "truncated", True),
            (dict(option=2,parent="future",outcome="passed"), "missing", False),
            (dict(option=2,warps=7), "missing", False),
            (dict(option=True), "missing", False),
            (dict(option=1000), "missing", False),
        ]:
            with self.subTest(value=value), TemporaryDirectory() as tmp, patch(
                    "kernelagent.agent.regions.model_settings", return_value=model_settings(planner_model="fake")), patch(
                    "kernelagent.agent.decision.ChatBackend.complete", return_value=ModelReply(json.dumps(value), {})) as api:
                for replay in (False, False, True):
                    calls = []
                    action = choose(Path(tmp), plan, cuts, [], calls, 36, replay)
                    self.assertEqual(action["route"], "launch" if valid else "triton")
                    self.assertEqual(calls[0]["explanation"], quality)
                    self.assertEqual(calls[0]["status"] == "validated", valid)
                api.assert_called_once()
                self.assertNotRegex(json.dumps(api.call_args.args[-1]), "secret|sealed")

    def test_revision_requires_same_region_and_measured_parent(self):
        from kernelagent.agent.regions import attribution, decode, legal, options

        cuts = {k: dict(id=k, program={}, routes=["triton"], weighted=None) for k in ("a", "b")}
        first = dict(id="a", route="triton")
        prior = dict(action=first, candidate="base", local=dict(outcome="regression"))
        menu = options(legal(cuts, [prior], True), cuts, [prior])
        self.assertNotIn(first, menu)
        self.assertEqual(len(menu), len({fingerprint(a) for a in menu}))
        reply = dict(option=1, parent="base", outcome="regression", hypothesis="lower occupancy cost", risk="tails")
        revised = decode(reply, menu, [prior])
        self.assertEqual(revised["route"], "launch")
        for invalid in (dict(reply, parent="other"), dict(reply, outcome="passed"),
                        dict(reply, option=len(menu)), dict(reply, option=True)):
            with self.assertRaises(ValueError):
                decode(invalid, menu, [prior])
        result = dict(regions=list(cuts.values()), public=[prior, dict(candidate="new", action=revised)],
                      calls=[dict(turn=1, reason="invalid_output"), dict(turn=2, output=reply),
                             dict(turn=3, output=dict(option=0))])
        rows = attribution(result)
        self.assertEqual([r["source"] for r in rows], ["fallback", "generated", "stop"])
        self.assertEqual(rows[1]["relation"], "revision")
        self.assertFalse(rows[0]["changed"])
        self.assertTrue(rows[1]["changed"])
        self.assertIsNone(rows[2]["executed"])

    def test_forecast_uses_completed_public_steps(self):
        plan = dict(contract=22, limits=dict(max_candidates=2, pairs_per_candidate=18),
                    compiler=dict(expected_calls=1000), agent={})
        previous = dict(measurements=dict(visible=dict(pairs=[dict(gpu_wall_ms=750)]), selection=None),
                        correctness=dict(visible={"execution": {"elapsed_ms": 50}}))
        decisions = [dict(audit=dict(status="validated", elapsed_ms=900))]
        estimate = hypotheses.cost_forecast(plan, [{}], decisions, [previous], 18)
        self.assertEqual((estimate["request_ms"], estimate["remaining_experiment_ms"]), (900, 800))
        self.assertEqual(hypotheses.cost_skip([{}, {}], estimate), "local_trial_cheaper")
        self.assertEqual(hypotheses.cost_forecast(plan, [{}], decisions, [previous], 9)["remaining_experiment_ms"], 0)

    def test_candidate_drift_and_global_veto(self):
        from kernelagent.agent.search import podium

        def trial(name, ratio, baseline=1, role=None):
            issues = [dict(kind="batch", source=[role])] if role else []
            quality = dict(status="unstable" if issues else "stable", issues=issues)
            return dict(candidate_id=name, score=ratio, outcome="measurement_unstable" if issues else "passed",
                        measurements=dict(visible=dict(baseline_ms=baseline, quality=quality, pairs=[])))

        a, b = trial("a", 2), trial("b", 3)
        bad = trial("c", None, role="candidate")
        self.assertEqual(podium([a, bad]), [])
        catalog = dict(eligible=[dict(id="c"), dict(id="a")])
        limits = dict(pair_budget=18, max_candidates=2, pairs_per_candidate=9)
        self.assertEqual(next_turn(catalog, [bad], limits, False, isolate=True)[0], [dict(id="a")])
        drift = trial("c", None, role="baseline")
        self.assertEqual(next_turn(catalog, [drift], limits, False, isolate=True)[3], "measurement_unstable")
        for rows, order in (([a], [a]), ([a, bad], [a]), ([bad, a], [a]), ([bad], []),
                            ([a, b], [b, a]), ([a, trial("b", None, role="baseline")], []),
                            ([a, trial("b", 3, baseline=1.6)], [])):
            with self.subTest(rows=rows):
                self.assertEqual(podium(json.loads(json.dumps(rows)), independent=True), order)

    def test_native_rebuild_requires_independent_evidence(self):
        from kernelagent.runtime.deployment import verify_rebuild

        check = dict(passed=True, max_abs_error=0, atol=.0001, rtol=.001)
        cases = [dict(name=k) for k in ("visible", "selection", "final")]
        plan = dict(run_id="a", input_digests={c["name"]: [] for c in cases})
        summary = dict(recommended=True, selected="native", inputs=dict(scenarios=cases[:2], final=cases[2],
                                                                      atol=.0001, rtol=.001))
        result = dict(run_id="a", deployment="native", compilation="not_required",
                      checks=dict.fromkeys(plan["input_digests"], check))
        verify_rebuild(result, summary, plan)
        for change in (dict(compilation="compiled"), dict(checks={"visible": check}), dict(deployment="other")):
            with self.assertRaises(ValueError):
                verify_rebuild(result | change, summary, plan)



class PlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = patch("kernelagent.agent.model_api.ChatBackend.source", "scripted")
        source.start()
        self.addCleanup(source.stop)
        self.settings = model_settings("planner", planner_model="offline", base_url="http://localhost")
        self.plan = dict(run_id="test", agent=dict(model="offline"), compiler=dict(expected_calls=10))
        self.plan["input_digests"] = {"selection": "private1", "final": "private2"}
        op = dict(id="visible/op-1", line=2, operator="aten.sin", cuda_us=8)
        self.options = [dict(id="a", strategy="reuse", top_hotspots=[op])]
        self.profile = dict(repeats=1, rows=[dict(kernel_count=2)])
        self.answer = dict(action="stop", fact_ids=[op["id"]], hypothesis="unlikely_to_amortize", assessment="untested")

    def decide(self, turn=1, history=(), previous=()):
        payload = hypotheses.request("source", "goal", self.profile, self.options, 12, self.plan, history, previous)
        self.assertNotIn("private", json.dumps(payload))
        return hypotheses.decide(self.root, lambda path, key, fn, closed: (fn(), False), False,
                                 self.plan, self.settings, CallJournal(self.root/"journal", "test"),
                                 None, payload, turn)

    def test_cost_gate_only_uses_visible_and_remaining_budget(self):
        self.plan.update(contract=21, sm_count=24, runtime={"device": "GPU"}, limits={"max_candidates": 2})
        region = dict(entry_us=100, layer_us=1000, calls=1, share=.1)
        self.plan["agent"].update(strategy="cost-aware", region=region)
        options = [*self.options, dict(self.options[0], id="b")]
        forecast = hypotheses.cost_forecast(self.plan, [])
        self.assertEqual(hypotheses.cost_skip(self.options, forecast), "single_route")
        self.assertEqual(hypotheses.cost_skip(options, forecast), "short_reuse_horizon")
        self.plan["compiler"]["expected_calls"] = 100000
        self.assertIsNone(hypotheses.cost_skip(options, hypotheses.cost_forecast(self.plan, [])))
        self.assertEqual(hypotheses.cost_skip(options, hypotheses.cost_forecast(self.plan, [{}])), "local_trial_cheaper")
        with patch("kernelagent.agent.decision.bounded_complete", return_value=ModelReply(json.dumps(self.answer), {})):
            self.assertEqual(self.decide()["selected"], "stop")
        region["private"] = 7
        with self.assertRaises(ValueError):
            hypotheses.cost_forecast(self.plan, [])

    def test_retry_and_actual_feedback_switch_are_committed(self):
        self.plan.update(contract=20, sm_count=24, runtime={"device": "GPU"}, limits={"max_candidates": 2})
        native = dict(self.options[0], id="native-softmax", strategy="native_softmax")
        self.options.append(native)
        follow = dict(action=native["id"], hypothesis="reuse_library", assessment="inconclusive",
                      fact_ids=["result", "visible/op-1"])
        fact = dict(candidate_id="a", outcome="correctness_failed",
                    check=dict(passed=False, kind="numeric", reason="private-error"))
        first = dict(self.answer, action="a", hypothesis="reduce_operations")
        with patch("kernelagent.agent.decision.sleep"), patch("kernelagent.agent.decision.bounded_complete",
                side_effect=[ModelFailure("http_502"), ModelReply(json.dumps(first), {}),
                             ModelReply(json.dumps(follow), {})]) as api:
            initial = self.decide()
            self.assertEqual(initial["audit"]["retry_reason"], "http_502")
            step = self.decide(2, [fact], [initial])
            self.assertEqual(step["selected"], native["id"])
            self.assertEqual(self.decide(2, [fact], [initial]), step)
            self.assertEqual(call_metrics([initial["audit"], step["audit"]])["model_calls"], api.call_count)
            self.assertEqual(api.call_count, 3)

    def test_committed_and_unconfirmed_requests(self):
        followup = self.answer | dict(assessment="inconclusive", fact_ids=["result"])
        with patch("kernelagent.agent.decision.bounded_complete", side_effect=[
                InterruptedError, ModelReply(json.dumps(followup), {"prompt_tokens": 45})]) as api:
            with self.assertRaises(InterruptedError):
                self.decide()
            result = self.decide()
            self.assertEqual(result["audit"]["reason"], "interrupted_call")
            self.assertFalse(result["audit"]["returned"])
            self.assertEqual(api.call_count, 1)
            fact = dict(candidate_id="a", outcome="within_noise", check=dict(passed=True, detail="private3"),
                        timing=dict(speedup=1.01, secret="private4"))
            decision = self.decide(2, [fact], [result])
            self.assertEqual(decision["selected"], "stop")
            self.assertNotIn("raw_reply", decision["audit"])
            self.assertEqual(self.decide(2, [fact], [result]), decision)
            fact["timing"]["speedup"] = 100
            with self.assertRaisesRegex(ValueError, "committed facts"):
                self.decide(2, [fact], [result])
            self.assertEqual(api.call_count, 2)

    def test_fallback_has_no_authority_to_invent_actions_or_facts(self):
        root = self.root
        for change, reason in ((dict(action="unauthorized"), "invalid_output"),
                               (dict(fact_ids=["selection/op-1"]), "invalid_facts"),
                               (dict(assessment="supported"), "invalid_facts"),
                               (dict(hypothesis="bandwidth saturated"), "invalid_output"),
                               ({}, "timeout")):
            with self.subTest(change=change), patch("kernelagent.agent.model_api.ChatBackend.complete",
                    return_value=ModelReply(json.dumps(self.answer | change), {}),
                    side_effect=None if change else TimeoutError):
                self.root = root / next(iter(change), "timeout")
                self.root.mkdir()
                decision = self.decide()
                self.assertEqual(decision["selected"], "a")
                self.assertEqual(decision["audit"]["reason"], reason)
                self.assertEqual(decision["audit"]["returned"], bool(change))

    def test_visible_latency_and_launch_claims_are_distinct(self):
        item = self.options[0] | dict(strategy="change_block", program=dict(config=dict(block=128)), elements=4099)
        plan = self.plan | dict(contract=15, sm_count=24, limits=dict(max_candidates=2))
        check = dict(passed=True, execution=dict(actual="triton", block=256, kernels=1))
        prior = dict(candidate_id="parent", outcome="not_amortized", elements=4099, check=check,
                     timing=dict(quality="stable", verdict="候选更快", issues=[], private="secret"))
        payload = hypotheses.request("source", "goal", self.profile, [item], 27, plan, [prior], [])
        self.assertNotIn("secret", json.dumps(payload))
        self.assertEqual(payload["facts"]["result"]["grid"], 17)
        self.assertEqual(payload["actions"]["a"]["grid"], 33)
        answer = dict(action="a", hypothesis="increase_grid_parallelism", assessment="supported",
                      fact_ids=["visible/op-1", "result"])
        self.assertEqual(hypotheses.validate(answer, payload), answer)
        for change in [dict(action="parent"), dict(action="block512"), dict(assessment="refuted"),
                       dict(fact_ids=["final/op-1", "result"])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                hypotheses.validate(answer | change, payload)
        prior["timing"]["verdict"] = "当前数据不足以确认收益"
        payload = hypotheses.request("source", "goal", self.profile, [item], 27, plan, [prior], [])
        with self.assertRaises(ValueError):
            hypotheses.validate(answer, payload)

    def test_partial_checks_and_unexecuted_choices_get_no_credit(self):
        counts = Counter()
        row = dict(quality=dict(status="stable", issues=[]), speedup=2, baseline_ms=2, candidate_ms=1, threshold_ms=0)
        trial = dict(candidate_id="a", correctness=dict(visible=dict(passed=True)),
                     measurements=dict(visible=row), outcome="passed")
        record = agent_metrics.trial_record(trial, counts, Counter())
        self.assertFalse(record["stable"] or record["correct"])
        audit = dict(turn=1, status="validated", attempted=True, returned=True, elapsed_ms=1, usage={})
        agent_metrics.action_record(dict(attempts=[trial], choices=[dict(candidate_id="a")]),
                                    dict(audit=audit, selected="b", default="a"), counts, Counter())
        self.assertEqual((counts["validated"], counts["adopted"], counts["executed"]), (1, 0, 0))


class LoweringTests(unittest.TestCase):
    def setUp(self):
        self.source = "def op(left, right):\n    z = right - left\n    return z * 3.5"
        keys = ("i0", "i1", "n1.0", "n2.0")
        values = {key: dict(shape=[7], dtype="torch.float32", storage=key, device="cuda:0", contiguous=True)
                  for key in keys}
        self.graph = dict(inputs=[{"ref": "i0"}, {"ref": "i1"}], values=values, returns={"ref": "n2.0"},
                          nodes=[dict(id="n1", operator="aten.sub.Tensor", random=False, outputs=["n1.0"],
                                      arguments=[[{"ref": "i1"}, {"ref": "i0"}], {"dict": []}]),
                                 dict(id="n2", operator="aten.mul.Tensor", random=False, outputs=["n2.0"],
                                      arguments=[[{"ref": "n1.0"}, 3.5], {"dict": []}])])

    def test_operand_order_scalar_and_specialization(self):
        plan = lower(self.source, "op", self.graph)
        self.assertEqual(plan["steps"], [["sub", ["v1", "v0"], "float32"], ["mul", ["v2", 3.5], "float32"]])
        for meta in self.graph["values"].values():
            meta["shape"] = [19, 801]
        self.assertEqual(emit(plan), emit(lower(self.source, "op", self.graph)))
        self.graph["nodes"][1]["arguments"][0][1] = -3.5
        self.assertNotEqual(fingerprint(plan), fingerprint(lower(self.source.replace("3.5", "-3.5"), "op", self.graph)))

    def test_unproved_semantics_rejected(self):
        first, last = self.graph["nodes"]
        for node, change in [(first, dict(random=True)), (first, dict(operator="user.sub.Tensor")),
                             (first, dict(operator="aten.sub_.Tensor")),
                             (last, dict(arguments=[[{"ref": "n2.0"}, 3.5], {"dict": []}])),
                             (last, dict(arguments=[[{"ref": "n1.0"}, 1], {"dict": [["alpha", 2]]}]))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                lower(self.source, "op", dict(self.graph, nodes=[n | change if n is node else n for n in (first, last)]))
        for expr in ("left.add_(right)", "torch.rand_like(left)", "left if left.ndim else right", "left[:, 1:]"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                lower(self.source.replace("right - left", expr), "op", self.graph)

    def test_block_is_part_of_executable_identity(self):
        program = lower(self.source, "op", self.graph, config=SCHEDULED)
        base = configured({}, program)
        variants = [base, revise(base, 128), revise(base, 512)]
        for field in ("id", "source_sha256"):
            self.assertEqual(len({item[field] for item in variants}), 3)
        for item in variants:
            block = item["program"]["config"]["block"]
            code = emit(item["program"])
            self.assertIn(engine.symbol(item["id"]), code)
            self.assertIn(f"triton.cdiv(n, {block})", code)
            self.assertIn(f"out, n, {block}, enable_fp_fusion=False", code)
            self.assertEqual(item["program"]["steps"], program["steps"])
        for block in (256, 256.0, 0, 384, 1024):
            with self.subTest(block=block), self.assertRaises(ValueError):
                revise(base, block)

    def test_last_axis_contract_and_public_schedule(self):
        source = "def op(x, r): return x.mean(-1, True) + x"
        graph = self.graph
        for k, v in graph["values"].items():
            v["shape"] = [3, 1 if k in ("n1.0", "i1") else 513]
            v["stride"] = [v["shape"][1], 1]
        reduce, add = graph["nodes"]
        reduce.update(operator="aten.mean.dim", arguments=[[{"ref":"i0"}, {"list":[-1]}, True], {"dict":[]}])
        add.update(operator="aten.add.Tensor", arguments=[[{"ref":"n1.0"}, {"ref":"i0"}], {"dict":[]}])
        policy = engine.policy("triton", 100000, 2, version=11, kernel_search="feedback")
        plan = dict(entry="op", compiler=policy, limits=dict(pairs_per_candidate=18, max_candidates=2),
                    contract=16, sm_count=24, input_digests={"final": "private"})
        profile = dict(graph=graph, rows=[], repeats=1)
        item = fusion_candidate(source, plan, [profile], dict(top_hotspots=[]))
        self.assertEqual(item["strategy"], "row_fusion")
        payload = hypotheses.request(source, "goal", profile, [item], 36, plan, [], [])
        self.assertNotIn("private", json.dumps(payload))
        action = payload["actions"][item["id"]]
        self.assertEqual((action["grid"], action["width"], action["block"]), (3, 513, 1024))
        self.assertIsNone(hypotheses.call_reason([item], [], plan))
        revision = schedule_revision(item, dict(id="obs", outcome="passed"), policy, plan["limits"], [], 27)
        self.assertEqual((revision["grid"], revision["next_block"]), (3, None))
        with self.assertRaises(ValueError):
            revise(item, 128)
        with self.assertRaises(ValueError):
            fusion_candidate(source, dict(plan, compiler=dict(policy, version=10)), [profile], {})
        settings = dict(scenarios=[dict(name="visible", args=[dict(shape=[3, n], dtype="float32") for n in (513, 1)])],
                        final=dict(name="final", args=[dict(shape=[5, n], dtype="float32") for n in (128, 1)]))
        checks = dict(visible=dict(execution=dict(binary="a", block=1024)),
                      final=dict(execution=dict(binary="b", block=128)))
        verify_specializations(item["program"], settings, checks)
        checks["final"]["execution"]["binary"] = "a"
        with self.assertRaisesRegex(ValueError, "constexpr"):
            verify_specializations(item["program"], settings, checks)
        settings["final"]["args"][1]["shape"] = [128]
        with self.assertRaisesRegex(ValueError, "input roles"):
            verify_specializations(item["program"], settings, checks)
        for axis, keep in (([0], True), ([0, 1], True), ([-1], False)):
            with self.subTest(axis=axis, keep=keep), self.assertRaises(ValueError):
                reduce["arguments"][0][1:] = [{"list":axis}, keep]
                fusion_candidate(source, plan, [profile], {})
        reduce["arguments"][0][1:] = [{"list":[1]}, True]
        for change in (dict(shape=[3, 4097]), dict(shape=[3, 512]), dict(contiguous=False),
                       dict(storage="i1"), dict(dtype="torch.bfloat16")):
            bad = deepcopy(graph)
            bad["values"]["i0"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fusion_candidate(source, plan, [dict(graph=bad)], {})

    def test_reduction_cast_version_is_replayable(self):
        source = "import torch\ndef op(x, y): return (x-y).sum(-1, True, dtype=torch.float16)"
        for key, meta in self.graph["values"].items():
            meta["shape"] = [3, 1 if key == "n2.0" else 17]
        self.graph["values"]["n2.0"]["dtype"] = "torch.float16"
        sub, total = self.graph["nodes"]
        sub["arguments"][0].reverse()
        total.update(operator="aten.sum.dim_IntList",
                     arguments=[[{"ref": "n1.0"}, {"list": [-1]}, True], {"dict": [["dtype", "torch.float16"]]}])
        for version in (11, 12, 13):
            plan = dict(entry="op", compiler=dict(version=version))
            program = fusion_candidate(source, plan, [dict(graph=self.graph)], {})["program"]
            code = emit(program)
            self.assertEqual("tl.where(mask, v2.to(tl.float16)" in code, version >= 12)
            if version == 13:
                self.assertEqual(program["reductions"], [dict(output=3, operand=2, op="sum", cast="float16", identity="zero")])
            self.assertEqual(program.get("reduction_dtype"), "float16" if version == 12 else None)

    def test_feedback_changes_action_with_identical_plan(self):
        parent = dict(id="first", program=dict(config=SCHEDULED), elements=32001)
        policy = engine.policy("triton", 10000, 2, version=7, kernel_search="feedback")
        limits = dict(max_candidates=2, pairs_per_candidate=18)
        attempts = [dict(economics={}, measurements=dict(visible=dict(pairs=[dict(gpu_wall_ms=25)])))]
        timing = dict(speedup=1.1, candidate_ms=.2, baseline_ms=.22, threshold_ms=.01)
        fact = dict(id="visible-id", check=dict(execution=dict(elapsed_ms=40)), timing=timing)
        for outcome, delta, expected in (
            ("passed", {}, 128), ("passed", dict(candidate_ms=.05, speedup=4.4), None),
            ("within_noise", dict(threshold_ms=.25), None), ("within_noise", dict(threshold_ms=.03), 128),
            ("regression", dict(candidate_ms=.5, speedup=.44), 128),
            ("measurement_unstable", {}, None), ("correctness_failed", {}, None),
            ("restart_failed", {}, None), ("not_amortized", dict(candidate_ms=.005), None),
        ):
            with self.subTest(outcome=outcome, delta=delta):
                measured = dict(fact, outcome=outcome, timing=timing | delta)
                choice = schedule_revision(parent, measured, policy, limits, attempts, 27)
                self.assertEqual(choice["next_block"], expected)
                self.assertEqual(choice["evidence"], "visible-id")
        measured = dict(fact, outcome="passed")
        for size, calls, reason in ((4099, 10000, "explore_underfilled_grid"),
                                    (4099, None, "unknown_horizon"), (4099, 10, "insufficient_horizon"),
                                    (127, 10000, "no_grid_shortfall"), (32001, 10000, "no_grid_shortfall")):
            choice = schedule_revision(dict(parent, elements=size), measured, dict(policy, version=8, expected_calls=calls),
                                       limits, attempts, 27, sm_count=24)
            self.assertEqual(choice["reason"], reason)
            self.assertEqual(choice["next_block"], 128 if reason == "explore_underfilled_grid" else None)
        for budget, cap, limit, reason in [(26,2,2,"pair_budget"), (27,1,2,"candidate_limit"), (27,2,1,"compile_budget")]:
            decision = schedule_revision(parent, measured, dict(policy, limit=limit),
                                         dict(limits, max_candidates=cap), attempts, budget)
            self.assertEqual(decision["reason"], reason)
        for size, strategy, expected in [(32001,"fixed",512), (100000,"feedback",512), (129,"feedback",None),
                                         (32001,"single",None)]:
            choice = schedule_revision(dict(parent, elements=size), measured, dict(policy, kernel_search=strategy),
                                       limits, attempts, 27)
            self.assertEqual(choice["next_block"], expected)

    def test_search_wall_adds_once_only_to_deployment(self):
        fresh = dict(estimate=dict(extra_ms=10, break_even_calls=10),
                     observed=dict(rows=dict(visible=dict(remaining=dict(eager_ms=198, compiled_ms=99)))))
        row = dict(search_wall_ms=120, deployment=dict(fresh_process=fresh))
        self.assertEqual(research_break_even(row), 130)
        self.assertIsNone(research_break_even(dict(row, search_wall_ms=None)))
        fresh["scope"] = "initialized_only"
        self.assertIsNone(research_break_even(dict(row, contract=13)))
        fresh["scope"] = "same_cache_estimate"
        self.assertEqual(research_break_even(dict(row, contract=13)), 130)
        fresh["estimate"]["break_even_calls"] = None
        self.assertIsNone(research_break_even(row))

    def test_search_caps(self):
        settings = dict(rounds=3, scenarios=[{}, {}])
        for mode, pairs, plans, expected in (
            ("single", None, None, (36, 1, False)), ("feedback", None, None, (45, 2, False)),
            ("fixed", None, None, (45, 2, False)), ("feedback", 29, None, (29, 2, True)),
            ("feedback", 0, 1, (0, 1, True)), ("feedback", None, 1, (36, 1, True)),
        ):
            limits, cap, warning = search_budget(settings, 2, pairs, plans, mode)
            self.assertEqual((limits["pair_budget"], cap, bool(warning)), expected)

    def test_visible_baseline_pilot_replays_ordered_prefix(self):
        original, visible = object(), object()
        settings = dict(block_size=16, samples=25, warmup=3)
        for selected, blocks in ((16, [16]), (64, [16, 64]), (None, [16, 64])):
            calls = []

            def measure(fn, args, timing):
                self.assertIs(fn, original)
                self.assertIs(args, visible)
                block = timing["block_size"]
                calls.append(block)
                return [1.0 if block == selected or len(calls) % 2 else 3.0] * timing["samples"]

            with self.subTest(selected=selected), TemporaryDirectory() as tmp:
                root = Path(tmp)
                pilot = calibrate_timing(root, settings, "plan", original, visible, measure=measure)
                self.assertEqual(pilot["selected"], selected)
                self.assertEqual(calls, [block for block in blocks for _ in range(4)])
                self.assertEqual(pilot, calibrate_timing(root, settings, "plan"))
                with self.assertRaises(ValueError):
                    calibrate_timing(root, dict(settings, warmup=4), "plan")

    def test_serial_time_bounds_and_restart(self):
        pair = dict(gpu_wall_ms=10, binding=dict(scenario="visible"), evidence="pair")
        trial = dict(measurements=dict(visible=dict(pairs=[pair])), correctness={})
        record = dict(search_wall_ms=12, elapsed_current_process_ms=13, completed_pairs=1, reused_pairs=0,
                      attempts=[trial], costs=dict(gpu_wall_ms=10), final_validation={},
                      selection=dict(analysis_ms=0), compiler=dict(generation_ms=2), process_scope="continuous",
                      reused_sha256=fingerprint([]))
        plan = dict(contract=13, probe={})
        verify_cost_scope(record, plan, {})
        for field, bad in (("search_wall_ms", .001), ("search_wall_ms", 11), ("elapsed_current_process_ms", 11),
                           ("reused_pairs", 40000), ("reused_pairs", False), ("completed_pairs", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_cost_scope(record | {field: bad}, plan, {})
        resumed = dict(record, elapsed_current_process_ms=1, reused_pairs=1, reused_sha256=fingerprint(["pair"]))
        verify_cost_scope(dict(resumed, process_scope="after_winner"), plan, {})
        verify_cost_scope(dict(resumed, process_scope="resumed", search_wall_ms=None), plan, {})
        later = dict(resumed, process_scope="resumed", search_wall_ms=None, completed_pairs=2,
                     attempts=[trial, trial], elapsed_current_process_ms=10.002, final_validation=dict(check={}, elapsed_ms=2))
        with self.assertRaisesRegex(ValueError, "process time"):
            verify_cost_scope(later, plan, {})
        verify_cost_scope(dict(later, elapsed_current_process_ms=12), plan, {})
        with TemporaryDirectory() as tmp:
            checks = dict(visible=dict(execution=dict(elapsed_ms=3)))
            first = dict(trial, folder="trials/01", correctness=checks)
            second = dict(trial, folder="trials/02", correctness=checks,
                          measurements=dict(visible=dict(pairs=[dict(pair, evidence="next")])))
            prior = ["probe.json", "selection.json", "trials/01/check-visible.json"]
            run = dict(later, attempts=[first, second], selection=dict(analysis_ms=1, compiler=dict(generation_ms=1)),
                       reused_stages=prior, elapsed_current_process_ms=15)
            verify_cost_scope(run, dict(plan, contract=14), {}, Path(tmp))
            for change in (dict(elapsed_current_process_ms=12), dict(reused_stages=prior[1:])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_cost_scope(run | change, dict(plan, contract=14), {}, Path(tmp))

    def test_explicit_unavailable_never_runs_another_backend(self):
        config = engine.policy("triton", 1000, 1, version=5)
        plan = dict(compiler=config, environment=dict(cuda=True, triton={}))
        plan["probe"] = engine.probe_plan(plan)
        result = engine.expand(dict(eligible=[dict(id="rewrite")], analysis={}), plan, [])
        self.assertEqual(result["eligible"], [])
        self.assertEqual(result["reason"], "triton_missing")

    def test_auto_uses_independent_availability(self):
        catalog = dict(eligible=[dict(id="rewrite", origin="local_generation")], analysis={
            "visible": dict(complete=True, opportunities=[], repeats=1, coverage=dict(kernel=dict(count=2)))})
        profile = [dict(name="visible", graph=self.graph, rows=[dict(cuda_us=1, id="op", line=2, operator="sub")])]
        for mode, ind, triton, complete, expected in [
            ("auto", False, True, True, ["triton", "eager"]),
            ("auto", True, True, False, ["original", "eager", "rewrite"]),
            ("auto", True, True, True, ["triton", "eager", "original", "rewrite"]),
            ("auto", False, False, True, ["eager"]),
            ("triton", False, True, True, ["triton"]),
            ("inductor", False, True, True, []),
        ]:
            with self.subTest(mode=mode, expected=expected):
                catalog["analysis"]["visible"]["complete"] = complete
                env = dict(cuda=True, triton=triton, compile_api=True, backends=["inductor"] if ind else [])
                plan = dict(entry="op", compiler=engine.policy(mode, 100, 2, version=6),
                            environment=env, source_sha256="base")
                with patch.object(engine, "probe", return_value=dict(passed=True) if ind else None,
                                  side_effect=None if ind else engine.probe) as probe:
                    plan["probe"] = engine.probe_plan(plan)
                    self.assertEqual(probe.call_count, int(mode != "triton"))
                result = engine.expand(deepcopy(catalog), plan, profile, self.source)
                if mode == "auto":
                    self.assertEqual(plan["probe"]["triton"]["passed"], triton)
                    self.assertEqual(plan["probe"]["inductor"]["passed"], ind)
                self.assertEqual([c.get("implementation", "eager") for c in result["eligible"]], expected)

    def test_failure_scope_and_budget(self):
        options = [dict(id="triton-x", implementation="triton", source_sha256="a"),
                   dict(id="inductor-original", implementation="original", source_sha256="b"),
                   dict(id="inductor-rewrite", implementation="rewrite", source_sha256="a")]
        catalog = dict(compiler=dict(backends={}, limit=2), eligible=options)
        limits = dict(max_candidates=3, pair_budget=18, pairs_per_candidate=9)
        for kind, limit, expected in [("compile", 2, 2), ("unconfirmed", 2, 2), ("numeric", 2, 1),
                                      ("dll_load", 2, 2), ("compile", 1, 0), ("no_cuda", 2, 0)]:
            catalog["compiler"]["limit"] = limit
            trial = dict(candidate_id="triton-x", candidate_sha256="a", economics={}, measurements={},
                         correctness=dict(visible=dict(kind=kind)), outcome="correctness_failed")
            with self.subTest(kind=kind, limit=limit):
                legal, _, _, stop = next_turn(catalog, [trial], limits, False)
                self.assertEqual(legal, options[1:1+expected])
                self.assertEqual(bool(stop), not expected)
        trial.update(outcome="measurement_unstable", correctness=dict(visible=dict(passed=True)))
        self.assertEqual(next_turn(catalog, [trial], limits, False)[3], "measurement_unstable")
        options.append(dict(id="native-softmax"))
        self.assertEqual(next_turn(catalog, [trial], limits, False)[0], options[1:])
        self.assertEqual(next_turn(catalog, [trial], dict(limits, max_candidates=1), False)[3], "candidate_limit")


class DirectEvidenceTests(unittest.TestCase):
    def fixture(self, run="test", inductor=True):
        task = dict(study.suite())["gate"]
        plan = dict(run_id=run, source_sha256="source", compiler=dict(config={}),
                    environment=dict(cuda=True, triton=True, compile_api=True, backends=["inductor"] if inductor else []),
                    input_digests=dict(visible=["x", "y"]))
        summary = dict(inputs=task["settings"], attempts=[dict(candidate_id="triton-abc", candidate_sha256="candidate")])
        spec = study.control_spec(plan, summary)
        checks, pairs = {}, {}
        artifacts = dict(eager="source", triton="ab"*32, inductor="cd"*32)
        summary["attempts"][0]["correctness"] = dict(visible=dict(passed=True, execution=dict(binary=artifacts["triton"])))
        for backend in ("triton", "inductor"):
            if backend == "inductor" and not inductor:
                checks[backend] = dict(unavailable="backend_missing")
                continue
            jit = backend == "triton"
            info = dict(identity=fingerprint([spec, backend]), actual=backend, calls=6, graphs=1, kernels=1,
                        cache_hits=[] if jit else [True], wrapper_ms=1, first_ms=1, elapsed_ms=3)
            if jit:
                info.update(binary=artifacts[backend], activity=[spec["symbol"]], cache="disk", jit_ms=1)
            else:
                info.update(code_sha256=artifacts[backend])
            checks[backend] = dict(passed=True, execution=info, max_abs_error=0, cross_call_error=0,
                                   rtol=.001, atol=.0001, witnesses=[dict(index=i, changed=True, error=0) for i in range(2)])
        for left, right in study.CONTRASTS:
            if not inductor and "inductor" in (left, right):
                continue
            binding = study.binding_for(spec, checks, left, right)
            label = binding["candidate_id"]
            pairs[label] = []
            for i, (key, phase, order) in enumerate(study.pair_schedule("visible", 3)):
                arms, samples = [], []
                for j, role in enumerate(order):
                    backend = left if role == "baseline" else right
                    samples.append([float(len(pairs)+j)]*21)
                    arms.append(study.arm_record(binding, 2*i+j, backend, artifacts[backend],
                                                 int(backend != "eager"), 360, samples[-1]))
                pairs[label].append(dict(binding=binding, id=f"{label}/{key}", phase=phase, order=order, arms=arms,
                                         gpu_wall_ms=100, samples_ms=samples, medians_ms=[r[0] for r in samples]))
        return dict(spec=spec, checks=checks, pairs=pairs), plan, summary

    def test_clock_and_mode_binding(self):
        spec = dict(timing=dict(block_size=4))
        binding = device_control.binding(spec, {}, "graph", "eager", "triton")
        samples = [[.001, .003], [.001, .003]]
        pair = dict(binding=binding, id="pair", phase="ab", order=["baseline", "candidate"],
                    gpu_wall_ms=.07, samples_ms=samples, medians_ms=[.002, .002],
                    host_ms=[[[.001, .002], [.002, .004]]]*2)

        def verify(value):
            verify_pair_record(value, "pair", "ab", pair["order"], binding, 2)

        verify(pair)
        with self.assertRaisesRegex(ValueError, "interval block"):
            verify_pair_record(pair, "pair", "ab", pair["order"], binding, 2, block=8)
        control = dict(binding, interval={})
        verify_pair_record(dict(pair, binding=control), "pair", "ab", pair["order"], control, 2, block=4)
        summary = device_control.intervals([pair], "candidate")
        self.assertAlmostEqual(summary["correlation"], 1.)
        self.assertEqual(summary["cuda_ms"]["p90"], .003)
        for changes in (dict(gpu_wall_ms=-1), dict(gpu_wall_ms=float("inf")), dict(gpu_wall_ms=.01),
                        dict(host_ms=[[[2, 1]]*2]*2), dict(host_ms=[[[.001, .005]]*2]*2),
                        dict(binding=device_control.binding(spec, {}, "graph_copy", "eager", "triton"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(dict(pair, **changes))
        del pair["host_ms"]
        with self.assertRaises(ValueError):
            verify(pair)

    def test_unbound_or_reordered_crossover(self):
        rows = [dict(label=label, choice=choice, context="fake") for i, label in enumerate(row_protocol.LOADS)
                for choice in row_protocol.sequence(i)]
        with self.assertRaisesRegex(ValueError, "unbound"):
            row_protocol.select(rows)
        for changed in (rows[:-1], rows[::-1], rows + rows[:1]):
            with self.assertRaisesRegex(ValueError, "reordered"):
                row_protocol.select(changed, checks={})

    def test_complete_and_partial_controls(self):
        self.assertEqual(len(study.verify_direct(*self.fixture())), 3)
        self.assertEqual(list(study.verify_direct(*self.fixture(inductor=False))), ["eager-triton"])

    def test_control_substitution(self):
        direct, plan, summary = self.fixture()
        other = self.fixture("another")[0]
        label = "inductor-triton"
        for change in ("all", "one", "swap", "raw", "foreign", "left", "right", "inputs", "timing", "binary"):
            row = deepcopy(direct)
            pairs = row["pairs"]
            p = pairs[label][6]
            if change == "all":
                row = None
            elif change == "one":
                del pairs[label]
            elif change == "swap":
                pairs[label] = pairs["eager-triton"]
            elif change == "raw":
                for k in ("samples_ms", "medians_ms"):
                    p[k] = pairs["eager-triton"][6][k]
            elif change == "foreign":
                pairs[label] = other["pairs"][label]
            elif change == "left":
                p["arms"][0]["dispatches"] += 1
            elif change == "right":
                p["arms"][1]["artifact"] = "01"*32
            elif change == "binary":
                row["checks"]["triton"]["execution"]["binary"] = "02"*32
            else:
                row["spec"][change] = {}
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.verify_direct(row, plan, summary)


class SharedMeasurementTests(unittest.TestCase):
    def test_resumed_timing_never_charges_just_the_tail(self):
        from benchmarks.counterfactual import duration, economics

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"wall.json"
            self.assertIsNone(duration(path,"stage",True,None,10))
            self.assertIsNone(duration(path,"stage",False,None,10))
            self.assertIsNone(economics({},None)["utility"])

    def test_block_normalization(self):
        from kernelagent.runtime.inputs import measure_entry
        import types

        timing = types.ModuleType("kernelagent.benchmarking.timing")
        timing.measure = lambda fn, inputs, **kwargs: [kwargs["block_size"]*0.5]
        for block in (1,16,32,128):
            with patch.dict("sys.modules",{"kernelagent.benchmarking.timing":timing}):
                self.assertEqual(measure_entry(None,(),dict(warmup=1,samples=1,block_size=block)),[0.5])

    def test_conservative_retry_and_binding(self):
        from kernelagent.benchmarking import reliability

        plan = dict(inputs=dict(visible=["a"]), runtime=dict(device="gpu"))
        bad = dict(outcome="measurement_unstable",gpu_ms=2,pairs=9,check=dict(passed=True))
        good = dict(bad,outcome="passed",stats=dict(deltas_ms=[.1,.2,.3],baseline_ms=1,threshold_ms=.05))
        for result,label in [(bad,"measurement_unstable"),(good,"inconclusive")]:
            with patch.object(reliability.program,"compare",side_effect=[(bad,{}),(result,{})]) as measure:
                row = reliability.compare(Path("."),plan,"visible","x","y")
                self.assertEqual((measure.call_count,row["pairs"],row["gpu_ms"],row["outcome"]),(2,18,4,label))
                self.assertNotEqual(*(c.args[3] for c in measure.call_args_list))
        with patch.object(reliability.program,"compare",return_value=(good,{})) as measure:
            for current in (plan,dict(plan,runtime=dict(device="gpu2")),dict(plan,inputs=dict(visible=["b"]))):
                reliability.compare(Path("."),current,"visible","x","y")
            self.assertEqual(len({c.args[3]["plan"] for c in measure.call_args_list}),3)
        good["stats"]["deltas_ms"][0] = .01
        self.assertEqual(reliability.classify(good),"no_material_gain")

    def test_direct_evidence_and_negative_transfer(self):
        from benchmarks.counterfactual import head_to_head, transfer, identity

        self.assertEqual(identity("x=a+b"),identity("x = a + b # aliased label"))
        gain = dict(outcome="confirmed_improvement",attempts=[dict(stats=dict(deltas_ms=[1.]))])
        bad = dict(outcome="measurement_unstable")
        loss = dict(outcome="performance_regression",
                    attempts=[dict(stats=dict(deltas_ms=[-1.],threshold_ms=.1,candidate_ms=2))])
        for second,label in [(bad,"inconclusive"),(gain,"inconclusive"),(loss,"win")]:
            self.assertEqual(head_to_head([{"p-c":gain},{"p-c":second}],"c","p"),label)
        self.assertEqual(transfer("agent","combined",dict(agent=dict(valid=True,winner="c"),
                                                         combined=dict(valid=True,winner=None))),"negative")

    def test_shared_planner_can_only_read_public_observation(self):
        from kernelagent.agent.regions import choose

        plan = dict(version=6,agent="adaptive",limit=2,model="fake",runtime=dict(device="gpu"),
                    timing=dict(rounds=3),expected_calls=100,shared="same",
                    inputs=dict(selection="private",final="reserved"),policies={"grid":"other-arm"})
        info = dict(id="a", routes=["native","triton","tile2"])
        cuts = {"a":dict(fact=info, program={"anchor":0},routes=info["routes"],weighted=None)}
        prior = dict(action=dict(id="a",route="native"),candidate="p",local=dict(outcome="passed"),
                     entry=dict(outcome="confirmed_improvement"))
        with TemporaryDirectory() as tmp, patch("kernelagent.agent.regions.model_settings",
                return_value=model_settings(planner_model="fake")), patch(
                "kernelagent.agent.decision.ChatBackend.complete",
                return_value=ModelReply('{"option":2,"evidence":"E1"}',{})) as api:
            for replay in (False,False,True):
                self.assertEqual(choose(Path(tmp),plan,cuts,[prior],[],72,replay)["route"],"tile2")
            self.assertEqual(api.call_count,1)
            for secret in ("private","reserved","other-arm"):
                self.assertNotIn(secret,str(api.call_args))

    def test_shared_definition_exports_once(self):
        from kernelagent.analysis.regions import groups, parse

        for name in ("gate", "intermediate"):
            source = f"""import torch
def branch(x):
    {name} = x.sigmoid() * x
    second = {name} + x
    normalized = torch.softmax(second, dim=-1)
    return normalized * {name} + x
"""
            spec, *_ = parse(source, normalize=True)
            self.assertEqual(list(groups(spec["blocks"], split_shared=True)),
                             [(0, 1), (1, 2), (2, 3), (3, 4)])

    def test_diagnosis_bound_to_visible_cut_before_dispatch(self):
        from zipfile import ZipFile
        from kernelagent.agent import regions
        from kernelagent.optimization.regions import opportunities

        with ZipFile("portfolio/semantic.zip") as z:
            plan, profile, state = (json.loads(z.read(f"modulate/{k}.json"))["result"]
                                    for k in ("plan", "profile", "state"))
        cuts = opportunities(plan, profile)[1]
        key, = cuts
        self.assertIn("broadcast", cuts[key]["fact"]["semantics"]["structures"])
        action = dict(region=key, transforms=[dict(rows=2), dict(warps=4)], evidence="E1")
        plan.update(agent="adaptive", limit=3, model_limit=1, model="fake", pilot_ms=.1)
        for diagnosis in ("broadcast_reuse", "reduction_order"):
            with self.subTest(diagnosis=diagnosis), TemporaryDirectory() as tmp, patch(
                    "kernelagent.agent.regions.model_settings", return_value=model_settings(planner_model="fake")), patch(
                    "kernelagent.agent.decision.bounded_complete",
                    return_value=ModelReply(json.dumps(dict(action, hypothesis=diagnosis)), {})) as api:
                for replay in (False, True):
                    calls, trace = [], []
                    regions.choose(Path(tmp), plan, cuts, [state["observation"]], calls, 144, replay, trace=trace)
                    self.assertEqual(calls[0]["status"] == "validated", diagnosis == "broadcast_reuse")
                    self.assertEqual(trace[0]["proposed"] is not None, diagnosis == "broadcast_reuse")
                self.assertEqual(api.call_count, 1)
                for scene in ("selection", "final"):
                    self.assertNotIn(plan["inputs"][scene][0]["digest"], str(api.call_args))

    def test_plan_generation_and_boundaries(self):
        from zipfile import ZipFile
        from kernelagent.agent import regions
        from kernelagent.optimization.regions import implementation, opportunities

        with ZipFile("portfolio/counterfactual.zip") as z:
            plan,profile=(json.loads(z.read("energy/"+k+".json"))["result"] for k in ("plan","profile"))
        cuts=opportunities(dict(plan,version=7),profile)[1]
        key=next(iter(cuts))
        prior=dict(candidate="a",action=dict(id=key,route="triton"),local=dict(outcome="no_material_gain"))
        history=[prior]
        menu=regions.options(regions.legal(cuts,history,True),cuts,history)
        answer=dict(region=key,transforms=[dict(rows=4),dict(warps=2)],evidence="E1")
        result=regions.synthesis(answer,menu,history,cuts)
        self.assertEqual(result["parent"],"a")
        step = dict(prior, candidate="b", action=result["action"])
        audit = dict(turn=2, output=result, explanation="missing")
        decisions = regions.attribution(dict(regions=[cuts[key]["fact"]], calls=[audit], public=[prior, step]))
        self.assertTrue(decisions[-1]["parsed"])
        self.assertEqual(decisions[-1]["relation"], "revision")
        code,symbol=implementation(cuts[key],result["action"])
        self.assertIn("triton.cdiv(rows, 4)",code)
        self.assertIn("_w2_tile4_",symbol)
        # The previous two-row schedule can transfer only if the new region admits it.
        from kernelagent.agent import experience

        old = dict(signature=experience.signature(plan, cuts[key]), config=dict(route="tile2"),
                   outcome="deployed", horizon=1, cost_ms=1)
        matches = experience.retrieve(dict(plan, version=7), cuts, {fingerprint(old): old})
        hint, = regions.advice(matches, menu)
        self.assertEqual(menu[hint["option"]-1], dict(id=key, route="tile", rows=2, warps=4))
        self.assertFalse(regions.advice(matches, [dict(id=key, route="native")]))
        for change in [dict(evidence="selection"),dict(region="ghost"),dict(code="eval(x)"),
                       dict(transforms=[dict(rows=3),dict(warps=4)]),
                       dict(transforms=[dict(rows=True),dict(warps=1)]),
                       dict(transforms=list(reversed(answer["transforms"]))),dict(transforms=[dict(route="triton")])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                regions.synthesis(dict(answer,**change),menu,history,cuts)
        history.append(step)
        with self.assertRaises(ValueError):
            regions.synthesis(dict(answer,evidence="E2"),regions.options(
                regions.legal(cuts,history,True),cuts,history),history,cuts)

    def test_memory_needs_a_matched_change_and_a_deployed_win(self):
        from kernelagent.agent.experience import attribution

        def arm(key, context=1):
            return dict(keys=[key] if key else [], trace=[dict(key=key, context=context, executed=key,
                        decision=[dict(policy="memory", effective=key, proposed=None)])])

        for hits, exposed, guided, verified, expected in (
            ([], False, arm("y"), {"combined":"y"}, (0,0,0)),
            ([1], False, arm("x"), {}, (0,0,0)),
            ([1], True, arm("x"), {"combined":"x"}, (1,0,0)),
            ([1], True, arm("y",2), {"memory":"y"}, (1,0,0)),
            ([1], False, arm("y"), {}, (0,1,0)),
            ([1], False, arm("y"), {"memory":"y"}, (0,1,1)),
            ([1], False, arm(None), {}, (0,0,0)),
            ([1], False, dict(arm("y"),keys=[]), {"memory":"y"}, (0,0,0)),
            ([1], False, arm("y"), {"memory":"y","local":"y"}, (0,1,0)),
        ):
            credit = attribution(hits, exposed, dict(local=arm("x"), memory=guided), 1, verified)
            self.assertEqual(tuple(credit[k] for k in ("memory_exposed", "memory_affected_decision",
                                                       "memory_increment_verified")), expected)

    def test_matched_model_credit_requires_an_adopted_departure(self):
        from benchmarks.matched import contrast

        def arm(action, proposal=None):
            key = None if action == "stop" else action
            decision = dict(policy="local", proposed=proposal, effective="x")
            return dict(keys=[key] if key else [],
                        trace=[dict(context="prefix", executed=action, key=key, decision=[decision])])

        control = dict(primary="x", deployed=True, delivery_ms=20)
        for action, proposal, changed in (("x", "x", False), ("x", None, False), ("y", "y", True)):
            paths = dict(left=arm("x"), right=arm(action, proposal))
            rows = dict(left=dict(control, deployed=False), right=dict(control, primary=action))
            result = contrast(paths, rows, "left", "right")
            self.assertEqual(result["incremental"], changed)
        stop = contrast(dict(left=arm("x"), right=arm("stop","stop")),
                        dict(left=control, right=dict(control, deployed=False, delivery_ms=None)), "left", "right")
        self.assertTrue(stop["missed"] and stop["change"]["stopped"])
        self.assertIsNone(stop["extra_ms"])
        self.assertFalse(stop["incremental"])

    def test_group_credit_and_complete_cost(self):
        from benchmarks.counterfactual import contributions, delivery

        gain=dict(outcome="confirmed_improvement",attempts=[dict(stats=dict(deltas_ms=[1.]))])
        loss=dict(outcome="performance_regression",attempts=[dict(stats=dict(
            deltas_ms=[-1.],threshold_ms=.1,candidate_ms=2))])
        direct=[{"parent-x":gain},{"parent-x":loss}]
        owners=dict(parent=set(),x={"agent","combined"})
        verified=dict(agent="x",combined="x")
        self.assertEqual(contributions(direct,owners,verified),{"model_only_proposed":1,"model_only_won":1})
        only = contributions(direct, dict(parent=set(), x={"combined"}), verified)
        self.assertEqual(only["combined_exclusive_win"], 1)
        self.assertNotIn("memory_increment", only)
        self.assertNotIn("memory_only_won", contributions(direct, dict(parent=set(), x={"memory"}), {}))
        owners["x"].add("grid")
        self.assertEqual(contributions(direct,owners,verified)["shared_won"],1)
        self.assertNotIn("shared_won",contributions(direct,owners,{}))
        self.assertNotIn("shared_won",contributions([direct[0],{"parent-x":None}],owners,verified))
        for ms,expected in ((10,16),(None,None)):
            d=delivery(dict(verified=True,recheck_ms=ms,margins=[(1,1)]),5)
            self.assertEqual(d["full_payback"],None if expected is None else expected+1)

    def test_synthesis_resume_and_hidden_boundary(self):
        from kernelagent.agent.regions import choose
        from kernelagent.runtime import trials

        plan=dict(version=9,agent="adaptive",limit=3,model="fake",runtime=dict(device="gpu"),
                  timing=dict(rounds=3),expected_calls=100,shared="public",
                  inputs=dict(selection="never-send-this",final="reserved-token"))
        fact=dict(id="r",tiles=[2,4],block=512)
        cuts={"r":dict(fact=fact,program={"anchor":0},routes=["triton"],weighted=None)}
        obs=dict(action=dict(id="r",route="triton"),candidate="parent",local=dict(outcome="inconclusive"))
        reply=ModelReply(json.dumps(dict(region="r",transforms=[dict(rows=2),dict(warps=1)],evidence="E1")),{})
        for stage in ("reserved","answered"):
            with self.subTest(stage=stage), TemporaryDirectory() as tmp, patch(
                    "kernelagent.agent.regions.model_settings",return_value=model_settings(planner_model="fake")), patch(
                    "kernelagent.agent.decision.bounded_complete",return_value=reply) as api:
                if stage=="reserved":
                    api.side_effect=InterruptedError
                def attempt(calls):
                    return choose(Path(tmp),plan,cuts,[obs],calls,144,False,trace=[])
                with patch.object(trials,"save_result",side_effect=InterruptedError), self.assertRaises(InterruptedError):
                    attempt([])
                calls=[]
                attempt(calls)
                self.assertEqual(api.call_count,1)
                self.assertEqual(calls[0]["status"],"validated" if stage=="answered" else "fallback")
                self.assertEqual(call_metrics(calls)["model_durations_unknown"],int(stage=="reserved"))
                for secret in ("never-send-this","reserved-token"):
                    self.assertNotIn(secret,str(api.call_args))

    def test_guided_correction_replays_and_never_credits_a_fallback(self):
        from kernelagent.agent import regions

        plan = dict(version=10, agent="adaptive", limit=3, model="fake", runtime=dict(device="gpu"),
                    timing=dict(rounds=3), expected_calls=100000, shared="public",
                    inputs=dict(selection="hidden", final="secret"))
        cuts = dict(r=dict(fact=dict(id="r", tiles=[2], block=512, axis=-1),
                           program=dict(anchor=0, visible=dict(width=505)), routes=["triton"], weighted=None))
        obs = dict(action=dict(id="r", route="triton"), candidate="p", gpu_ms=1, local=dict(outcome="inconclusive"))
        duplicate = dict(region="r", transforms=[dict(rows=1), dict(warps=4)], evidence="E1")
        valid = dict(duplicate, transforms=[dict(rows=2), dict(warps=1)])
        for correction in (valid, duplicate, dict(valid, evidence="Final")):
            with self.subTest(reply=correction), TemporaryDirectory() as tmp, patch(
                    "kernelagent.agent.regions.model_settings", return_value=model_settings(planner_model="fake")), patch(
                    "kernelagent.agent.decision.bounded_complete",
                    side_effect=[ModelReply(json.dumps(r), {}) for r in (duplicate, correction)]) as api:
                for replay in (False, False, True):
                    calls, trace = [], []
                    chosen = regions.choose(Path(tmp), plan, cuts, [obs], calls, 144, replay, trace=trace)
                    self.assertEqual(len(calls), 2)
                    self.assertIn("duplicate", calls[0]["detail"])
                    self.assertEqual(chosen["warps"], 1 if correction == valid else 4)
                    self.assertEqual(trace[0]["proposed"] is None, correction != valid)
                self.assertEqual(api.call_count, 2)
                sent = api.call_args.args[-1]
                self.assertEqual(sent["legal_now"]["r"]["rows"]["1"], [1, 2, 8])
                self.assertIn("duplicate", sent["correction"])
                for secret in ("hidden", "secret", "Final"):
                    self.assertNotIn(secret, str(sent))

    def test_only_independent_baselines_decide_stability(self):
        from kernelagent.benchmarking import confirmation

        def measurement(ms):
            return dict(measurements=dict(visible=dict(baseline_ms=ms, quality=dict(status="stable"))))

        row = dict(stats=dict(speedup=2, baseline_ms=2, candidate_ms=1), outcome="confirmed_improvement")
        repeat = dict(rows=dict(visible=row, selection=row))
        self.assertTrue(confirmation.promising(dict(row, outcome="measurement_unstable", check=dict(passed=True))))
        for reason in ("execution_unconfirmed", "correctness_failed", "measurement_path_changed"):
            self.assertFalse(confirmation.promising(dict(row, outcome=reason)))
        self.assertEqual(confirmation.adjudicate([repeat]*2, [measurement(1),measurement(1)])[1], "confirmed")
        self.assertEqual(confirmation.adjudicate([dict(repeat, interrupted=True), repeat], []),
                         (None, "interrupted_measurement"))
        self.assertEqual(confirmation.adjudicate([repeat]*2, [measurement(1),measurement(3)]), (None,"baseline_drift"))
        for indices in ((0,), (0,1,2), (0,0), (1,0)):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                confirmation.adjudicate([dict(repeat, repeat=i) for i in indices], [])

    def test_compiled_wrapper_matches_all_and_only_its_launches(self):
        from kernelagent.runtime.dispatch import validate

        expected = dict(device=2, work={}, compiled=True)
        work = [dict(device=2, name=name, stream=7, correlation=i, grid=[3,1,1], block=[128,1,1],
                     duration_us=4) for i, name in enumerate(("a","b"))]
        row = dict(device=2, scopes=1, ms=1, kernels=2, work=work,
                   launches=[dict(correlation=i, fx="frozen") for i in range(2)],
                   artifacts=[dict(key="frozen", symbols=["a","b"])])
        self.assertIsNone(validate([row], [], True, exact=True, expected=expected))
        strict = dict(expected,whole=True)
        row["warm_graphs"] = deepcopy(row["artifacts"])
        self.assertIsNone(validate([row],[],True,expected=strict))
        for field in ("duration", "extra", "consistent_forgery"):
            bad = deepcopy(row)
            if field == "duration":
                bad["work"][0]["duration_us"] = 0
            elif field == "extra":
                bad["work"].append(dict(work[0],name="unrelated",correlation=3))
                bad["launches"].append(dict(correlation=3,fx=None))
                bad["kernels"] += 1
                self.assertIsNone(validate([bad],[],True,expected=dict(strict,whole=False)))
            else:
                bad["artifacts"][0].update(key="other",symbols=["new","b"])
                bad["work"][0]["name"] = "new"
                for e in bad["launches"]:
                    e["fx"] = "other"
            self.assertTrue(validate([bad],[],True,expected=strict))
        for field, change in (("fx","unrelated"), ("name","unrelated"), ("fx",None)):
            bad = deepcopy(row)
            bad["work" if field == "name" else "launches"][1][field] = change
            self.assertTrue(validate([bad], [], True, exact=True, expected=expected))

    def test_non_submittable_entry_never_prunes_an_alternative(self):
        from kernelagent.benchmarking.costs import marginal

        plan = dict(limit=3, model_limit=2, expected_calls=1000000, version=12)
        entry = dict(passed=True, outcome="confirmed_improvement", baseline_ms=.08, candidate_ms=.01, speedup=8)
        for local, qualified in ((dict(entry, outcome="no_material_gain"), False),
                                 (dict(entry, eligible=False), False), (entry, True)):
            for sunk in (0, 1e9):
                t = dict(entry=entry, local=local, candidate="fast", gpu_ms=sunk)
                result = marginal(plan, [t], dict(model_ms=sunk, model_calls=0), 144)
                self.assertEqual(result["upper_ms"], 80000)
                self.assertEqual(result["best"], "fast" if qualified else None)
                self.assertEqual(result["submit"], qualified)

    def test_next_cost_is_incremental_and_requests_have_a_hard_cap(self):
        from kernelagent.agent import regions
        from kernelagent.runtime import trials

        plan = dict(
            version=12,
            agent="adaptive",
            limit=3,
            model_limit=1,
            model="fake",
            pilot_ms=0.1,
            runtime=dict(device="gpu"),
            timing=dict(rounds=3),
            shared="public",
            inputs=dict(selection="hidden", final="secret"),
        )
        cuts = dict(
            r=dict(
                fact=dict(
                    id="r", tiles=[2], block=512, axis=-1, kernels=4, inputs={}, expression="x.sum(-1)"
                ),
                program=dict(anchor=0, visible=dict(width=505)),
                routes=["triton"],
                weighted=None,
            )
        )
        failure = dict(
            passed=True, outcome="performance_regression", baseline_ms=0.1, candidate_ms=0.2, speedup=0.5
        )
        row = dict(action=dict(id="r", route="triton"), candidate="p", local=failure, entry=failure)
        reply = dict(region="r", transforms=[dict(rows=2), dict(warps=4)], evidence="E1")
        for horizon, spent, reason in (
            (1, 0, "no_marginal_headroom"),
            (225000, 0, "planner_not_economic"),
            (1000000, 1e9, "visible_feedback"),
        ):
            with (
                self.subTest(horizon=horizon),
                TemporaryDirectory() as tmp,
                patch(
                    "kernelagent.agent.regions.model_settings",
                    return_value=model_settings(planner_model="fake"),
                ),
                patch(
                    "kernelagent.agent.decision.bounded_complete",
                    return_value=ModelReply(json.dumps(reply), {}),
                ) as api,
            ):
                args = (Path(tmp), dict(plan, expected_calls=horizon), cuts, [dict(row, gpu_ms=spent)])
                if reason == "visible_feedback":
                    save = trials.save_result

                    def crash(path, data):
                        save(path, data)
                        raise InterruptedError

                    with patch.object(trials, "save_result", crash), self.assertRaises(InterruptedError):
                        regions.choose(*args, [], 144, False)
                trace = []
                action = regions.choose(*args, [], 144, False, trace=trace)
                self.assertEqual(trace[0]["reason"], reason)
                self.assertEqual(api.call_count, int(reason == "visible_feedback"))
                if api.called:
                    self.assertEqual(action, trace[0]["default"])
                    self.assertNotIn("secret", str(api.call_args.args[-1]))
                    self.assertNotIn("hidden", str(api.call_args.args[-1]))
                self.assertEqual(action, regions.choose(*args, [], 144, True))
                if api.called:
                    disabled = dict(args[1], model_limit=0, model=None)
                    local_trace = []
                    self.assertEqual(
                        action,
                        regions.choose(None, disabled, cuts, args[3], [], 144, False, trace=local_trace),
                    )
                    self.assertEqual(local_trace[0]["reason"], "model_budget")
                    api.assert_called_once()

    def test_retested_recipe_must_earn_early_submission(self):
        from kernelagent.agent import regions

        target = dict(route="tile", rows=2, warps=1)
        hint = dict(priority="prefer", config=target)
        plan = dict(
            version=11,
            agent="local",
            shared="public",
            limit=3,
            model_limit=0,
            expected_calls=1000000,
            pilot_ms=0.1,
            timing=dict(rounds=3),
        )
        cuts = dict(
            r=dict(fact=dict(tiles=[2], block=512), program=dict(anchor=0), routes=["triton"], weighted=None)
        )
        for outcome in ("performance_regression", "confirmed_improvement"):
            entry = dict(outcome=outcome, passed=True, baseline_ms=0.1, candidate_ms=0.05, speedup=2)
            trial = dict(action=dict(target, id="r"), candidate="a", gpu_ms=100, entry=entry, local=entry)
            result = regions.choose(
                None, plan, cuts, [trial], [], 144, True, memory=dict(matches={"r": [hint]})
            )
            self.assertEqual(result is None, outcome == "confirmed_improvement")
        # One apparently stable Visible path still leaves room to test a cheap alternative.
        adaptive = dict(plan, version=12, agent="adaptive")
        trace = []
        alternative = regions.choose(None, adaptive, cuts, [trial], [], 144, True, trace=trace)
        self.assertEqual(trace[0]["reason"], "test_alternative_before_submission")
        other = dict(trial, candidate="b", action=alternative)
        self.assertIsNone(regions.choose(None, adaptive, cuts, [trial, other], [], 72, True))
