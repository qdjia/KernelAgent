"""Bind a reversible model check to a verified trial and its actual inputs."""
from hashlib import sha256

from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime.inputs import packed_tensor
from kernelagent.runtime.trials import verify_check
from kernelagent.studies.model_transfer import verify_logits

PEAK_SCOPE = "process CUDA allocated during pairs including resident weights and checks"


def context_identity(summary, capture, key, scope, diagnostic=None):
    selected = summary["selected"]
    candidate = diagnostic or selected
    trial = next((t for t in summary["attempts"] if t["candidate_id"] == candidate), None)
    if not trial or not trial["correctness"]["visible"]["passed"]:
        raise ValueError("no validated implementation at this call site")
    if not diagnostic and not summary["recommended"]:
        raise ValueError("cannot deploy a rejected implementation")
    index = 1 if scope == "long-prefill" else 0
    task = capture["tasks"][key]
    row = task["rows"][index]
    role = summary["inputs"]["scenarios"][index]
    if row["args"] != role["args"] or sha256(task["source"].encode()).hexdigest() != summary["source_sha256"]:
        raise ValueError("call site differs from frozen input or source")
    sites = [capture["site"]]
    if scope == "expanded-prefill":
        sites.extend(n for n, r in capture["profiles"][key]["regions"].items() if r["routes"] and n not in sites)
    return dict(scope=scope, sites=sites, candidate=candidate, artifact=trial["candidate_sha256"],
                binary=trial["correctness"][role["name"]].get("execution", {}).get("binary"),
                purpose="diagnostic" if diagnostic or len(sites)>1 else "selected",
                capture=fingerprint(capture), request=index, key=key, run_id=summary["run_id"]), trial


def verify_context(outcome, identity, capture, timing):
    key, scope = identity["key"], identity["scope"]
    row = capture["tasks"][key]["rows"][identity["request"]]
    required = {"sites", "binary", "logits", "logits_max_error", "baseline_hash", "candidate_hash",
                "restored_hash", "repeat_hash"}
    if (not required <= outcome.keys() or outcome.get("identity") != identity or outcome.get("restored") is not True
            or outcome.get("tokens") != row["tokens"] or type(outcome.get("peak_allocated")) is not int
            or outcome["peak_allocated"] <= 0):
        raise ValueError("identity, tokens, restoration or memory evidence differs")
    if "schedule" in identity:
        threads, mask = outcome["threads"], outcome["affinity"]
        if (type(threads) is not int or threads <= 0 or type(mask) is not int or mask <= 0
                or (identity["schedule"] == "single") != (mask.bit_count() == 1)
                or outcome["peak_scope"] != PEAK_SCOPE):
            raise ValueError("CPU schedule or allocation scope differs")
    checks = outcome["sites"]
    if (set(checks) != set(identity["sites"]) or
            checks[capture["site"]]["weight"] != sha256(packed_tensor(row["args"][1])).hexdigest() or
            outcome["binary"] != identity["binary"]):
        raise ValueError("unexpected replacement sites")
    for check in checks.values():
        if ("operator" not in check or check["hits"] != 1 or type(check["hits"]) is not int or type(check["fallback"]) is not int
                or check["fallback"] != int(scope == "model-decode")):
            raise ValueError("candidate dispatch not confirmed")
        verify_check(row, check["operator"], timing)
        if not check["operator"]["passed"]:
            raise ValueError("operator mismatch")
    if scope == "layer":
        verify_check(row, outcome["layer"], timing)
        if not outcome["layer"]["passed"]:
            raise ValueError("layer mismatch")
    logit = outcome["logits"]
    dtype = row["input"]["dtype"]
    width = row["input"]["shape"][1] if scope == "layer" else 1
    verify_logits(logit, {k: timing[k] for k in ("rtol", "atol")}, 3, scope, dtype, width)
    # Raw logits precede generation's min_new_tokens EOS suppression.
    step = int(scope == "model-decode")
    if logit["baseline_token"] != row["tokens"][step] and (
            logit["baseline_token"] != 2 or outcome.get("suppression") != dict(eos=2, next_tokens=[row["tokens"][step]]*2)):
        raise ValueError("missing EOS suppression evidence for pinned SmolLM2")
    reference = outcome["baseline_hash"]
    if (outcome["logits_max_error"] != logit["max_abs_error"] or not valid_time(outcome["logits_max_error"])
            or len(bytes.fromhex(reference)) != 32 or outcome["restored_hash"] != reference
            or outcome["repeat_hash"] != outcome["candidate_hash"] or len(bytes.fromhex(outcome["repeat_hash"])) != 32):
        raise ValueError("logits, repeated invocation or restoration evidence differs")


def verify_legacy_context(row, outcome, timing, scope):
    # Historical files have no relative-error witnesses or proof of dispatch.
    error = outcome["logits_max_error"]
    if not valid_time(error) or error > timing["atol"]:
        raise ValueError("legacy record cannot prove relative tolerance without reference values")
    if (outcome["restored"] is not True
            or outcome["tokens"] != row["tokens"] or scope != "layer" and "peak_allocated" not in outcome
            or "peak_allocated" in outcome and (type(outcome["peak_allocated"]) is not int or outcome["peak_allocated"] <= 0)):
        raise ValueError("insufficient legacy diagnostic evidence")
    for output in (("operator", "layer") if scope == "layer" else ("operator",)):
        if output not in outcome:
            raise ValueError(f"missing legacy {output} check")
        verify_check(row, outcome[output], timing)
        if not outcome[output]["passed"]:
            raise ValueError("failed call-site validation")
