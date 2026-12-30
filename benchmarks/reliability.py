"""Paired timing audit using sealed implementations from the public six-arm study."""

import subprocess
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from kernelagent.agent.discovery import GPU, TIMING
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.benchmarking.reliability import POLICY, calibrate, compare
from kernelagent.runtime import program
from kernelagent.runtime.inputs import inputs_for
from kernelagent.runtime.trials import cached, read_checkpoint, sysinfo


def telemetry():
    query = "temperature.gpu,clocks.sm,power.draw,utilization.gpu"
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return dict(zip(query.split(","), output.stdout.strip().split(","))) if not output.returncode else None


def diagnostic(root, index, live=False):
    block = root / str(index)
    results = {}
    if live:
        import torch

        start = perf_counter()
        torch.cuda.init()
        init = 1000 * (perf_counter() - start)
    with ZipFile(Path(__file__).parents[1] / "portfolio/adaptive.zip") as archive:
        import json

        for name in ("energy", "wider", "rms"):
            path = block / name
            prefix = name + "/combined/"
            plan = json.loads(archive.read(prefix + "plan.json"))["result"]
            trials = json.loads(archive.read(prefix + "region.json"))["result"]["trials"]
            spec = dict(entry=plan["entry"], module=False)
            files = ["original.py", *[t["id"] + "/experiment.py" for t in trials[: 2 if name == "energy" else 1]]]
            codes = [archive.read(prefix + f).decode() for f in files]
            for i, code in enumerate(codes):
                program.artifact(path / f"{i}.py", code, not live)
            if live:
                args = inputs_for(plan["origin"]["scenarios"][0])[0]
                if program.metadata(args) != plan["inputs"]["visible"] or sysinfo() != plan["runtime"]:
                    raise ValueError("changed diagnostic environment or sample")
                funcs = [program.entry(path / f"{i}.py", spec) for i in range(len(files))]
            plan = dict(plan, diagnostic=index, policy=POLICY, codes=list(map(fingerprint, codes)))
            key = fingerprint(plan)

            def prepare():
                first = []
                for fn in funcs:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    fn(*args)
                    torch.cuda.synchronize()
                    first.append((perf_counter() - start) * 1000)
                return dict(first_ms=first, init_ms=init, before=telemetry())

            receipt = path / "start.json"
            info = cached(receipt, key, prepare)[0] if live else read_checkpoint(receipt, key)
            pilot = calibrate(path, plan, (funcs[0], args) if live else None)
            rows = {}
            for test, a, b in [("self", 1, 1), ("gain", 0, 1)] + ([("revision", 1, 2)] if name == "energy" else []):
                for method in ("old", "new") if index % 2 else ("new", "old"):
                    legacy = method == "old"
                    timing = TIMING if legacy else dict(TIMING, block_size=pilot["block"])
                    current = (funcs[a], funcs[b], args) if live else None
                    row = compare(
                        path / test / method,
                        dict(plan, timing=timing),
                        "visible",
                        plan["codes"][a],
                        plan["codes"][b],
                        current,
                        legacy=legacy,
                    )
                    rows[test + "-" + method] = row
                    print(
                        index,
                        name,
                        test,
                        method,
                        timing["block_size"],
                        row["outcome"],
                        round(row["gpu_ms"]),
                        flush=True,
                    )
            end = path / "end.json"
            after = cached(end, key, telemetry)[0] if live else read_checkpoint(end, key)
            results[name] = dict(info=info, after=after, pilot=pilot, rows=rows)
    if live:
        cached(block / "digest.json", fingerprint(results), lambda: fingerprint(results))
    if read_checkpoint(block / "digest.json", fingerprint(results)) != fingerprint(results):
        raise ValueError("changed measurement audit")
    return results


def audit_process(path, index):
    import torch

    with torch.no_grad(), execution_lock(GPU):
        diagnostic(path, index, True)


def audit_summary(root, runs):
    from collections import Counter

    audits = [diagnostic(root, i) for i in range(1, runs + 1)]
    for mode in ("old", "new"):
        groups = {}
        for audit in audits:
            for name, t in audit.items():
                for label, row in t["rows"].items():
                    if label.endswith(mode):
                        groups.setdefault((name, label), []).append(row)
        rows = [r for group in groups.values() for r in group]
        controls = [r for (_, label), rows_ in groups.items() if label.startswith("self") for r in rows_]
        print("self false wins", sum(r["outcome"] in ("passed","confirmed_improvement") for r in controls),
              "of",len(controls))
        print(
            mode,
            Counter(r["outcome"] for r in rows),
            "consistent",
            sum(len({r["outcome"] for r in group}) == 1 for group in groups.values()),
            len(groups),
            "pairs ms",
            sum(r["gpu_ms"] for r in rows),
            "retry ms",
            sum(r["retry_ms"] for r in rows),
        )
    print("pilot ms", sum(t["pilot"]["gpu_ms"] for audit in audits for t in audit.values()))
