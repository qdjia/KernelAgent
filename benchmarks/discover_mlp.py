"""Real, pinned SmolLM2 MLP. Expose weights as arguments, no modification to Transformers."""
import argparse
from contextlib import ExitStack
from pathlib import Path

from benchmarks.real_workload import PROMPTS, generate
from kernelagent.benchmarking.pair import execution_lock
from kernelagent.capture.attention_capture import MODEL, REVISION, load_smol
from kernelagent.runtime.inputs import load_entry
from kernelagent.studies.discovery import run, verify
from kernelagent.studies.model_transfer import LAYER

SOURCE = """import torch
import torch.nn.functional as F


class Block(torch.nn.Module):
    def forward(self, hidden, gate, up, down):
        a = F.linear(hidden, gate)
        b = F.linear(hidden, up)
        y = F.silu(a) * b
        return F.linear(y, down)
"""


# The full FP32 post-attention branch, including its residual. Keep the same projections.
BRANCH = SOURCE.replace("hidden, gate, up, down):", """x, weight, gate, up, down):
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden = weight * (x * torch.rsqrt(variance + {epsilon}))""").replace(
    "return F.linear(y, down)", "projected = F.linear(y, down)\n        return x + projected")


def capture(assets, branch):
    import torch

    model, tokenizer, hashes, version = load_smol(assets, REVISION, LAYER, "float32")
    layer = model.model.layers[LAYER]
    mlp = layer.mlp
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    if branch:
        norm = layer.post_attention_layernorm
        weights = (norm.weight, *weights)
    source = BRANCH.format(epsilon=norm.variance_epsilon) if branch else SOURCE
    adapter = load_entry(source, "<adapter>", "Block")().eval()
    rows = {"prefill": [], "decode": []}
    with ExitStack() as hooks:
        hooks.enter_context((norm if branch else mlp).register_forward_pre_hook(
            lambda m, args: inputs.append(args[0])))
        hooks.enter_context((layer if branch else mlp).register_forward_hook(
            lambda m, args, y: outputs.append(y)))
        for prompt in PROMPTS:
            inputs, outputs = [], []
            generate(model, tokenizer, prompt)
            for label, (x, y) in zip(rows, zip(inputs[:2], outputs[:2], strict=True), strict=True):
                args = (x.flatten(0, 1), *weights)
                torch.testing.assert_close(adapter(*args).view_as(y), y, rtol=0, atol=0)
                rows[label].append(args)
    return source, rows, dict(model=MODEL, revision=REVISION, assets=hashes, transformers=version, layer=LAYER,
                      prompts=PROMPTS, attention=model.config._attn_implementation, adapter="bitwise verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--branch", action="store_true", help="include post-attention normalization and skip connection")
    args = parser.parse_args()
    if args.assets:
        import torch
        with torch.no_grad(), execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"):
            source, rows, origin = capture(args.assets, args.branch)
    for phase in ("prefill", "decode"):
        root = args.root/phase
        if args.assets:
            run(root, source, captured=rows[phase], origin=dict(origin, phase=phase))
        print(phase, verify(root))
