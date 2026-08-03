"""Measured evidence for the zero-copy shared-weights claim.

One 4-bit weight buffer serves three roles: rollout policy (base + LoRA live),
trainer base (frozen), GRPO reference (base + LoRA scale 0). This probe records
memory at each phase, then loads a literal second model copy — the counterfactual
a two-engine (separate rollout/learner) design pays on every GPU stack.

Usage: uv run python benchmarks/zero_copy_probe.py [qwen3-1.7b]
"""

import json
import sys

import mlx.core as mx
from mlx.utils import tree_flatten

from smelt.trainer import MODELS, TrainConfig, adapter_disabled, load_model, sequence_logprobs

GB = 1024**3


def snap(tag: str, phases: list) -> None:
    phases.append(
        {
            "tag": tag,
            "active_gb": round(mx.get_active_memory() / GB, 3),
            "peak_gb": round(mx.get_peak_memory() / GB, 3),
        }
    )


def main(model_key: str = "qwen3-1.7b") -> None:
    phases = []
    model, _tok = load_model(TrainConfig(model=model_key))
    mx.eval(model.parameters())
    trainable = sum(v.nbytes for _, v in tree_flatten(model.trainable_parameters()))
    total = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    snap("base+lora_loaded", phases)

    x = mx.random.randint(0, 1000, (2, 256))
    mx.eval(sequence_logprobs(model, x))
    snap("policy_forward", phases)

    with adapter_disabled(model):
        ref = sequence_logprobs(model, x)
        mx.eval(ref)  # must eval inside: scales are baked into the graph at build time
    snap("reference_forward", phases)  # claim: no weight-sized growth vs policy_forward

    from mlx_lm import load as hf_load

    second, _ = hf_load(MODELS[model_key])
    mx.eval(second.parameters())
    snap("second_copy_loaded", phases)  # counterfactual: what a two-engine design pays

    print(
        json.dumps(
            {
                "model": model_key,
                "frozen_weights_gb": round((total - trainable) / GB, 3),
                "lora_trainable_mb": round(trainable / 1024**2, 2),
                "phases": phases,
                "counterfactual_delta_gb": round(
                    phases[-1]["active_gb"] - phases[-2]["active_gb"], 3
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:2])
