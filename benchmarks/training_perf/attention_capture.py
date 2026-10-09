"""Capture actual E2B attention inputs/upstream gradients for isolated kernel work."""
import hashlib
import json
from pathlib import Path


def install(output, arithmetic):
    import torch
    from safetensors.torch import save_file
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    original = gemma.eager_attention_forward
    captured = set()
    output = Path(output) / "attention-cases"
    output.mkdir(parents=True)

    def capture(module, query, key, value, attention_mask, **kwargs):
        result = original(module, query, key, value, attention_mask, **kwargs)
        kind = "local" if module.is_sliding else "global"
        if arithmetic.phase != "forward" or kind in captured:
            return result
        captured.add(kind)
        tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in
                   [("query", query), ("key", key), ("value", value), ("output", result[0])]}
        if attention_mask is not None:
            tensors["mask"] = attention_mask.detach().cpu().contiguous()
        metadata = {"kind": kind, "layer": module.layer_idx, "head_dim": module.head_dim,
                    "strides": {name: list(tensor.stride()) for name, tensor in
                                [("query", query), ("key", key), ("value", value), ("output", result[0])]},
                    "groups": module.num_key_value_groups, "sliding_window": module.sliding_window,
                    "scaling": kwargs.get("scaling"), "softcap": kwargs.get("softcap"),
                    "dropout": kwargs.get("dropout", 0), "source": gemma.__file__,
                    "source_sha256": hashlib.sha256(Path(gemma.__file__).read_bytes()).hexdigest(),
                    "scope": "Actual warmup forward and upstream gradient; isolated attention reference gradients must be recomputed because KV can be shared across layers."}

        metadata.update(getattr(arithmetic, "capture_context", {}))

        def gradient_hook(gradient):
            tensors["upstream_gradient"] = gradient.detach().cpu().contiguous()
            save_file(tensors, str(output / f"{kind}.safetensors"))
            (output / f"{kind}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        result[0].register_hook(gradient_hook)
        return result

    gemma.eager_attention_forward = capture
    return lambda: setattr(gemma, "eager_attention_forward", original)
