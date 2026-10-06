"""Inspect the unchanged efficient candidate's dense masks without CUDA or weights."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/EFFICIENTATTENTIONMEMORYCPU1.json"
COMMIT = "cf30153c4c131c8164ee7798e5022d810682e2cb"
URL = f"https://raw.githubusercontent.com/pytorch/pytorch/{COMMIT}/aten/src/ATen/native/transformers/attention.cpp"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    import torch
    import transformers.masking_utils as masks
    import transformers.integrations.sdpa_attention as sdpa
    import transformers.models.gemma4.modeling_gemma4 as gemma
    from torch.distributed.tensor.placement_types import Shard

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("Hide CUDA for this CPU/meta inspection")
    if torch.version.git_version != COMMIT:
        raise RuntimeError("Installed Torch revision differs")
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum

    policy = resum.make_policy(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct", rank=32, alpha=64)
    if not all(parameter.is_meta for parameter in policy.parameters()):
        raise RuntimeError("Policy construction allocated parameter values")
    config = policy.config
    embedding = policy.text_model.embed_tokens.weight
    # Optimistic BF16 parameter-only size from the loader's Shard(0) placements.
    # Excludes trainable adapters, padding, buffers, collectives and all-gathers.
    resident = []
    for rank in range(6):
        count = embedding.numel()
        for parameter in policy.parameters():
            if parameter.requires_grad or parameter is embedding:
                continue
            if parameter.ndim == 0:
                count += parameter.numel()
            else:
                rows, _ = Shard(0)._local_shard_size_and_offset(parameter.shape[0], 6, rank)
                count += rows * (parameter.numel() // parameter.shape[0])
        resident.append(count * 2 / 2**30)
    shapes = []
    for length in (1025, 32768, 65536):
        device = "cpu" if length == 1025 else "meta"
        inputs = torch.empty((1, length, config.hidden_size), dtype=torch.bfloat16, device=device)
        # Packed-sequence detection reads position values: keep this small O(L) tensor on CPU.
        positions = torch.arange(length, device="cpu").unsqueeze(0)
        kwargs = dict(config=config, inputs_embeds=inputs, attention_mask=None,
                      past_key_values=None, position_ids=positions)
        full = masks.create_causal_mask(**kwargs)
        sliding = masks.create_sliding_window_causal_mask(**kwargs)
        if full is not None or sliding.shape != (1, 1, length, length) or sliding.dtype != torch.bool:
            raise RuntimeError("Installed no-padding mask contract differs")
        bias = torch.where(sliding, 0.0, torch.scalar_tensor(float("-inf"), dtype=inputs.dtype, device=device))
        if device == "cpu":
            query = torch.arange(length)[:, None]
            key = torch.arange(length)[None, :]
            expected = (key <= query) & (key > query - config.sliding_window)
            if not torch.equal(sliding[0, 0], expected):
                raise RuntimeError("Real sliding mask differs at the window boundary")
            if not torch.equal(bias == 0, sliding) or not torch.isneginf(bias[~sliding]).all():
                raise RuntimeError("Boolean-to-BF16 bias polarity differs")
        qkv = {}
        for kind in ("full_attention", "sliding_attention"):
            index = config.layer_types.index(kind)
            layer = config.per_layer_config[index]
            q = torch.empty((1, layer.num_attention_heads, length, layer.head_dim), dtype=torch.bfloat16, device="meta")
            k = torch.empty((1, layer.num_key_value_heads, length, layer.head_dim), dtype=torch.bfloat16, device="meta")
            repeated = sdpa.repeat_kv(k, layer.num_attention_heads // layer.num_key_value_heads)
            qkv[kind] = {"query_shape": list(q.shape), "original_kv_shape": list(k.shape),
                         "repeated_kv_shape": list(repeated.shape),
                         "one_query_or_repeated_kv_gib": q.numel() * 2 / 2**30}
        sliding_components = sliding.numel() / 2**30 + bias.numel() * 2 / 2**30 + 3 * qkv["sliding_attention"]["one_query_or_repeated_kv_gib"]
        shapes.append({"length": length, "device": device, "full_mask": None,
                       "sliding_mask_shape": list(sliding.shape), "sliding_mask_strides": list(sliding.stride()),
                       "bool_mask_gib": sliding.numel() / 2**30, "bf16_additive_bias_gib": bias.numel() * 2 / 2**30,
                       "qkv": qkv, "sliding_mask_bias_qkv_gib": sliding_components,
                       "with_optimistic_resident_base_per_rank_gib": [sliding_components + value for value in resident]})
    with urlopen(URL, timeout=30) as response:
        source = response.read()
    text = source.decode()
    for anchor in ("auto attn_mask = convert_boolean_attn_mask(attn_mask_, query_.dtype());",
                   "return at::where(*attn_mask, 0.0, at::scalar_tensor(neg_inf,",
                   "attn_mask.value() = preprocess_mask(attn_mask.value(), query_, key, value);"):
        if anchor not in text:
            raise RuntimeError("Official installed-revision mask conversion differs")
    local = [Path(__file__), Path(masks.__file__), Path(sdpa.__file__), Path(gemma.__file__),
             ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json", ROOT / "benchmarks/resum_training.py",
             LAB / "adapters/qat_train.py", LAB / "adapters/gemma_efficient_attention_v1.py"]
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "CPU/meta source-bound accounting, no checkpoint values, CUDA, kernel launch or model forward",
            "torch_git": COMMIT, "cuda_initialized": torch.cuda.is_initialized(),
            "local_sha256": {str(path.relative_to(ROOT)): sha(path) for path in local},
            "official_source": {"url": URL, "sha256": hashlib.sha256(source).hexdigest()},
            "optimistic_frozen_base_per_rank_gib": resident, "mask_observations": shapes,
            "interpretation": "At 65536, the unchanged efficient wrapper plus installed dense sliding-mask path needs a 4-GiB boolean mask, 8-GiB BF16 bias and three 1-GiB Q/repeated-K/repeated-V tensors while resident base shards remain. The optimistic parameter-only sum exceeds every selected 24-GiB 4090 before output, adapters, buffers, all-gathers or backward. This rules out that unchanged six-rank resident path at 65536, not efficient attention with a changed mask/sharding/offload implementation or universal workstation feasibility. At 32768, this lower bound alone does not exclude the path.",
            "limitations": ["symbolic/source lower bounds, not a measured GPU peak or observed OOM",
                            "no padded or packed-sequence qualification", "no natural policy parity or optimizer gate",
                            "per-rank parameter estimate assumes existing six-way Shard(0), ignored tied embedding and no parameter offload"],
            "failed_cpu_attempt": "All-meta position_ids caused packed-sequence detector Tensor.item failure before artifacts; corrected by O(L) CPU position_ids.",
            "command": "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/efficient_attention_memory_cpu_v1.py --write"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        result = collect()
        with OUT.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        result = json.loads(OUT.read_text())
        if any(sha(ROOT / path) != value for path, value in result["local_sha256"].items()):
            raise RuntimeError("Local source changed after inspection")
    print(json.dumps({"artifact": str(OUT), "sha256": sha(OUT), "cuda_initialized": result["cuda_initialized"],
                      "observations": result["mask_observations"]}))
