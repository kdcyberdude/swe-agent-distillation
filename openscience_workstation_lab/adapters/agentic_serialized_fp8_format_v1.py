"""CPU-only format check. Never converts the real checkpoint's tensor data."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import torch
from compressed_tensors.compressors.naive_quantized.base import FloatQuantizationCompressor
from compressed_tensors.quantization import preset_name_to_scheme
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "openscience_workstation_lab/configs/agentic_serialized_fp8_format_v1.json"
EXPECTED_REVISION = "2173ae2effcf4237ac75bb802ad150fba2e447f2"
EXPECTED_HASH_FILES = {
    "config.json", "model.safetensors.index.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
    "processor_config.json", "generation_config.json",
}


def verify_source(config: dict, root: Path = ROOT) -> Path:
    if config.get("schema") != "agentic_serialized_fp8_format_v1" or config.get("real_conversion_permitted") is not False:
        raise ValueError("unapproved format configuration")
    if config.get("source_root") != "models/agentic-27b" or config.get("scheme") != "FP8_DYNAMIC" or config.get("format") != "float-quantized":
        raise ValueError("unexpected source or quantization scheme")
    if config.get("source_model") != "opencsg/Agentic-27B" or config.get("source_revision") != EXPECTED_REVISION:
        raise ValueError("unexpected source model or revision")
    if set(config.get("source_sha256", {})) != EXPECTED_HASH_FILES:
        raise ValueError("incomplete source hash set")
    if config.get("excluded_exact") != ["lm_head.weight", "model.language_model.embed_tokens.weight"] or config.get("excluded_prefixes") != ["model.visual.", "model.language_model.layers.*.linear_attn."]:
        raise ValueError("unexpected quantization exclusions")
    model = root / config["source_root"]
    revision = (model / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != config["source_revision"]:
        raise ValueError("source revision mismatch")
    for name, expected in config["source_sha256"].items():
        actual = hashlib.sha256((model / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"source hash mismatch: {name}")
    architecture = json.loads((model / "config.json").read_text())["architectures"]
    if architecture != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("source architecture mismatch")
    return model


def classify(name: str, meta: dict) -> str:
    if name in {"lm_head.weight", "model.language_model.embed_tokens.weight"}:
        return "exempt_head_embedding"
    if name.startswith("model.visual."):
        return "exempt_vision"
    if ".linear_attn." in name:
        return "exempt_gdn"
    if name.startswith("model.language_model.layers.") and name.endswith(".weight") and len(meta["shape"]) == 2:
        return "candidate_text_linear"
    return "exempt_other"


def audit_headers(model: Path) -> dict:
    index = json.loads((model / "model.safetensors.index.json").read_text())
    expected = index["weight_map"]
    counts, sizes, seen = {}, {}, set()
    for shard in sorted(model.glob("model-*.safetensors")):
        with shard.open("rb") as stream:
            header_length = struct.unpack("<Q", stream.read(8))[0]
            if header_length > 16_000_000:
                raise ValueError("oversized safetensors header")
            header = json.loads(stream.read(header_length))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name in seen or expected.get(name) != shard.name:
                raise ValueError(f"index/header mismatch: {name}")
            seen.add(name)
            category = classify(name, meta)
            if meta["dtype"] != "BF16":
                raise ValueError(f"unexpected source dtype: {name}")
            counts[category] = counts.get(category, 0) + 1
            sizes[category] = sizes.get(category, 0) + meta["data_offsets"][1] - meta["data_offsets"][0]
    if seen != set(expected) or sum(sizes.values()) != index["metadata"]["total_size"]:
        raise ValueError("incomplete source index/header inventory")
    return {"counts": counts, "bytes": sizes, "total_bytes": sum(sizes.values())}


def fixture_roundtrip() -> dict:
    """Write only 8 synthetic BF16 values, then load their FP8 tensor/scale."""
    scheme = preset_name_to_scheme("FP8_DYNAMIC", ["Linear"])
    weights = torch.tensor([[0.0, 1.0, -2.0, 4.0], [0.5, -1.0, 2.0, -4.0]], dtype=torch.bfloat16)
    scale = (weights.float().abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    compressed = FloatQuantizationCompressor.compress({"weight": weights, "weight_scale": scale}, scheme)
    if compressed["weight"].dtype != torch.float8_e4m3fn or compressed["weight_scale"].shape != (2, 1):
        raise ValueError("unexpected FP8 fixture layout")
    with tempfile.TemporaryDirectory(prefix="agentic-fp8-format-") as temp:
        path = Path(temp) / "fixture.safetensors"
        save_file({"layer.weight": compressed["weight"], "layer.weight_scale": compressed["weight_scale"]}, path)
        loaded = load_file(path)
    local = {key.removeprefix("layer."): value for key, value in loaded.items()}
    if not torch.equal(local["weight"].view(torch.uint8), compressed["weight"].view(torch.uint8)):
        raise ValueError("FP8 bytes changed on reload")
    if not torch.equal(local["weight_scale"], compressed["weight_scale"]):
        raise ValueError("FP8 scales changed on reload")
    reconstructed = FloatQuantizationCompressor.decompress(local, scheme)["weight"]
    expected = compressed["weight"].float() * scale
    if not torch.allclose(reconstructed.float(), expected, atol=1e-6, rtol=0):
        raise ValueError("FP8 fixture reconstruction mismatch")
    return {"dtype": str(local["weight"].dtype), "weight_shape": list(local["weight"].shape),
            "scale_shape": list(local["weight_scale"].shape),
            "max_abs_quant_error": float((reconstructed.float() - weights.float()).abs().max())}


def validate_loader_config() -> dict:
    # Installed vLLM parser and target/ignore logic; no GPU kernel or full model load.
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    group = preset_name_to_scheme("FP8_DYNAMIC", ["Linear"]).model_dump(mode="json")
    config = CompressedTensorsConfig.from_config({
        "quant_method": "compressed-tensors", "format": "float-quantized",
        "config_groups": {"group_0": group},
        "ignore": ["lm_head", "re:.*visual.*", "re:.*linear_attn.*"],
    })
    cases = {
        "model.language_model.layers.0.mlp.up_proj": True,
        "model.language_model.layers.0.linear_attn.in_proj_qkv": False,
        "model.visual.blocks.0.attn.qkv": False,
        "lm_head": False,
    }
    for name, expected in cases.items():
        matched = config.get_scheme_dict(torch.nn.Linear(4, 2), name) is not None
        if matched != expected:
            raise ValueError(f"vLLM target selection mismatch: {name}")
    selected = config.get_scheme_dict(torch.nn.Linear(4, 2), next(iter(cases)))
    if selected["weights"].strategy != "channel" or selected["input_activations"].strategy != "token" or not selected["input_activations"].dynamic:
        raise ValueError("vLLM FP8 objective mismatch")
    return {"format": config.quant_format, "selected": [name for name, expected in cases.items() if expected],
            "excluded": [name for name, expected in cases.items() if not expected]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    model = verify_source(config)
    print(json.dumps({"source": audit_headers(model), "fixture": fixture_roundtrip(),
                      "loader": validate_loader_config()}, sort_keys=True))


if __name__ == "__main__":
    main()
