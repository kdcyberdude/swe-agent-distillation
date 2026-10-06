"""CPU-only structural and checksum check for the Q0O2 vLLM LoRA export.

This checks disk compatibility, not a running worker's loaded weights or output.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
ADAPTER = ROOT / "grpo_workstation_lab/experiments/Q0O2/checkpoint"
PREFIX = "base_model.model.model.language_model.layers."
SOURCE_SHA = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
CONFIG_SHA = "b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_shapes(text_config: dict, rank: int) -> dict[str, tuple[int, int]]:
    expected = {}
    hidden = text_config["hidden_size"]
    for layer, layer_type in enumerate(text_config["layer_types"]):
        full = layer_type == "full_attention"
        assert full or layer_type == "sliding_attention"
        head_dim = text_config["global_head_dim"] if full else text_config["head_dim"]
        q_width = text_config["num_attention_heads"] * head_dim
        kv_heads = (text_config["num_global_key_value_heads"] if full and
                    text_config["attention_k_eq_v"] else text_config["num_key_value_heads"])
        modules = {"q_proj": q_width}
        if not (full and text_config["attention_k_eq_v"]):
            modules["v_proj"] = kv_heads * head_dim
        for module, width in modules.items():
            stem = f"{PREFIX}{layer}.self_attn.{module}.lora_"
            expected[stem + "A.weight"] = (rank, hidden)
            expected[stem + "B.weight"] = (width, rank)
    return expected


def check(base: Path = BASE, adapter: Path = ADAPTER) -> dict:
    config_path = base / "config.json"
    if sha256(config_path) != CONFIG_SHA:
        raise ValueError("Base config SHA256 mismatch")
    archived = (ROOT / "grpo_workstation_lab/inventory/model_safetensors.sha256").read_text().split()
    if archived != [SOURCE_SHA, "models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors"]:
        raise ValueError("Archived base SHA256 claim mismatch")
    if (base / "model.safetensors").stat().st_size != 23_265_352_448:
        raise ValueError("Base file size mismatch")
    settings = json.loads((adapter / "adapter_config.json").read_text())
    if (Path(settings["base_model_name_or_path"]).resolve() != BASE.resolve() or
            settings["r"] != 32 or settings["lora_alpha"] != 64 or
            set(settings["target_modules"]) != {"q_proj", "v_proj"} or
            settings["bias"] != "none" or settings["peft_type"] != "LORA"):
        raise ValueError("Unexpected PEFT adapter configuration")
    shapes = expected_shapes(json.loads(config_path.read_text())["text_config"], 32)
    file_path = adapter / "adapter_model.safetensors"
    manifest = json.loads((adapter / "adapter_manifest.json").read_text())
    file_sha = sha256(file_path)
    if file_sha != manifest["safetensors_file_sha256"]:
        raise ValueError("Adapter file SHA256 mismatch")
    digest = hashlib.sha256()
    nonzero_tensors = 0
    nonzero_elements = 0
    with safe_open(file_path, framework="pt", device="cpu") as reader:
        actual_keys = set(reader.keys())
        if actual_keys != set(shapes):
            raise ValueError(f"Adapter keys differ: missing={sorted(set(shapes)-actual_keys)}, "
                             f"extra={sorted(actual_keys-set(shapes))}")
        for name in sorted(actual_keys):
            tensor = reader.get_tensor(name)
            if tuple(tensor.shape) != shapes[name] or tensor.dtype != torch.float32:
                raise ValueError(f"Unexpected adapter tensor shape/dtype: {name}")
            if not bool(tensor.isfinite().all()):
                raise ValueError(f"Nonfinite adapter tensor: {name}")
            count = int(tensor.count_nonzero())
            nonzero_tensors += count > 0
            nonzero_elements += count
            digest.update(name.encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    if digest.hexdigest() != manifest["tensor_sha256"]:
        raise ValueError("Adapter tensor SHA256 mismatch")
    if nonzero_tensors == 0:
        raise ValueError("Adapter has no nonzero tensors")
    return {"disk_format_check": "pass", "base_sha256_archived_not_rehashed": SOURCE_SHA,
            "base_config_sha256": CONFIG_SHA, "adapter_file_sha256": file_sha,
            "adapter_tensor_sha256": digest.hexdigest(), "tensor_count": len(shapes),
            "nonzero_tensor_count": nonzero_tensors,
            "nonzero_element_count": nonzero_elements,
            "rank": 32, "alpha": 64, "vllm_runtime_mapping": "model.language_model -> model; q/v -> packed qkv_proj"}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
