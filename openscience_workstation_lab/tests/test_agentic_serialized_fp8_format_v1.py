import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "openscience_workstation_lab/adapters/agentic_serialized_fp8_format_v1.py"
SPEC = importlib.util.spec_from_file_location("agentic_serialized_fp8_format_v1", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CONFIG = json.loads(MODULE.CONFIG.read_text())


def test_source_and_headers_only():
    model = MODULE.verify_source(CONFIG)
    inventory = MODULE.audit_headers(model)
    assert inventory["total_bytes"] == 54_713_457_120
    assert inventory["counts"]["candidate_text_linear"] == 256
    assert inventory["bytes"]["exempt_gdn"] == 11_124_102_144


def test_fixture_export_reload_and_vllm_mapping():
    # Run the installed vLLM probe in the exact benchmark interpreter, not
    # whichever Python owns the test runner.
    result = subprocess.run([str(ROOT / "benchmarks/.venv/bin/python"), str(SOURCE)],
                            check=True, capture_output=True, text=True)
    receipt = json.loads(result.stdout)
    fixture = receipt["fixture"]
    assert fixture["dtype"] == "torch.float8_e4m3fn"
    assert fixture["scale_shape"] == [2, 1]
    assert fixture["max_abs_quant_error"] == 0.0
    mapping = receipt["loader"]
    assert len(mapping["selected"]) == 1
    assert len(mapping["excluded"]) == 3


@pytest.mark.parametrize("change", ["revision", "config_hash", "template_hash", "tokenizer_hash", "scope", "conversion"])
def test_provenance_and_scope_fail_closed(change):
    config = copy.deepcopy(CONFIG)
    if change == "revision":
        config["source_revision"] = "0" * 40
    elif change == "config_hash":
        config["source_sha256"]["config.json"] = "0" * 64
    elif change == "template_hash":
        config["source_sha256"]["chat_template.jinja"] = "0" * 64
    elif change == "tokenizer_hash":
        config["source_sha256"]["tokenizer.json"] = "0" * 64
    elif change == "scope":
        config["excluded_prefixes"] = []
    else:
        config["real_conversion_permitted"] = True
    with pytest.raises(ValueError):
        MODULE.verify_source(config)


def test_header_index_tamper_rejected(tmp_path):
    # A changed index is rejected before any shard opens.
    config = copy.deepcopy(CONFIG)
    config["source_root"] = "models/agentic-27b"
    config["source_sha256"]["model.safetensors.index.json"] = "0" * 64
    with pytest.raises(ValueError, match="index"):
        MODULE.verify_source(config)


def test_classification_keeps_gdn_and_vision_bf16():
    meta = {"shape": [8, 8]}
    assert MODULE.classify("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", meta) == "exempt_gdn"
    assert MODULE.classify("model.visual.blocks.0.attn.qkv.weight", meta) == "exempt_vision"
    assert MODULE.classify("model.language_model.layers.0.mlp.up_proj.weight", meta) == "candidate_text_linear"
