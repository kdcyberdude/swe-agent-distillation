"""CPU fixture checks for the fail-closed v2 first-call freezer."""

import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest


PATH = Path(__file__).resolve().parents[1] / "adapters/freeze_v2_case_inputs.py"
SPEC = importlib.util.spec_from_file_location("freeze_v2_case_inputs", PATH)
FREEZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FREEZER)


def test_first_prompt_matches_existing_agent_template():
    task = next(json.loads(line) for line in FREEZER.TASKS.open()
                if json.loads(line)["instance_id"] == "fastapi_14301")
    messages = FREEZER.first_messages(task)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert task["problem_statement"] in messages[1]["content"]
    assert "/workspace" in messages[1]["content"]
    assert "/testbed" not in messages[1]["content"]


def test_renderer_reproduces_archived_real_first_call():
    task = next(json.loads(line) for line in FREEZER.TASKS.open()
                if json.loads(line)["instance_id"] == "rich_3067")
    archive = (FREEZER.LAB / "experiments/R0SMOKE/group/attempt_00_seed_2026092800"
               / "context_requests.jsonl")
    archived = json.loads(archive.open().readline())
    assert FREEZER.first_messages(task) == archived["messages"]


def test_finalize_requires_exact_saved_tokenize_exchanges():
    pending = {"status": "awaiting_exact_server_tokenize",
               "cases": [{"case_id": case_id, "tokenize_request": {"model": "fixture"},
                          "output_limits": {"max_tokens": 128}, "prompt_token_ids": None}
                         for case_id in FREEZER.IDS]}
    identity = {"attestation_level": "process_and_configuration_only",
                "loaded_bytes_verified": False, "base_url": "http://127.0.0.1:8021/v1",
                "served_alias": FREEZER.MODEL.name, "logprobs_mode": "raw_logprobs",
                "server_config_sha256": "a" * 64, "vllm_source_sha256": {"a.py": "b" * 64},
                "gpu_workers": {"123": "GPU-fixture"},
                "processes": [{"pid": 123, "start_ticks": 456, "cmdline_sha256": "c" * 64}],
                "unit": "fixture.service",
                "models_response": {"data": [{"id": FREEZER.MODEL.name,
                                               "root": str(FREEZER.MODEL),
                                               "max_model_len": 65536}]}}
    endpoint = "http://127.0.0.1:8021/tokenize"
    exchanges = [{"case_id": case_id, "method": "POST", "url": endpoint,
                  "request_body": json.dumps({"model": "fixture"}),
                  "http_status": 200,
                  "response_body": json.dumps({"count": 3, "tokens": [2, 105, 107],
                                               "max_model_len": 65536})}
                 for case_id in FREEZER.IDS]
    receipt = {"base_url": identity["base_url"], "endpoint": endpoint,
               "captured_utc": "2026-09-28T18:00:00Z",
               "server_identity_before": identity, "server_identity_after": copy.deepcopy(identity),
               "model_source_sha256": FREEZER.MODEL_SHA, "exchanges": exchanges}
    freeze = lambda document: FREEZER.finalize(copy.deepcopy(pending), document,
                                                pending_sha256="d" * 64,
                                                capture_sha256="e" * 64)
    with patch.object(FREEZER, "prepare", return_value=copy.deepcopy(pending)):
        frozen = freeze(receipt)
        assert frozen["status"] == "frozen_before_sampling"
        assert frozen["optimizer_or_generation_admission"] is False
        assert frozen["pending_manifest_sha256"] == "d" * 64
        assert frozen["tokenize_capture_file_sha256"] == "e" * 64
        assert all(case["prompt_token_ids"] == [2, 105, 107] for case in frozen["cases"])
        bad = copy.deepcopy(receipt)
        bad["exchanges"][1]["response_body"] = json.dumps(
            {"count": 2, "tokens": [2, 105, 107], "max_model_len": 65536})
        with pytest.raises(ValueError, match="matching count"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["exchanges"][0]["request_body"] = json.dumps({"messages": "changed"})
        with pytest.raises(ValueError, match="request differs"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["exchanges"][1]["response_body"] = json.dumps(
            {"count": 3, "tokens": [2, 105, 108], "max_model_len": 65536})
        with pytest.raises(ValueError, match="same prompt IDs"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["server_identity_after"]["gpu_workers"] = {"999": "GPU-fixture"}
        with pytest.raises(ValueError, match="changed"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["exchanges"][0]["http_status"] = 500
        with pytest.raises(ValueError, match="HTTP 200"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["exchanges"][0]["response_body"] = json.dumps(
            {"count": 3, "tokens": [2, 105, 107]})
        with pytest.raises(ValueError, match="matching count"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["server_identity_after"]["server_config_sha256"] = "f" * 64
        with pytest.raises(ValueError, match="changed"):
            freeze(bad)
        bad = copy.deepcopy(receipt)
        bad["exchanges"][0]["response_body"] = json.dumps(
            {"count": 32769, "tokens": [2] * 32769, "max_model_len": 65536})
        with pytest.raises(ValueError, match="exact integer IDs"):
            freeze(bad)


def test_exclusive_final_write_preserves_pending(tmp_path):
    pending = tmp_path / "manifest.json"
    final = tmp_path / "manifest.final.json"
    FREEZER.write_exclusive(pending, {"status": "pending"})
    digest = FREEZER.sha(pending)
    FREEZER.write_exclusive(final, {"status": "frozen"})
    assert FREEZER.sha(pending) == digest
    with pytest.raises(FileExistsError):
        FREEZER.write_exclusive(final, {"status": "replaced"})
    assert json.loads(final.read_text())["status"] == "frozen"
