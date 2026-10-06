"""CPU checks for the prospective rich_3882 post-tool input freezer."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from jinja2 import StrictUndefined, Template
import yaml


PATH = Path(__file__).resolve().parents[1] / "adapters/freeze_v2_posttool_inputs.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location("freeze_v2_posttool_inputs", PATH)
FREEZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FREEZER)


def fixture_case(case_id=FREEZER.IDS[0]):
    task = next(json.loads(line) for line in FREEZER.TASKS.open()
                if json.loads(line)["instance_id"] == "rich_3882")
    initial = FREEZER.first_messages(task)
    selected = {row["case_id"]: row for row in json.loads(FREEZER.CONTRACT.read_text())
                ["fixed_case_selection"]["cases"]}
    call = {"id": "call_original_01", "type": "function",
            "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}
    assistant = {"role": "assistant", "content": "inspect repository",
                 "tool_calls": [call], "extra": {"actions": [{"command": "pwd",
                                                          "tool_call_id": call["id"]}]}}
    execution = {"tool_call_id": call["id"], "command": "pwd", "completed": True,
                 "output": "/workspace\n", "returncode": 0, "exception_info": None}
    template = yaml.safe_load(FREEZER.CONFIG.read_text())["model"]["observation_template"]
    observation = {"role": "tool", "tool_call_id": call["id"],
                   "content": Template(template, undefined=StrictUndefined).render(output=execution),
                   "extra": {"raw_output": execution["output"], "returncode": 0}}
    history = initial + [assistant, observation]
    prepared = [{k: v for k, v in item.items() if k != "extra"} for item in history]
    first_message = prepared[2]
    first = {"completed": True, "request_messages": initial,
             "response_message": first_message, "generated_token_ids": [10, 11],
             "request_body": json.dumps({"model": FREEZER.MODEL.name, "messages": initial,
                                         "tools": [FREEZER.bash_tool()]}),
             "response_body": json.dumps({"choices": [{"message": first_message,
                                                         "token_ids": [10, 11]}]})}
    capture = {"case_id": case_id, "seed": selected[case_id]["seed"],
               "task_number": 6, "instance_id": "rich_3882", "snapshot_sha256": "a" * 64,
               "task_reset_identifier": "reset-1", "clean_reset": True,
               "verifier_internals_exposed": False, "reference_solution_exposed": False,
               "agent_messages_before_second_call": history,
               "first_actor_exchange": first, "tool_execution": execution,
               "second_call_request_messages": prepared,
               "second_call_tokenize_request": {"model": FREEZER.MODEL.name,
                                               "messages": prepared,
                                               "tools": [FREEZER.bash_tool()]}}
    return capture, selected, initial


def test_original_action_observation_and_ids_are_preserved():
    capture, selected, initial = fixture_case()
    case = FREEZER._case(capture, selected, initial, "a" * 64)
    assert case["agent_messages_before_second_call"][-1]["tool_call_id"] == "call_original_01"
    assert case["tokenize_request"]["messages"][-1]["content"] == capture[
        "agent_messages_before_second_call"][-1]["content"]
    assert case["first_actor_exchange"]["generated_token_ids"] == [10, 11]
    for field, replacement in (("seed", 0), ("clean_reset", False),
                               ("verifier_internals_exposed", True),
                               ("task_reset_identifier", "")):
        bad = copy.deepcopy(capture)
        bad[field] = replacement
        with pytest.raises(ValueError):
            FREEZER._case(bad, selected, initial, "a" * 64)
    bad = copy.deepcopy(capture)
    bad["agent_messages_before_second_call"][-1]["tool_call_id"] = "substituted"
    with pytest.raises(ValueError, match="ID mismatch"):
        FREEZER._case(bad, selected, initial, "a" * 64)
    bad = copy.deepcopy(capture)
    bad["agent_messages_before_second_call"][-1]["content"] = "invented observation"
    with pytest.raises(ValueError, match="observation text"):
        FREEZER._case(bad, selected, initial, "a" * 64)
    bad = copy.deepcopy(capture)
    bad["first_actor_exchange"]["generated_token_ids"] = [12]
    with pytest.raises(ValueError, match="generated IDs"):
        FREEZER._case(bad, selected, initial, "a" * 64)


def test_boundary_fails_closed_below_1025_ids():
    capture, selected, initial = fixture_case(FREEZER.IDS[1])
    case = FREEZER._case(capture, selected, initial, "a" * 64)
    first_case = copy.deepcopy(case)
    first_case["case_id"] = FREEZER.IDS[0]
    pending = {"status": "awaiting_exact_server_tokenize",
               "optimizer_or_generation_admission": False,
               "cases": [first_case, case]}
    receipt = {"endpoint": "http://127.0.0.1:8021/tokenize",
               "captured_utc": "2026-09-28T18:00:00Z",
               "exchanges": [{"case_id": id_, "method": "POST",
                              "url": "http://127.0.0.1:8021/tokenize",
                              "request_body": json.dumps(case["tokenize_request"]),
                              "http_status": 200,
                              "response_body": json.dumps({"count": count,
                                                           "tokens": [2] * count,
                                                           "max_model_len": 65536})}
                             for id_, count in ((FREEZER.IDS[0], 1024),
                                                (FREEZER.IDS[1], 1024))]}
    with patch.object(FREEZER, "prepare", return_value=pending), patch.object(
            FREEZER, "validate_receipt", return_value=(receipt["exchanges"], {"status": "stable"})):
        with pytest.raises(ValueError, match="below 1025"):
            FREEZER.finalize(pending, receipt, capture_path=Path("fixture"),
                             pending_sha256="a" * 64, receipt_sha256="b" * 64)
        receipt["exchanges"][1]["response_body"] = json.dumps(
            {"count": 1025, "tokens": [2] * 1025, "max_model_len": 65536})
        frozen = FREEZER.finalize(pending, receipt, capture_path=Path("fixture"),
                                  pending_sha256="a" * 64, receipt_sha256="b" * 64)
    assert frozen["status"] == "frozen_before_sampling"
    assert frozen["optimizer_or_generation_admission"] is False
    assert len(frozen["cases"][1]["prompt_token_ids"]) == 1025
