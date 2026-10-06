"""CPU fault fixtures for NATURAL0 live identity admission."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import vllm30_v2_natural_live_witness_v1 as witness


INVOCATION = "a" * 32
START = 1_000_000_000_000


def receipt(path: Path, row: dict) -> None:
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    path.chmod(0o600)


def fixture(tmp_path: Path):
    (tmp_path / "imports").mkdir()
    (tmp_path / "resident").mkdir()
    members = {100, 201, 202, 203}
    processes = {pid: {"pid": pid, "start_ticks": pid, "start_time_ns": START,
                       "cgroup": [f"0::{witness.CGROUP}"]} for pid in members}
    compute = {201: witness.UUIDS[0], 202: witness.UUIDS[1], 203: witness.UUIDS[2]}
    props = {"ActiveState": "active", "ControlGroup": witness.CGROUP,
             "InvocationID": INVOCATION, "MainPID": "100"}
    for rank, pid in enumerate((201, 202, 203)):
        boot = f"{rank + 1:016x}"
        common = {"pid": pid, "boot_id": boot, "invocation_id": INVOCATION,
                  "time_ns": START + 1_000_000_000}
        receipt(tmp_path / "imports" / f"activate-{pid}-{boot}.json", {
            **common, "event": "overlay_activated", "vllm_version": witness.VERSION,
            "installed_root": str(witness.VLLM_ROOT.parent.resolve()),
            "staged_root": str(witness.STAGED.resolve()),
            "lab_helper_sha256": witness.LAB_HELPER_PINS})
        relative, installed, staged = witness.PINNED[witness.WORKER_MODULE]
        receipt(tmp_path / "imports" /
                f"import-{pid}-{boot}-{witness.WORKER_MODULE.replace('.', '_')}.json", {
                    **common, "event": "module_imported", "module": witness.WORKER_MODULE,
                    "module_file": str((witness.STAGED / relative).resolve()),
                    "installed_sha256": installed, "staged_sha256": staged,
                    "vllm_version": witness.VERSION})
        receipt(tmp_path / "resident" / f"resident-pp{rank}-{pid}.json", {
            **common, "schema_version": 1,
            "level": "selected_resident_bytes_and_quant_structure", "pp_rank": rank,
            "pp_layers": [20 * rank, 20 * (rank + 1)],
            "model_class": "vllm.model_executor.models.gemma4.Gemma4ForCausalLM",
            "policy_version": "base", "lora_rank_capacity": 32,
            "loaded_lora_adapter_ids": [], "actual_request_lora_checked": False,
            "quant_scheme": "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16.CompressedTensorsWNA16",
            "quant_kernel": "vllm.model_executor.kernels.linear.mixed_precision.marlin.MarlinLinearKernel",
            "packed_dtype": "torch.int32", "scale_dtype": "torch.bfloat16",
            "packed_shape": [10, 10], "scale_shape": [10, 10],
            "selected_tensors": [{"rank": rank}]})
    return props, members, compute, processes


def run(tmp_path: Path, fixture_data):
    props, members, compute, processes = fixture_data
    return witness.attest_pre(properties=props, members=members, compute=compute,
                              processes=processes, artifact=tmp_path, check_local=False)


def test_pre_binds_three_pp_workers(tmp_path):
    data = fixture(tmp_path)
    row = run(tmp_path, data)
    assert row["phase"] == "pre_request"
    assert [worker["pid"] for worker in row["workers"]] == [201, 202, 203]
    assert [worker["gpu_uuid"] for worker in row["workers"]] == list(witness.UUIDS)


def test_pre_rejects_missing_rank(tmp_path):
    data = fixture(tmp_path)
    (tmp_path / "resident/resident-pp1-202.json").unlink()
    with pytest.raises(ValueError, match="resident count"):
        run(tmp_path, data)


def test_pre_rejects_stale_pid_receipt(tmp_path):
    data = fixture(tmp_path)
    data[3][202]["start_time_ns"] = START + 20_000_000_000
    with pytest.raises(ValueError, match="stale/foreign"):
        run(tmp_path, data)


def test_pre_rejects_loaded_lora_drift(tmp_path):
    data = fixture(tmp_path)
    path = tmp_path / "resident/resident-pp2-203.json"
    row = json.loads(path.read_text())
    row["loaded_lora_adapter_ids"] = [1]
    receipt(path, row)
    with pytest.raises(ValueError, match="QAT/base/LoRA"):
        run(tmp_path, data)


def test_pre_rejects_foreign_compute_pid_and_wrong_invocation(tmp_path):
    data = fixture(tmp_path)
    data[2][999] = witness.UUIDS[0]
    with pytest.raises(ValueError, match="missing, foreign"):
        run(tmp_path, data)
    data[2].pop(999)
    data[0]["InvocationID"] = "b" * 32
    with pytest.raises(ValueError, match="stale/foreign"):
        run(tmp_path, data)


def test_pre_rejects_request_already_admitted(tmp_path):
    data = fixture(tmp_path)
    receipt(tmp_path / "resident/request-pp0-201-any.json", {})
    with pytest.raises(ValueError, match="request already admitted"):
        run(tmp_path, data)


def test_local_preflight_and_small_source_pins_cpu():
    pins = witness._local_pins()
    assert pins["preflight"]["sha256"] == witness.EXPECTED_WEIGHT_SHA256
    assert pins["installed"] == witness.VLLM_PINS
    for rank in range(3):
        source, selected = witness._expected_selected(rank)
        assert source["recorded_full_sha256"] == witness.EXPECTED_WEIGHT_SHA256
        assert len(selected) == 3 and all(len(x["sha256"]) == 64 for x in selected)


def request_fixture(tmp_path: Path, data, monkeypatch):
    before = run(tmp_path, data)
    native, external = "opaque-native-7", "chatcmpl-external-9"
    for worker in before["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        path = tmp_path / "resident" / f"request-pp{rank}-{pid}-{witness._sha(native.encode())}.json"
        receipt(path, {"schema_version": 1, "event": "zero_adapter_request_registered",
                       "pid": pid, "boot_id": worker["boot_id"],
                       "invocation_id": INVOCATION, "pp_rank": rank,
                       "native_request_id": native, "policy_version": "base",
                       "lora_request": None, "loaded_lora_adapter_ids": [],
                       "prompt_sha256": witness.PROMPT_SHA, "prompt_token_count": 1302,
                       "resident_receipt_sha256": worker["resident_sha256"]})
    (tmp_path / "capture").mkdir()
    terminal_boot = "f" * 16
    common = {"pid": 100, "boot_id": terminal_boot,
              "invocation_id": INVOCATION, "time_ns": START + 1_000_000_000}
    receipt(tmp_path / "imports" / f"activate-100-{terminal_boot}.json", common)
    module_name = "vllm.v1.engine.output_processor"
    relative, installed, staged = witness.PINNED[module_name]
    receipt(tmp_path / "imports" /
            f"import-100-{terminal_boot}-{module_name.replace('.', '_')}.json", {
                **common, "event": "module_imported", "module": module_name,
                "module_file": str((witness.STAGED / relative).resolve()),
                "installed_sha256": installed, "staged_sha256": staged,
                "vllm_version": witness.VERSION})
    step = {"pid": 203, "native_request_id": native,
            "prompt_sha256": witness.PROMPT_SHA, "sampled_token_id": 7}
    terminal = {"pid": 100, "native_request_id": native, "request_id": external,
                "generated_token_ids": [7]}
    receipt(tmp_path / "capture/worker-one.json", step)
    receipt(tmp_path / "capture/terminal-one.json", terminal)
    body = b'{"model":"fixture"}'
    response = b'{"id":"chatcmpl-external-9"}'
    (tmp_path / "action.request.body").write_bytes(body)
    (tmp_path / "action.response.body").write_bytes(response)
    tokenize = {"model": "fixture-tokenize"}
    token_raw = witness.compact(tokenize)
    ids = list(range(1302))
    token_response = witness.compact({"tokens": ids, "count": 1302})
    (tmp_path / "tokenize.request.body").write_bytes(token_raw)
    (tmp_path / "tokenize.response.body").write_bytes(token_response)
    receipt(tmp_path / "tokenize.http.json", {"status": 200,
            "request_sha256": witness._sha(token_raw),
            "response_sha256": witness._sha(token_response)})
    monkeypatch.setattr(witness, "frozen_requests", lambda: (tokenize, json.loads(body), ids))
    receipt(tmp_path / "action.http.json", {"status": 200,
            "request_sha256": witness._sha(body), "response_sha256": witness._sha(response)})
    result = {"native_request_id": native, "external_request_id": external,
              "generated_token_ids": [7]}
    receipt(tmp_path / "natural_join.json", {"result": result,
            "worker_file": "worker-one.json",
            "worker_sha256": witness._sha((tmp_path / "capture/worker-one.json").read_bytes()),
            "terminal_file": "terminal-one.json",
            "terminal_sha256": witness._sha((tmp_path / "capture/terminal-one.json").read_bytes())})

    def binder(*, steps, terminal, request_body, response, http_status):
        assert steps == [step] and terminal["request_id"] != terminal["native_request_id"]
        assert response["id"] == external and http_status == 200
        return result

    monkeypatch.setattr(witness, "bind_captured_completion", binder)
    now = witness.attest_pre(properties=data[0], members=data[1], compute=data[2],
                             processes=data[3], artifact=tmp_path, check_local=False,
                             require_no_request=False)
    return before, now


def test_post_binds_distinct_internal_external_ids(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    before, now = request_fixture(tmp_path, data, monkeypatch)
    result = witness.attest_post(before=before, now=now, artifact=tmp_path)
    assert result["native_request_id"] == "opaque-native-7"
    assert result["external_request_id"] == "chatcmpl-external-9"
    assert len(result["requests"]) == 3


def test_post_rejects_missing_rank_or_lora_drift(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    before, now = request_fixture(tmp_path, data, monkeypatch)
    path = next((tmp_path / "resident").glob("request-pp1-*.json"))
    path.unlink()
    with pytest.raises(ValueError, match="exactly three"):
        witness.attest_post(before=before, now=now, artifact=tmp_path)
    receipt(path, {"pid": 202, "lora_request": {"id": 1}})
    with pytest.raises(ValueError, match="zero-adapter"):
        witness.attest_post(before=before, now=now, artifact=tmp_path)


def test_post_rejects_foreign_terminal_pid(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    before, now = request_fixture(tmp_path, data, monkeypatch)
    path = tmp_path / "capture/terminal-one.json"
    row = json.loads(path.read_text())
    row["pid"] = 999
    receipt(path, row)
    join_path = tmp_path / "natural_join.json"
    join = json.loads(join_path.read_text())
    join["terminal_sha256"] = witness._sha(path.read_bytes())
    receipt(join_path, join)
    with pytest.raises(ValueError, match="terminal PID"):
        witness.attest_post(before=before, now=now, artifact=tmp_path)
