"""CPU-only frozen NATURAL3 control and source closure tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUT = LAB / "experiments/VLLM30V2NATURAL3"
sys.path.insert(0, str(LAB / "adapters"))
import vllm30_v2_natural3_resident_launcher_v1 as launcher
import vllm30_v2_natural3_live_witness_v1 as witness
import vllm30_v2_natural3_actor_admission_v1 as admission


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_model_and_context_dry_plan_is_pinned():
    row = launcher.plan()
    assert row["experiment_id"] == "VLLM30V2NATURAL3"
    assert row["context_total_configured_tokens"] == 65536
    assert row["input_ceiling_tokens"] == row["output_ceiling_tokens"] == 32768
    assert row["generation_or_context_qualification"] is False
    assert row["adapter_state"] == "none_loaded; rank_32_serving_cap_only"
    assert row["max_zmq_socket_path_bytes"] <= 107
    assert row["environment"]["TMPDIR"] == row["environment"]["VLLM_RPC_BASE_PATH"]
    assert row["environment"]["CUDA_VISIBLE_DEVICES"] == "0,1,5"
    assert "activation_site_v4" in row["environment"]["PYTHONPATH"]
    assert row["argv"][2] == str(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct")
    assert row["source_sha256"]["benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py"] == sha(ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py")


def test_actor_plan_and_live_gates_close_without_prior_id():
    plan = json.loads((OUT / "actor_control_plan.json").read_text())
    gates = json.loads((OUT / "live_gates_plan.json").read_text())
    assert sha(OUT / "actor_control_plan.json") == witness.ACTOR_PLAN_SHA == admission.ACTOR_PLAN_SHA
    assert plan["resident_promotion_cutoff_seconds"] == 300
    assert plan["admit_if_server_elapsed_seconds_at_most"] == 500
    assert plan["actor_start_grace_seconds_max"] == 30
    assert plan["post_attestation_grace_seconds_max"] == 30
    assert plan["all_pp_native_finish_required"] is True
    assert plan["actor_runtime_seconds_max"] == 360
    assert plan["server_monitor_stop_seconds"] == 895
    assert plan["actor_source_sha256"] == sha(LAB / "adapters/vllm30_v2_natural3_actor_v1.py")
    assert gates["pre_owner"].startswith("monitor only")
    assert gates["promotion_owner"].startswith("monitor only")
    assert gates["pre_command"] == [
        str(ROOT / "benchmarks/.venv/bin/python"),
        str(LAB / "adapters/vllm30_v2_natural3_live_witness_v1.py"),
        "--phase", "pre", "--output", str(OUT / "pre_request_attestation.json")]
    assert gates["actor_command"] == plan["argv"]
    assert gates["post_attestation_grace_seconds_max"] == 30
    assert gates["all_pp_native_finish_required"] is True
    assert gates["post_command"] == [
        str(ROOT / "benchmarks/.venv/bin/python"),
        str(LAB / "adapters/vllm30_v2_natural3_live_witness_v1.py"),
        "--phase", "post", "--before", str(OUT / "pre_request_attestation.json"),
        "--output", str(OUT / "post_request_attestation.json")]
    for field, relative in (
        ("witness_source_sha256", "adapters/vllm30_v2_natural3_live_witness_v1.py"),
        ("admission_source_sha256", "adapters/vllm30_v2_natural3_actor_admission_v1.py"),
        ("actor_source_sha256", "adapters/vllm30_v2_natural3_actor_v1.py"),
        ("promotion_source_sha256", "orchestration/vllm30_v2_natural3_promotion_v1.py"),
    ):
        assert gates[field] == sha(LAB / relative)


def test_external_controls_pin_monitor_promotion_and_exact_lease():
    controls = json.loads((OUT / "external_controls_plan.json").read_text())
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert controls["id"] == manifest["id"] == "VLLM30V2NATURAL3"
    assert controls["manifest_sha256"] == sha(OUT / "manifest.json")
    assert controls["actor_plan_sha256"] == sha(OUT / "actor_control_plan.json")
    assert controls["live_gates_sha256"] == sha(OUT / "live_gates_plan.json")
    assert controls["monitor_source_sha256"] == sha(LAB / "orchestration/vllm30_v2_natural3_monitor_v1.py")
    assert controls["promotion_source_sha256"] == sha(LAB / "orchestration/vllm30_v2_natural3_promotion_v1.py")
    assert controls["launcher_source_sha256"] == sha(LAB / "adapters/vllm30_v2_natural3_resident_launcher_v1.py")
    assert controls["contract_sha256"] == sha(LAB / "configs/vllm30_v2_natural3_contract_v1.json")
    assert controls["gpu_command"] == manifest["command"]
    assert controls["gpu_systemd_command"][-3:] == manifest["command"]
    assert controls["resident_promotion_cutoff_seconds"] == 300
    assert controls["actor_start_grace_seconds_max"] == 30
    assert controls["post_attestation_grace_seconds_max"] == 30
    assert controls["short_tmpdir"] == "/tmp/grpo-v2n3-u1000"
