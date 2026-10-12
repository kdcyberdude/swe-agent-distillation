"""Validate a closed eight/async replay and compare its recipe with four streams."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import native_CURRENT_eight_async_gate_v1 as gate


def load(path):
    return json.loads(Path(path).read_text())


def link(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(spec):
    if link(spec["path"])["sha256"] != spec["sha256"]:
        raise ValueError("Saved evidence changed: " + spec["path"])
    return load(spec["path"])


def validate(after, before):
    result, old_result = load(after / "result.json"), load(before / "result.json")
    inputs, old_inputs = load(after / "inputs.json"), load(before / "inputs.json")
    artifact, old_artifact = Path(inputs["artifact"]), Path(old_inputs["artifact"])
    manifest, old_manifest = load(artifact / "manifest.json"), load(old_artifact / "manifest.json")
    state, old_state = load(artifact / "updated/training_state.json"), load(old_artifact / "updated/training_state.json")
    if (after / "failure.json").exists():
        raise ValueError("Replay failed; a timing comparison is inadmissible")
    gate.source_gate(manifest)
    for row in (result, old_result):
        assert row["closure"]["status"] == "actual_CURRENT_update_naturally_closed"
        assert row["all_six_preclip_gradients_exact_against_original_reference"] is True
        assert (row["calls"], row["actions"], row["tokens"], row["rounds_per_rank"]) == (140, 48238, 715977, 24)
        for field in ("terminal", "lease_close", "update_phase"):
            checked(row["closure"][field])
    assert inputs["driver"] == old_inputs["driver"] and inputs["boot_arguments"] == old_inputs["boot_arguments"]
    assert inputs["nccl_p2p_disable"] is old_inputs["nccl_p2p_disable"] is False
    assert inputs["benchmark_configuration"]["NCCL_P2P_LEVEL"] == old_inputs["benchmark_configuration"]["NCCL_P2P_LEVEL"] == "SYS"
    command = manifest["command"]; env = command[:command.index("/usr/bin/python3")]
    for value in ("NCCL_P2P_LEVEL=SYS", "NCCL_P2P_DISABLE=0", "PYTORCH_ALLOC_CONF=" + gate.ALLOCATOR,
                  "PYTORCH_CUDA_ALLOC_CONF=" + gate.ALLOCATOR):
        assert value in env
    contract = copy.deepcopy(manifest["runtime_contract"])
    old_contract = old_manifest["runtime_contract"]
    assert all(contract[key] == value for key, value in gate.EXECUTION_FIELDS.items())
    for key in gate.EXECUTION_FIELDS:
        if key in old_contract:
            contract[key] = old_contract[key]
        else:
            del contract[key]
    execution = contract["controlled_CURRENT_execution"]
    assert execution.pop("eight_async_execution") == manifest["eight_async_execution"]
    assert execution["profile"] == gate.PROFILE
    execution["profile"] = old_contract["controlled_CURRENT_execution"]["profile"]
    assert contract == old_contract, "Only reviewed stream/allocator execution fields may differ"
    for key in ("base_sha256", "adapter_sha256", "rank_state_sha256", "applied_prepared_sha256", "updates_completed"):
        assert state[key] == old_state[key], key
    preclips = []
    for rank in range(6):
        path = artifact / "candidate/preclip" / f"preclip-rank{rank}.json"
        row = load(path); gate.require_scope(row)
        compare = row["comparison_before_clip"]
        assert compare["all_six_ranks_exact_equal"] and compare["all6_original_objective_forward_packed_state_exact"]
        assert compare["global_unequal_elements"] == 0 and compare["comparison_tolerance"] is None
        assert row["prepared_buffers"] == load(old_artifact / "candidate/preclip" / path.name)["prepared_buffers"]
        preclips.append(link(path))
    links = re.findall(r"Channel \d+/\d+ : (\d+)\[\d+\] -> (\d+)\[\d+\] via (\S+)", (artifact / "unit.log").read_text())
    assert links and all(row[2] == "P2P/CUMEM" for row in links)
    assert {int(row[0]) for row in links} == {int(row[1]) for row in links} == set(range(6))
    capture = load(after.parent / "driver615" / (after.name + "-capture-state.json"))
    assert capture["status"] == "complete" and capture["exit_code"] == 0
    assert len(capture["collectors"]) == 3 and all(row["exit_code"] == 0 for row in capture["collectors"])
    metrics = load(after / "hardware-metrics/receipt.json")
    assert metrics["status"] == "capture_stopped_at_preclip" and len(metrics["stop_codes"]) == 2 and not any(metrics["stop_codes"].values())
    assert metrics["metric_configuration_sha256"] == load(before / "hardware-metrics/receipt.json")["metric_configuration_sha256"]
    summary, old_summary = load(after / "summary.json"), load(before / "summary.json")
    keys = ("training_loop_seconds", "setup_update_export_seconds", "loop_tokens_per_second", "charged_actions_per_second", "estimated_loop_mfu_pct_of_measured_bf16_gemm")
    return {"status": "pass_same_numerical_workload_different_reviewed_execution_recipe",
            "after": link(after / "summary.json"), "before": link(before / "summary.json"),
            "all_six_preclip_exact": True, "adapter_optimizer_rng_frozen_base_exact_against_before": True,
            "only_reviewed_contract_differences": True, "all_six_eight_stream_scopes_and_allocator_gates_passed": True,
            "selected_peer_link_count": len(links), "all_selected_links": "P2P/CUMEM",
            "main_and_three_collectors_exit_zero": True, "matched_hardware_metric_definitions": True,
            "all_six_preclip_receipts": preclips, "worker_environment": link(after / "worker-environment.json"),
            "capture_state": link(after.parent / "driver615" / (after.name + "-capture-state.json")),
            "comparison": {key: {"before": old_summary[key], "after": summary[key], "change_pct": 100 * (summary[key] / old_summary[key] - 1)} for key in keys},
            "limitation": "One later eight/async/SYS run versus the earlier four/native/SYS run; conditioning is not matched and order is not randomized. This compares execution recipes, not an isolated driver effect. Fresh restoration is excluded."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("after", type=Path)
    parser.add_argument("before", type=Path)
    args = parser.parse_args()
    result = validate(args.after.resolve(), args.before.resolve())
    path = args.after / "configuration-comparison.json"
    path.open("x").write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["comparison"], indent=2))
