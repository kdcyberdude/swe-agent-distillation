"""Admit diagnostic traces only after the whole original CURRENT state gate."""
import argparse
from pathlib import Path
import re

from validate_eight_current import checked, gate, link, load
from run import write


def validate(output, before):
    inputs, previous = load(output / "inputs.json"), load(before / "inputs.json")
    result = load(output / "result.json")
    artifact, old_artifact = Path(inputs["artifact"]), Path(previous["artifact"])
    manifest = load(artifact / "manifest.json")
    old_manifest = load(old_artifact / "manifest.json")
    assert not (output / "failure.json").exists()
    assert result["closure"]["status"] == "actual_CURRENT_update_naturally_closed"
    assert result["all_six_preclip_gradients_exact_against_original_reference"] is True
    assert (result["calls"], result["actions"], result["tokens"], result["rounds_per_rank"]) == (140, 48238, 715977, 24)
    for field in ("terminal", "lease_close", "update_phase"):
        checked(result["closure"][field])
    gate.source_gate(manifest)
    for name, digest in inputs["source_sha256"].items():
        assert link(Path(__file__).resolve().parent / name)["sha256"] == digest, name
    root = Path(__file__).resolve().parents[2]
    for name in ("deep_profile_runtime.py", "deep_current_parent.py", "deep_current_worker.py", "eight_parent.py"):
        key = "benchmarks/gpu_setup/" + name
        assert link(root / key)["sha256"] == manifest["source_sha256"][key], key
    assert manifest["runtime_contract"] == old_manifest["runtime_contract"]
    assert inputs["driver"] == previous["driver"] and inputs["boot_arguments"] == previous["boot_arguments"]
    state, old_state = load(artifact / "updated/training_state.json"), load(old_artifact / "updated/training_state.json")
    for key in ("base_sha256", "adapter_sha256", "rank_state_sha256", "applied_prepared_sha256", "updates_completed"):
        assert state[key] == old_state[key], key
    owner = load(artifact / "parent_owned_v1.json")
    captures = []
    for rank in range(6):
        preclip = load(artifact / "candidate/preclip" / f"preclip-rank{rank}.json")
        gate.require_scope(preclip)
        assert preclip["comparison_before_clip"]["global_unequal_elements"] == 0
        assert preclip["comparison_before_clip"]["all6_original_objective_forward_packed_state_exact"] is True
        receipt = artifact / "deep-profile" / f"capture-rank{rank}.json"
        capture = load(receipt)
        launch = load(receipt.with_name(f"launch-rank{rank}.json"))
        update = load(artifact / "updated" / f"update-rank{rank}.json")
        assert capture["rank"] == launch["rank"] == update["rank"] == rank
        assert capture["worker_pid"] == update["worker_pid"]
        assert capture["invocation_id"] == launch["invocation_id"] == update["invocation_id"] == owner["invocation_id"]
        assert launch["manifest_sha256"] == link(artifact / "manifest.json")["sha256"]
        assert launch["uid"] == 1000 and link(Path(launch["command"][0]))["sha256"] == launch["nsys_sha256"]
        assert capture["allocator"] == "cudaMallocAsync" and capture["activities"] == ["CPU"]
        assert capture["cpu_trace_scope"].startswith("One first shared_native_forward MLP call")
        assert [row["round"] for row in capture["rounds"]] == [2, 3]
        assert capture["selected_python_calls"]["copy_dense_operand"] > 0
        assert capture["selected_python_calls"]["shared_native_prepared"] > 0
        paths = [receipt, receipt.with_name(f"launch-rank{rank}.json"),
                 receipt.with_name(f"rank{rank}.nsys-rep"), receipt.with_name(f"rank{rank}.sqlite"),
                 Path(capture["cpu_trace"])]
        assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
        for path in paths:
            # Nsight raw files can contain process environments; keep them local.
            path.chmod(0o600)
        captures.append({"rank": rank, "evidence": [link(path) for path in paths]})
    selected = re.findall(r"Channel \d+/\d+ : (\d+)\[\d+\] -> (\d+)\[\d+\] via (\S+)", (artifact / "unit.log").read_text())
    assert selected and all(row[2] == "P2P/CUMEM" for row in selected)
    assert {int(row[0]) for row in selected} == {int(row[1]) for row in selected} == set(range(6))
    lifecycle = load(output.parent / "driver615" / (output.name + "-capture-state.json"))
    assert lifecycle["status"] == "complete" and lifecycle["exit_code"] == 0
    assert len(lifecycle["collectors"]) == 3 and all(row["exit_code"] == 0 for row in lifecycle["collectors"])
    return {"status": "pass_actual_CURRENT_profile_with_original_exact_gates",
            "validator_source": link(Path(__file__).resolve()),
            "result": link(output / "result.json"), "before_state": link(old_artifact / "updated/training_state.json"),
            "same_numerical_and_execution_contract": True, "all_six_original_preclip_gradients_exact": True,
            "adapter_optimizer_rng_frozen_prepared_state_exact": True,
            "all_six_actual_eight_stream_allocator_memory_gates_passed": True,
            "full_24_round_natural_closure": True, "selected_p2p_links": len(selected),
            "all_selected_links": "P2P/CUMEM", "main_and_three_collectors_exit_zero": True,
            "per_rank_profiles": captures, "speed_comparison_admissible": False,
            "limitation": "Actual CURRENT rounds2–3 with profiler overhead; other rounds and final checks run without capture. CPU hardware scheduling samples are unavailable."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("before", type=Path)
    args = parser.parse_args()
    receipt = validate(args.output.resolve(), args.before.resolve())
    path = args.output / "profile-validation.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, receipt)
    print(receipt["status"])
