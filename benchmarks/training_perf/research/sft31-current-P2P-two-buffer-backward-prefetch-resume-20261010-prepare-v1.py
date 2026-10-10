"""Prepare a held source component; no admission, framework or GPU actions."""
import argparse
import hashlib
import json
from pathlib import Path
import resource

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-"


def pin(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def prepare():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    proof_path = HERE / (PREFIX + "proof-v1.json")
    proof = json.loads(proof_path.read_text())
    assert proof["passed"] and all(proof["gates"].values())
    registry = dict(proof["source_pins"])
    for path, expected in registry.items():
        assert pin(Path(path)) == expected, path
    for name in ("prepare-v1.py", "proof-v1.json", "guide-v1.md"):
        path = HERE / (PREFIX + name)
        registry[str(path)] = pin(path)
    assert sum(item["bytes"] for item in registry.values()) <= 32 * 1024**2
    result = {
        "schema": "held_two_buffer_backward_prefetch_component_v1",
        "default_off": True, "dispatch_allowed": False, "source_review_passed": False,
        "candidate_path": str(HERE / (PREFIX + "candidate-v1.py")),
        "binding_path": str(HERE / (PREFIX + "binding-v1.py")),
        "source_registry": registry,
        "source_proof": {"path": str(proof_path), **pin(proof_path)},
        "binding_switch_requirements": {
            "layer_sharded_binding.backward_prefetch": True,
            "two_buffer_prefetch.backward_prefetch": True,
            "two_buffer_prefetch.phases": ["forward", "backward"],
            "two_buffer_prefetch.raw_cap_bytes_per_rank": 3346366464},
        "protected_contract": {"raw_slots": 2, "persistent_local_bytes_per_rank": 2745630720,
                               "maximum_layer_bytes": 300367872, "raw_cap_bytes_per_rank": 3346366464,
                               "arithmetic_changed": False, "objective_changed": False,
                               "current_frozen_training_sources_modified": False},
        "descriptor_expected_warm_plus_Adam1": {
            "gathers": 237, "asynchronous_gathers": 236, "layer_visits": 240,
            "private_VJP_entries": 1400, "broad_device_joins": 476,
            "backward_prefetch_targets_per_pass": list(range(58, -1, -1))},
        "continuous_composition_requirements": {
            "modify_a_new_private_factory_only": True,
            "gathers_for_N_updates": "119 + 118*N",
            "asynchronous_gathers_for_N_updates": "118*(N+1)",
            "extra_first_backward_broad_joins": "N+1",
            "reuse_current_raw_at_phase_boundaries": True,
            "preserve_all_original_source_stat_and_lifetime_guards": True},
        "qualification": proof["qualification"],
        "decision": "Independent source review, then root-owned source-bound runtime ordering/fit/finite and short performance screen before continuous promotion",
        "component_is_not_a_GPU_job": True,
        "preparation_budget": {"cpu": 43, "CUDA_VISIBLE_DEVICES": "", "math_threads": 1,
                               "RAM_GiB": 4, "wall_seconds_max": 120, "source_metadata_bytes_max": 33554432}}
    target = HERE / (PREFIX + "prepare-v1.json")
    assert not target.exists()
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"prepared": True, "held": True, "path": str(target), **pin(target)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.parse_args()
    prepare()
