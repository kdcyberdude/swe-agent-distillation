"""Versioned preparation and runner-compatible BF16 learner source binding."""

from types import FunctionType

import qat_recomputed_serial_execution_v2 as _v2

for _name, _value in _v2.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

SOURCE_RECORD = LAB / "reports/qat_recomputed_serial_update_v2_cpu_candidate.json"
EXECUTOR = LAB / "orchestration/recomputed_serial_execution_v3.py"
WORKER = LAB / "adapters/qat_recomputed_serial_worker_v3.py"
EXTRA_SOURCES = _v2.EXTRA_SOURCES | {
    "grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v3.py",
    "grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v3.py",
    "grpo_workstation_lab/orchestration/recomputed_serial_execution_v3.py",
    "grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v2.py",
    "grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json",
    "grpo_workstation_lab/tests/test_recomputed_serial_inputs_v3.py",
}

# Clone each original v1 control against these globals, then retain v2's actual
# archive/HEAD correction and explicit kernel2 prerequisite substitutions.
for _name, _value in _v2.prior.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ == _v2.prior.__name__:
        code = _value.__code__
        code = code.replace(co_names=tuple("qat_recomputed_serial_update_v2" if n ==
            "qat_recomputed_serial_update_v1" else n for n in code.co_names))
        _bound = FunctionType(code, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

_draft, _validate = draft, validate


def draft(run_id="RECOMPUTEDSERIALGPU4"):
    manifest = _draft(run_id)
    manifest["snapshot_provenance"] = "archive_hash_and_runner_head_v2"
    manifest["behavior_provenance"] = "paired_raw_sampler_alias_seed_v2"
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


def validate(path, execution=False):
    manifest = load(path)
    require(manifest.get("snapshot_provenance") == "archive_hash_and_runner_head_v2"
        and manifest.get("behavior_provenance") == "paired_raw_sampler_alias_seed_v2",
        "Explicit raw-input provenance version differs")
    result = _validate(path, execution)
    if execution:
        from prepare_recomputed_serial_rollouts_v2 import collect
        proof = load(result["inputs"]["provenance"])
        collection = checked_link(proof["collection_manifest"])
        rebuilt, rebuilt_proof = collect(proof["collection_manifest"]["path"])
        require(rebuilt == load(result["inputs"]["rollouts"])
            and rebuilt_proof == proof and collection.get("status") == "complete",
            "Prepared group differs from independently reconstructed raw behavior")
    return result


verify_episode_sources = FunctionType(_v2.verify_episode_sources.__code__, globals(),
    _v2.verify_episode_sources.__name__, _v2.verify_episode_sources.__defaults__)
verify_prerequisites = FunctionType(_v2.verify_prerequisites.__code__, globals(),
    _v2.verify_prerequisites.__name__, _v2.verify_prerequisites.__defaults__)
