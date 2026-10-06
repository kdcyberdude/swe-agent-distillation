"""Preserve the v3 learner and bind every summary record to its frozen compactor."""

from types import FunctionType

import qat_recomputed_serial_execution_v3 as _v3

for _name, _value in _v3.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

EXECUTOR = LAB / "orchestration/recomputed_serial_execution_v4.py"
WORKER = LAB / "adapters/qat_recomputed_serial_worker_v4.py"
EXTRA_SOURCES = _v3.EXTRA_SOURCES | {
    "grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v4.py",
    "grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v4.py",
    "grpo_workstation_lab/orchestration/recomputed_serial_execution_v4.py",
    "grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v3.py",
    "grpo_workstation_lab/tests/test_recomputed_serial_inputs_v4.py",
    "grpo_workstation_lab/tests/test_prepare_qat_rollouts.py",
}

for _name, _value in _v3.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ in {
            _v3.__name__, _v3._v2.prior.__name__, _v3._v2.__name__}:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

_base_draft = FunctionType(_v3._draft.__code__, globals(), _v3._draft.__name__, _v3._draft.__defaults__)
_validate = FunctionType(_v3._validate.__code__, globals(), _v3._validate.__name__, _v3._validate.__defaults__)


def draft(run_id="RECOMPUTEDSERIALGPU5"):
    manifest = _base_draft(run_id)
    manifest["snapshot_provenance"] = "archive_hash_and_runner_head_v2"
    manifest["behavior_provenance"] = "paired_raw_sampler_alias_seed_v2"
    manifest["summary_provenance"] = "all_accepted_rejected_frozen_compactor_identity_v3"
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


def validate(path, execution=False):
    manifest = load(path)
    require(manifest.get("snapshot_provenance") == "archive_hash_and_runner_head_v2"
        and manifest.get("behavior_provenance") == "paired_raw_sampler_alias_seed_v2"
        and manifest.get("summary_provenance") == "all_accepted_rejected_frozen_compactor_identity_v3",
        "Explicit raw-input/summary provenance version differs")
    result = _validate(path, execution)
    if execution:
        from prepare_recomputed_serial_rollouts_v3 import collect
        proof = load(result["inputs"]["provenance"])
        collection = checked_link(proof["collection_manifest"])
        rebuilt, rebuilt_proof = collect(proof["collection_manifest"]["path"])
        require(rebuilt == load(result["inputs"]["rollouts"])
            and rebuilt_proof == proof and collection.get("status") == "complete",
            "Prepared group differs from independently reconstructed actor/compactor behavior")
    return result
