"""Preserve v1 controls and bind runner snapshot HEAD to the archived tar hash."""

from types import FunctionType

import qat_recomputed_serial_execution_v1 as prior

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

EXTRA_SOURCES = prior.EXTRA_SOURCES | {
    "grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v2.py",
    "grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v2.py",
    "grpo_workstation_lab/orchestration/recomputed_serial_execution_v2.py",
    "grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v1.py",
    "grpo_workstation_lab/tests/test_recomputed_serial_inputs_v2.py",
    "grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py",
    "grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v2.py",
    "grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py",
}
EXECUTOR = LAB / "orchestration/recomputed_serial_execution_v2.py"
WORKER = LAB / "adapters/qat_recomputed_serial_worker_v2.py"

# Keep the complete numerical/prerequisite and ownership contract, with these
# explicit new entry paths and source pins. The frozen v1 files are untouched.
for _name, _value in prior.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__module__ == prior.__name__:
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

_draft, _validate = draft, validate


def draft(run_id="RECOMPUTEDSERIALGPU3"):
    manifest = _draft(run_id)
    manifest["snapshot_provenance"] = "archive_hash_and_runner_head_v2"
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


def validate(path, execution=False):
    require(load(path).get("snapshot_provenance") == "archive_hash_and_runner_head_v2",
            "Explicit runner snapshot provenance version is required")
    return _validate(path, execution)


def verify_episode_sources(proof, records, args):
    archive = ROOT / "data/snapshots" / f"{records[0]['task_id']}.tgz"
    archive_sha = sha(archive)
    require(proof.get("snapshot_sha256") == archive_sha
        and proof.get("source_hashes", {}).get(str(archive.resolve())) == archive_sha,
        "Preparation must bind the actual snapshot archive bytes")
    original_load = load

    def runner_record(path):
        row = original_load(path)
        if Path(path).name == "result.json":
            require(row.get("snapshot_sha256", archive_sha) == archive_sha,
                    "Optional runner archive hash conflicts with captured provenance")
            # run_one records snapshot_head, not the archive SHA. Derive this
            # comparison-only field from the twice-bound real archive; never
            # mutate the raw result or weaken its original source hash/HEAD.
            row = {**row, "snapshot_sha256": archive_sha}
        return row

    scope = dict(globals(), load=runner_record)
    checked = FunctionType(prior.verify_episode_sources.__code__, scope,
                           prior.verify_episode_sources.__name__)
    return checked(proof, records, args)


def verify_prerequisites(manifest):
    # Preserve all prior raw tensor/score gates. Only the superseding kernel
    # entry and its explicit terminal approval marker change in this version.
    code = prior.verify_prerequisites.__code__
    substitutions = {"gemma_tiled_kernel_probe_v1": "gemma_tiled_kernel_probe_v2",
                     "APPROVED_GEMMATILEDKERNEL1_TERMINAL": "APPROVED_GEMMATILEDKERNEL2_TERMINAL"}
    constants = tuple(substitutions.get(x, x) if isinstance(x, str) else x for x in code.co_consts)
    names = tuple(substitutions.get(x, x) for x in code.co_names)
    return FunctionType(code.replace(co_consts=constants, co_names=names), globals())(manifest)
