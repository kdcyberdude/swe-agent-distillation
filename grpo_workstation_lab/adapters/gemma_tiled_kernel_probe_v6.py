"""Separate FP32-work algorithm attempt under the v2 source/ownership controls."""

import argparse
import copy
import json
from pathlib import Path
from types import FunctionType

import gemma_tiled_kernel_probe_v2 as controls

for _name, _value in controls.__dict__.items():
    if not _name.startswith("__"):
        globals()[_name] = _value

RUN_ID = "GEMMATILEDKERNEL6"
OUT = LAB / "experiments" / RUN_ID
MANIFEST, CANDIDATE = OUT / "manifest.json", OUT / "candidate_manifest.json"
UNIT = "grpo-lab-gemmatiledkernel6.service"
REQUEST = dict(controls.REQUEST, artifact_root=str(OUT))
COMMAND = controls.COMMAND[:-2] + [str(Path(__file__)), "--execute"]
SOURCE_FILES = controls.SOURCE_FILES | {
    "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v2.py",
    "grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v6.py",
    "grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v6.py",
    "grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v6.py",
    "grpo_workstation_lab/tests/test_gemma_tiled_efficient_training_v2.py",
}


def draft():
    manifest = copy.deepcopy(load(controls.CANDIDATE))
    manifest.update(id=RUN_ID, resource_request=REQUEST, command=COMMAND,
        status="cpu_candidate_pending_independent_review", admission="candidate_pending_independent_review",
        independent_review=None, attention_work_dtype="float32", bf16_input_output_preserved=True,
        source_numerical_failure={"path": str(controls.OUT / "parent_terminal_summary_v1.json"),
            "sha256": sha(controls.OUT / "parent_terminal_summary_v1.json")},
        code_sha256={name: sha(ROOT / name) for name in sorted(SOURCE_FILES)})
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


_validation_code = controls.validate.__code__.replace(co_consts=tuple(
    "APPROVED_GEMMATILEDKERNEL6" if value == "APPROVED_GEMMATILEDKERNEL2" else value
    for value in controls.validate.__code__.co_consts))
_validate = FunctionType(_validation_code, globals(), argdefs=controls.validate.__defaults__)


def validate(manifest, execute=False):
    _validate(manifest, execute)
    require(manifest.get("attention_work_dtype") == "float32"
        and manifest.get("bf16_input_output_preserved") is True,
        "Explicit FP32 attention work contract differs")
    link = manifest.get("source_numerical_failure", {})
    require(link.get("path") == str(controls.OUT / "parent_terminal_summary_v1.json")
        and sha(Path(link["path"])) == link.get("sha256"), "Original numerical failure provenance differs")


unit_fields = FunctionType(controls.unit_fields.__code__, globals())
process_identity = FunctionType(controls.process_identity.__code__, globals())
launch_argv = FunctionType(controls.launch_argv.__code__, globals())
owned_lease = FunctionType(controls.owned_lease.__code__, globals())
_run_code = controls.run.__code__.replace(co_names=tuple(
    "gemma_tiled_efficient_training_v2" if name == "gemma_tiled_efficient_training_v1" else name
    for name in controls.run.__code__.co_names))
save = FunctionType(controls.save.__code__, globals())
run = FunctionType(_run_code, {**controls.run.__globals__, **globals()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = load(MANIFEST)
    if args.dry_run:
        validate(manifest)
        print(json.dumps({"dry_run": True, "cases": CASES, "gpu_load": False,
            "attention_work_dtype": "float32", "control_sha256": manifest["control_sha256"]}))
    else:
        try:
            run(manifest)
        except Exception as error:
            save("failure.json", {"status": "failed_tiled_primitive", "error": repr(error),
                "manifest_sha256": sha(MANIFEST), "optimizer_step": False})
            raise
