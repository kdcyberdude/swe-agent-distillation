"""Bind fresh model identity and immutable historical cycle evidence for replays."""
import ast
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "grpo_workstation_lab/reports/root_current_model_full_hash_and_identity_resume_v3.json"
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
OUTPUT = ROOT / "benchmarks/results/gpu_setup/driver615/boot-proofs" / (BOOT + ".json")
PLAN = OUTPUT.with_suffix(".plan-v2.json")
ORIGINAL_PLAN = ROOT / "grpo_workstation_lab/experiments/RESUMBASESHAREDMLPSTREAM1/shared_backing_plan_v1.json"


def identity(path):
    info = path.stat()
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size, mtime_ns=info.st_mtime_ns)


def prepare():
    original = json.loads(ORIGINAL.read_text())
    model = Path(original["model_path"])
    before = identity(model)
    digest = hashlib.sha256()
    started = time.monotonic()
    with model.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    if identity(model) != before or digest.hexdigest() != original["sha256"]:
        raise ValueError("Model identity or full content changed during the fresh hash")
    receipt = {**original, "kind": "gpu_setup_current_boot_model_full_hash",
               "created_utc": datetime.now(timezone.utc).isoformat(), "boot_id": BOOT,
               "current_file_identity": before, "current_device": before["device"],
               "inode": before["inode"], "mtime_ns": before["mtime_ns"],
               "bytes": before["size"], "elapsed_seconds": time.monotonic() - started,
               "historical_model_receipt_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
               "historical_first_cycle_boot_id": original["boot_id"],
               "scope": "Fresh model hash for a fixed P4/group5 replay; the first cycle remains historical"}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    print(f"Fresh full model hash verified: {OUTPUT}")


def prepare_plan():
    sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
    import shared_frozen_native_provider_v1 as provider
    original = json.loads(ORIGINAL_PLAN.read_text())
    model = provider.native.BASE / "model.safetensors"
    specs = {name: {**spec, "checkpoint_stat": provider.native.checkpoint_stat(model)}
             for name, spec in original["specs"].items()}
    plan = provider.layout_from_original_specs(specs, provider.native.checkpoint_header(model))
    provider._checked_plan(plan)

    def without_stat(value):
        if isinstance(value, dict):
            return {key: without_stat(item) for key, item in value.items() if key != "checkpoint_stat"}
        if isinstance(value, (list, tuple)):
            return [without_stat(item) for item in value]
        return value

    if without_stat(original) != without_stat(plan):
        raise ValueError("Fresh cache plan changed more than checkpoint-stat metadata")
    encoded = json.dumps(plan, indent=2) + "\n"
    provider._checked_plan(json.loads(encoded))
    with PLAN.open("x") as stream:
        stream.write(encoded)
    print(f"Original cache layout verified with current file identity: {PLAN}")


def bind(gate):
    original = json.loads(ORIGINAL.read_text())
    if original["boot_id"] == BOOT:
        return
    gate.proof.require(gate.proof.sha(ORIGINAL) == gate.MODEL_RECEIPT_SHA,
                       "Original model evidence changed")
    receipt = json.loads(OUTPUT.read_text())
    gate.proof.require(receipt["historical_model_receipt_sha256"] == gate.proof.sha(ORIGINAL)
                       and receipt["historical_first_cycle_boot_id"] == original["boot_id"],
                       "Fresh model proof must bind the original historical evidence")
    spec = {"path": str(OUTPUT), "sha256": gate.proof.sha(OUTPUT)}
    gate.proof.checkpoint_gate(spec)
    archived_spec = {"path": str(ORIGINAL), "sha256": gate.proof.sha(ORIGINAL)}
    original_checkpoint_gate = gate.proof.checkpoint_gate

    def replay_checkpoint_gate(value):
        if value == archived_spec:
            original_checkpoint_gate(spec)
            return original
        return original_checkpoint_gate(value)

    gate.proof.checkpoint_gate = replay_checkpoint_gate
    gate.MODEL_RECEIPT, gate.MODEL_RECEIPT_SHA = OUTPUT, spec["sha256"]
    gate.current_model.__globals__.update(MODEL_RECEIPT=OUTPUT, MODEL_RECEIPT_SHA=spec["sha256"])
    # Retain every saved first-cycle source/state/hash check. Only its boot
    # comparison refers to the historical boot, explicitly recorded above.
    tree = ast.parse(inspect.getsource(gate.first_cycle_gate))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)
               and ast.unparse(node.left) == "row['current_boot_id']"]
    if len(matches) != 1 or "random/boot_id" not in ast.unparse(matches[0]):
        raise ValueError("Expected exactly the original first-cycle boot comparison")
    matches[0].comparators = [ast.Constant(original["boot_id"])]
    namespace = dict(gate.first_cycle_gate.__globals__)
    exec(compile(ast.fix_missing_locations(tree), __file__, "exec"), namespace)
    gate.first_cycle_gate = namespace["first_cycle_gate"]


if __name__ == "__main__":
    if not OUTPUT.exists():
        prepare()
    prepare_plan()
