"""Immutable V2: preserve primaries and retain partial scalar installation evidence."""
import importlib.util
from pathlib import Path

V1 = Path(__file__).resolve().with_name("sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-helper-v1.py")
spec = importlib.util.spec_from_file_location("private_frozen_scalar_inventory_V1", V1)
baseline = importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline)


def note(primary, secondary):
    try:
        primary.add_note("Scalar inventory secondary: " + repr(secondary)[:4096])
    except BaseException:
        pass


class Inventory(baseline.Inventory):
    def __init__(self, policy, owner, entries, rank):
        self.closed_record = None
        try:
            super().__init__(policy, owner, entries, rank)
        except BaseException as primary:
            # Baseline's rollback dynamically calls this V2 nonthrowing close.
            record = self.closed_record or self.close(False)
            try:
                primary._layer_protocol_inventory_partial_record = record
            except BaseException as secondary:
                note(primary, secondary)
            raise

    def observe(self, kind, layer, stem, call):
        self.record(kind + "_begin", layer, stem)
        self.frames.append((kind, layer, stem))
        primary = None
        try:
            return call()
        except BaseException as caught:
            primary = caught
            raise
        finally:
            self.frames.pop()
            try:
                self.record(kind + "_end", layer, stem,
                            None if primary is None else type(primary).__name__)
            except BaseException as secondary:
                if primary is None:
                    raise
                note(primary, secondary)

    def close(self, completed):
        if self.closed_record is not None:
            return self.closed_record
        errors, ownership = [], []
        for target, name, had_local, original, replacement in reversed(getattr(self, "restores", [])):
            try:
                current = target.__dict__.get(name)
                pristine = current is original if had_local else name not in target.__dict__
                if pristine:
                    continue  # Installation may have failed before this assignment.
                if current is not replacement:
                    ownership.append(name)
                if had_local:
                    setattr(target, name, original)
                else:
                    delattr(target, name)
            except BaseException as secondary:
                errors.append({"method": name, "type": type(secondary).__name__, "message": str(secondary)[:4096]})
        if hasattr(self, "restores"):
            self.restores.clear()
        self.closed = True
        self.closed_record = {"schema": "sft31_scalar_layer_protocol_inventory_v2",
            "rank": getattr(self, "rank", None), "completed_training_export": completed,
            "events": getattr(self, "events", []),
            "event_fields": ["sequence", "kind", "CPU_phase", "repetition", "batch", "layer", "raw_stem", "nested_depth", "exception_type"],
            "event_cap": 50000, "event_cap_reached": getattr(self, "failed_event_cap", False),
            "live_frames_at_cleanup": list(getattr(self, "frames", [])),
            "ownership_errors": ownership, "cleanup_errors": errors,
            "owned_methods_and_private_class_restored": not errors and not ownership,
            "new_tensor_reads_or_copies": 0, "new_GPU_synchronizations": 0,
            "module_full_backward_hooks_installed": 0,
            "scope": "CPU dispatch order including recomputation/early stop and original private VJP; no CUDA completion/timing/deadlock proof",
            "qualification": {k: False for k in ("numerical", "pilot", "broader_quality", "performance", "hardware_limit")}}
        return self.closed_record
