"""Default-off owned replica dispatch; immutable native modules stay unchanged."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-resume-20261010-"
CANDIDATE = HERE / "sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-candidate-v1.py"
HELPER = HERE / "sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def failure(error):
    return {"type": type(error).__name__, "message": str(error)}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def honest_inverse(scope, private):
    inverse = dict(scope.source_inverse)
    inverse["candidate_body_before_flag_seam_sha256"] = inverse.pop("original_backward_sha256")
    inverse["candidate_body_after_flag_seam_sha256"] = inverse.pop("strict_backward_sha256")
    inverse["candidate_body_accumulation_cast_return_and_tensor_operations_unchanged_by_flag_seam"] = inverse.pop(
        "original_CPU_accumulation_cast_return_and_tensor_operations_unchanged")
    inverse.update(scope="One strict-flag seam in the NEW replica candidate body; not a native-v8 body arithmetic inverse.",
        native_v8_backward_body_unchanged=False,
        original_native_backward_source_sha256=private._native_order_original_backward_source_sha256,
        candidate_source_path=private._native_order_candidate_source, accumulator_device="gpu",
        complete_accumulators_staged_to_CPU_before_original_final_casts=True)
    scope.source_inverse = inverse


class OwnedDispatch:
    def __init__(self, native, private, torch, registry, helper, rank, mode):
        self.native, self.private, self.torch = native, private, torch
        self.registry, self.name, self.original = registry, native.NAME, native.tiled_attention_forward
        self.rank, self.mode, self.strict = rank, mode, None
        self.register_attempted = self.closed = False

    def start(self):
        require(self.registry[self.name] is self.original, "Original factory registry identity")
        # Scope construction's sole owned assignment is last. Keep the returned
        # Scope before any fallible relabel/registry work so rollback can close it.
        self.strict = self.helper_scope(self.private, self.torch, self.rank, self.mode)
        honest_inverse(self.strict, self.private)
        self.register_attempted = True
        self.registry.register(self.name, self.private.tiled_attention_forward)
        require(self.registry[self.name] is self.private.tiled_attention_forward, "Owned private forward dispatch")
        require(self.native._ReleasedInputsBackward.backward is self.native_backward,
                "Imported native class was not changed")
        return self

    def set_step(self, *args):
        require(self.strict is not None and not self.closed, "One active private strict scope")
        self.strict.set_step(*args)

    def finish(self, completed):
        require(not self.closed, "One owned registry/strict close")
        self.closed = True
        errors, strict_record = [], None
        if self.strict is not None:
            try:
                strict_record = self.strict.finish(completed)
                strict_record["regions_restored_before_accumulation"] = strict_record.pop("regions_restored_before_CPU_accumulation")
                if completed:
                    require(strict_record["strict_region_counts"] == {"warmup": 120, "productive": 720}
                            and strict_record["complete_backward_calls"] == 420
                            and strict_record["False5_complete_backward_returns"] == 420
                            and strict_record["regions_restored_before_accumulation"] == 840,
                            "Original60 layers/two query chunks, replica32 warmup/reset/sixupdate counts")
            except BaseException as error:
                errors.append(failure(error))
        if self.register_attempted:
            try:
                if self.registry[self.name] is not self.private.tiled_attention_forward:
                    errors.append({"type": "RegistryOwnershipFailure", "message": "Owned registry identity changed"})
            except BaseException as error:
                errors.append(failure(error))
            try:
                self.registry.register(self.name, self.original)
                require(self.registry[self.name] is self.original, "Original registry restored")
            except BaseException as error:
                errors.append(failure(error))
        try:
            require(self.native._ReleasedInputsBackward.backward is self.native_backward,
                    "Imported native class still unchanged")
        except BaseException as error:
            errors.append(failure(error))
        try:
            registry_restored = self.registry[self.name] is self.original
        except BaseException as error:
            registry_restored = False
            errors.append(failure(error))
        self.cleanup_record = {**(strict_record or {}), "rank": self.rank, "mode": self.mode, "completed": completed,
            "strict_scope": strict_record, "registry_restore_attempted": self.register_attempted,
            "registry_restored": registry_restored,
            "native_class_unchanged": self.native._ReleasedInputsBackward.backward is self.native_backward,
            "cleanup_errors": errors, "candidate_backward_is_new_body": True,
            "qualification": {k: False for k in ("numerical", "pilot", "performance", "broader_quality", "hardware_limit")}}
        require(not errors, "Owned replica dispatch cleanup: " + repr(errors))
        return self.cleanup_record


def build(native, private, torch, registry, helper, rank, mode):
    owner = OwnedDispatch(native, private, torch, registry, helper, rank, mode)
    # No customized constructor: the reviewed Scope's install-last guarantee
    # is preserved. Relabeling is guarded after the Scope is owned by owner.
    class HonestScope(helper.Scope):
        pass
    owner.helper_scope = HonestScope
    owner.native_backward = native._ReleasedInputsBackward.backward
    try:
        return owner.start()
    except BaseException as primary:
        try:
            owner.finish(False)
        except BaseException as secondary:
            try:
                primary.add_note("Replica constructor rollback failure: " + repr(failure(secondary)))
            except BaseException:
                pass
        raise


def install(policy, rank, mode, *, root_admitted=False):
    require(root_admitted is True and mode == "candidate", "Default-off raw-only root replica admission")
    import torch
    import gemma_tiled_efficient_training_v8 as native
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    require(policy.config._attn_implementation == native.NAME
            and ALL_ATTENTION_FUNCTIONS[native.NAME] is native.tiled_attention_forward,
            "Actual original v25 factory/native8 dispatch")
    helper = load(HELPER, "owned_full_update_strict_flag_helper")
    candidate = load(CANDIDATE, "owned_full_update_immutable_replica_candidate")
    return build(native, candidate.create(native, 32), torch, ALL_ATTENTION_FUNCTIONS, helper, rank, mode)
