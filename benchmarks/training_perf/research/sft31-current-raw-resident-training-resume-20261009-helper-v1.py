"""Private source-only raw-resident factory/FSDP route; runtime held."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OWNER = HERE / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py"
DECODE = HERE / "sft31_w4_input_vjp_v1.py"
LAYOUT = HERE / "sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py"
CAP = 16473784320


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_native_weight_flag(module):
    if module.weight is not None:
        return module.weight.requires_grad
    spec = getattr(module, "_actor_native_marlin_spec", None)
    require(spec is not None and module.bias is None
            and tuple(spec["shape"]) == (module.out_features, module.in_features),
            "None weight requires the original frozen native descriptor")
    return False


def remaining_sentinel_source(source):
    before, after = "    for name in FROZEN_SAMPLES:\n", "    for name in _raw_remaining_frozen_samples:\n"
    require(source.count(before) == 1 and after not in source, "Original frozen sentinel seam")
    changed = source.replace(before, after, 1)
    require(changed.replace(after, before, 1) == source, "Entire original sentinel inverse")
    ast.parse(changed)
    return changed


class RawTrainingScope:
    def __init__(self, native, output, rank, plan):
        self.native, self.output, self.rank, self.plan = native, output, rank, plan
        self.owner = self.binding = self.policy = self.old = self.original_assert = self.checked_assert = None
        self.fingerprints = self.baseline = None
        self.stats = {"mode": "candidate", "scope": "raw_checkpoint_only_resident_per_rank_original_one_layer_prepared",
            "raw_cap_bytes": CAP, "full_model_runtime_qualified": False,
            "remaining_sentinel_calls": 0, "raw_identity_guard_calls": 0, "methods_restored": False}

    def init_policy(self, factory, policy, base):
        require(self.owner is None and self.plan["raw_resident"]["cap_bytes_per_rank"] == CAP,
                "One admitted original native raw owner factory")
        import torch
        import qat_bf16_recomputed_policy_v1 as original
        import qat_full_update as old
        import sft31_row_first_loader_facade_resume_20261009_v1 as loader
        owned = load(OWNER, "private_training_raw_owner")
        decode = load(DECODE, "original_training_BF16_decode")
        before = tuple(policy.named_parameters())
        trainable = tuple((name, tuple(p.shape)) for name, p in before if p.requires_grad)
        require(len(trainable) == 220 and all("lora_" in name for name, _ in trainable)
                and all(p.is_meta and p.dtype == torch.bfloat16 for _, p in before),
                "Original meta220 LoRA/BF16 policy required")
        self.owner = owned.RawOwner(torch, self.native, decode.decode_weight,
            owned.checkpoint_raw_loader, torch.device("cuda", torch.cuda.current_device()), CAP, root_admitted=True)
        self.binding = owned.install_into_meta_policy(policy, self.owner)
        self.policy, self.old, self.original_assert = policy, old, old.assert_frozen_base
        native_entries = [(name, module) for name, module in policy.named_modules()
                          if hasattr(module, "_actor_native_marlin_spec")]
        removed = {name + ".weight" for name, _ in native_entries}
        expected_names = tuple(name for name, _ in before if name not in removed)
        samples = tuple(name for name in old.FROZEN_SAMPLES if name not in removed)
        require(samples and all(name in expected_names for name in samples), "Preserve all remaining original sentinels")
        namespace = {**old.frozen_base_fingerprints.__globals__, "_raw_remaining_frozen_samples": samples}
        source = remaining_sentinel_source(inspect.getsource(old.frozen_base_fingerprints))
        exec(compile(source, __file__ + ":remaining_original_sentinels", "exec"), namespace)
        self.fingerprints = namespace["frozen_base_fingerprints"]
        def checked_frozen(target):
            self.original_assert(target)
            require(target is self.policy, "Candidate frozen proof belongs to the original policy")
            observed = self.fingerprints(target)
            if self.baseline is None:
                self.baseline = observed
            require(observed == self.baseline, "Remaining original frozen sentinel changed")
            self.stats["remaining_sentinel_calls"] += 1
            self.audit_raw()
        self.checked_assert = checked_frozen
        old.assert_frozen_base = checked_frozen
        selected = loader.setup(original, factory)
        policy, mesh = selected.init_policy(policy, base)
        projections = [m for m in policy.modules() if hasattr(m, "_actor_native_marlin_spec")]
        managed = set()
        for module in [*policy.text_model.layers, policy]:
            for group in module._get_fsdp_state()._fsdp_param_groups:
                managed.update((id(p._module_info.module), p._module_info.param_name) for p in group.fsdp_params)
        require(len(projections) == 410 and all(m.weight is None for m in projections)
                and not any((id(m), "weight") in managed for m in projections),
                "All410 frozen native weights must be absent from FSDP")
        require(tuple(name for name, _ in policy.named_parameters()) == expected_names
                and tuple((name, tuple(p.shape)) for name, p in policy.named_parameters() if p.requires_grad) == trainable,
                "Original remaining parameter and220 LoRA names/shapes/order changed")
        require(policy.lm_head.weight is policy.text_model.embed_tokens.weight and mesh.size() == 6
                and not any(p.is_meta or p.dtype != torch.bfloat16 for p in policy.parameters()),
                "Original head alias/six-rank/materialized BF16 state differs")
        require(not self.native._CPU_INPUT_LAYOUT_CACHE and not self.native._CPU_INPUT_LAYOUT_CACHE_ENABLED
                and not self.native._CPU_CACHE, "Raw candidate retained a CPU layout or prepared mirror")
        self.stats.update(native_removed=410, FSDP_native_weights=0, trainable_parameter_objects=220,
            logical_native_frozen_elements=sum(n * k for n, k in self.owner.shapes.values()),
            parameter_count_scope="Registration/storage ownership only; original represented model and useful FLOP numerator unchanged",
            original_seed=7, original_loader_source=loader.__file__, remaining_sentinels=list(samples),
            norm_parameter_names=[name for name in expected_names if "norm" in name and name.endswith("weight")],
            head_alias=True, init_state_names_preserved=True)
        return policy, mesh

    def audit_raw(self):
        require(self.owner is not None and self.owner.active, "Installed raw owner required")
        for module, _, _, _ in self.binding.entries:
            spec = module._actor_native_marlin_spec
            require(tuple(sorted(spec.items())) == self.owner.descriptors[(spec["path"], spec["stem"])],
                    "Original native descriptor changed")
        require(self.native.checkpoint_stat(self.plan["checkpoint_identity"]["path"]) == tuple(
                self.plan["checkpoint_identity"]["stat"]), "Immutable raw checkpoint changed")
        for values, identities in self.owner.raw_items.values():
            require(tuple(owned_tensor_identity(t) for t in values) == identities,
                    "Resident raw checkpoint input mutated")
        require(0 <= self.owner.raw_bytes <= CAP and not self.native._CPU_CACHE
                and not self.native._CPU_INPUT_LAYOUT_CACHE, "Raw-only residency/lifetime bound")
        self.stats["raw_identity_guard_calls"] += 1

    def preload_all_raw(self):
        require(self.owner is not None and self.binding is not None, "Original full-model init must precede raw preload")
        keys = {(module._actor_native_marlin_spec["path"], module._actor_native_marlin_spec["stem"])
                for module, _, _, _ in self.binding.entries}
        require(len(keys) == 410 and sum(n * k * 9 // 16 for n, k in self.owner.shapes.values()) == CAP,
                "Exact original unique410 raw byte ledger differs before uploads")
        for module, _, _, _ in self.binding.entries:
            spec = module._actor_native_marlin_spec
            self.owner.raw(spec, spec["stem"])
        self.audit_raw()
        require(len(self.owner.raw_items) == 410 and self.owner.raw_bytes == CAP,
                "Complete raw checkpoint owner representation/residency differs")
        self.stats["full_raw_preload_completed"] = True

    def close(self):
        if self.old is not None:
            require(self.old.assert_frozen_base is self.checked_assert, "Owned frozen guard replaced")
            self.old.assert_frozen_base = self.original_assert
        if self.owner is not None and self.owner.active:
            self.audit_raw()
            self.stats.update(raw_peak_bytes=self.owner.raw_peak_bytes, raw_misses=self.owner.raw_misses,
                              final_raw_bytes_before_close=self.owner.raw_bytes)
            self.owner.close()
            require(not self.owner.raw_items and self.owner.raw_bytes == 0, "Owned raw cache survives close")
        # Materialized/FSDP model is discarded after original exports; never claim a meta inverse here.
        self.binding = self.owner = self.policy = self.fingerprints = None
        self.stats.update(methods_restored=True, owned_raw_released=True,
                          registration_inverse_scope="Original source inverse only; actual FSDP model discarded after exports",
                          CUBLAS_workspace_clear_per_projection=False)


def owned_tensor_identity(value):
    return (tuple(value.shape), tuple(value.stride()), value.storage_offset(),
            value.dtype, str(value.device), value.data_ptr(), value._version)


@contextmanager
def route_context(native, output, rank, mode, plan, write):
    completed, scope, stats = False, None, None
    try:
        if mode == "control":
            helper = load(LAYOUT, "qualified_control_CPU_layout_lifetime")
            with helper.input_layout_reuse(native, True) as stats:
                yield None
        else:
            require(mode == "candidate", "Original matched two-arm route")
            scope = RawTrainingScope(native, output, rank, plan)
            yield scope
            scope.audit_raw()
        completed = True
    finally:
        def receipt():
            write(output / f"raw-resident-route-rank{rank}.json", {
                "rank": rank, "mode": mode, "phase": plan["phase"],
                "actual_training_updates": 0 if plan["phase"] == "init_only" else None,
                "completed": completed, "stats": stats,
                "control_scope": "Unchanged qualified CPU layout cache and managed410 row-first init",
                "no_numerical_training_quality_or_performance_promotion": True})
        if scope is not None:
            try:
                scope.close()
            except BaseException as error:
                completed = False
                scope.stats["cleanup_error"] = repr(error)
                raise
            finally:
                stats = scope.stats
                receipt()
        else:
            receipt()
