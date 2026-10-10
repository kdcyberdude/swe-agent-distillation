"""Held private training dispatch; no framework import until explicit install."""
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

candidate = load(HERE / (PREFIX + "candidate-v1.py"), "private_training_centered_core")
cleanup = load(HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py",
               "earned_primary_secondary_preservation")

def flags(torch):
    return [torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]

def restore_flags(torch, wanted):
    errors = []
    setters = [lambda: torch.use_deterministic_algorithms(wanted[0], warn_only=wanted[1])]
    matmul = torch.backends.cuda.matmul
    setters += [lambda key=key, value=value: setattr(matmul, key, value) for key, value in zip(
        ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"), wanted[2:])]
    for setter in setters:
        try:
            setter()
        except BaseException as error:
            errors.append(dict(type=type(error).__name__, message=str(error)))
    return errors

class Owner:
    def __init__(self, native, torch, registry, rank, mode, *, root_admitted=False):
        require(root_admitted is True and rank in range(6) and mode == "candidate",
                "Held original warm/reset/Adam1 physical0-5 candidate")
        require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and flags(torch) == [False]*5,
                "Pre-CUDA workspace and external False5")
        self.native, self.torch, self.registry = native, torch, registry
        self.rank, self.mode = rank, mode
        self.original = native.tiled_attention_forward
        self.native_backward = native._ReleasedInputsBackward.backward
        self.core = candidate.create(torch, enabled=True)
        self.step, self.active, self.closed, self.attempted = 0, None, False, False
        self.calls = {step: {phase: {kind: 0 for kind in ("local", "global")}
                     for phase in ("forward", "backward")} for step in (0,1)}
        self.restored, self.secondary_errors, self.maximum_logical_saved_QKV_bytes = 0, [], 0
        self.batch = None
        self.strict = self  # Existing training step callback interface only; no SDPA Scope inheritance.
        owner = self

        class Centered(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, window):
                owner.core.validate(q,k,v,window=window)
                ctx.save_for_backward(q,k,v)
                ctx.window = window
                ctx.strides = tuple(tuple(x.stride()) for x in (q,k,v))
                owner.maximum_logical_saved_QKV_bytes = max(owner.maximum_logical_saved_QKV_bytes,
                    sum(x.numel()*x.element_size() for x in (q,k,v)))
                with owner.region("forward", window):
                    return owner.core.forward(q,k,v,window)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, incoming):
                q,k,v = ctx.saved_tensors
                require(tuple(tuple(x.stride()) for x in (q,k,v)) == ctx.strides,
                        "Original saved GPU tensor strides; autograd checks versions")
                with owner.region("backward", ctx.window):
                    gradients = owner.core.vjp(q,k,v,incoming,ctx.window)
                return (*gradients, None)

        def forward(module, query, key, value, attention_mask, dropout=0.0,
                    scaling=None, is_causal=None, position_bias=None, **kwargs):
            require(dropout == 0 and scaling == 1.0 and is_causal is not False
                    and module.is_causal and position_bias is None
                    and not kwargs.get("output_attentions",False), "Original causal scale1/dropout0 contract")
            window = module.sliding_window
            require(isinstance(attention_mask,native.TrainingMask) and attention_mask.length == query.shape[2]
                    and attention_mask.window == window
                    and query.shape[1] == key.shape[1]*module.num_key_value_groups,
                    "Original TrainingMask and GQA boundary")
            return Centered.apply(query,key,value,window), None

        self.private = SimpleNamespace(tiled_attention_forward=forward, backward_class=Centered)

    @contextmanager
    def region(self, phase, window):
        require(not self.closed and self.active is None and flags(self.torch) == [False]*5
                and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Private manual phase entry")
        self.active, primary = phase, None
        try:
            self.torch.use_deterministic_algorithms(True,warn_only=False)
            matmul = self.torch.backends.cuda.matmul
            matmul.allow_tf32 = matmul.allow_bf16_reduced_precision_reduction = matmul.allow_fp16_reduced_precision_reduction = False
            require(flags(self.torch) == [True,False,False,False,False], "Manual deterministic precision flags")
            yield
            require(flags(self.torch) == [True,False,False,False,False], "Manual flags unchanged by body")
            self.calls[self.step][phase]["global" if window is None else "local"] += 1
        except BaseException as error:
            primary = error
            raise
        finally:
            errors = restore_flags(self.torch,[False]*5)
            self.secondary_errors.extend(dict(stage=phase+"_flag_restore",**e) for e in errors)
            restored = not errors and flags(self.torch) == [False]*5
            self.restored += int(restored)
            self.active = None
            if not restored and primary is None:
                raise RuntimeError("Manual phase restoration failed")

    def set_step(self, repetition, batch_index, batch_sha, initial_sha, targets):
        require(self.step == 0 and self.active is None and repetition == 1 and batch_index == 0
                and targets == 417 and len(batch_sha) == len(initial_sha) == 64,
                "Original genuine Adam1/batch0 after warmup/reset")
        require(self.calls[0] == {"forward":{"local":100,"global":20},
                                  "backward":{"local":50,"global":10}}, "Full original warmup and outer replay")
        self.step, self.batch = 1, (batch_sha,initial_sha,targets)

    def start(self):
        require(self.registry[self.native.NAME] is self.original, "Original registry boundary before replacement")
        self.attempted = True
        self.registry.register(self.native.NAME,self.private.tiled_attention_forward)
        require(self.registry[self.native.NAME] is self.private.tiled_attention_forward,
                "Private model dispatch alias")
        return self

    def finish(self, completed):
        require(not self.closed and self.active is None, "One complete private dispatch close")
        self.closed = True
        errors = []
        if completed:
            try:
                expected = {"forward":{"local":100,"global":20},"backward":{"local":50,"global":10}}
                require(self.step == 1 and self.calls == {0:expected,1:expected} and self.restored == 360
                        and not self.secondary_errors and flags(self.torch) == [False]*5,
                        "New manual warm+Adam1:240FW/120VJP/360regions, not old nested SDPA counts")
                require(self.core.ledger == dict(forward_mm=20160,backward_mm=44160,FP32_output_mm=64320,
                    BF16_input_mm=64320,analytic_one_key_rows=3840,KV_group_adds=8640,outer_KV_adds=6720),
                    "Original50local/10global warm/replay/update1 manual ledger")
            except BaseException as error:
                errors.append(("manual_count_contract",error))
        if self.attempted:
            try:
                require(self.registry[self.native.NAME] is self.private.tiled_attention_forward,
                        "Only restore the private registry entry we own")
                self.registry.register(self.native.NAME,self.original)
                require(self.registry[self.native.NAME] is self.original,"Original registry restored")
            except BaseException as error:
                errors.append(("manual_registry_cleanup",error))
        require(self.native._ReleasedInputsBackward.backward is self.native_backward,"Native class unchanged")
        self.cleanup_record = dict(rank=self.rank,mode=self.mode,completed=completed and not errors,
            manual_calls=self.calls,regions_restored=self.restored,manual_mm_ledger=dict(self.core.ledger),
            registry_restored=self.registry[self.native.NAME] is self.original,native_class_unchanged=True,
            secondary_errors=self.secondary_errors,
            cleanup_errors=[dict(stage=s,type=type(e).__name__,message=str(e)) for s,e in errors],
            maximum_logical_saved_QKV_bytes=self.maximum_logical_saved_QKV_bytes,
            saved_tensors_scope="Same three GPU QKV references as native; storage aliases and actual peak remain unknown",
            no_P_retention=True,all_qualification_held=True)
        require(not errors and not self.secondary_errors,"Private manual close failures: "+repr(self.cleanup_record))
        return self.cleanup_record

def build(native, torch, registry, rank, mode, *, root_admitted=False):
    owner = Owner(native,torch,registry,rank,mode,root_admitted=root_admitted)
    try:
        return owner.start()
    except BaseException as primary:
        try:
            owner.finish(False)
        except BaseException as secondary:
            cleanup.retain_secondaries(primary,[("manual_constructor_rollback",secondary)])
        raise

def install(policy, rank, mode, *, root_admitted=False):
    require(root_admitted is True,"Default-off helper; future independently admitted worker required")
    import torch
    import gemma_tiled_efficient_training_v8 as native
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    require(policy.config._attn_implementation == native.NAME,"Original selected model interface")
    return build(native,torch,ALL_ATTENTION_FUNCTIONS,rank,mode,root_admitted=True)
