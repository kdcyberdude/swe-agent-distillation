"""Private v8 nested-gradient flag scope; original tensor arithmetic is unchanged."""
from contextlib import contextmanager
import hashlib
import inspect
import os
from pathlib import Path
import textwrap

BACKEND_SHA = "ecd19262757be22d0217a2aae561c2fb955ab92b202787960c9ad5907c61351e"
BEFORE = "                        gradients = torch.autograd.grad(output, (q, k, v),\n                            grad_output[:, start:end, q_start:q_stop].transpose(1, 2))\n"
AFTER = "                        with _strict_attention_backward_region():\n                            gradients = torch.autograd.grad(output, (q, k, v),\n                                grad_output[:, start:end, q_start:q_stop].transpose(1, 2))\n"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def failure(error):
    return {"type": type(error).__name__, "message": str(error)}


def flags(torch):
    return [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]


def instrument(source):
    require(source.count(BEFORE) == 1 and "_strict_attention_backward_region" not in source, "One exact original v8 nested grad seam")
    changed = source.replace(BEFORE, AFTER, 1)
    require(changed.replace(AFTER, BEFORE, 1) == source, "Complete original backward inverse")
    return changed


class Scope:
    def __init__(self, backend, torch, rank, mode):
        self.torch, self.rank, self.mode = torch, rank, mode
        self.cls = backend._ReleasedInputsBackward
        self.original = self.cls.backward
        self.active = self.closed = False
        self.step = {"repetition": 0, "scope": "Original warmup before reset"}
        self.environment = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        self.counts = {"warmup": 0, "productive": 0}
        self.region_returns = self.backward_returns = self.backward_calls = 0
        self.secondary_errors = []
        require(self.environment is None and flags(torch) == [False] * 5, "Original CUBLASNone and False5 after original init")
        require(hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() == BACKEND_SHA,
                "Exact installed original v8 source")
        source = inspect.getsource(self.original)
        require("@staticmethod\n" in source and "@once_differentiable\n" in source, "Original static/once-differentiable decorators")
        changed = instrument(source)
        namespace = {**vars(backend), "_strict_attention_backward_region": self.region}
        exec(compile(textwrap.dedent(changed), "<strict_v8_nested_grad_only>", "exec"), namespace)
        candidate = namespace["backward"].__func__
        self.source_inverse = {"original_backward_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "strict_backward_sha256": hashlib.sha256(changed.encode()).hexdigest(), "whole_one_seam_inverse": True,
            "original_CPU_accumulation_cast_return_and_tensor_operations_unchanged": True}
        def observed_backward(ctx, grad_output):
            require(not self.active and flags(torch) == [False] * 5, "Original flags entering complete attention backward")
            self.backward_calls += 1
            primary = None
            try:
                result = candidate(ctx, grad_output)
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    require(not self.active and flags(torch) == [False] * 5, "False5 before complete attention return/outer linear VJP")
                    if primary is None:
                        self.backward_returns += 1
                except BaseException as secondary:
                    self.secondary_errors.append(failure(secondary))
                    if primary is None:
                        raise
            return result
        self.installed = observed_backward
        # No fallible constructor work follows this single owned assignment.
        self.cls.backward = staticmethod(self.installed)

    @contextmanager
    def region(self):
        require(not self.closed and not self.active and flags(self.torch) == [False] * 5,
                "Serialized original False5 nested-gradient entry")
        require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == self.environment, "CUBLAS environment untouched")
        previous = flags(self.torch)
        self.active = True
        primary = None
        try:
            self.torch.use_deterministic_algorithms(True, warn_only=False)
            require(flags(self.torch) == [True, False, False, False, False], "StrictTrue/warnFalse only in original nested grad")
            key = "productive" if self.step["repetition"] == 1 else "warmup"
            self.counts[key] += 1
            yield
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                self.torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
                require(flags(self.torch) == previous == [False] * 5,
                        "Exact original flags restored before CPU accumulation")
                require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == self.environment, "CUBLAS environment unchanged after nested grad")
                self.region_returns += 1
            except BaseException as secondary:
                self.secondary_errors.append(failure(secondary))
                if primary is None:
                    raise
            finally:
                self.active = False

    def set_step(self, repetition, batch_index, batch_sha, initial_sha, targets):
        require(not self.active and not self.closed and repetition == 1 and batch_index == 0 and targets == 417
                and len(batch_sha) == len(initial_sha) == 64 and self.counts["warmup"] > 0,
                "Original productive step only after completed warmup/reset/commoninitial220")
        self.step = {"repetition": repetition, "batch_index": batch_index, "batch_sha256": batch_sha,
                     "initial_adapter_sha256": initial_sha, "global_target_tokens": targets}

    def finish(self, completed):
        require(not self.closed, "One owned strict helper close")
        errors = []
        if self.cls.backward is not self.installed:
            errors.append("Owned strict class backward identity changed")
        self.cls.backward = staticmethod(self.original)
        self.closed = True
        if flags(self.torch) != [False] * 5:
            try:
                self.torch.use_deterministic_algorithms(False, warn_only=False)
            except BaseException as secondary:
                errors.append(failure(secondary))
        if self.active or flags(self.torch) != [False] * 5:
            errors.append("Strict flag region escaped attention backward")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != self.environment:
            errors.append("CUBLAS environment changed")
        errors += self.secondary_errors
        if completed and (not all(self.counts.values()) or self.region_returns != sum(self.counts.values())
                          or self.backward_returns != self.backward_calls):
            errors.append("Missing warmup/productive strict region or complete-return evidence")
        require(not errors, "Strict helper cleanup/counts: " + repr(errors))
        return {"rank": self.rank, "mode": self.mode, "completed": completed,
                "class_backward_restored": self.cls.backward is self.original, "flags_final": flags(self.torch),
                "CUBLAS_WORKSPACE_CONFIG": self.environment, "CUBLAS_environment_unchanged": True,
                "strict_region_counts": dict(self.counts), "regions_restored_before_CPU_accumulation": self.region_returns,
                "complete_backward_calls": self.backward_calls, "False5_complete_backward_returns": self.backward_returns,
                "productive_step": self.step, "source_inverse": self.source_inverse,
                "secondary_errors": [], "scope": "Nested attention gradient flag policy only; no linearVJP/clip/Adam change or qualification"}


def install(policy, rank, mode, *, root_admitted=False):
    require(root_admitted is True and mode in ("control", "candidate"), "Default-off root strict helper admission")
    import torch
    import gemma_tiled_efficient_training_v8 as backend
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    require(policy.config._attn_implementation == backend.NAME
            and ALL_ATTENTION_FUNCTIONS[backend.NAME] is backend.tiled_attention_forward,
            "Actual original v25 factory registered v8 backend")
    return Scope(backend, torch, rank, mode)
