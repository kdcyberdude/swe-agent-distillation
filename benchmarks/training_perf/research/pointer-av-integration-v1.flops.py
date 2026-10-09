"""Count observed matrix arithmetic without inferring FLOPs from GPU busy time."""
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.distributed.tensor import DTensor


class MatrixArithmetic(TorchDispatchMode):
    def __init__(self, device_type="cuda"):
        super().__init__()
        self.device_type = device_type
        self.phase = "forward"
        self.executed = {"forward": 0, "backward": 0}
        self.model_forward_and_vjp = 0
        self.native_calls = {"forward": 0, "backward": 0}
        self.pointer_av_calls = {"forward": 0, "backward": 0}
        self.aten_calls = {"forward": 0, "backward": 0}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        if name == "gpu_setup::pointer_av":
            probability, value, tokens = args
            if probability.device.type == value.device.type == self.device_type:
                width = 640 + tokens % 64
                self.executed[self.phase] += 2 * 8 * probability.shape[2] * 64 * width * 256
                self.pointer_av_calls[self.phase] += 1
        if name in ("aten::mm", "aten::bmm", "aten::addmm"):
            left, right = args[1:3] if name == "aten::addmm" else args[:2]
            if (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                    and not isinstance(left, DTensor) and not isinstance(right, DTensor)
                    and left.device.type == right.device.type == self.device_type
                    and left.is_floating_point() and right.is_floating_point()):
                batch = left.shape[0] if name == "aten::bmm" else 1
                work = 2 * batch * left.shape[-2] * left.shape[-1] * right.shape[-1]
                self.executed[self.phase] += work
                self.aten_calls[self.phase] += 1
                if self.phase == "forward":
                    # A matrix product plus each required operand gradient;
                    # excludes checkpoint replay from the useful-model count.
                    self.model_forward_and_vjp += work * (1 + int(left.requires_grad) + int(right.requires_grad))
        return func(*args, **(kwargs or {}))

    @contextmanager
    def native_scope(self):
        import qat_actor_native_marlin_linear_v4 as native
        original = native._native_forward

        def counted(inputs, spec):
            n, k = spec["group_shape"]
            tokens = inputs.numel() // k
            self.executed[self.phase] += 2 * tokens * n * k
            self.native_calls[self.phase] += 1
            if self.phase == "forward":
                first, last = spec["output_slice"]
                useful = 2 * tokens * (last - first) * k
                self.model_forward_and_vjp += useful * (1 + int(inputs.requires_grad))
            return original(inputs, spec)

        native._native_forward = counted
        try:
            with self:
                yield self
        finally:
            if native._native_forward is not counted:
                raise RuntimeError("Native arithmetic observer was replaced during profiling")
            native._native_forward = original

    def report(self, policy, tokens):
        # Algorithmic causal attention work: QK and AV forward, and their
        # Q/K/V derivatives. GEMM/tile padding and recomputation are excluded.
        attention = 0
        for index, layer in enumerate(policy.text_model.layers):
            attn = layer.self_attn
            local = policy.config.layer_types[index] == "sliding_attention"
            window = min(tokens, policy.config.sliding_window) if local else tokens
            pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
            dim = attn.head_dim
            # Layer0's frozen K projection has no trainable input path.
            factor = 10 if index == 0 else 12
            attention += factor * policy.config.num_attention_heads * dim * pairs
        return {"observed_matrix_flops_by_phase": self.executed,
                "observed_native_group_gemm_calls": self.native_calls,
                "observed_aten_matrix_calls": self.aten_calls,
                "observed_pointer_av_calls": self.pointer_av_calls,
                "useful_projection_head_lora_forward_and_vjp_flops": self.model_forward_and_vjp,
                "algorithmic_attention_forward_and_backward_flops_estimate": attention,
                "useful_model_training_flops_estimate": self.model_forward_and_vjp + attention,
                "executed_covered_matrix_flops": sum(self.executed.values()),
                "scope": "BF16-equivalent matrix arithmetic, not a hardware instruction counter",
                "assumptions": [
                    "One FMA is two FLOPs; no 6N full-weight-training formula",
                    "Actual native fused group shapes count executed dense-equivalent work",
                    "Useful native work uses the requested output slice and required frozen-base input VJP",
                    "ATen forward products account for required operand gradients; DTensor logical redispatches are excluded",
                    "Attention estimate uses exact causal/window geometry and configured head dimensions",
                    "Softmax, norms, activations, reductions and optimizer scalar arithmetic are omitted",
                    "Executed covered work includes observed matrix recomputation but omits custom attention replay/padding",
                    "Useful-model count excludes recomputation; it is an estimate with the listed coverage"]}
