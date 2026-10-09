"""Retain selected frozen MLP GEMM outputs instead of recomputing them."""
from contextlib import contextmanager

import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from torch.utils._python_dispatch import TorchDispatchMode


def configure(text, mode):
    selected = []
    pointers = set()
    projections = {}
    capacity = torch.cuda.get_device_properties(next(text.parameters()).device).total_memory if mode in ("mlp_capacity", "mlp_window_capacity") else None
    for index, layer in enumerate(text.layers):
        narrow = layer.mlp.intermediate_size == text.config.intermediate_size
        full = narrow or (mode in ("mlp_half", "mlp_capacity", "mlp_window_capacity") and index % 2 == 0)
        if mode == "mlp_capacity":
            # The measured 8k batch leaves room for all MLP products on 32 GiB
            # boards. On 24 GiB retain three more wide layers and all down
            # projections, whose output is small relative to avoided work.
            full |= capacity > 28 * 2**30 or index < 21
        elif mode == "mlp_window_capacity":
            # Dense backward buffers in the packed-score candidate need more
            # working space on 24 GiB boards. Keep half the wide gate/up outputs
            # and all down outputs there; 32 GiB retains the full MLP cache.
            full |= capacity > 28 * 2**30
        names = ("gate_proj", "up_proj", "down_proj") if full else (("down_proj",) if mode in ("mlp_capacity", "mlp_window_capacity") else ())
        if names:
            selected.append(index)
            projections[index] = names
            pointers.update(getattr(layer.mlp, name).weight.data_ptr() for name in names)
    counts = {"saved_calls": 0, "reused_calls": 0, "saved_output_bytes": 0, "avoided_matrix_flops": 0}

    def selected_mm(op, args):
        return op == torch.ops.aten.mm.default and args[1].data_ptr() in pointers

    def policy(ctx, op, *args, **kwargs):
        if selected_mm(op, args):
            counts["saved_calls"] += 1
            counts["saved_output_bytes"] += args[0].shape[0] * args[1].shape[1] * args[0].element_size()
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    class ReplayObserver(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            # Torch 2.13 reuses the forward policy decision without calling it again.
            # Observe above the replay cache; the lower arithmetic observer sees only
            # operations actually executed, so cached GEMMs are excluded from FLOPs.
            if selected_mm(op, args):
                counts["reused_calls"] += 1
                counts["avoided_matrix_flops"] += 2 * args[0].shape[0] * args[0].shape[1] * args[1].shape[1]
            return op(*args, **(kwargs or {}))

    def contexts():
        forward, cached = create_selective_checkpoint_contexts(policy)

        @contextmanager
        def replay():
            with cached, ReplayObserver():
                yield

        return forward, replay()

    metadata = {"mode": mode, "layer_indices": selected, "projections": projections, "device_capacity_bytes": capacity,
                "policy": "Save listed frozen MLP projection outputs; recompute other operations. Capacity policy is a measured 8k experiment, not an arbitrary-context memory guarantee.",
                "counts": counts}
    return contexts, metadata
