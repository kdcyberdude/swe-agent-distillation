"""Bounded checkpoint cache for sixteen local and seven global outputs.

Only the low-level operation is cached. The enclosing custom autograd forward,
projections, and shared-KV dictionary writes still execute during replay.
"""
from contextlib import contextmanager
from functools import partial


def _output_bytes(torch, output):
    storages = {}
    for value in output:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[(value.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def _context_factory(torch, metadata, layer_stats):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    operations = (torch.ops.aten._efficient_attention_forward.default,
                  torch.ops.aten._flash_attention_forward.default)

    def context_fn():
        saved_bytes = 0

        def policy(ctx, op, *args, **kwargs):
            nonlocal saved_bytes
            if op not in operations:
                return CheckpointPolicy.PREFER_RECOMPUTE
            if saved_bytes:
                raise RuntimeError("Expected one local attention operation per selected layer")
            saved_bytes = _output_bytes(torch, ctx.op_output)
            retained = metadata["cached_output_bytes"] + saved_bytes
            if retained > metadata["max_output_bytes"]:
                raise RuntimeError("Attention checkpoint cache exceeds its output-byte bound")
            metadata["cached_output_bytes"] = retained
            metadata["peak_cached_output_bytes"] = max(metadata["peak_cached_output_bytes"], retained)
            metadata["saved_output_bytes_total"] += saved_bytes
            metadata["cached_forward_calls"] += 1
            layer_stats["cached_forward_calls"] += 1
            return CheckpointPolicy.MUST_SAVE

        class ReplayMeter(TorchDispatchMode):
            def __torch_dispatch__(self, op, types, args=(), kwargs=None):
                nonlocal saved_bytes
                output = op(*args, **(kwargs or {}))
                if op in operations:
                    if not saved_bytes:
                        raise RuntimeError("Local attention replay has no retained output")
                    metadata["cached_output_bytes"] -= saved_bytes
                    saved_bytes = 0
                    metadata["reused_forward_calls"] += 1
                    layer_stats["reused_forward_calls"] += 1
                return output

        forward, replay = create_selective_checkpoint_contexts(policy)

        @contextmanager
        def measured_replay():
            with replay, ReplayMeter():
                yield

        return forward, measured_replay()

    return context_fn


def _install(torch, text, metadata, local_layer_count):
    from torch.utils.checkpoint import checkpoint

    local = [(index, layer) for index, layer in enumerate(text.layers)
             if layer.self_attn.is_sliding]
    if len(local) < local_layer_count:
        raise ValueError("Fewer local layers than requested attention caches")
    replacements = []
    selected = sorted((local[-local_layer_count:] if local_layer_count else []) + [(index, layer) for index, layer in enumerate(text.layers) if not layer.self_attn.is_sliding])
    for index, layer in selected:
        original = getattr(layer, "_gradient_checkpointing_func", None)
        if (not layer.gradient_checkpointing or not isinstance(original, partial)
                or original.func is not checkpoint or original.args
                or original.keywords.get("use_reentrant") is not False
                or "context_fn" in original.keywords):
            raise ValueError("Expected the original nonreentrant checkpoint without another context")
        layer_stats = {"cached_forward_calls": 0, "reused_forward_calls": 0}
        metadata["layers"][str(index)] = layer_stats
        replacement = partial(original, context_fn=_context_factory(torch, metadata, layer_stats))
        replacements.append((layer, original, replacement))
    # Validate every selected layer before changing any checkpoint callable.
    for layer, _, replacement in replacements:
        layer._gradient_checkpointing_func = replacement
    metadata["selected_layer_indices"] = [index for index, _ in selected]
    return replacements


@contextmanager
def binding(torch, gemma, *, enabled=False, local_layer_count=8, max_output_bytes=1300 * 2**20):
    """Install after the unchanged HF checkpoint enable call; yield live counters.

    This eager-only cache supports one model and one backward per forward, as
    required by the bounded training runner. Output-byte accounting includes
    the entire low-level result tuple and PyTorch retains its mutation checks.
    """
    if enabled is not True or local_layer_count < 0 or max_output_bytes <= 0:
        raise ValueError("Explicit cache selection and positive bounds required")
    cls = gemma.Gemma4TextModel
    original = cls.gradient_checkpointing_enable
    owned_method = "gradient_checkpointing_enable" in cls.__dict__
    replacements = []
    metadata = {"selected_layer_indices": [], "max_output_bytes": max_output_bytes,
                "cached_output_bytes": 0, "peak_cached_output_bytes": 0,
                "saved_output_bytes_total": 0, "cached_forward_calls": 0,
                "reused_forward_calls": 0, "layers": {}}

    def enable(text, *args, **kwargs):
        if replacements:
            raise RuntimeError("Attention cache binding expects one checkpoint enable call")
        result = original(text, *args, **kwargs)
        replacements.extend(_install(torch, text, metadata, local_layer_count))
        return result

    cls.gradient_checkpointing_enable = enable
    try:
        yield metadata
    finally:
        if owned_method:
            cls.gradient_checkpointing_enable = original
        else:
            del cls.gradient_checkpointing_enable
        for layer, original_checkpoint, replacement in replacements:
            if layer._gradient_checkpointing_func is replacement:
                layer._gradient_checkpointing_func = original_checkpoint
