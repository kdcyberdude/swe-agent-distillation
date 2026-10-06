"""Disabled four-stream V8 with ordered GPU FP32 KV adds; exact bytes unqualified."""
import hashlib
from pathlib import Path
from contextlib import contextmanager, ExitStack
import torch
from torch.autograd.function import once_differentiable
import gemma_tiled_efficient_training_v8 as original

if hashlib.sha256(Path(__file__).with_name('gemma_V8_four_stable_streams_component_v1.py').read_bytes()).hexdigest() != '66a5a10f4689c663a854bb6a2a4e1942aadb23d8c58e68910436d78ad3390aae':
    raise RuntimeError('Exact original four-stream source required')

NAME = 'gemma_V8_four_stream_GPU_KV_accum_component_v1'
TrainingMask, training_mask = original.TrainingMask, original.training_mask
QUERY_CHUNK, BACKWARD_QUERY_HEAD_CHUNK = original.QUERY_CHUNK, original.BACKWARD_QUERY_HEAD_CHUNK
kernel = original.kernel
_return_gradients = original._return_gradients
_streams = None
_drain_stream = None
_readout = {}
_scope_readout = {}


def _fence_one(index, stream):
    stream.synchronize()
    _scope_readout['fenced_streams'][index] = True


def _fence_drain():
    _drain_stream.synchronize()
    _scope_readout['drain_stream_fenced'] = True


def _fence_all(streams):
    # ExitStack runs every callback even if one synchronization raises.
    with ExitStack() as fences:
        if _drain_stream is not None:
            fences.callback(_fence_drain)
        for index, stream in enumerate(streams):
            fences.callback(_fence_one, index, stream)


@contextmanager
def _compute_stream_scope(device):
    """The caller retains four streams for the complete bounded component scope."""
    global _streams, _scope_readout
    if _streams is not None:
        raise RuntimeError('Four-stream scopes cannot nest')
    pair = tuple(torch.cuda.Stream(device=device) for _ in range(4))
    _streams = pair
    _scope_readout = {'eligible_forwards': 0, 'eligible_backwards': 0, 'inner_calls': 0,
        'drained_calls': 0, 'max_pending_calls': 0, 'fallback_forwards': 0,
        'fallback_lengths': {}, 'stream_handles': [stream.cuda_stream for stream in pair],
        'fenced_streams': [False] * 4, 'all_streams_fenced': False, 'closed': False,
        'state_cleared': False, 'whole_model_or_policy_qualified': False}
    try:
        yield
    finally:
        try:
            _fence_all(pair)
        finally:
            _streams = None
            _scope_readout['all_streams_fenced'] = all(_scope_readout['fenced_streams']) and _scope_readout.get('drain_stream_fenced', False)
            _scope_readout['closed'] = _scope_readout['state_cleared'] = True


@contextmanager
def stream_scope(device, *, enabled=False):
    """No streams or accumulator work by default; isolated explicit scope only."""
    global _drain_stream
    if _streams is not None or _drain_stream is not None:
        raise RuntimeError('GPU KV scopes cannot nest')
    if not enabled:
        yield
        return
    _drain_stream = torch.cuda.Stream(device=device)
    try:
        with _compute_stream_scope(device):
            _scope_readout['drain_stream_handle'] = _drain_stream.cuda_stream
            _scope_readout['drain_stream_fenced'] = False
            yield
    finally:
        _drain_stream = None


def backward_readout():
    return dict(_readout)


def scope_readout():
    return {**_scope_readout, 'fallback_lengths': dict(_scope_readout.get('fallback_lengths', {})),
            'fenced_streams': list(_scope_readout.get('fenced_streams', [])),
            'stream_handles': list(_scope_readout.get('stream_handles', []))}


def _enqueue_KV(grad_key, grad_value, gradients, bounds):
    _, _, _, end, head, head_end, k_start = bounds
    with torch.cuda.stream(_drain_stream):
        gradients[1].record_stream(_drain_stream)
        gradients[2].record_stream(_drain_stream)
        grad_key[:, head:head_end, k_start:end].add_(gradients[1])
        grad_value[:, head:head_end, k_start:end].add_(gradients[2])


class _GPUKVFourStreamBackward(original._ReleasedInputsBackward):
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        global _readout
        query, key, value = ctx.saved_tensors
        query_device, key_device, value_device = query.device, key.device, value.device
        key_dtype, value_dtype = key.dtype, value.dtype
        grad_query = torch.empty_like(query, device='cpu')
        grad_key = torch.zeros_like(key, dtype=torch.float32, device=key.device)
        grad_value = torch.zeros_like(value, dtype=torch.float32, device=value.device)
        groups = query.shape[1] // key.shape[1]
        kv_chunk = max(1, BACKWARD_QUERY_HEAD_CHUNK // groups)
        streams = _streams
        if streams is None or _drain_stream is None:
            raise RuntimeError('Caller four-stream scope ended before backward')
        producer = torch.cuda.current_stream(query.device)
        _drain_stream.wait_stream(producer)
        grad_key.record_stream(_drain_stream)
        grad_value.record_stream(_drain_stream)
        for stream in streams:
            stream.wait_stream(producer)
            for tensor in (query, key, value, grad_output):
                tensor.record_stream(stream)
        pending = []
        calls = max_pending = drained = 0

        def drain():
            nonlocal drained
            stream, event, bounds, tensors = pending[0]
            q_start, q_stop, start, end, head, head_end, k_start = bounds
            q, k, v, output, gradients = tensors
            event.synchronize()
            with torch.cuda.stream(stream):
                grad_query[:, q_start:q_stop, start:end].copy_(gradients[0])
            _enqueue_KV(grad_key, grad_value, gradients, bounds)
            pending.pop(0)
            drained += 1

        try:
            for start in reversed(range(0, query.shape[2], QUERY_CHUNK)):
                end = min(start + QUERY_CHUNK, query.shape[2])
                k_start = 0 if ctx.window is None else max(0, start - ctx.window + 1)
                for head in reversed(range(0, key.shape[1], kv_chunk)):
                    head_end = min(head + kv_chunk, key.shape[1])
                    q_begin, q_end = head * groups, head_end * groups
                    for q_start in reversed(range(q_begin, q_end, BACKWARD_QUERY_HEAD_CHUNK)):
                        q_stop = min(q_start + BACKWARD_QUERY_HEAD_CHUNK, q_end)
                        stream = streams[calls % 4]
                        with torch.cuda.stream(stream), torch.enable_grad():
                            q = query[:, q_start:q_stop, start:end].detach().requires_grad_()
                            k = key[:, head:head_end, k_start:end].detach().float().requires_grad_()
                            v = value[:, head:head_end, k_start:end].detach().float().requires_grad_()
                            output = kernel._attend(q, k, v, start, k_start, ctx.window, ctx.scaling)
                            gradients = torch.autograd.grad(output, (q, k, v),
                                grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                            event = torch.cuda.Event()
                            event.record(stream)
                        pending.append((stream, event, (q_start, q_stop, start, end, head, head_end, k_start),
                                        (q, k, v, output, gradients)))
                        del q, k, v, output, gradients, event
                        calls += 1
                        max_pending = max(max_pending, len(pending))
                        if len(pending) == 4:
                            drain()
            while pending:
                drain()
            _drain_stream.synchronize()
            grad_key = grad_key.cpu()
            grad_value = grad_value.cpu()
        except BaseException:
            # Retain front packet and all inputs until all four compute streams and drain are fenced.
            _fence_all(streams)
            raise
        _readout = {'mode': 'four_stable_streams_GPU_KV_original_inner_calls', 'calls': calls,
            'drained_calls': drained, 'max_pending_calls': max_pending, 'stream_count': 4,
            'stream_handles': [stream.cuda_stream for stream in streams],
            'original_CPU_add_order': False, 'original_FP32_add_traversal_order': True,
            'KV_accumulation_device': 'cuda', 'KV_CPU_copies': 2,
            'KV_accumulator_bytes': grad_key.numel() * grad_key.element_size() + grad_value.numel() * grad_value.element_size(),
            'drain_stream_handle': _drain_stream.cuda_stream, 'original_head_chunk': 4, 'original_query_chunk': 1024,
            'actual_overlap_measured': False, 'whole_model_or_policy_qualified': False}
        _scope_readout['eligible_backwards'] += 1
        _scope_readout['inner_calls'] += calls
        _scope_readout['drained_calls'] += drained
        _scope_readout['max_pending_calls'] = max(_scope_readout['max_pending_calls'], max_pending)
        del query, key, value
        gradients = _return_gradients(grad_query, grad_key, grad_value, query_device,
            key_device, value_device, key_dtype, value_dtype)
        return (*gradients, None, None, None, None, None, None, None)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    global _readout
    window = getattr(module, 'sliding_window', None)
    eligible = _streams is not None and query.device.type == 'cuda' \
        and query.dtype == key.dtype == value.dtype == torch.bfloat16 \
        and query.shape[0] == key.shape[0] == value.shape[0] == 1 \
        and query.shape[1] == 32 and key.shape == value.shape \
        and query.shape[2] == key.shape[2] and 0 < query.shape[2] <= 8767 \
        and ((key.shape[1], query.shape[3], key.shape[3], window) in ((4, 512, 512, None), (16, 256, 256, 1024)))
    if not eligible:
        if _streams is not None:
            _scope_readout['fallback_forwards'] += 1
            length = str(query.shape[2])
            counts = _scope_readout['fallback_lengths']
            counts[length] = counts.get(length, 0) + 1
        _readout = {'mode': 'original_V8_fallback', 'auxiliary_tensor_work': False,
                    'whole_model_or_policy_qualified': False}
        return original.tiled_attention_forward(module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, position_bias=position_bias, **kwargs)
    _scope_readout['eligible_forwards'] += 1
    return _GPUKVFourStreamBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
