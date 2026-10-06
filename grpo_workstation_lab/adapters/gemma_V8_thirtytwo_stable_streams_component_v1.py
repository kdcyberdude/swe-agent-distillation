"""Default-off original V8 calls on 32 stable streams with ordered CPU drains."""
from contextlib import contextmanager, ExitStack
import torch
from torch.autograd.function import once_differentiable
import gemma_tiled_efficient_training_v8 as original

NAME = 'gemma_V8_thirtytwo_stable_streams_component_v1'
TrainingMask, training_mask = original.TrainingMask, original.training_mask
QUERY_CHUNK, BACKWARD_QUERY_HEAD_CHUNK = original.QUERY_CHUNK, original.BACKWARD_QUERY_HEAD_CHUNK
kernel = original.kernel
_return_gradients = original._return_gradients
_streams = None
_readout = {}
_scope_readout = {}


def _fence_one(index, stream):
    stream.synchronize()
    _scope_readout['fenced_streams'][index] = True


def _fence_all(streams):
    # ExitStack runs every callback even if one synchronization raises.
    with ExitStack() as fences:
        for index, stream in enumerate(streams):
            fences.callback(_fence_one, index, stream)


@contextmanager
def stream_scope(device):
    """The caller retains 32 streams for the complete bounded component scope."""
    global _streams, _scope_readout
    if _streams is not None:
        raise RuntimeError('32-stream scopes cannot nest')
    pair = tuple(torch.cuda.Stream(device=device) for _ in range(32))
    _streams = pair
    _scope_readout = {'eligible_forwards': 0, 'eligible_backwards': 0, 'inner_calls': 0,
        'drained_calls': 0, 'max_pending_calls': 0, 'fallback_forwards': 0,
        'fallback_lengths': {}, 'stream_handles': [stream.cuda_stream for stream in pair],
        'fenced_streams': [False] * 32, 'all_streams_fenced': False, 'closed': False,
        'state_cleared': False, 'whole_model_or_policy_qualified': False}
    try:
        yield
    finally:
        try:
            _fence_all(pair)
        finally:
            _streams = None
            _scope_readout['all_streams_fenced'] = all(_scope_readout['fenced_streams'])
            _scope_readout['closed'] = _scope_readout['state_cleared'] = True


def backward_readout():
    return dict(_readout)


def scope_readout():
    return {**_scope_readout, 'fallback_lengths': dict(_scope_readout.get('fallback_lengths', {})),
            'fenced_streams': list(_scope_readout.get('fenced_streams', [])),
            'stream_handles': list(_scope_readout.get('stream_handles', []))}


class _ThirtytwoStreamBackward(original._ReleasedInputsBackward):
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        global _readout
        query, key, value = ctx.saved_tensors
        query_device, key_device, value_device = query.device, key.device, value.device
        key_dtype, value_dtype = key.dtype, value.dtype
        grad_query = torch.empty_like(query, device='cpu')
        grad_key = torch.zeros_like(key, dtype=torch.float32, device='cpu')
        grad_value = torch.zeros_like(value, dtype=torch.float32, device='cpu')
        groups = query.shape[1] // key.shape[1]
        kv_chunk = max(1, BACKWARD_QUERY_HEAD_CHUNK // groups)
        streams = _streams
        if streams is None:
            raise RuntimeError('Caller 32-stream scope ended before backward')
        producer = torch.cuda.current_stream(query.device)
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
                grad_key[:, head:head_end, k_start:end].add_(gradients[1].cpu())
                grad_value[:, head:head_end, k_start:end].add_(gradients[2].cpu())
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
                        stream = streams[calls % 32]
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
                        if len(pending) == 32:
                            drain()
            while pending:
                drain()
        except BaseException:
            # References above remain live until all 32 streams are fenced.
            _fence_all(streams)
            raise
        _readout = {'mode': 'thirtytwo_stable_streams_original_inner_calls', 'calls': calls,
            'drained_calls': drained, 'max_pending_calls': max_pending, 'stream_count': 32,
            'stream_handles': [stream.cuda_stream for stream in streams],
            'original_CPU_add_order': True, 'original_head_chunk': 4, 'original_query_chunk': 1024,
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
    return _ThirtytwoStreamBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
