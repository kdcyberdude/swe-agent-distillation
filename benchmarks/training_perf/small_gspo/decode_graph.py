"""Experimental native-kernel graph for one E2B generation call.

The host PLE lookup, mask construction, LM head and sampler stay native. Graphs
are discarded before leaving generate, so every call captures current adapters.
Capture and the first subsequent replay must preserve all output and KV bytes.
"""
from contextlib import contextmanager
import functools


def cache_layers(cache):
    layers = cache.layers
    if (type(cache).__name__ != 'StaticCache' or getattr(cache, 'offloading', False)
            or len(layers) != 15):
        raise ValueError('Original fifteen-layer E2B static KV cache required')
    for index, layer in enumerate(layers):
        expected = 'StaticLayer' if index % 5 == 4 else 'StaticSlidingWindowLayer'
        if type(layer).__name__ != expected or not layer.is_initialized:
            raise ValueError('Initialized native local/global cache layout required')
        if layer.is_sliding and (layer.max_cache_len != 512 or layer.cumulative_length_int < 512):
            raise ValueError('Decode graph requires a full native sliding window')
    return layers


def snapshot(cache):
    return [(layer.keys.clone(), layer.values.clone(), layer.cumulative_length.clone(),
             getattr(layer, 'cumulative_length_int', None)) for layer in cache_layers(cache)]


def restore(cache, saved):
    for layer, (key, value, length, count) in zip(cache_layers(cache), saved, strict=True):
        layer.keys.copy_(key)
        layer.values.copy_(value)
        layer.cumulative_length.copy_(length)
        if count is not None:
            layer.cumulative_length_int = count


def advance_host_lengths(cache):
    # Only the Python counters are outside the graph. The three global tensor
    # counters advance in the captured native update kernels during replay.
    for layer in cache_layers(cache):
        if layer.is_sliding:
            layer.cumulative_length_int += 1


def same_cache(torch, cache, saved):
    return all(torch.equal(layer.keys, key) and torch.equal(layer.values, value)
               and torch.equal(layer.cumulative_length, length)
               and getattr(layer, 'cumulative_length_int', None) == count
               for layer, (key, value, length, count) in zip(cache_layers(cache), saved, strict=True))


def sliding_decode_updates(torch, cache):
    """Move the native full-window index allocation outside graph capture."""
    state = dict(enabled=True, restored=False)
    replacements = []
    layers = [layer for layer in cache_layers(cache) if layer.is_sliding]
    if any('update' in layer.__dict__ for layer in layers):
        raise ValueError('Original sliding-cache update binding required')
    for layer in layers:
        index = torch.tensor([-1], dtype=int, device=layer.device)
        native = layer.update

        def update(key, value, *args, _layer=layer, _index=index, _native=native, **kwargs):
            if not state['enabled']:
                return _native(key, value, *args, **kwargs)
            if key.shape[-2] != 1 or _layer.cumulative_length_int < _layer.max_cache_len:
                raise ValueError('Only a single decode token in a full sliding cache is supported')
            _layer.cumulative_length_int += 1
            # Same native roll, tensor-index assignment and in-place copy order.
            keys = _layer.keys.roll(-1, dims=-2)
            values = _layer.values.roll(-1, dims=-2)
            keys[:, :, _index] = key
            values[:, :, _index] = value
            _layer.keys.copy_(keys)
            _layer.values.copy_(values)
            return _layer.keys, _layer.values

        layer.update = update
        replacements.append((layer, update))

    def remove():
        for layer, update in replacements:
            if layer.update is not update:
                raise RuntimeError('Owned sliding-cache update binding changed')
            del layer.update
        state['restored'] = True

    return state, remove


def copy_inputs(torch, inputs, stored=None):
    if stored is not None and inputs.keys() != stored.keys():
        raise ValueError('Decode graph input fields changed')
    copied = {} if stored is None else stored
    for name, value in inputs.items():
        previous = None if stored is None else stored[name]
        if isinstance(value, torch.Tensor):
            if not value.is_cuda:
                raise ValueError('Decode graph tensor inputs must remain on CUDA')
            if stored is None:
                copied[name] = value.clone()
            else:
                if (value.shape, value.dtype, value.device) != (
                        previous.shape, previous.dtype, previous.device):
                    raise ValueError('Decode graph input layout changed')
                previous.copy_(value)
        elif isinstance(value, dict):
            copied[name] = copy_inputs(torch, value, previous)
        elif stored is None:
            copied[name] = value
        elif value is not previous and value != previous:
            raise ValueError('Decode graph cache or scalar input changed')
    return copied


@contextmanager
def binding(torch, model, result, output_directory=None):
    modules = [m for m in model.modules() if type(m).__name__ == 'Gemma4TextModel']
    if len(modules) != 1:
        raise ValueError('One original Gemma4 text decoder required')
    module, = modules
    if 'forward' in module.__dict__:
        raise ValueError('Decode graph requires the original instance forward')
    native = module.forward
    state = dict(prefills=0, warmup_decodes=0, captures=0, replays=0,
                 exact_checks=[], restored=False)
    result.setdefault('decode_graph_calls', []).append(state)
    graph = static = output = None
    warmup_stream = None
    cache_updates = remove_cache_updates = None

    @functools.wraps(native)
    def forward(*args, **kwargs):
        nonlocal graph, static, output, warmup_stream, cache_updates, remove_cache_updates
        inputs = kwargs.get('inputs_embeds')
        if (args or inputs is None or inputs.ndim != 3 or inputs.shape[0] not in (1, 2)
                or inputs.shape[-1] != 1536 or inputs.dtype != torch.bfloat16
                or module.training or torch.is_grad_enabled()):
            raise ValueError('Inference-only original E2B B1/B2 decoder required')
        if inputs.shape[1] > 1:
            if graph is not None:
                raise ValueError('A graph cannot cross generation calls')
            state['prefills'] += 1
            return native(**kwargs)
        if state['warmup_decodes'] < 3:
            if warmup_stream is None:
                warmup_stream = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            warmup_stream.wait_stream(current)
            with torch.cuda.stream(warmup_stream):
                value = native(**kwargs)
            current.wait_stream(warmup_stream)
            value.last_hidden_state.record_stream(current)
            state['warmup_decodes'] += 1
            return value
        cache = kwargs['past_key_values']
        cache_layers(cache)
        if cache_updates is None:
            cache_updates, remove_cache_updates = sliding_decode_updates(torch, cache)
            state['sliding_cache_updates'] = cache_updates
        if (kwargs.get('position_ids') is None or not isinstance(kwargs.get('attention_mask'), dict)
                or kwargs.get('per_layer_inputs') is None):
            raise ValueError('Native positions, prepared masks and frozen PLE lookup required')
        check = graph is None or state['replays'] == 0
        if check:
            before = snapshot(cache)
            cache_updates['enabled'] = False
            try:
                reference = native(**kwargs).last_hidden_state.clone()
            finally:
                cache_updates['enabled'] = True
            expected = snapshot(cache)
            restore(cache, before)
            del before
        if graph is None:
            static = copy_inputs(torch, kwargs)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=warmup_stream):
                output = native(**static)
            # Capture runs Python bookkeeping but defers device execution.
            graph.replay()
            state['captures'] += 1
        else:
            copy_inputs(torch, kwargs, static)
            advance_host_lengths(cache)
            graph.replay()
            state['replays'] += 1
        if check:
            exact = torch.equal(output.last_hidden_state, reference) and same_cache(torch, cache, expected)
            state['exact_checks'].append(dict(replay=state['replays'], output_and_cache_exact=exact))
            if output_directory is not None and (not exact or len(result['decode_graph_calls']) == 1):
                proof = dict(native=reference.cpu(), candidate=output.last_hidden_state.cpu(),
                             output_and_cache_exact=exact, replay=state['replays'])
                if not exact:
                    proof['native_cache'] = [[x.cpu() if isinstance(x, torch.Tensor) else x for x in row]
                                             for row in expected]
                    proof['candidate_cache'] = [[x.cpu() if isinstance(x, torch.Tensor) else x for x in row]
                                                for row in snapshot(cache)]
                torch.save(proof, output_directory /
                    f'decode-graph-call{len(result["decode_graph_calls"])-1}-replay{state["replays"]}.pt')
            if not exact:
                raise ValueError('Native decode graph changed hidden states or KV cache bytes')
        return output

    module.forward = forward
    try:
        yield state
    finally:
        owned = module.forward is forward
        del module.forward
        torch.cuda.synchronize()
        graph = static = output = None
        if remove_cache_updates is not None:
            remove_cache_updates()
        state['restored'] = True
        if not owned:
            raise RuntimeError('Owned native decode graph binding changed')
