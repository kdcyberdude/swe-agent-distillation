"""Private native-v8 fixture hook; install only in the admitted qualified control."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise ValueError(message)


def install(policy, output, rank, mode, *, root_admitted=False):
    require(root_admitted, 'Native attention capture is default off')
    require(mode in ('control', 'candidate'), 'Exact nativecontrol/rawcandidate arm')
    if mode != 'control':
        class Disabled:
            def set_step(self, *args):
                pass
            def finish_step(self):
                pass
            def close(self):
                return {'rank': rank, 'mode': mode, 'attention_capture_disabled': True}
            def finish(self, completed):
                return self.close()
        return Disabled()
    import torch
    from safetensors.torch import save_file
    import gemma_tiled_efficient_training_v8 as native
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    require(len([m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]) == 410,
            'Capture only the qualified dense410 native owner')
    require(sum(p.requires_grad for p in policy.parameters()) == 220,
            'Original220 trainable LoRA objects required')
    original = ALL_ATTENTION_FUNCTIONS.get_interface(native.NAME, None)
    require(original is native.tiled_attention_forward, 'Exact current native-v8 interface')
    state = {'context': None, 'captured': {}, 'handles': [], 'closed': False}
    output = Path(output) / 'native-attention-fixtures'
    if rank == 1:
        output.mkdir(exist_ok=False)

    def begin(repetition, batch_index, batch_sha256, adapter_sha256, global_targets):
        require(repetition != 1 or (batch_index == 0 and global_targets == 417),
                'Original first global batch and objective')
        state['context'] = dict(repetition=repetition, batch_index=batch_index,
                                batch_sha256=batch_sha256, initial_adapter_sha256=adapter_sha256,
                                global_target_tokens=global_targets)

    def wrapper(module, query, key, value, mask, **kwargs):
        result = original(module, query, key, value, mask, **kwargs)
        ctx = state['context']
        if (rank != 1 or ctx is None or ctx['repetition'] != 1
                or module.layer_idx not in (1, 5)
                or module.layer_idx in state['captured']):
            return result
        kind = 'local' if module.layer_idx == 1 else 'global'
        require(query.shape == (1, 32, 1924, 256 if kind == 'local' else 512),
                'Exact original rank1/update1 geometry including1024+900 chunks')
        require(key.shape == value.shape == (1, 16 if kind == 'local' else 4, 1924, query.shape[-1]),
                'Exact original grouped KV geometry')
        require(all(t.dtype == torch.bfloat16 and t.requires_grad for t in (query, key, value)),
                'Represented BF16 inputs and all native input VJPs required')
        require(module.sliding_window == (1024 if kind == 'local' else None)
                and kwargs.get('scaling') == 1.0 and kwargs.get('dropout', 0.0) == 0.0,
                'Original causal/window scale1/dropout0 contract')
        require(query is not key and query is not value and key is not value,
                'Distinct post-norm/rotary Q/K/V boundary required; upstream shared projection is separate')
        tensors = {}
        metadata = dict(kind=kind, rank=rank, layer=module.layer_idx, mode=mode,
                        source_repetition=1, source_batch_index=ctx['batch_index'],
                        batch_sha256=ctx['batch_sha256'], initial_adapter_sha256=ctx['initial_adapter_sha256'],
                        global_target_tokens=ctx['global_target_tokens'],
                        backend=native.NAME, query_chunk=1024, backward_query_head_chunk=4,
                        groups=module.num_key_value_groups, window=module.sliding_window,
                        scaling=kwargs.get('scaling'), dropout=kwargs.get('dropout', 0.0),
                        module_is_causal=module.is_causal, mask_type=type(mask).__name__,
                        mask_length=mask.length, mask_window=mask.window,
                        caller_scalars={k: v for k, v in kwargs.items()
                                        if v is None or type(v) in (str, bool, int, float)},
                        other_caller_arguments={k: {'type': type(v).__name__}
                                                for k, v in kwargs.items()
                                                if v is not None and type(v) not in (str, bool, int, float)},
                        source=str(Path(native.__file__).resolve()),
                        source_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                        inputs_are_distinct_objects=True, tensors={},
                        scope='Native qualified grouped original warmup/reset/update1; capture timing is diagnostic. '
                              'QKV boundary gradients are separate; global original shared k-projection transforms remain outside operation.')
        state['captured'][module.layer_idx] = metadata

        @torch.no_grad()
        def retain(name, tensor):
            require(tensor.device.type == 'cuda' and tensor.dtype == torch.bfloat16
                    and all(s >= 0 for s in tensor.stride()), 'Original BF16 CUDA represented tensor')
            require(bool(torch.isfinite(tensor).all()), 'Nonfinite native fixture')
            cpu = tensor.detach().to('cpu').contiguous()
            tensors[name] = cpu
            metadata['tensors'][name] = dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                dtype=str(tensor.dtype), original_device=str(tensor.device), requires_grad=tensor.requires_grad,
                represented_sha256=hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest())

        for name, tensor in [('Q', query), ('K', key), ('V', value), ('Y', result[0])]:
            retain(name, tensor)

        def hook(name):
            def capture(gradient):
                require(name not in tensors, 'One exact native gradient contribution')
                retain(name, gradient)
                if set(tensors) == {'Q', 'K', 'V', 'Y', 'gO', 'gQ', 'gK', 'gV'}:
                    path = output / (kind + '.safetensors')
                    save_file(tensors, str(path))
                    with path.open('rb') as stream:
                        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                    metadata['payload'] = dict(path=str(path.resolve()), bytes=path.stat().st_size,
                                              sha256=digest)
                    require(sum(p.stat().st_size for p in output.iterdir()) <= 512 * 2**20,
                            'Bounded512MiB attention fixture artifacts')
                    metadata['completed'] = True
                    (output / (kind + '.json')).write_text(json.dumps(metadata, indent=2) + '\n')
                    tensors.clear()
                return gradient
            return capture

        for name, tensor in [('gO', result[0]), ('gQ', query), ('gK', key), ('gV', value)]:
            state['handles'].append(tensor.register_hook(hook(name)))
        return result

    ALL_ATTENTION_FUNCTIONS.register(native.NAME, wrapper)

    def finish():
        if state['context'] is not None and state['context']['repetition'] == 1 and rank == 1:
            require(set(state['captured']) == {1, 5}
                    and all(m.get('completed') for m in state['captured'].values()),
                    'Both complete native attention fixtures before unchanged clip/Adam')
        state['context'] = None

    def close():
        try:
            return {'rank': rank, 'mode': mode, 'fixture_layers': sorted(state['captured']),
                    'fixtures_completed': all(m.get('completed') for m in state['captured'].values()),
                    'qualified_grouped_control_only': True, 'no_performance_or_quality_promotion': True}
        finally:
            for handle in state['handles']:
                handle.remove()
            ALL_ATTENTION_FUNCTIONS.register(native.NAME, original)
            state['closed'] = True

    def completed_finish(completed):
        try:
            if completed:
                finish()
        except BaseException:
            close()
            raise
        return close()

    return SimpleNamespace(set_step=begin, finish_step=finish, close=close, finish=completed_finish)
