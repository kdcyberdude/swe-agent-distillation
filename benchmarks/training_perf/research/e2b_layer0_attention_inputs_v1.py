"""Read-only actual layer0 cached attention inputs/output and common-input eager."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

from e2b_actor_body_witness_v3 import ids_sha, tensor_sha, weight_sha
from e2b_completion_runtime_witness_v1 import CompletionWitness
from e2b_cycle_runtime_witness_v1 import check_realized
from e2b_sampler_distribution_witness_v4 import bind_internal_id
from e2b_actor_density_v1 import ROOT, require


def layout(tensor):
    return {'shape': list(tensor.shape), 'stride': list(tensor.stride()), 'dtype': str(tensor.dtype),
        'storage_offset': tensor.storage_offset(), 'data_pointer_mod256': tensor.data_ptr() % 256}


def logical_cache(kv_cache, metadata, key, value):
    import torch
    require(kv_cache.dtype == key.dtype == value.dtype == torch.bfloat16 and kv_cache.ndim == 4
        and kv_cache.shape[1] == 1 and kv_cache.shape[-1] == 512, 'Actual unquantized layer0 logicalB,H,N,2D cache required')
    require(metadata.seq_lens.reshape(-1).tolist() == [122] and metadata.query_start_loc.tolist() == [0, 1]
        and metadata.num_actual_tokens == metadata.max_query_len == 1 and metadata.causal,
        'Actual single causal cached position121 metadata differs')
    slots = torch.arange(122, device=kv_cache.device)
    blocks = metadata.block_table[0, slots // kv_cache.shape[2]].long()
    require(bool((blocks >= 0).all()) and bool((blocks < kv_cache.shape[0]).all()), 'Physical cache block mapping invalid')
    logical = kv_cache[blocks, 0, slots % kv_cache.shape[2], :]
    k, v = logical[:, :256].unsqueeze(1), logical[:, 256:].unsqueeze(1)
    require(torch.equal(k[-1:], key) and torch.equal(v[-1:], value), 'Actual latestK/V differs from logical cache slot121')
    return k, v, blocks.detach().cpu().tolist()


def signatures(impl):
    require(type(impl).__name__ == 'TritonAttentionImpl'
        and type(impl).__module__ == 'vllm.v1.attention.backends.triton_attn', 'Actual Triton backend differs')
    require(impl.num_heads == 8 and impl.num_kv_heads == 1 and impl.head_size == 256
        and impl.scale == 1. and tuple(impl.sliding_window) == (511, 0)
        and not impl.logits_soft_cap and impl.kv_cache_dtype == 'auto'
        and not impl._is_per_token_head_quant and impl.alibi_slopes is None and impl.sinks is None,
        'Actual layer0 scaling/window/GQA/quantization/softcap differs')
    source = Path(inspect.getfile(type(impl))).resolve()
    return {'backend': type(impl).__module__ + '.' + type(impl).__name__, 'source': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'scale': impl.scale,
        'window_left_right': list(impl.sliding_window), 'num_heads': 8, 'num_kv_heads': 1,
        'head_size': 256, 'cache_dtype': impl.kv_cache_dtype, 'attention_softcap': impl.logits_soft_cap}


class AttentionWitness(CompletionWitness):
    def e2b_begin_attention_inputs(self, external, prompt_json, generated_json, directory):
        require(not getattr(self, '_e2b_attention_state', None), 'Attention already armed')
        prompt, generated = json.loads(prompt_json), json.loads(generated_json); path = Path(directory).resolve()
        require(path.is_relative_to(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs')
            and len(prompt) == 91 and len(generated) == 32, 'Pinned91+32-ID actual request required')
        fields = check_realized(self.e2b_cycle_runtime_witness_v1())
        language = self.model_runner.model.language_model; attention = language.model.layers[0].self_attn
        require(not attention.is_kv_shared_layer and not attention.config.attention_k_eq_v,
            'Layer0 projected distinctK/V contract differs')
        impl = attention.attn.impl; actual = signatures(impl)
        state = {'external': external, 'internal': None, 'prompt': prompt, 'generated': generated,
            'directory': path, 'arrays': {}, 'impl': impl, 'forward': impl.forward, 'calls': [],
            'signature': actual, 'realized_configuration': fields,
            'head_weight_sha256': weight_sha(language.lm_head.weight)}
        def observed(module, layer, query, key, value, kv_cache, metadata, output, **kwargs):
            import torch
            rows = list(self.model_runner.input_batch.req_ids)
            require(len(rows) == 1 and metadata is not None, 'Unbound/multi-request target attention')
            internal = bind_internal_id(external, rows[0], state['internal']); state['internal'] = internal
            request = self.model_runner.requests[internal]; count = len(request.output_token_ids)
            require(list(request.prompt_token_ids) == prompt and request.lora_request is None
                and list(request.output_token_ids) == generated[:count] and count <= 31, 'Actual attention cached prefix differs')
            require(metadata.seq_lens.reshape(-1).tolist() == [91 + count], 'Actual attention context length differs')
            state['calls'].append({'committed_outputs': count, 'seq_len': 91 + count})
            if count != 31: return state['forward'](layer, query, key, value, kv_cache, metadata, output, **kwargs)
            require(not state['arrays'] and query.is_cuda and query.shape == (1, 8, 256), 'Missing/repeated actual query121')
            require(query.dtype == output.dtype == torch.bfloat16 and output.shape == query.shape,
                'Actual represented query/output dtype differs')
            state['live_layouts'] = {name: layout(tensor) for name, tensor in
                [('Q', query), ('currentK', key), ('currentV', value), ('cache', kv_cache), ('output', output)]}
            state['metadata'] = {'causal': metadata.causal, 'seq_len': 122, 'num_actual_tokens': 1,
                'max_query_len': metadata.max_query_len, 'block_table': metadata.block_table.detach().cpu().tolist(),
                'block_size': kv_cache.shape[2], 'seq_threshold_3D': metadata.seq_threshold_3D,
                'num_par_softmax_segments': metadata.num_par_softmax_segments,
                'segment_buffers_present': [getattr(metadata, name) is not None for name in
                    ('softmax_segm_output', 'softmax_segm_max', 'softmax_segm_expsum')]}
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as profiler:
                with torch.profiler.record_function('actual_layer0_cached_attention121'):
                    result = state['forward'](layer, query, key, value, kv_cache, metadata, output, **kwargs)
            trace = path / 'actual-attention-chrome.json'; profiler.export_chrome_trace(str(trace))
            state['trace_path'] = str(trace); state['trace_sha256'] = hashlib.sha256(trace.read_bytes()).hexdigest()
            k, v, blocks = logical_cache(kv_cache, metadata, key, value)
            state['logical_cache_blocks'] = blocks
            state['arrays'] = {name: tensor.detach().cpu().contiguous().clone() for name, tensor in
                [('Q16', query), ('K16', k), ('V16', v), ('actor_Y16', output)]}
            from e2b_grpo_native_v3 import PRECISION_FLAGS
            state['body_precision_flags'] = [getattr(owner, key) for owner, key in PRECISION_FLAGS]
            return result
        impl.forward = MethodType(observed, impl); self._e2b_attention_state = state
        return {'armed': True, 'worker_pid': os.getpid(), 'external_request_id': external,
            'prompt_ids_sha256': ids_sha(prompt), 'generated_ids_sha256': ids_sha(generated),
            'realized_configuration': fields, 'head_weight_sha256': state['head_weight_sha256'],
            'actual_attention_signature': actual}

    def e2b_take_attention_inputs(self, external):
        import torch
        from safetensors.torch import save_file
        from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
        state = self._e2b_attention_state
        require(state and state['external'] == external, 'Attention take binding differs')
        try:
            require(len(state['calls']) == 32 and len(state['arrays']) == 4, 'Incomplete actual layer0 capture')
            q, k, v = [state['arrays'][name].to(self.device) for name in ('Q16', 'K16', 'V16')]
            module = SimpleNamespace(num_key_value_groups=8, head_dim=256, training=False)
            with torch.no_grad():
                eager, probabilities = eager_attention_forward(module, q.permute(1, 0, 2).unsqueeze(0),
                    k.permute(1, 0, 2).unsqueeze(0), v.permute(1, 0, 2).unsqueeze(0), None, scaling=1., dropout=0.)
            state['arrays']['native_eager_Y16'] = eager.reshape(1, 8, 256).cpu().contiguous()
            state['arrays']['native_eager_P16'] = probabilities.cpu().contiguous()
            from e2b_grpo_native_v3 import PRECISION_FLAGS
            require([getattr(owner, key) for owner, key in PRECISION_FLAGS] == state['body_precision_flags'],
                'Diagnostic eager changed actual body flags')
            arrays = state['directory'] / 'attention-inputs.safetensors'; require(not arrays.exists(), 'Create-only attention proof required')
            save_file(state['arrays'], str(arrays))
            return {'schema': 'e2b_actual_layer0_attention_inputs_v1', 'external_request_id': external,
                'internal_request_id': state['internal'], 'worker_pid': os.getpid(), 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
                'signature': state['signature'], 'realized_configuration': state['realized_configuration'],
                'head_weight_sha256': state['head_weight_sha256'], 'live_layouts': state['live_layouts'],
                'metadata': state['metadata'], 'calls': state['calls'], 'logical_cache_blocks': state['logical_cache_blocks'],
                'body_precision_flags': state['body_precision_flags'], 'current_KV_matches_cache_slot121': True,
                'source_eager_forward': str(Path(inspect.getfile(eager_attention_forward)).resolve()),
                'array_path': str(arrays), 'array_sha256': hashlib.sha256(arrays.read_bytes()).hexdigest(),
                'tensor_sha256': {name: tensor_sha(tensor) for name, tensor in state['arrays'].items()},
                'trace_path': state['trace_path'], 'trace_sha256': state['trace_sha256'],
                'scope': 'Forward-only layer0 actor runtime +sameBF16-input native eager on physicalGPU0; no native model load/gradient/quality admission'}
        finally:
            state['impl'].forward = state['forward']; self._e2b_attention_state = None
