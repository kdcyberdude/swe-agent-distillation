"""Default-off read-only actual E2B fixed-prefill body/head capture extension."""
import hashlib
import json
import os
from pathlib import Path
import re
from types import MethodType

ROOT = Path(__file__).resolve().parents[3]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def tensor_sha(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def weight_sha(weight):
    import torch
    require(weight.dtype == torch.bfloat16 and weight.ndim == 2, 'Plain represented BF16 head required')
    digest = hashlib.sha256()
    for part in weight.detach().split(4096, dim=0):
        digest.update(part.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def realized_fields(worker, language, processor):
    import inspect
    config = worker.vllm_config.model_config.hf_config
    source = Path(inspect.getfile(type(processor))).resolve()
    return {'worker_pid': os.getpid(), 'realized_head_dtype': str(processor.head_dtype),
        'realized_soft_cap': processor.soft_cap, 'realized_scale': processor.scale,
        'realized_logits_as_input': processor.logits_as_input,
        'top_hf_head_dtype': getattr(config, 'head_dtype', None),
        'text_hf_head_dtype': getattr(getattr(config, 'text_config', None), 'head_dtype', None),
        'language_hf_head_dtype': getattr(getattr(language, 'config', None), 'head_dtype', None),
        'processor_type': type(processor).__module__ + '.' + type(processor).__qualname__,
        'processor_source': str(source), 'processor_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}


def retain_realized_fields(directory, fields):
    with (directory / 'actor-realized-head-before-guard.json').open('x') as stream:
        json.dump(fields, stream, indent=2, allow_nan=False); stream.write('\n')


def observe_forward(body, before):
    original = body.forward
    def observed(module, *args, **kwargs):
        before(module, args, kwargs)
        return original(*args, **kwargs)
    body.forward = MethodType(observed, body)
    return lambda: setattr(body, 'forward', original)


class Recorder:
    """CPU fixtures may exercise hooks; actual extension requires CUDA throughout."""
    def __init__(self, tokens, predictor_position, *, require_cuda):
        self.tokens, self.predictor_position, self.require_cuda = tokens, predictor_position, require_cuda
        self.arrays, self.records, self.handles = {}, [], []

    def retain(self, name, value):
        require(name not in self.arrays, 'Repeated body boundary: ' + name)
        require(value.is_cuda or not self.require_cuda, 'Actual CUDA boundary required')
        self.arrays[name] = value.detach().cpu().contiguous().clone()
        self.records.append({'name': name, 'shape': list(value.shape), 'dtype': str(value.dtype),
            'stride': list(value.stride()), 'storage_offset': value.storage_offset(),
            'data_pointer_mod256': value.data_ptr() % 256, 'sha256': tensor_sha(value)})

    def hook(self, name, *, before=False):
        def observe(module, args, value=None):
            tensor = args[0] if before else value[0] if isinstance(value, tuple) else value
            require(tensor is not None and tensor.shape[-1] > 0, 'Missing actual body tensor')
            flat = tensor.reshape(-1, tensor.shape[-1])
            require(flat.shape[0] >= self.tokens, 'Body boundary has insufficient positions: ' + name)
            self.retain(name, flat[:self.tokens])
        return observe

    def install(self, body):
        require(len(body.layers) == 35, 'Exact E2B35 decoder layers required')
        for index, layer in enumerate(body.layers):
            self.handles.append(layer.register_forward_hook(self.hook(f'layer{index}.Y')))
        norm = body.layers[0].input_layernorm
        self.handles += [norm.register_forward_pre_hook(self.hook('layer0.input_norm.X', before=True)),
                         norm.register_forward_hook(self.hook('layer0.input_norm.Y')),
                         body.norm.register_forward_pre_hook(self.hook('final_norm.X', before=True)),
                         body.norm.register_forward_hook(self.hook('final_norm.Y'))]
        self.retain('layer0.input_norm.W', norm.weight)
        self.retain('final_norm.W', body.norm.weight)

    def close(self):
        for handle in self.handles:
            handle.remove()


def binding(runner, external, expected_ids):
    rows = list(runner.input_batch.req_ids)
    require(len(rows) == 1 and re.fullmatch(re.escape(external) + r'-[0-9a-f]{8}', rows[0]),
            'Actual single request/internal suffix mismatch')
    request = runner.requests[rows[0]]
    require(list(request.prompt_token_ids) == expected_ids and request.lora_request is None,
            'Actual base prompt/adapter identity mismatch')
    return rows[0]


class BodyWitness:
    def e2b_begin_body_witness(self, external_request_id, input_ids_json, output_directory, predictor_position):
        import torch
        require(not getattr(self, '_e2b_body_state', None), 'Body capture already armed')
        ids = json.loads(input_ids_json); directory = Path(output_directory).resolve()
        require(directory.is_relative_to(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs')
                and len(ids) == 123 and all(type(i) is int for i in ids)
                and int(predictor_position) == 121, 'Pinned fixed123-ID/outlier capture required')
        require(self.vllm_config.parallel_config.tensor_parallel_size == 1
                and Path(self.vllm_config.model_config.model).resolve() == ROOT / 'models/gemma-4-E2B-it',
                'Actual E2B TP1 actor required')
        language = self.model_runner.model.language_model
        body, processor = language.model, language.logits_processor
        actual_fields = realized_fields(self, language, processor)
        actual_fields.update({'body_do_not_compile': body.do_not_compile,
            'fast_prefill_enabled': body.fast_prefill_enabled,
            'all35_decoder_calls_use_nnModule': all(type(layer).__call__ is torch.nn.Module.__call__ for layer in body.layers),
            'input_and_final_norm_calls_use_nnModule': all(type(norm).__call__ is torch.nn.Module.__call__
                for norm in (body.layers[0].input_layernorm, body.norm))})
        retain_realized_fields(directory, actual_fields)
        require(processor.head_dtype == torch.float32 and processor.soft_cap == 30.0
                and processor.scale == 1.0 and not processor.logits_as_input,
                'Realized actor FP32 head/softcap/scale differs')
        require(actual_fields['body_do_not_compile'] and not actual_fields['fast_prefill_enabled']
                and actual_fields['all35_decoder_calls_use_nnModule']
                and actual_fields['input_and_final_norm_calls_use_nnModule'], 'Actual eager body/boundary hook routes differ')
        require(language.lm_head.weight.shape == (262144, 1536)
                and language.lm_head.weight.dtype == torch.bfloat16, 'Actual plain BF16 head shape differs')
        recorder = Recorder(len(ids), int(predictor_position), require_cuda=True)
        recorder.install(body)
        state = {'external': external_request_id, 'ids': ids, 'directory': directory,
            'realized_configuration': actual_fields,
            'recorder': recorder, 'internal': None, 'model_calls': 0, 'head_calls': [],
            'head_weight_sha256': weight_sha(language.lm_head.weight),
            'realized_head_dtype': str(processor.head_dtype), 'processor_source': str(Path(__import__('inspect').getfile(type(processor))).resolve()),
            'processor_forward': processor._apply_head, 'processor': processor}
        def before(module, args, kwargs):
            require(state['model_calls'] == 0, 'Additional model forward in fixed echo')
            state['internal'] = binding(self.model_runner, external_request_id, ids)
            positions = kwargs.get('positions', args[1] if len(args) > 1 else None)
            actual = positions.detach().cpu().reshape(-1).tolist()
            require(actual[:len(ids)] == list(range(len(ids))), 'Actual prefill position IDs mismatch')
            state['positions'] = actual; state['model_calls'] += 1
        state['restore_body_forward'] = observe_forward(body, before)
        def apply_head(module, lm_head, hidden_states, embedding_bias):
            require(state['internal'] is not None and embedding_bias is None, 'Unbound/biased actual head')
            value = state['processor_forward'](lm_head, hidden_states, embedding_bias)
            require(value.dtype == torch.float32 and hidden_states.dtype == torch.bfloat16,
                    'Actual realized head input/output dtype mismatch')
            index = len(state['head_calls']); key = f'head.call{index}'
            recorder.retain(key + '.X', hidden_states)
            final = recorder.arrays['final_norm.Y'][int(predictor_position)]
            cpu = recorder.arrays[key + '.X'].reshape(-1, hidden_states.shape[-1])
            matches = (cpu == final).all(-1).nonzero().reshape(-1).tolist()
            require(len(matches) <= 1, 'Ambiguous represented outlier head row')
            if matches:
                recorder.retain(key + '.outlier_raw_logits', value.reshape(-1, value.shape[-1])[matches[0]])
            state['head_calls'].append({'key': key, 'rows': cpu.shape[0], 'outlier_matches': matches,
                'actual_output_dtype': str(value.dtype), 'actual_input_dtype': str(hidden_states.dtype)})
            return value
        processor._apply_head = MethodType(apply_head, processor)
        self._e2b_body_state = state
        return {'armed': True, 'external_request_id': external_request_id,
            'worker_pid': os.getpid(), 'actual_head_dtype': str(processor.head_dtype),
            'realized_configuration': actual_fields}

    def e2b_take_body_witness(self, external_request_id):
        import torch
        from safetensors.torch import save_file
        state = self._e2b_body_state
        require(state and state['external'] == external_request_id, 'Take request identity mismatch')
        try:
            torch.cuda.synchronize(self.device)
            require(state['model_calls'] == 1 and len(state['recorder'].arrays) >= 41
                    and sum(bool(c['outlier_matches']) for c in state['head_calls']) == 1,
                    'Incomplete actual body/head capture')
            require(all(f'layer{i}.Y' in state['recorder'].arrays
                and state['recorder'].arrays[f'layer{i}.Y'].shape == (123, 1536) for i in range(35)),
                'All35 actual decoder123-position boundaries required')
            path = state['directory'] / 'actor-body.safetensors'
            require(not path.exists(), 'Create-only actual body evidence required')
            save_file(state['recorder'].arrays, str(path))
            from e2b_grpo_native_v3 import PRECISION_FLAGS
            return {'kind': 'e2b_actual_fixed_prefill_body_head_witness_v3', 'external_request_id': external_request_id,
                'realized_configuration': state['realized_configuration'],
                'realized_configuration_sha256': hashlib.sha256((state['directory'] / 'actor-realized-head-before-guard.json').read_bytes()).hexdigest(),
                'internal_request_id': state['internal'], 'input_ids_sha256': ids_sha(state['ids']),
                'actual_positions': state['positions'], 'worker_pid': __import__('os').getpid(),
                'CUDA_VISIBLE_DEVICES': __import__('os').environ['CUDA_VISIBLE_DEVICES'],
                'head_weight_sha256': state['head_weight_sha256'], 'realized_head_dtype': state['realized_head_dtype'],
                'processor_source': state['processor_source'], 'processor_source_sha256': hashlib.sha256(Path(state['processor_source']).read_bytes()).hexdigest(),
                'head_calls': state['head_calls'], 'records': state['recorder'].records,
                'body_precision_flags': [getattr(owner, key) for owner, key in PRECISION_FLAGS],
                'array_path': str(path), 'array_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'body_math_changed': False, 'sampler_or_adapter_witness_claimed': False}
        finally:
            state['processor']._apply_head = state['processor_forward']
            state['restore_body_forward'](); state['recorder'].close(); self._e2b_body_state = None
