"""Read-only cached-decode position121 observer; no model arithmetic changes."""
import json
import os
from pathlib import Path
from types import MethodType

from e2b_actor_body_witness_v3 import Recorder, ids_sha, weight_sha
from e2b_completion_runtime_witness_v1 import CompletionWitness
from e2b_sampler_distribution_witness_v4 import bind_internal_id
from e2b_cycle_runtime_witness_v1 import check_realized
from e2b_actor_density_v1 import ROOT, require


class DecodeRecorder(Recorder):
    def __init__(self, *, require_cuda):
        super().__init__(1, 121, require_cuda=require_cuda)
        self.active = False

    def hook(self, name, *, before=False):
        original = super().hook(name, before=before)
        def observe(module, args, value=None):
            if self.active: original(module, args, value)
        return observe


def model_binding(runner, external, prompt, generated, positions, previous=None):
    rows = list(runner.input_batch.req_ids)
    require(len(rows) == 1, 'Decode observer requires exactly one actual request')
    internal = bind_internal_id(external, rows[0], previous)
    request = runner.requests[internal]
    require(list(request.prompt_token_ids) == prompt and request.lora_request is None,
        'Actual decode prompt/base binding differs')
    outputs = list(request.output_token_ids)
    require(outputs == generated[:len(outputs)] and len(outputs) <= 31,
        'Actual cached decode token prefix differs')
    expected = list(range(len(prompt))) if not outputs else [len(prompt) + len(outputs) - 1]
    require(positions == expected, 'Actual cached decode positions/count differ')
    return internal, len(outputs)


class DecodeWitness(CompletionWitness):
    def e2b_begin_decode_body(self, external, prompt_json, generated_json, directory):
        import torch
        require(not getattr(self, '_e2b_decode_state', None), 'Decode body already armed')
        prompt, generated = json.loads(prompt_json), json.loads(generated_json)
        path = Path(directory).resolve()
        require(path.is_relative_to(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs')
            and len(prompt) == 91 and len(generated) == 32 and all(type(i) is int for i in prompt + generated),
            'Pinned ordinary91+32-ID diagnostic required')
        fields = check_realized(self.e2b_cycle_runtime_witness_v1())
        require(self.vllm_config.parallel_config.tensor_parallel_size == 1
            and Path(self.vllm_config.model_config.model).resolve() == ROOT / 'models/gemma-4-E2B-it',
            'Actual E2B TP1 required')
        language = self.model_runner.model.language_model
        body, processor = language.model, language.logits_processor
        require(body.do_not_compile and not body.fast_prefill_enabled,
            'Actual eager non-fast-prefill branch required')
        require(all(type(module).__call__ is torch.nn.Module.__call__ for module in
            [*body.layers, body.layers[0].input_layernorm, body.norm]), 'Actual decoder/norm hook route differs')
        recorder = DecodeRecorder(require_cuda=True); recorder.install(body)
        state = {'external': external, 'prompt': prompt, 'generated': generated, 'directory': path,
            'recorder': recorder, 'internal': None, 'calls': [], 'target_calls': 0, 'head_calls': 0,
            'head_weight_sha256': weight_sha(language.lm_head.weight), 'realized_configuration': fields,
            'body': body, 'body_forward': body.forward, 'processor': processor,
            'head_forward': processor._apply_head, 'target_pending_head': False}
        def forward(module, *args, **kwargs):
            positions = kwargs.get('positions', args[1] if len(args) > 1 else None)
            require(positions is not None, 'Missing actual positions')
            actual = positions.detach().cpu().reshape(-1).tolist()
            state['internal'], count = model_binding(self.model_runner, external, prompt, generated,
                actual, state['internal'])
            state['calls'].append({'positions': actual, 'committed_outputs': count})
            target = actual == [121]
            if target:
                require(state['target_calls'] == 0 and count == 31, 'Repeated/wrong target cached step')
                state['target_calls'] += 1; state['target_pending_head'] = True
            recorder.active = target
            try: return state['body_forward'](*args, **kwargs)
            finally: recorder.active = False
        def apply_head(module, lm_head, hidden_states, embedding_bias):
            value = state['head_forward'](lm_head, hidden_states, embedding_bias)
            if state['target_pending_head']:
                require(state['head_calls'] == 0 and embedding_bias is None
                    and hidden_states.shape == (1, 1536) and value.shape == (1, 262144)
                    and hidden_states.dtype == torch.bfloat16 and value.dtype == torch.float32,
                    'Actual target head shape/dtype differs')
                recorder.retain('head.X', hidden_states); recorder.retain('head.raw', value)
                require(torch.equal(recorder.arrays['head.X'].view(torch.uint8),
                    recorder.arrays['final_norm.Y'].view(torch.uint8)), 'Target head/final norm routing differs')
                state['head_calls'] += 1; state['target_pending_head'] = False
            return value
        body.forward = MethodType(forward, body); processor._apply_head = MethodType(apply_head, processor)
        self._e2b_decode_state = state
        return {'armed': True, 'worker_pid': os.getpid(), 'external_request_id': external,
            'prompt_ids_sha256': ids_sha(prompt), 'generated_ids_sha256': ids_sha(generated),
            'realized_configuration': fields, 'head_weight_sha256': state['head_weight_sha256']}

    def e2b_take_decode_body(self, external):
        import torch
        from safetensors.torch import save_file
        state = self._e2b_decode_state
        require(state and state['external'] == external, 'Decode take binding differs')
        try:
            torch.cuda.synchronize(self.device)
            require(state['target_calls'] == state['head_calls'] == 1 and len(state['calls']) == 32,
                'Incomplete actual32-step decode capture')
            recorder = state['recorder']
            require(all(recorder.arrays[f'layer{i}.Y'].shape == (1, 1536) for i in range(35)),
                'All35 one-row decoder boundaries required')
            path = state['directory'] / 'actor-decode.safetensors'
            require(not path.exists(), 'Create-only decode proof required'); save_file(recorder.arrays, str(path))
            return {'schema': 'e2b_actual_cached_decode_body_v1', 'external_request_id': external,
                'internal_request_id': state['internal'], 'worker_pid': os.getpid(),
                'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'predictor_position': 121,
                'target_position': 122, 'target_token': state['generated'][-1], 'calls': state['calls'],
                'prompt_ids_sha256': ids_sha(state['prompt']), 'generated_ids_sha256': ids_sha(state['generated']),
                'realized_configuration': state['realized_configuration'],
                'head_weight_sha256': state['head_weight_sha256'], 'records': recorder.records,
                'array_path': str(path), 'array_sha256': __import__('hashlib').sha256(path.read_bytes()).hexdigest(),
                'body_arithmetic_changed': False, 'native_model_loaded': False,
                'scope': 'One actual base cached predictor row; input IDs/sampler/terminal independently checked by controller'}
        finally:
            state['body'].forward = state['body_forward']; state['processor']._apply_head = state['head_forward']
            state['recorder'].close(); self._e2b_decode_state = None
