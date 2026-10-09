"""CPU hook/API negatives; fixtures do not earn actual runtime witnesses."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from e2b_actor_body_witness_v1 import Recorder, binding, BodyWitness, ROOT
from e2b_actor_body_trace_v1 import echo_parse


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(4, 4, bias=False)) for _ in range(35)])
        for layer in self.layers:
            layer.input_layernorm = nn.LayerNorm(4)
            layer.forward = lambda x, layer=layer: layer[0](layer.input_layernorm(x))
        self.norm = nn.LayerNorm(4)

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return self.norm(x)


class Tests(unittest.TestCase):
    def test_hooks_capture_actual_values_and_restore(self):
        model = Body(); recorder = Recorder(3, 1, require_cuda=False); recorder.install(model)
        inputs = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        with torch.no_grad(): output = model(inputs)
        recorder.close()
        self.assertTrue(torch.equal(recorder.arrays['layer0.input_norm.X'], inputs[0]))
        self.assertTrue(torch.equal(recorder.arrays['final_norm.Y'], output[0]))
        self.assertEqual(sum(k.startswith('layer') and k.endswith('.Y') for k in recorder.arrays), 36)
        self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules()))

    def test_actual_scope_rejects_cpu_before_any_runtime_claim(self):
        recorder = Recorder(3, 1, require_cuda=True)
        with self.assertRaisesRegex(ValueError, 'Actual CUDA'): recorder.retain('X', torch.ones(3, 4))

    def test_binding_rejects_other_prompt_adapter_and_internal_id(self):
        req = SimpleNamespace(prompt_token_ids=[2, 3], lora_request=None)
        runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=['cmpl-fixed-0-1234abcd']), requests={'cmpl-fixed-0-1234abcd': req})
        self.assertEqual(binding(runner, 'cmpl-fixed-0', [2, 3]), 'cmpl-fixed-0-1234abcd')
        for ids in ([3, 2], [2]):
            with self.assertRaises(ValueError): binding(runner, 'cmpl-fixed-0', ids)
        req.lora_request = object()
        with self.assertRaises(ValueError): binding(runner, 'cmpl-fixed-0', [2, 3])
        req.lora_request = None
        with self.assertRaises(ValueError): binding(runner, 'cmpl-other-0', [2, 3])

    def test_installed_echo_zero_schema_and_score_shift(self):
        body = {'model': 'base', 'prompt': [2, 3, 4]}
        scores = [None, -.3, -.4]
        response = {'model': 'base', 'choices': [{'prompt_token_ids': [2, 3, 4],
            'logprobs': {'tokens': ['token_id:2', 'token_id:3', 'token_id:4'], 'token_logprobs': scores},
            'prompt_logprobs': [None, {'3': {'logprob': -.3}}, {'4': {'logprob': -.4}}]}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 1}}
        self.assertEqual(echo_parse(body, response), scores)
        response['choices'][0]['prompt_logprobs'][2]['4']['logprob'] = -.5
        with self.assertRaisesRegex(ValueError, 'Independent prompt'): echo_parse(body, response)

    def test_realized_head_dtype_and_lifecycle_interface(self):
        processor = SimpleNamespace(head_dtype=torch.bfloat16, soft_cap=30.0, scale=1.0, logits_as_input=False)
        worker = SimpleNamespace(vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1),
            model_config=SimpleNamespace(model=str(ROOT / 'models/gemma-4-E2B-it'))),
            model_runner=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(model=object(), logits_processor=processor))))
        with self.assertRaisesRegex(ValueError, 'Realized actor FP32'):
            BodyWitness.e2b_begin_body_witness(worker, 'cmpl-fixed-0', json.dumps(list(range(123))),
                str(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/cpu-fixture/worker'), 121)
        # The installed API exposes private projection BEFORE softcap, so this
        # wrapper's positional signature must match the pinned installed source.
        import ast
        path = Path(__file__).parents[2] / '.venv/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py'
        tree = ast.parse(path.read_text())
        fn = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_apply_head')
        self.assertEqual([arg.arg for arg in fn.args.args], ['self', 'lm_head', 'hidden_states', 'embedding_bias'])


if __name__ == '__main__': unittest.main()
